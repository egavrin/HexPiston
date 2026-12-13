/* Enumerate the same cold record reads as inference, without requesting routed IDs,
   uploading transient weights, or executing a model operation. */
static int enumerate_fixed(qx_model *m) {
    for (m->layer=0;m->layer<40;++m->layer) {
        TRY(layer_prefix(m));
        TRY(route_panel(m,NULL));
        TRY(compact_expert(m,QG_EXPERTS));
        TRY(rpc(m,QG_INJECT,(qg_request){0},0,NULL,0));
    }
    TRY(output_head(m));
    m->recording=0;
    m->catalog->target_count=m->catalog->count;
    if (m->mtp) {
        const part norms[]={{"nextn.enorm.weight",1,QG_H},{"nextn.hnorm.weight",1,QG_X}};
        TRY(parameters(m,QG_MTP_NORM,norms,2,0,NULL,0));
        TRY(projection(m,"nextn.eh_proj.weight",0,QKV,RESULT,QG_H,2*QG_H));
        TRY(mixer(m,"hc_attn",0));TRY(sparse_attention(m,0));TRY(mixer(m,"hc_ffn",0));
        TRY(route_panel(m,NULL));
        unsigned slot;TRY(ensure_expert(m,QG_EXPERTS,&slot));
        TRY(mixer(m,"nextn.hc_head",1));
    }
    return 0;
}
static int larger_record(const void *av,const void *bv) {
    const fixed_record *a=av,*b=bv;
    if (a->bytes!=b->bytes) return a->bytes>b->bytes?-1:1;
    return (a->spec.key>b->spec.key)-(a->spec.key<b->spec.key);
}
static unsigned pack_windows(fixed_catalog *c,unsigned used[QG_WINDOWS],int reserve_stage) {
    unsigned windows=0;
    /* Keep first use in plan order for streaming. MTP must fit the target
       before giving spare capacity to the optional draft. */
    if (reserve_stage) {
        unsigned first=c->target_count;
        qsort(c->records,first,sizeof(c->records[0]),larger_record);
        qsort(c->records+first,c->count-first,sizeof(c->records[0]),larger_record);
    }
    for (unsigned i=0;i<c->count;++i) {
        fixed_record *r=c->records+i;r->window=QG_WINDOWS;
        for (unsigned w=0;w<QG_WINDOWS-(unsigned)reserve_stage;++w) {
            unsigned off=(used[w]+QG_WINDOW_ALIGN-1)&~(QG_WINDOW_ALIGN-1);
            if (r->bytes>QX_HMX_BANK_MAX_PAYLOAD-QG_WINDOW_TAIL-off) continue;
            r->offset=off;r->window=w;used[w]=off+r->bytes;
            if (windows<=w) windows=w+1;
            break;
        }
    }
    return windows;
}
static int fixed_window_stop(qx_model *m,unsigned w) {
    ++m->stats.fixed_window_stops;
    return qx_hmx_bank_close(&m->windows[w]);
}
typedef struct { uint8_t *head,*dense; } fixed_scratch;
typedef struct {
    const qx_model *model;
    const fixed_record *const *records;
    qg_fixed_entry *entry;
    uint8_t *base;
    unsigned count,first,stride;
    fixed_scratch scratch;
    qx_model_stats stats;
    int rc;
} fixed_reader;

static void *read_fixed_lane(void *arg) {
    fixed_reader *lane=arg;
    const qx_model *m=lane->model;
    for (unsigned i=lane->first;i<lane->count;i+=lane->stride) {
        const fixed_record *r=lane->records[i];
        uint8_t *raw=lane->base+r->offset,*dst=raw;
        qx_q5_head_window head={0};
        if (lane->scratch.head && r->spec.kind==QG_BANK_HEAD) {
            qx_q5_head_window candidate={QX_Q5_HEAD_V1,(r->spec.key%256)*QX_Q5_HEAD_WINDOW,r->spec.rows};
            if (r->parts==1 && qx_q5_head_bytes(&candidate)==r->bytes) head=candidate;
        }
        /* A matrix in a pack layout goes to the window as it is. */
        const qx_tensor *matrix=r->parts==1 && r->spec.kind!=QG_BANK_EXPERT ? r->source[0].tensor : NULL;
        unsigned laid_out=matrix ? matrix->type : 0;
        for (unsigned j=0;j<r->parts;++j) {
            const fixed_source *src=r->source+j;
            unsigned layer=src->tensor?0:(r->spec.key-QG_DENSE_KEYS)/257;
            int encode=head.version && laid_out!=QX_TYPE_Q5_K_HEAD;
            lane->rc=read_compact_source(m,&lane->stats,m->trunk,src->tensor,src->offset,layer,QG_EXPERTS,
                                         encode?lane->scratch.head:dst,src->bytes);
            if (lane->rc) return NULL;
            if (encode && qx_q5_head_encode(&head,lane->scratch.head,src->bytes,dst,src->bytes)) {
                memcpy(dst,lane->scratch.head,src->bytes);head=(qx_q5_head_window){0};
            }
            dst+=src->bytes;
        }
        unsigned version=laid_out==QX_TYPE_Q8_0_TILED?QX_DENSE_V1:0,type=r->spec.type[0];
        if (!version && laid_out!=QX_TYPE_Q5_K_HEAD && lane->scratch.dense && r->parts==1 && (r->spec.kind==QG_BANK_MATRIX || r->spec.kind==QG_BANK_HEAD) &&
            qx_dense_bytes(QX_DENSE_V1,type,r->spec.rows,r->spec.cols)==r->bytes &&
            qx_dense_finite(type,raw,r->bytes)) {
            unsigned stride=r->bytes/r->spec.rows;
            for (unsigned j=0;j<r->spec.rows;j+=QX_DENSE_PANEL) {
                unsigned rows=r->spec.rows-j<QX_DENSE_PANEL?r->spec.rows-j:QX_DENSE_PANEL;
                uint8_t *panel=raw+(size_t)j*stride;
                qx_dense_reorder_panel(type,rows,r->spec.cols,panel,lane->scratch.dense,0);
                memcpy(panel,lane->scratch.dense,rows*stride);
            }
            version=QX_DENSE_V1;
        }
        if (i+1<lane->count) memset(dst,0,lane->records[i+1]->offset-r->offset-r->bytes);
        qg_bank_spec spec=r->spec;
        unsigned bytes=pack_router(&spec,raw,r->bytes);
        memset(raw+bytes,0,r->bytes-bytes);
        lane->entry[i]=(qg_fixed_entry){.spec=spec,.offset=r->offset,.bytes=bytes,.head=head};
        if (version) lane->entry[i].dense=(qg_dense_window){version,type,r->spec.rows};
    }
    return NULL;
}

/* One window can be in flight. Readers never touch the shared RPC packet. */
typedef struct fixed_load {
    fixed_catalog catalog;
    unsigned used[QG_WINDOWS],windows,count;
    const fixed_record *records[QG_FIXED_SLOTS];
    qg_fixed_entry entry[QG_FIXED_SLOTS];
    fixed_scratch scratch[2];
    fixed_reader lanes[2];
    pthread_t thread[2];
    int live[2];
} fixed_load;

static int start_window(qx_model *m,fixed_load *load) {
    unsigned w=m->stats.fixed_windows,n=0;
    if (w==load->windows || m->stats.fixed_window_stops) return 0;
    const fixed_catalog *c=&load->catalog;
    const fixed_record **records=load->records;
    unsigned capacity=load->used[w];
    for (unsigned i=0;i<c->count;++i)
        if (c->records[i].window==w) records[n++]=c->records+i;
    if (!n || records[n-1]->offset+records[n-1]->bytes!=capacity) return -1;
    qx_hmx_bank **bank=m->windows+w;
    ++m->stats.weight_map_attempts;
    if (qx_hmx_bank_open(m->hmx,capacity+QG_WINDOW_TAIL,bank)) return fixed_window_stop(m,w);
    void *base=NULL;
    if (qx_hmx_bank_begin(*bank,&base)) return fixed_window_stop(m,w);
    fixed_scratch *scratch=load->scratch;
    unsigned stride=n>1 && (!scratch[0].head || scratch[1].head) &&
                           (!scratch[0].dense || scratch[1].dense) ? 2 : 1;
    load->count=n;
    for (unsigned i=0;i<stride;++i) {
        load->lanes[i]=(fixed_reader){.model=m,.records=records,.entry=load->entry,.base=base,
            .count=n,.first=i,.stride=stride,.scratch=scratch[i]};
        load->live[i]=!pthread_create(load->thread+i,NULL,read_fixed_lane,load->lanes+i);
        if (!load->live[i]) read_fixed_lane(load->lanes+i);
    }
    return 0;
}

static int finish_window(qx_model *m,fixed_load *load,unsigned ticket,unsigned key) {
    unsigned w=m->stats.fixed_windows,first=m->stats.fixed_records,n=load->count;
    unsigned capacity=load->used[w];
    qx_hmx_bank **bank=m->windows+w;
    fixed_reader *lanes=load->lanes;
    qg_fixed_entry *entry=load->entry;
    load->count=0;
    int rc=0;
    for (unsigned i=0;i<lanes[0].stride;++i) {
        if (load->live[i]) pthread_join(load->thread[i],NULL);
        m->stats.compact_read_seconds+=lanes[i].stats.compact_read_seconds;
#ifdef QX_PREFILL_PROFILE
        if (m->profile) m->profile->storage_s+=lanes[i].stats.compact_read_seconds;
#endif
        m->stats.compact_read_bytes+=lanes[i].stats.compact_read_bytes;
        m->stats.fixed_read_bytes+=lanes[i].stats.fixed_read_bytes;
        if (!rc) rc=lanes[i].rc;
    }
    if (rc) {
        int cleanup=qx_hmx_bank_close(bank);
        return cleanup?cleanup:rc;
    }
    if (ticket) {
        unsigned i=0;
        while (i<n && entry[i].spec.key!=key) ++i;
        if (i==n || m->bank_bytes[1]) return fixed_window_stop(m,w);
    }
    unsigned used=entry[n-1].offset+entry[n-1].bytes;
    if (qx_hmx_bank_publish(*bank,used)) return fixed_window_stop(m,w);
    qx_bank_span span;
    if (qx_hmx_bank_slice(*bank,0,used,&span)) return fixed_window_stop(m,w);
    uint8_t *cmd=payload(m);
    memcpy(cmd,&span,sizeof(span));
    memcpy(cmd+sizeof(span),entry,n*sizeof(*entry));
    uint32_t accepted=0;
    TRY(rpc(m,QG_FIXED_WINDOW,(qg_request){.id=w,.start=first,.rows=n,.src=ticket},sizeof(span)+n*sizeof(*entry),&accepted,sizeof(accepted)));
    if (!accepted) return fixed_window_stop(m,w);
    if (accepted!=1) return -1;
    for (unsigned i=0;i<n;++i) {
        qg_fixed_entry *e=entry+i;unsigned size=qg_param_expands(&e->spec)?e->spec.rows*4:e->bytes;
        m->bank[first+i]=(host_bank){.key=e->spec.key,.bytes=size,.group=qg_copy_group(&e->spec)};
        m->bank_bytes[0]+=size;m->stats.fixed_window_bytes+=e->bytes;
        if (e->spec.kind==QG_BANK_HEAD) m->stats.fixed_head_bytes+=e->bytes;
        if (e->spec.kind==QG_BANK_HEAD && e->head.version) m->stats.direct_head_bytes+=e->bytes;
    }
    ++m->stats.fixed_windows;m->stats.fixed_records+=n;
    unsigned extent=4096+((capacity+QG_WINDOW_TAIL+4095u)&~4095u);
    m->stats.fixed_window_extent+=extent;m->stats.compact_mapped_bytes+=capacity;m->stats.mapped_live_bytes+=extent;
    if (m->stats.mapped_live_bytes>m->stats.mapped_peak_bytes) m->stats.mapped_peak_bytes=m->stats.mapped_live_bytes;
    if (++m->stats.weight_maps_live>m->stats.weight_maps_peak) m->stats.weight_maps_peak=m->stats.weight_maps_live;
    return 0;
}
static int end_fixed(qx_model *m) {
    fixed_load *load=m->loading;
    if (!load) return 0;
    int rc=0;
    if (load->count) {
        for (unsigned i=0;i<load->lanes[0].stride;++i)
            if (load->live[i]) pthread_join(load->thread[i],NULL);
        rc=qx_hmx_bank_close(&m->windows[m->stats.fixed_windows]);
    }
    const fixed_catalog *c=&load->catalog;
    if (m->mtp_map_staging) {
        uint64_t displaced[2]={0};
        for (unsigned i=0;i<c->count;++i)
            if (c->records[i].window>=m->stats.fixed_windows) displaced[i>=c->target_count]+=c->records[i].bytes;
        fprintf(stderr,"mtp_stage_displaced_target_bytes=%llu mtp_stage_displaced_draft_bytes=%llu\n",
                (unsigned long long)displaced[0],(unsigned long long)displaced[1]);
    }
    for (unsigned i=0;i<2;++i) {
        free(load->scratch[i].dense);
        free(load->scratch[i].head);
    }
    fprintf(stderr,"fixed_windows=%llu catalog_records=%u resident_records=%llu raw_bytes=%llu registered_bytes=%llu head_bytes=%llu fallback=%u\n",
            (unsigned long long)m->stats.fixed_windows,c->count,(unsigned long long)m->stats.fixed_records,
            (unsigned long long)m->stats.fixed_window_bytes,(unsigned long long)m->stats.fixed_window_extent,
            (unsigned long long)m->stats.fixed_head_bytes,c->count-(unsigned)m->stats.fixed_records);
    free(load);m->loading=NULL;
    return rc;
}

static int prepare_fixed(qx_model *m,int stream) {
    if (m->fixed_prepared) return 0;
    fixed_load *load=calloc(1,sizeof(*load));if (!load) return -2;
    m->plan=calloc(QG_PLAN_LIMIT,sizeof(*m->plan));
    if (!m->plan) { free(load);return -2; }
    unsigned count=m->count,layer=m->layer;qx_model_stats saved=m->stats;
    m->loading=load;m->catalog=&load->catalog;m->recording=1;
    int rc=enumerate_fixed(m);
    m->stats=saved;m->catalog=NULL;m->recording=0;m->count=count;m->layer=layer;
    m->mtp_map_staging=m->mtp!=0;
    if (!rc) load->windows=pack_windows(&load->catalog,load->used,m->mtp_map_staging);
    for (unsigned i=0;i<2 && load->windows;++i) {
        load->scratch[i].head=malloc(QX_Q5_HEAD_WINDOW*QX_Q5_HEAD_ROW_BYTES);
        load->scratch[i].dense=malloc(qx_dense_bytes(QX_DENSE_V1,8,QX_DENSE_PANEL,8192));
    }
    while (!rc) {
        rc=start_window(m,load);
        if (rc || !load->count || (stream && !m->mtp)) break;
        rc=finish_window(m,load,0,0);
    }
    if (rc || !load->count) {
        int cleanup=end_fixed(m);
        if (!rc) rc=cleanup;
    }
    if (!rc) m->fixed_prepared=1;
    return rc;
}
