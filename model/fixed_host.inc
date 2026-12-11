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
    unsigned first=reserve_stage?c->target_count:c->count;
    qsort(c->records,first,sizeof(c->records[0]),larger_record);
    qsort(c->records+first,c->count-first,sizeof(c->records[0]),larger_record);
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

static int publish_fixed(qx_model *m,const fixed_catalog *c,unsigned w,unsigned capacity,const fixed_scratch scratch[2]) {
    const fixed_record *records[QG_FIXED_SLOTS];
    unsigned first=m->stats.fixed_records,n=0;
    for (unsigned i=0;i<c->count;++i)
        if (c->records[i].window==w) records[n++]=c->records+i;
    if (!n || records[n-1]->offset+records[n-1]->bytes!=capacity) return -1;
    qx_hmx_bank **bank=m->windows+w;
    ++m->stats.weight_map_attempts;
    if (qx_hmx_bank_open(m->hmx,capacity+QG_WINDOW_TAIL,bank)) return fixed_window_stop(m,w);
    void *base=NULL;
    if (qx_hmx_bank_begin(*bank,&base)) return fixed_window_stop(m,w);
    uint8_t *cmd=payload(m); qg_fixed_entry *entry=(qg_fixed_entry *)(cmd+sizeof(qx_bank_span));
    fixed_reader lanes[2]={{.model=m,.records=records,.entry=entry,.base=base,
                            .count=n,.stride=1,.scratch=scratch[0]}};
    pthread_t thread;
    if (n>1 && (!scratch[0].head || scratch[1].head) && (!scratch[0].dense || scratch[1].dense)) {
        lanes[1]=lanes[0];
        lanes[1].first=1;
        lanes[1].stride=2;
        lanes[1].scratch=scratch[1];
        if (!pthread_create(&thread,NULL,read_fixed_lane,lanes+1)) lanes[0].stride=2;
    }
    read_fixed_lane(lanes);
    unsigned lane_count=lanes[0].stride;
    /* Finish all writes before publication or cancellation of the mapped bank. */
    if (lane_count==2) pthread_join(thread,NULL);
    int rc=0;
    for (unsigned i=0;i<lane_count;++i) {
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
    unsigned used=entry[n-1].offset+entry[n-1].bytes;
    if (qx_hmx_bank_publish(*bank,used)) return fixed_window_stop(m,w);
    qx_bank_span span;
    if (qx_hmx_bank_slice(*bank,0,used,&span)) return fixed_window_stop(m,w);
    memcpy(cmd,&span,sizeof(span));
    uint32_t accepted=0;
    TRY(rpc(m,QG_FIXED_WINDOW,(qg_request){.id=w,.start=first,.rows=n},sizeof(span)+n*sizeof(*entry),&accepted,sizeof(accepted)));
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
static int prepare_fixed(qx_model *m) {
    if (m->fixed_prepared) return 0;
    fixed_catalog *c=calloc(1,sizeof(*c));if (!c) return -2;
    m->plan=calloc(QG_PLAN_LIMIT,sizeof(*m->plan));
    if (!m->plan) { free(c); return -2; }
    unsigned count=m->count,layer=m->layer;qx_model_stats saved=m->stats;
    m->catalog=c;
    m->recording=1;
    int rc=enumerate_fixed(m);
    m->stats=saved;m->catalog=NULL;m->recording=0;
    m->mtp_map_staging=m->mtp!=0;
    unsigned used[QG_WINDOWS]={0},windows=rc?0:pack_windows(c,used,m->mtp_map_staging);
    size_t head_bytes=QX_Q5_HEAD_WINDOW*QX_Q5_HEAD_ROW_BYTES;
    size_t dense_bytes=qx_dense_bytes(QX_DENSE_V1,8,QX_DENSE_PANEL,8192);
    fixed_scratch scratch[2]={{0}};
    for (unsigned i=0;i<2;++i) if (windows) {
        scratch[i].head=malloc(head_bytes);
        scratch[i].dense=malloc(dense_bytes);
    }
    for (unsigned w=0;!rc && w<windows && !m->stats.fixed_window_stops;++w)
        rc=publish_fixed(m,c,w,used[w],scratch);
    if (m->mtp_map_staging) {
        uint64_t displaced[2]={0};
        for (unsigned i=0;i<c->count;++i)
            if (c->records[i].window>=m->stats.fixed_windows) displaced[i>=c->target_count]+=c->records[i].bytes;
        fprintf(stderr,"mtp_stage_displaced_target_bytes=%llu mtp_stage_displaced_draft_bytes=%llu\n",
                (unsigned long long)displaced[0],(unsigned long long)displaced[1]);
    }
    for (unsigned i=0;i<2;++i) {
        free(scratch[i].dense);
        free(scratch[i].head);
    }
    fprintf(stderr,"fixed_windows=%llu catalog_records=%u resident_records=%llu raw_bytes=%llu registered_bytes=%llu head_bytes=%llu fallback=%u\n",
            (unsigned long long)m->stats.fixed_windows,c->count,(unsigned long long)m->stats.fixed_records,
            (unsigned long long)m->stats.fixed_window_bytes,(unsigned long long)m->stats.fixed_window_extent,
            (unsigned long long)m->stats.fixed_head_bytes,c->count-(unsigned)m->stats.fixed_records);
    m->count=count;m->layer=layer;free(c);
    if (!rc) m->fixed_prepared=1;
    return rc;
}
