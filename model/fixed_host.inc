/* Enumerate the same cold record reads as inference, without requesting routed IDs,
   uploading transient weights, or executing a model operation. */
static int enumerate_fixed(qx_model *m) {
    for (m->layer=0;m->layer<40;++m->layer) {
        TRY(layer_prefix(m));
        TRY(route_panel(m,NULL));
        unsigned slot;TRY(ensure_expert(m,QG_EXPERTS,&slot));
    }
    TRY(output_head(m,NULL));
    m->catalog->target_count=m->catalog->count;
    if (m->mtp) {
        const part norms[]={{"nextn.enorm.weight",1,QG_H},{"nextn.hnorm.weight",1,QG_X}};
        TRY(parameters(m,QG_MTP_NORM,norms,2,0,NULL,0));
        TRY(projection(m,"nextn.eh_proj.weight",0,QKV,RESULT,QG_H,2*QG_H,NULL));
        TRY(mixer(m,"hc_attn",0));TRY(sparse_attention(m));TRY(mixer(m,"hc_ffn",0));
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
            if (r->bytes>QX_HMX_BANK_MAX_PAYLOAD-off) continue;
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
static int publish_fixed(qx_model *m,fixed_catalog *c,unsigned w,unsigned capacity,uint8_t *head_scratch,uint8_t *dense_scratch,unsigned dense_type) {
    qx_hmx_bank **bank=m->windows+w;unsigned first=m->stats.fixed_records,n=0;
    ++m->stats.weight_map_attempts;
    if (qx_hmx_bank_open(m->hmx,capacity,bank)) return fixed_window_stop(m,w);
    void *base=NULL;
    if (qx_hmx_bank_begin(*bank,&base)) return fixed_window_stop(m,w);
    uint8_t *cmd=payload(m); qg_fixed_entry *entry=(qg_fixed_entry *)(cmd+sizeof(qx_bank_span));
    unsigned filled=0;
    for (unsigned i=0;i<c->count;++i) {
        fixed_record *r=c->records+i;if (r->window!=w) continue;
        memset((uint8_t *)base+filled,0,r->offset-filled);
        unsigned off=r->offset;
        qx_q5_head_window head={0};
        if (head_scratch && r->spec.kind==QG_BANK_HEAD) {
            qx_q5_head_window candidate={QX_Q5_HEAD_V1,(r->spec.key%256)*QX_Q5_HEAD_WINDOW,r->spec.rows};
            if (r->parts==1 && qx_q5_head_bytes(&candidate)==r->bytes) head=candidate;
        }
        for (unsigned j=0;j<r->parts;++j) {
            fixed_source *src=r->source+j;
            if (!src->tensor) m->layer=(r->spec.key-QG_DENSE_KEYS)/257;
            uint8_t *dst=(uint8_t *)base+off;
            int rc=compact_read(m,m->trunk,src->tensor,src->offset,QG_EXPERTS,head.version?head_scratch:dst,src->bytes);
            if (rc) return rc;
            if (head.version && qx_q5_head_encode(&head,head_scratch,src->bytes,dst,src->bytes)) {
                memcpy(dst,head_scratch,src->bytes);head=(qx_q5_head_window){0};
            }
            off+=src->bytes;
        }
        unsigned version=0,type=r->spec.type[0];
        if (dense_scratch && r->parts==1 && r->spec.kind==QG_BANK_MATRIX && (!dense_type || type==dense_type) &&
            qx_dense_bytes(QX_DENSE_V1,type,r->spec.rows,r->spec.cols)==r->bytes) {
            uint8_t *raw=(uint8_t *)base+r->offset;
            if (qx_dense_finite(type,raw,r->bytes)) {
                unsigned stride=r->bytes/r->spec.rows;
                for (unsigned j=0;j<r->spec.rows;j+=QX_DENSE_PANEL) {
                    unsigned rows=r->spec.rows-j<QX_DENSE_PANEL?r->spec.rows-j:QX_DENSE_PANEL;
                    uint8_t *panel=raw+(size_t)j*stride;
                    qx_dense_reorder_panel(type,rows,r->spec.cols,panel,dense_scratch,0);
                    memcpy(panel,dense_scratch,rows*stride);
                }
                version=QX_DENSE_V1;
            }
        }
        filled=off;
        entry[n]=(qg_fixed_entry){.spec=r->spec,.offset=r->offset,.bytes=r->bytes,.head=head};
        if (version) entry[n].dense=(qg_dense_window){version,type,r->spec.rows};
        ++n;
    }
    if (!n || filled!=capacity) return -1;
    if (qx_hmx_bank_publish(*bank,capacity)) return fixed_window_stop(m,w);
    qx_bank_span span;
    if (qx_hmx_bank_slice(*bank,0,capacity,&span)) return fixed_window_stop(m,w);
    memcpy(cmd,&span,sizeof(span));
    uint32_t accepted=0;
    TRY(rpc(m,QG_FIXED_WINDOW,(qg_request){.id=w,.start=first,.rows=n},sizeof(span)+n*sizeof(*entry),&accepted,sizeof(accepted)));
    if (!accepted) return fixed_window_stop(m,w);
    if (accepted!=1) return -1;
    for (unsigned i=0;i<n;++i) {
        qg_fixed_entry *e=entry+i;unsigned size=e->spec.kind==QG_BANK_PARAM?e->spec.rows*4:e->bytes;
        m->bank[first+i]=(host_bank){.key=e->spec.key,.bytes=size,.group=qg_copy_group(&e->spec)};
        m->bank_bytes[0]+=size;m->stats.fixed_window_bytes+=e->bytes;
        if (e->spec.kind==QG_BANK_HEAD) m->stats.fixed_head_bytes+=e->bytes;
        if (e->spec.kind==QG_BANK_HEAD && e->head.version) m->stats.direct_head_bytes+=e->bytes;
    }
    ++m->stats.fixed_windows;m->stats.fixed_records+=n;
    unsigned extent=4096+((capacity+4095u)&~4095u);
    m->stats.fixed_window_extent+=extent;m->stats.compact_mapped_bytes+=capacity;m->stats.mapped_live_bytes+=extent;
    if (m->stats.mapped_live_bytes>m->stats.mapped_peak_bytes) m->stats.mapped_peak_bytes=m->stats.mapped_live_bytes;
    if (++m->stats.weight_maps_live>m->stats.weight_maps_peak) m->stats.weight_maps_peak=m->stats.weight_maps_live;
    return 0;
}
static int prepare_fixed(qx_model *m) {
    if (!windows_enabled(m) || m->fixed_prepared) return 0;
    fixed_catalog *c=calloc(1,sizeof(*c));if (!c) return -2;
    unsigned count=m->count,layer=m->layer;qx_model_stats saved=m->stats;
#ifndef QX_OPPO_PRODUCTION
    const char *trace=m->trace,*prefill=m->prefill_trace;
    m->trace=m->prefill_trace=NULL;
#endif
    m->catalog=c;
    int rc=enumerate_fixed(m);
    m->stats=saved;m->catalog=NULL;
#ifdef QX_OPPO_PRODUCTION
    m->mtp_map_staging=m->mtp!=0;
    int packed_head=1,packed_dense=1;
    unsigned type=0;
#else
    m->trace=trace;m->prefill_trace=prefill;
    m->mtp_map_staging=m->mtp && m->stage_requested;
    const char *layout=getenv("QX_Q5_HEAD_LAYOUT");
    int packed_head=!layout || strcmp(layout,"0");
    const char *dense=getenv("QX_DENSE_LAYOUT");
    unsigned type=dense && !strcmp(dense,"q8_0")?8:dense && !strcmp(dense,"iq4_xs")?23:0;
    int packed_dense=dense && (type || !strcmp(dense,"1"));
#endif
    unsigned used[QG_WINDOWS]={0},windows=rc?0:pack_windows(c,used,m->mtp_map_staging);
    uint8_t *scratch=packed_head?malloc(QX_Q5_HEAD_WINDOW*QX_Q5_HEAD_ROW_BYTES):NULL;
    uint8_t *dense_scratch=packed_dense?malloc(qx_dense_bytes(QX_DENSE_V1,8,QX_DENSE_PANEL,8192)):NULL;
    for (unsigned w=0;!rc && w<windows && !m->stats.fixed_window_stops;++w) rc=publish_fixed(m,c,w,used[w],scratch,dense_scratch,type);
    if (m->mtp_map_staging) {
        uint64_t displaced[2]={0};
        for (unsigned i=0;i<c->count;++i)
            if (c->records[i].window>=m->stats.fixed_windows) displaced[i>=c->target_count]+=c->records[i].bytes;
        fprintf(stderr,"mtp_stage_displaced_target_bytes=%llu mtp_stage_displaced_draft_bytes=%llu\n",
                (unsigned long long)displaced[0],(unsigned long long)displaced[1]);
    }
    free(dense_scratch);
    free(scratch);
    fprintf(stderr,"fixed_windows=%llu catalog_records=%u resident_records=%llu raw_bytes=%llu registered_bytes=%llu head_bytes=%llu fallback=%u\n",
            (unsigned long long)m->stats.fixed_windows,c->count,(unsigned long long)m->stats.fixed_records,
            (unsigned long long)m->stats.fixed_window_bytes,(unsigned long long)m->stats.fixed_window_extent,
            (unsigned long long)m->stats.fixed_head_bytes,c->count-(unsigned)m->stats.fixed_records);
    m->count=count;m->layer=layer;free(c);
    if (!rc) m->fixed_prepared=1;
    return rc;
}
