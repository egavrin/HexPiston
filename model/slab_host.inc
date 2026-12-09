static int slab_run(qx_model *m,const uint32_t *ids,unsigned count,unsigned panel,float *logits,int record) {
    TRY(prepare_fixed(m));
    uint64_t allocated=0;
    TRY(rpc(m,QG_SLAB_OPEN,(qg_request){.rows=count,.start=m->position},0,&allocated,sizeof(allocated)));
    if (allocated>m->stats.slab_peak_bytes) m->stats.slab_peak_bytes=allocated;
    const qx_tensor *t=m->embedding;
#ifndef QX_OPPO_PRODUCTION
    if (!t || t->rank!=2 || t->dims[0]!=QG_H || t->dims[1]!=QG_VOCAB || t->type!=30 || t->row_bytes!=QG_H*2) return -1;
#endif
    for (unsigned off=0;off<count;off+=panel) {
        unsigned n=count-off<panel?count-off:panel;
        uint8_t *raw=payload(m); memcpy(raw,ids+off,n*4);
        for (unsigned j=0;j<n;++j)
            TRY(compact_read(m,m->trunk,t,(uint64_t)ids[off+j]*t->row_bytes,0,raw+n*4+j*t->row_bytes,t->row_bytes));
        TRY(rpc(m,QG_SLAB_FILL,(qg_request){.start=off,.rows=n},n*(4+t->row_bytes),NULL,0));
    }
    uint64_t experts_before=m->stats.slab_experts;
    for (m->layer=0;m->layer<40;++m->layer) {
        for (unsigned off=0;off<count;off+=panel) {
            unsigned n=count-off<panel?count-off:panel;
            m->recording=record && !off;
            m->count=n;
            TRY(rpc(m,QG_SLAB_PANEL,(qg_request){.layer=m->layer,.start=off,.rows=n},0,NULL,0));
            TRY(layer_prefix(m));
            TRY(route_panel(m,NULL));
            TRY(rpc(m,QG_SLAB_SAVE,(qg_request){.layer=m->layer},0,NULL,0));
            ++m->stats.slab_panels;
        }
        m->recording=record;
        uint16_t counts[QG_EXPERTS+1];
        TRY(rpc(m,QG_SLAB_GROUPS,(qg_request){.layer=m->layer},0,counts,sizeof(counts)));
        unsigned assignments=0;
        for (unsigned e=0;e<QG_EXPERTS;++e) assignments+=counts[e];
        if (assignments!=count*QG_TOP || counts[QG_EXPERTS]!=count) return -1;
        for (unsigned e=0;e<=QG_EXPERTS;++e) if (counts[e]) {
            unsigned slot;
            TRY(ensure_expert(m,e,&slot));
            TRY(rpc(m,QG_SLAB_EXPERT,(qg_request){.layer=m->layer,.src=e,.id=slot},0,NULL,0));
            ++m->stats.compact_experts; ++m->stats.expert_sets; ++m->stats.slab_experts;
        }
        TRY(rpc(m,QG_SLAB_ADVANCE,(qg_request){.layer=m->layer},0,NULL,0));
    }
    if (m->next) {
        m->count=1;
        TRY(rpc(m,QG_SLAB_OUTPUT,(qg_request){.layer=40},0,NULL,0));
        TRY(output_head(m,logits));
    }
    TRY(rpc(m,QG_SLAB_CLOSE,(qg_request){.layer=40},0,NULL,0));
    ++m->stats.prefill_slabs;
    fprintf(stderr,"prefill_slab start=%u rows=%u panel=%u layers=40 panel_visits=%u expert_records=%llu route_assignments=%u scratch_bytes=%llu\n",
            m->position,count,panel,40*((count+panel-1)/panel),(unsigned long long)(m->stats.slab_experts-experts_before),
            count*40*QG_TOP,(unsigned long long)allocated);
    return 0;
}
int qx_model_prefill_slab(qx_model *m,const uint32_t *ids,unsigned count,unsigned panel,float *logits,uint32_t *next) {
#ifdef QX_OPPO_PRODUCTION
    if (panel!=QG_CHUNK || logits) return -1;
#endif
    if (!m || m->failed || !compact_enabled(m) || m->first || m->last!=39 || tracing(m) ||
        !ids || !count || count>QG_SLAB_MAX || count>m->context-m->position ||
        !panel || panel>QG_CHUNK || (logits && !next)) return -1;
    for (unsigned i=0;i<count;++i) if (ids[i]>=QG_VOCAB) return -1;
    if (next) TRY(start_recording(m));
    int record=m->recording;
    m->next=next;
    if (m->mtp) memcpy(m->mtp_ids+m->position,ids,count*4);
    int rc=slab_run(m,ids,count,panel,logits,record);
    m->next=NULL; m->recording=record;
    rc=finish_recording(m,rc);
    if (rc) m->failed=1; else m->position+=count;
    return rc;
}
