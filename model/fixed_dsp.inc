/* The entry union holds a dense layout for these records and a Q5_K head window for a Q5_K head. */
static int fixed_dense(qg_bank_spec s) {
    return s.kind==QG_BANK_MATRIX || (s.kind==QG_BANK_HEAD && s.type[0]!=13);
}

/* One held lease covers every record in a published window. Only reset releases it. */
static int fixed_window(qx_dsp_context *ctx,graph *g,qg_request p,const uint8_t *data,size_t bytes,uint32_t *accepted) {
    unsigned n=p.rows,first=p.start;
    /* During a slab only the outstanding bank miss can admit another window. */
    if (g->running) {
        if (g->running!=QG_SLAB_START || !g->slab || !g->active || g->wait.kind!=QG_NEED_BANK ||
            g->wait.count!=1 || p.src!=g->wait.ticket) return -1;
    } else if (g->active || g->pos || p.src) return -1;
    if (p.id!=g->nwindow || p.id>=QG_WINDOWS ||
        first!=g->window_records || !n || n>QG_FIXED_SLOTS-first ||
        bytes!=sizeof(qx_bank_span)+n*sizeof(qg_fixed_entry)) return -1;
    if (g->bank_bytes[1]) return -1;
    for (unsigned i=first;i<QG_FIXED_SLOTS;++i) if (g->bank[i].data) return -1;
    qx_bank_span span;memcpy(&span,data,sizeof(span));
    if (span.offset || !span.length || span.length>QX_HMX_BANK_MAX_PAYLOAD) return -1;
    const qg_fixed_entry *entry=(const qg_fixed_entry *)(data+sizeof(span));
    unsigned end=0,expanded=0,alloc=0,requested=!g->running;
    for (unsigned i=0;i<n;++i) {
        const qg_fixed_entry *e=entry+i;unsigned size;
        if (g->bank[first+i].data || e->offset%QG_WINDOW_ALIGN || e->offset<end ||
            !e->bytes || e->bytes>QX_HMX_SLOT_BYTES-sizeof(qg_request)-sizeof(e->spec) ||
            e->offset>span.length || e->bytes>span.length-e->offset ||
            validate_record(g,e->spec,first+i,e->bytes,&size)) return -1;
        if (fixed_dense(e->spec) && e->dense.version) {
            if (e->dense.type!=e->spec.type[0] || e->dense.rows!=e->spec.rows ||
                qx_dense_bytes(e->dense.version,e->dense.type,e->dense.rows,e->spec.cols)!=e->bytes) return -1;
        } else if (e->head.version) {
            if (e->spec.kind!=QG_BANK_HEAD || e->head.first_row!=(e->spec.key%256)*QX_Q5_HEAD_WINDOW ||
                e->head.rows!=e->spec.rows || qx_q5_head_bytes(&e->head)!=e->bytes) return -1;
        } else if (e->head.first_row || e->head.rows) return -1;
        for (unsigned j=0;j<first;++j) if (g->bank[j].spec.key==e->spec.key) return -1;
        for (unsigned j=0;j<i;++j) if (entry[j].spec.key==e->spec.key) return -1;
        if (e->spec.key==g->wait.value[0]) requested=1;
        if (size!=e->bytes) expanded+=size;
        alloc+=size;end=e->offset+e->bytes;
    }
    if (!requested || end!=span.length || g->window_expanded+expanded>(1u<<20)) return -1;
    *accepted=0;
    qx_bank_lease *lease=g->window+p.id;
    QX_PROFILE_START(ctx,start);
    int rc=qx_bank_acquire(&span,lease);
    QX_PROFILE_END(ctx,start,QX_DSP_BANK_SYNC);
    if (rc) return lease->held?rc:0;
    for (unsigned i=0;i<n;++i) {
        const qg_fixed_entry *e=entry+i; qg_bank_spec spec=e->spec;
        int local=qg_param_expands(&spec);
        unsigned size=local?spec.rows*4:e->bytes;
        uint8_t *raw=(uint8_t *)lease->data+e->offset;
        uint8_t *buf=raw;
        if (local) {
            buf=malloc(size);
            if (!buf) {
                for (unsigned j=0;j<i;++j) release_bank(g->bank+first+j);
                return qx_bank_release(lease);
            }
            copy_record(spec,buf,raw,e->bytes);
        }
        g->bank[first+i]=(compact_bank){.data=buf,.spec=spec,.bytes=size,.window=p.id+1,.head=spec.kind==QG_BANK_HEAD && !fixed_dense(spec)?e->head:(qx_q5_head_window){0},
            .dense_version=fixed_dense(spec)?e->dense.version:0};
    }
    g->bank_bytes[0]+=alloc;g->mapped_bytes+=alloc-expanded;g->window_expanded+=expanded;
    ++g->nwindow;g->window_records+=n;record_peak(g,0);*accepted=1;return 0;
}
