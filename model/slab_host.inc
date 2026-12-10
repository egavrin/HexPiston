static int slab_run(qx_model *m,const uint32_t *ids,unsigned count,unsigned panel,uint32_t *next) {
    TRY(prepare_fixed(m));
    TRY(publish_plan(m));
    uint64_t allocated=0;
    TRY(rpc(m,QG_SLAB_OPEN,(qg_request){.rows=count,.start=m->position},0,&allocated,sizeof(allocated)));
    for (unsigned off=0;off<count;off+=panel) {
        unsigned n=count-off<panel?count-off:panel;
        TRY(compact_embeddings(m,ids+off,n));
        TRY(rpc(m,QG_SLAB_FILL,(qg_request){.start=off,.rows=n},n*(4+m->embedding->row_bytes),NULL,0));
    }

    qg_request p={.layer=m->epoch,.start=m->position,.rows=count,.flag=next!=NULL};
    unsigned op=QG_SLAB_START,bytes=0,ticket=0,layer=0,cursor=0,pc=0;
    uint64_t generation=0;
    unsigned panels=40*((count+panel-1)/panel);
    for (;;) {
        qg_slab_reply reply;
        int rc=rpc(m,op,p,bytes,&reply,sizeof(reply));
        if (rc) {
            fprintf(stderr,"slab_failure pos=%u layer=%u cursor=%u pc=%u kind=%u ticket=%u\n",
                    m->position,layer,cursor,pc,p.src,ticket);
            return rc;
        }
        const qg_reply *step=&reply.step;
        if (reply.generation && (!m->route_stage_pending || reply.generation!=generation ||
            step->kind!=QG_YIELD)) return -1;
        generation=reply.generation;
        m->route_stage_pending=generation!=0;
        if (step->kind==QG_DONE) {
            unsigned experts=step->value[2],gdn_chunks=step->value[QG_SLAB_GDN_CHUNKS];
            if (reply.layer!=40 || reply.cursor!=count || step->count!=(unsigned)(next!=NULL) ||
                step->value[1]!=panels || experts<40*(QG_TOP+1) || experts>40*(QG_EXPERTS+1) ||
                gdn_chunks>30*(count/(2*QG_CHUNK)) || (next && step->value[0]>=QG_VOCAB)) return -1;
            uint64_t us[QG_TIME_COUNT];
            memcpy(us,step->value+3,sizeof(us));
            m->stats.resident_head_us+=us[QG_TIME_HEAD];m->stats.resident_dense_us+=us[QG_TIME_DENSE];
            m->stats.resident_moe_us+=us[QG_TIME_MOE];m->stats.resident_gdn_us+=us[QG_TIME_GDN];
            m->stats.resident_qsa_us+=us[QG_TIME_QSA];
            m->stats.slab_panels+=panels;
            m->stats.slab_experts+=experts;
            m->stats.compact_experts+=experts;
            m->stats.expert_sets+=experts;
            m->stats.ple_rows+=16*count;
            if (next) m->stats.compact_head_windows+=(QG_VOCAB+QG_HEAD_ROWS-1)/QG_HEAD_ROWS;
            if (allocated>m->stats.slab_peak_bytes) m->stats.slab_peak_bytes=allocated;
            ++m->stats.prefill_slabs;
            fprintf(stderr,"prefill_slab start=%u rows=%u panel=%u layers=40 panel_visits=%u expert_records=%u route_assignments=%u scratch_bytes=%llu gdn_hmx_chunks=%u\n",
                    m->position,count,panel,panels,experts,count*40*QG_TOP,(unsigned long long)allocated,gdn_chunks);
            if (next) *next=step->value[0];
            return 0;
        }
        if (step->ticket<=ticket || reply.layer<layer || reply.layer>40 || reply.cursor>count ||
            (reply.layer==layer && (reply.cursor<cursor || (reply.cursor==cursor && step->pc<pc))) ||
            step->pc>m->plan_count || (step->kind!=QG_YIELD && step->pc==m->plan_count)) return -1;
        layer=reply.layer; cursor=reply.cursor; pc=step->pc; ticket=step->ticket;
        p=(qg_request){.layer=m->epoch,.start=m->position,.rows=count,.id=ticket,
                       .src=step->kind,.dst=layer,.cols=cursor,.flag=pc};
        op=QG_SLAB_RESUME;
        bytes=sizeof(generation);
        const qg_instruction *ins=m->plan+pc;
        if (step->kind==QG_YIELD) {
            if (step->count) return -1;
            ++m->stats.resident_yields;
        } else {
            ++m->stats.resident_misses;
            if (step->kind==QG_NEED_PLE) {
                if (ins->op!=QG_PLE_ROWS || layer!=1 || !step->count || step->count>QG_CHUNK*16) return -1;
                for (unsigned i=0;i<step->count;i+=16) {
                    unsigned n=step->count-i<16?step->count-i:16;
                    TRY(read_ple(m,m->ple_table,reply.ple_ids+i,n,(uint8_t *)payload(m)+bytes));
                    bytes+=136*n;
                }
            } else if (step->kind==QG_NEED_EXPERTS) {
                if (cursor!=count || ins->op!=QG_COMPACT_EXPERT || ins->p.layer!=layer) return -1;
                qg_request publish={.layer=m->epoch,.start=m->position,.id=ticket,.dst=layer,.cols=cursor};
                TRY(refill_layer(m,step,0,publish,&generation));
            } else if (step->kind==QG_NEED_BANK) {
                unsigned key=step->value[0];
                if (step->count!=1 || find_bank(m,key)!=QG_BANKS) return -1;
                if (ins->op==QG_COMPACT_EXPERT) {
                    if (ins->p.layer!=layer || key!=qg_expert_key(layer,QG_EXPERTS)) return -1;
                    m->layer=layer;
                    unsigned slot;
                    TRY(ensure_expert(m,QG_EXPERTS,&slot));
                } else TRY(refill_fixed(m,ins,key));
            } else return -1;
        }
        memcpy(payload(m),&generation,sizeof(generation));
    }
}

int qx_model_prefill_slab(qx_model *m,const uint32_t *ids,unsigned count,unsigned panel,float *logits,uint32_t *next) {
    if (panel!=QG_CHUNK || logits) return -1;
    if (!m || m->failed ||
        !ids || !count || count>QG_SLAB_MAX || count>m->context-m->position) return -1;
    for (unsigned i=0;i<count;++i) if (ids[i]>=QG_VOCAB) return -1;
    int rc=slab_run(m,ids,count,panel,next);
    if (rc) m->failed=1;
    else {
        if (m->mtp) memcpy(m->mtp_ids+m->position,ids,count*4);
        m->position+=count;
    }
    return rc;
}
