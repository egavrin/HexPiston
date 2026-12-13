/* Slab setup must determine which inputs are defined by the layer.
   A partial write, a missing operand or a direct HYPER projection still
   requires the original, fully initialized row. Check the actual residual
   owner through load, inject, normalization, save and the single-row tail. */
static void check_slab_flow(unsigned fallback) {
    graph *g=calloc(1,sizeof(*g));
    assert(g);
    g->limit=QG_CONTEXT; g->last=39;
    qg_instruction plan[]={
        {.op=QG_COMPACT_PARAM,.p={.src=QG_HC_NORM}},
        {.op=QG_COMPACT_MATRIX,.p={.src=NORMAL,.dst=DOWN,.cols=QG_X,.rows=128}},
        {.op=QG_COMPACT_MATRIX,.p={.src=NORMAL,.dst=DOWN,.cols=QG_X,.start=128,.rows=132}},
        {.op=QG_HC_DOWN},
        {.op=QG_COMPACT_MATRIX,.p={.src=DOWN,.dst=MIX_UP,.cols=256,.rows=QG_X}},
        {.op=QG_HC_MIX},
        {.op=QG_COMPACT_MATRIX,.p={.src=MIXED,.dst=RESULT,.cols=QG_H,.rows=QG_H}},
        {.op=QG_INJECT},
        {.op=QG_COMPACT_PARAM,.p={.src=QG_ROUTER}}
    };
    if (fallback==1) --plan[2].p.rows;
    if (fallback==2) --plan[1].p.rows;
    if (fallback==3) plan[4].p.src=KEY;
    if (fallback==4) plan[6].p.dst=HYPER;
    g->plan=malloc(sizeof(plan)); assert(g->plan);
    memcpy(g->plan,plan,sizeof(plan)); g->plan_count=sizeof(plan)/sizeof(*plan);
    uint64_t allocated;
    assert(!slab_open(g,&(qg_request){.rows=65},&allocated));
    prefill_slab *s=g->slab;
    s->stage=SLAB_PANELS;
    if (fallback!=5) start_plan(g,QG_SLAB_START);
    assert(!prepare_rows(g,QG_CHUNK));
    qx_dsp_context ctx={0};
    float norm[QG_X];
    for (unsigned i=0;i<QG_X;++i) norm[i]=0.375f;
    for (unsigned offset=0;offset<65;offset+=QG_CHUNK) {
        unsigned count=offset==64?1:QG_CHUNK;
        for (unsigned j=0;j<count;++j) {
            slab_row *r=slab_at(s,offset+j);
            r->token=4095-offset-j;
            for (unsigned i=0;i<QG_X;++i) r->hyper[i]=offset+j+(i%13)*0.25f;
            memset(g->rows+j,0xa7,sizeof(token_row));
            g->rows[j].hyper[0]=-123456;
            g->rows[j].core[0]=-654321;
        }
        assert(!slab_panel(&ctx,g,&(qg_request){.start=offset,.rows=count}));
        for (unsigned j=0;j<count;++j) {
            token_row *r=g->rows+j;
            assert(r->token==4095-offset-j);
            assert(r->hyper[0]==(fallback?(float)(offset+j):-123456.0f));
            assert(r->core[0]==(fallback?0:-654321.0f));
            for (unsigned i=0;i<QG_H;++i) r->result[i]=0.5f;
            for (unsigned h=0;h<4;++h) r->down[256+h]=h+1;
            for (unsigned k=0;k<QG_TOP;++k) { r->experts[k]=k; r->route[k]=0.125f; }
            r->shared=0.75f;
            memset(r->mixed,0,sizeof(r->mixed));
        }
        assert(!slab_instruction(&ctx,g,QG_INJECT,&(qg_request){0},g->rows));
        void *state=g;
        assert(command_impl(&ctx,&state,QG_HC_NORM,&(qg_request){0},sizeof(qg_request),NULL,0,NULL)==-1); /* Missing RMS weights must be rejected. */
        struct { qg_request p; float w[QG_X]; } *cmd=calloc(1,sizeof(*cmd));
        assert(cmd);
        memcpy(cmd->w,norm,sizeof(norm));
        assert(!command_impl(&ctx,&state,QG_HC_NORM,cmd,sizeof(*cmd),NULL,0,NULL));
        free(cmd);
        s->stage=SLAB_ROUTED; g->indexed[0]=offset+count;
        assert(!slab_save(&ctx,g));
        for (unsigned j=0;j<count;++j) {
            slab_row *r=slab_at(s,offset+j);
            for (unsigned i=0;i<QG_X;++i)
                assert(r->hyper[i]==offset+j+(i%13)*0.25f+(i/QG_H+1)*0.5f);
            float expected[QG_H];
            rms(r->hyper,expected,norm,QG_H);
            assert(!memcmp(expected,g->rows[j].norm,sizeof(expected)));
            if (!fallback) assert(g->rows[j].hyper[0]==-123456);
        }
    }
    assert(!qx_dsp_graph_close(g));
    printf("PASS persistent slab residual across 32+32+1 rows, fallback=%u\n",fallback);
}
