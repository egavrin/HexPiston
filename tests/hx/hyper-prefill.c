/* Execute a resident projection through its DFlash capture and the next
   missing bank. Compare with an independent, fully materialized mixer. */
#define QX_SIM_HMX
#define QX_SIM_TABLE_PAGES
#define QX_SIM_TIME_WORKERS
#define QG_CLOCK_US() UINT64_C(0)
#include "standalone.inc"
#include "../../model/graph_dsp.c"

int qx_bank_release(qx_bank_lease *lease) { (void)lease;abort(); }
int qx_bank_acquire(const qx_bank_span *span,qx_bank_lease *lease) { (void)span;(void)lease;abort(); }
int HAP_mem_request(HAP_mem_req_payload_t *p) { (void)p;abort(); }
enum { LONG_ROWS=512 };
static token_row rows[LONG_ROWS];
static graph g;
static prefill_slab s;
static df_session df;
static uint32_t seed=417;
static unsigned sample(void) {
    seed=seed*1664525+1013904223;
    return seed>>24;
}

static void run(qx_dsp_context *ctx,unsigned panels,unsigned type,unsigned workers,unsigned fallback) {
    unsigned m=panels*QG_CHUNK,bytes=QG_X*qx_dsp_row_bytes(type,256);
    uint8_t *weights=memalign(128,bytes);
    float *expected=malloc(m*QG_H*sizeof(float));
    assert(weights && expected && m<=LONG_ROWS);
    if (type==30) {
        for (unsigned i=0;i<bytes/2;++i)
            ((uint16_t *)weights)[i]=(uint16_t)((sample()&1?0x8000:0)|0x3b00|sample());
    } else {
        uint8_t *gguf=malloc(bytes);assert(gguf);
        for (unsigned i=0;i<bytes;++i) gguf[i]=sample();
        for (unsigned i=0;i<QG_X;++i) {
            uint16_t scales[]={qx_half_bits(0.00013f),qx_half_bits(0.00027f)};
            memcpy(gguf+i*144,scales,sizeof(scales));
        }
        qx_k_tile_rows(12,QG_X,256,weights,gguf,1);
        free(gguf);
    }
    qg_instruction plan[]={
        {.op=QG_COMPACT_MATRIX,.p={.layer=11,.src=DOWN,.dst=MIX_UP,.rows=QG_X,.cols=256}},
        {.op=QG_HC_MIX,.p={.flag=1,.layer=20}},
        {.op=QG_COMPACT_PARAM,.p={.src=QG_ROUTER,.layer=20,.start=77}}
    };
    if (fallback==1)
        plan[2]=(qg_instruction){.op=QG_COMPACT_MATRIX,.p={.layer=77,.src=MIX_UP,.dst=RESULT,.rows=32,.cols=QG_X}};
    memset(&g,0,sizeof(g));memset(&s,0,sizeof(s));memset(&df,0,sizeof(df));
    g.slab=&s; g.rows=rows; g.count=QG_CHUNK; g.last=39; g.limit=QG_CONTEXT;
    g.running=QG_SLAB_START; g.active=1; g.plan=plan; g.plan_count=3;
    g.df=&df; df.windows=QX_DF_SECTIONS;
    s.direct_rows=fallback!=2; s.phase=SLAB_PREFIX; s.stage=SLAB_PANEL_ACTIVE;
    s.count=m; s.extra_rows=rows+QG_CHUNK; s.group_panels=panels; s.layer=20;
    g.bank[0]=(compact_bank){.data=weights,.bytes=bytes,.spec={.kind=QG_BANK_MATRIX,.type={type},
                              .key=11,.rows=QG_X,.cols=256}};
    const float *down[LONG_ROWS];
    float *up[LONG_ROWS];
    for (unsigned r=0;r<m;++r) {
        down[r]=rows[r].down; up[r]=rows[r].up;
        for (unsigned i=0;i<256;++i) rows[r].down[i]=((int)sample()-128)*0.0061f;
        for (unsigned i=0;i<QG_X;++i) rows[r].norm[i]=((int)sample()-128)*0.0125f;
    }
    worker_count=workers;
    unsigned grant=ctx->vtcm_bytes;
    if (fallback==3) {
        ctx->vtcm_bytes=192u<<10;
        memset(ctx->vtcm+ctx->vtcm_bytes,0x95,65536);
    }
    uint64_t t=hexagon_sim_read_pcycles(),ticks=worker_cycles;
    assert(qx_dsp_tiled_rows(ctx,type,m,QG_X,256,down,weights,up,0)==1 && !pending);
    for (unsigned r=0;r<m;++r)
        hyper_mix(rows[r].up,rows[r].norm,expected+r*QG_H,QG_H);
    uint64_t ref=hexagon_sim_read_pcycles()-t,ref_workers=worker_cycles-ticks;
    for (unsigned r=0;r<m;++r) {
        memset(rows[r].up,0x96,sizeof(rows[r].up));
        memset(rows[r].mixed,0x95,sizeof(rows[r].mixed));
    }
    uint64_t macs=ctx->tiles;
    qg_slab_reply reply={0};
    t=hexagon_sim_read_pcycles();ticks=worker_cycles;
    assert(!slab_step(ctx,&g,&reply) && !pending);
    uint64_t cycles=hexagon_sim_read_pcycles()-t,callbacks=worker_cycles-ticks;
    assert(reply.step.kind==QG_NEED_BANK && reply.step.pc==2 && reply.step.value[0]==77);
    assert(ctx->tiles-macs==panels*(QG_X/32)*(256/32));
    for (unsigned r=0;r<m;++r) {
        unsigned page=r/QG_CHUNK,at=r%QG_CHUNK;
        assert(!memcmp(rows[r].mixed,expected+r*QG_H,QG_H*sizeof(float)));
        assert(df.valid[0][page]==UINT32_MAX);
        for (unsigned i=0;i<QG_H;++i)
            assert(df.tap[0][page][at*QG_H+i]==qx_half_bits(expected[r*QG_H+i]));
        if (!fallback) {
            for (unsigned i=0;i<sizeof(rows[r].up);++i) assert(((uint8_t *)up[r])[i]==0x96);
        } else {
            float mixed[QG_H];
            hyper_mix(up[r],rows[r].norm,mixed,QG_H);
            assert(!memcmp(mixed,expected+r*QG_H,sizeof(mixed)));
        }
    }
    if (fallback==3)
        for (unsigned i=0;i<65536;++i) assert(ctx->vtcm[ctx->vtcm_bytes+i]==0x95);
    ctx->vtcm_bytes=grant;
    for (unsigned p=0;p<panels;++p) free(df.tap[0][p]);
    printf("PASS hyper mixer rows=%u type=%u workers=%u fallback=%u ref=%llu workers_ref=%llu graph=%llu workers_graph=%llu\n",
           m,type,workers,fallback,(unsigned long long)ref,(unsigned long long)ref_workers,
           (unsigned long long)cycles,(unsigned long long)callbacks);
    fflush(stdout);
    free(expected);free(weights);
}
/* The original instructions are the oracle for the complete mixer:
   the optional injection, RMS, the down projection, its gates, the up
   projection and the mix. Rows hold the injection gates and results. */
static void mixer_reference(qx_dsp_context *ctx,unsigned m,unsigned type,const uint8_t *weights,
                            const uint8_t *up,const float *gain,slab_row *page,int inject,
                            float (*down)[260],float *mixed) {
    const float *x[LONG_ROWS],*gates[LONG_ROWS];
    float *y[LONG_ROWS],*ups[LONG_ROWS];
    hyper_job job={rows,m,QG_INJECT,gain,page};
    if (inject) graph_rows_run(ctx,m,hyper_rows,&job);
    job.op=QG_HC_NORM;
    graph_rows_run(ctx,m,hyper_rows,&job);
    for (unsigned j=0;j<m;++j) {
        x[j]=rows[j].norm;y[j]=rows[j].down;
        gates[j]=rows[j].down;ups[j]=rows[j].up;
    }
    for (unsigned j=0;j<m;j+=256)
        assert(qx_dsp_tiled_rows(ctx,type,m-j<256?m-j:256,260,QG_X,x+j,weights,y+j,0)==1 && !pending);
    job.op=QG_HC_DOWN;
    graph_rows_run(ctx,m,hyper_rows,&job);
    assert(qx_dsp_tiled_rows(ctx,30,m,QG_X,256,gates,up,ups,0)==1 && !pending);
    for (unsigned j=0;j<m;++j) {
        hyper_mix(rows[j].up,rows[j].norm,mixed+j*QG_H,QG_H);
        memcpy(down[j],rows[j].down,sizeof(*down));
    }
}

/* One 8192-wide input group would exhaust the full 8 MiB grant.
   Compare the graph with two explicit complete projections, including
   the last four unpadded injection channels. */
static void check_injection(qx_dsp_context *ctx,unsigned m,unsigned type) {
    enum { W=260, H=QG_X };
    unsigned bytes=W*qx_dsp_row_bytes(type,H);
    uint8_t *weights=memalign(128,bytes);
    slab_row *page=memalign(128,m*sizeof(*page));
    float *gain=malloc(H*sizeof(float));
    float (*expected)[W]=malloc(m*sizeof(*expected));
    const float *x[LONG_ROWS];
    float *y[LONG_ROWS];
    assert(weights && gain && page && expected);
    if (type==30) {
        for (unsigned i=0;i<bytes/2;++i)
            ((uint16_t *)weights)[i]=(uint16_t)((sample()&1?0x8000:0)|0x3b00|sample());
    } else {
        uint8_t *tmp=malloc(bytes);assert(tmp);
        uint16_t scale=qx_half_bits(0.00013f);
        for (unsigned i=0;i<bytes;i+=34) {
            memcpy(tmp+i,&scale,2);
            for (unsigned k=2;k<34;++k) tmp[i+k]=sample();
        }
        qx_k_tile_rows(8,W,H,weights,tmp,1);
        free(tmp);
    }
    for (unsigned i=0;i<H;++i) gain[i]=0.8f+sample()*0.001f;
    /* The simulator heap has no room for a copy of the residuals. Replay them. */
    uint32_t residuals=seed;
    for (unsigned j=0;j<m;++j) {
        for (unsigned c=0;c<H;++c) page[j].hyper[c]=((int)sample()-128)*0.0031f;
        x[j]=rows[j].norm;y[j]=expected[j];
        memset(rows[j].down,0x59,sizeof(rows[j].down));
        rows[j].up[0]=-11;
    }
    worker_count=8;
    hyper_job job={rows,m,QG_HC_NORM,gain,page};
    graph_rows_run(ctx,m,hyper_rows,&job);
    for (unsigned j=0;j<m;j+=256)
        assert(qx_dsp_tiled_rows(ctx,type,m-j<256?m-j:256,W,H,x+j,weights,y+j,0)==1 && !pending);
    memset(&g,0,sizeof(g));memset(&s,0,sizeof(s));
    g.rows=rows;g.slab=&s;g.count=QG_CHUNK;
    s.group_panels=m/QG_CHUNK;s.extra_rows=rows+QG_CHUNK;
    qg_request request={.layer=11,.src=NORMAL,.dst=DOWN,.rows=W,.cols=H};
    assert(!matrix_dense_group(ctx,&g,&request,weights,bytes,type,0));
    assert(s.group_done && !pending);
    for (unsigned j=0;j<m;++j)
        assert(!memcmp(expected[j],rows[j].down,sizeof(expected[j])) && rows[j].up[0]==-11);

    uint8_t *up=memalign(128,H*256*2);
    float (*gates)[4]=malloc(m*sizeof(*gates));
    float *mixed=malloc(m*QG_H*sizeof(float));
    static uint8_t poison[H*4];
    memset(poison,0xa9,sizeof(poison));
    assert(up && gates && mixed);
    for (unsigned i=0;i<H*256;++i)
        ((uint16_t *)up)[i]=(uint16_t)((sample()&1?0x8000:0)|0x3b00|sample());
    for (unsigned j=0;j<m;++j) {
        for (unsigned c=0;c<QG_H;++c) rows[j].result[c]=((int)sample()-128)*0.0047f;
        for (unsigned h=0;h<4;++h) gates[j][h]=((int)sample()-128)*0.013f;
    }
    qg_instruction plan[]={
        {.op=QG_INJECT},
        {.op=QG_COMPACT_PARAM,.p={.src=QG_HC_NORM,.start=10}},
        {.op=QG_COMPACT_MATRIX,.p=request},{.op=QG_HC_DOWN},
        {.op=QG_COMPACT_MATRIX,.p={.layer=12,.src=DOWN,.dst=MIX_UP,.rows=H,.cols=256}},
        {.op=QG_HC_MIX},{.op=QG_COMPACT_PARAM,.p={.src=QG_ROUTER,.start=77}}
    };
    /* Without the up projection the original instructions run up to its
       bank miss. With it, one fused pass mixes and never stores FP32 norms.
       The last mode also fuses the preceding injection into that pass. */
    unsigned fused_runs=0;
    for (unsigned mode=0;mode<3;++mode) {
        int inject=mode==2;
        uint32_t next=seed;
        seed=residuals;
        for (unsigned j=0;j<m;++j) {
            for (unsigned c=0;c<H;++c) page[j].hyper[c]=((int)sample()-128)*0.0031f;
            memcpy(rows[j].down+256,gates[j],sizeof(gates[j]));
        }
        mixer_reference(ctx,m,type,weights,up,gain,page,inject,expected,mixed);
        /* No mode under test writes MIX_UP. It holds the expected norms for
           mode 0 and the expected residuals for the fused modes. */
        for (unsigned j=0;j<m;++j) memcpy(rows[j].up,mode?page[j].hyper:rows[j].norm,H*4);
        seed=residuals;
        for (unsigned j=0;j<m;++j)
            for (unsigned c=0;c<H;++c) page[j].hyper[c]=((int)sample()-128)*0.0031f;
        seed=next;
        memset(&g,0,sizeof(g));memset(&s,0,sizeof(s));
        g.rows=rows;g.slab=&s;g.count=QG_CHUNK;
        s.group_panels=m/QG_CHUNK;s.extra_rows=rows+QG_CHUNK;
        g.bank[0]=(compact_bank){.data=(uint8_t *)gain,.bytes=H*4,
            .spec={.kind=QG_BANK_PARAM,.key=10,.type={QG_HC_NORM}}};
        g.bank[1]=(compact_bank){.data=weights,.bytes=bytes,
            .spec={.kind=QG_BANK_MATRIX,.key=11,.type={type},.rows=W,.cols=H}};
        if (mode) g.bank[2]=(compact_bank){.data=up,.bytes=H*256*2,
            .spec={.kind=QG_BANK_MATRIX,.key=12,.type={30},.rows=H,.cols=256}};
        g.plan=plan+!inject;g.plan_count=7-!inject;
        g.running=QG_SLAB_START;g.active=1;g.last=39;g.limit=QG_CONTEXT;
        s.direct_rows=1;s.stage=SLAB_PANEL_ACTIVE;s.phase=type==30?SLAB_SUFFIX:SLAB_PREFIX;s.count=m;
        for (unsigned i=0;i<s.group_panels;++i) s.pages[i]=page+i*QG_CHUNK;
        for (unsigned j=0;j<m;++j) {
            memset(rows[j].norm,0xa9,H*4);
            memset(rows[j].down,0x55,sizeof(*expected));
            memcpy(rows[j].down+256,gates[j],sizeof(gates[j]));
            memset(rows[j].mixed,0x95,sizeof(rows[j].mixed));
        }
        qg_slab_reply reply={0};
        uint64_t tiles=ctx->tiles;
        unsigned runs=sim_worker_runs;
        assert(!slab_step(ctx,&g,&reply) && !pending);
        assert(reply.step.kind==QG_NEED_BANK && reply.step.pc==(mode?5u+inject:3u) &&
               reply.step.value[0]==(mode?77u:12u));
        for (unsigned j=0;j<m;++j) assert(!memcmp(rows[j].down,expected[j],sizeof(*expected)));
        if (!mode) {
            assert(ctx->tiles-tiles==s.group_panels*9*256);
            for (unsigned j=0;j<m;++j) assert(!memcmp(rows[j].norm,rows[j].up,H*4));
            continue;
        }
        for (unsigned j=0;j<m;++j) assert(!memcmp(page[j].hyper,rows[j].up,H*4));
        assert(ctx->tiles-tiles==s.group_panels*(9*256+(H/32)*(256/32)));
        assert(g.bank[0].used<g.bank[1].used && g.bank[1].used<g.bank[2].used);
        /* Every normalized value stays in registers or VTCM. */
        for (unsigned j=0;j<m;++j) {
            assert(!memcmp(rows[j].mixed,mixed+j*QG_H,QG_H*sizeof(float)));
            assert(!memcmp(rows[j].norm,poison,H*4));
        }
        /* The injection adds no worker dispatch of its own. */
        if (inject) assert(sim_worker_runs-runs==fused_runs);
        fused_runs=sim_worker_runs-runs;
        printf("PASS fused mixer, 260 channels and no FP32 norms rows=%u type=%u inject=%d jobs=%u\n",
               m,type,inject,fused_runs);
        fflush(stdout);
    }
    free(weights);free(expected);free(gain);free(page);free(up);free(mixed);free(gates);
}

/* Run the compact router through publication of the first expert request.
   A full FP32 reduction decides ties, including across the panel boundary. */
static void check_router(qx_dsp_context *ctx,unsigned grant) {
    enum { M=2*QG_CHUNK };
    static uint16_t w[QG_ROUTER_VALUES] __attribute__((aligned(128)));
    static slab_row pages[M];
    static routed_batch batch;
    unsigned saved=ctx->vtcm_bytes;
    uint32_t saved_seed=seed;
    ctx->vtcm_bytes=grant;
    worker_count=8;
    qg_instruction router={.op=QG_COMPACT_PARAM,.p={.src=QG_ROUTER,.start=77}};
    memset(&g,0,sizeof(g)); memset(&s,0,sizeof(s));
    g.slab=&s; g.rows=rows; g.count=QG_CHUNK; g.last=39; g.limit=QG_CONTEXT;
    g.running=QG_SLAB_START; g.active=1; g.plan=&router; g.plan_count=1;
    g.batch=&batch; g.indexed[0]=M;
    g.bank[0]=(compact_bank){.data=(uint8_t *)w,.bytes=sizeof(w),
        .spec={.kind=QG_BANK_PARAM,.type={QG_ROUTER},.key=77,.rows=QG_ROUTER_VALUES}};
    s.phase=SLAB_SUFFIX; s.stage=SLAB_PANEL_ACTIVE; s.count=M;
    s.extra_rows=rows+QG_CHUNK; s.group_panels=2;
    s.pages[0]=pages; s.pages[1]=pages+QG_CHUNK;
    for (unsigned i=0;i<QG_ROUTER_VALUES;++i) {
        float f=((int)sample()-128)*0.00031f;
        uint32_t bits; memcpy(&bits,&f,sizeof(bits)); w[i]=bits>>16;
    }
    memcpy(w+QG_H,w,QG_H*2);
    for (unsigned i=0;i<M;++i) {
        float scale=i%13==0?0:i%13==1?1e-9f:i%13==2?128.0f:0.0061f;
        for (unsigned k=0;k<QG_H;++k) rows[i].mixed[k]=((int)sample()-128)*scale;
        memset(rows[i].experts,0xff,sizeof(rows[i].experts));
    }
    uint64_t tiles=ctx->tiles;
    qg_slab_reply reply={0};
    assert(!slab_step(ctx,&g,&reply) && !pending);
    assert(reply.step.kind==QG_NEED_EXPERTS && s.stage==SLAB_GROUPED && s.cursor==M && s.panels==2);
    for (unsigned i=0;i<M;++i) {
        float scores[QG_EXPERTS+1];
        float_dot_matmul_rows(30,QG_EXPERTS+1,QG_H,(const uint8_t *)w,rows[i].mixed,1,scores,1);
        select_experts(rows+i,scores,NULL);
        for (unsigned k=0;k<QG_TOP;++k) assert(rows[i].experts[k]==pages[i].expert[k]);
        assert(!memcmp(rows[i].route,pages[i].route,sizeof(pages[i].route)));
        assert(rows[i].shared==pages[i].shared);
    }
    assert(ctx->tiles-tiles==(grant==saved?2*(QG_EXPERTS/32)*(QG_H/32):0));
    ctx->vtcm_bytes=saved;
    seed=saved_seed;
    printf("PASS router rows=%u grant=%u full FP32 decision and scales\n",M,grant);
    fflush(stdout);
}

int main(void) {
    sim_enable_hmx();
    qx_dsp_context ctx={0};
    int enabled=0;
    assert(!qx_dsp_dense64_workspace(&ctx,256,&enabled) && enabled);
    assert(large_pages==1 && wide_grants==1);
    qx_dsp_begin(&ctx);
    check_router(&ctx,384u<<10);
    check_router(&ctx,VTCM_BYTES);
    run(&ctx,2,30,8,0);
    run(&ctx,4,QX_TYPE_Q4_K_TILED,4,0);
    run(&ctx,8,30,8,0);
    run(&ctx,16,30,8,0);
    /* A smaller grant still has room for the table and a narrow bank.
       Exercise the boundary with all eight workers and a guarded end. */
    ctx.vtcm_bytes=4u<<20;
    memset(ctx.vtcm+ctx.vtcm_bytes,0xcd,65536);
    run(&ctx,8,30,8,0);
    for (unsigned i=0;i<65536;++i) assert(ctx.vtcm[ctx.vtcm_bytes+i]==0xcd);
    ctx.vtcm_bytes=VTCM_BYTES;
    check_injection(&ctx,512,30);
    check_injection(&ctx,384,QX_TYPE_Q8_0_TILED);
    check_injection(&ctx,64,30);
    run(&ctx,2,QX_TYPE_Q4_K_TILED,0,0);
    run(&ctx,2,30,4,1);
    run(&ctx,2,30,4,2);
    run(&ctx,2,30,4,3);
    assert(!qx_dsp_release(&ctx));
    /* A device unable to provide the required page must preserve the
       normal grant. The original mixer still supports this mapping. */
    reject_pages=1;
    assert(!qx_dsp_dense64_workspace(&ctx,256,&enabled) && enabled);
    assert(large_pages==2 && wide_grants==1 && ctx.vtcm_bytes==VTCM_BYTES);
    run(&ctx,2,30,8,0);
    assert(!qx_dsp_release(&ctx));
    puts("PASS direct HMX mixer, all taps, live intermediate and short workspace");
    return 0;
}
