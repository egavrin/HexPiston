/* Run a sequence of resident projections up to the next missing bank.
   Compare all registers to the normal allocation path, including a resume
   after the first matrix and a partial write to the source register. */
#define QX_SIM_HMX
#define QX_SIM_TABLE_PAGES
#define QG_CLOCK_US() UINT64_C(0)
#include "standalone.inc"
#include "activation.h"
static unsigned allocations,conversions;
static void *count_malloc(size_t n) { ++allocations;return malloc(n); }
static void count_half_rows(const float *x,unsigned n,uint16_t *out) {
    ++conversions;qx_half_rows(x,n,out);
}
#define malloc count_malloc
#define qx_half_rows count_half_rows
#include "../../model/graph_dsp.c"
#undef qx_half_rows
#undef malloc

int qx_bank_release(qx_bank_lease *lease) { (void)lease;abort(); }
int qx_bank_acquire(const qx_bank_span *span,qx_bank_lease *lease) { (void)span;(void)lease;abort(); }
int HAP_mem_request(HAP_mem_req_payload_t *p) { (void)p;abort(); }

static graph g;
static routed_batch b;
static token_row rows[QG_MTP_RESIDENT_ROWS],expected[QG_MTP_RESIDENT_ROWS];
static uint16_t weights[64*QG_H] __attribute__((aligned(128)));
static uint32_t seed=571;
static unsigned sample(void) {
    seed=seed*1664525+1013904223;
    return seed>>24;
}
static void run(qx_dsp_context *ctx,unsigned m,unsigned op,int split) {
    qg_instruction plan[]={
        {.op=QG_COMPACT_MATRIX,.p={.layer=11,.src=MIXED,.dst=QKV,.rows=64,.cols=QG_H}},
        {.op=QG_COMPACT_MATRIX,.p={.layer=12,.src=MIXED,.dst=KEY,.rows=64,.cols=QG_H,.id=1}},
        {.op=QG_COMPACT_MATRIX,.p={.layer=11,.src=MIXED,.dst=VALUE,.rows=64,.cols=QG_H}},
        {.op=QG_COMPACT_MATRIX,.p={.layer=11,.src=MIXED,.dst=MIXED,.rows=64,.cols=QG_H}},
        {.op=QG_COMPACT_MATRIX,.p={.layer=11,.src=MIXED,.dst=QKV,.rows=64,.cols=QG_H,.start=64}},
        {.op=QG_COMPACT_MATRIX,.p={.layer=13,.src=MIXED,.dst=QKV,.rows=64,.cols=1024,.start=128,.id=2}},
        {.op=QG_COMPACT_MATRIX,.p={.layer=13,.src=RESULT,.dst=QKV,.rows=64,.cols=1024,.start=192,.id=2}},
        {.op=QG_COMPACT_PARAM,.p={.src=QG_ROUTER,.layer=20,.start=77}}
    };
    unsigned bytes=2*QG_MTP_RESIDENT_ROWS*sizeof(qx_int_row);
    uint8_t *area=memalign(128,bytes+256);
    assert(area);memset(area,0xa7,bytes+256);
    uint32_t initial=seed;
    for (unsigned direct=0;direct<=1;++direct) {
        seed=initial;memset(rows,0,sizeof(rows));
        for (unsigned r=0;r<m;++r) for (unsigned j=0;j<QG_H;++j) {
            rows[r].mixed[j]=((int)sample()-128)*0.0061f;
            rows[r].result[j]=((int)sample()-128)*0.0133f;
        }
        memset(&g,0,sizeof(g));memset(&b,0,sizeof(b));
        g.running=op;g.rows=rows;g.count=m;g.active=1;g.last=39;g.limit=QG_CONTEXT;
        g.plan=plan;g.plan_count=g.trunk_count=sizeof(plan)/sizeof(plan[0]);g.batch=&b;
        if (direct) b.gate_rows=(qx_int_row *)(area+128);
        for (unsigned i=0;i<3;++i) {
            unsigned k=i==2?1024:QG_H;
            g.bank[i]=(compact_bank){.data=(uint8_t *)weights,.bytes=64*k*2,
                .spec={.kind=QG_BANK_MATRIX,.type={30},.key=11+i,.rows=64,.cols=k}};
        }
        qsa_input qsa={0};qg_reply reply={0};
        allocations=conversions=0;
        uint64_t t=hexagon_sim_read_pcycles();
        if (split) {
            g.bank[1].data=NULL;
            assert(!step_plan(ctx,&g,&reply,&qsa) && !pending && !qsa.input);
            assert(reply.kind==QG_NEED_BANK && reply.pc==1 && g.pc==1);
            g.bank[1].data=(uint8_t *)weights;
            for (unsigned r=0;r<m;++r) rows[r].mixed[0]+=5.0f;
        }
        assert(!step_plan(ctx,&g,&reply,&qsa) && !pending && !qsa.input);
        assert(reply.kind==QG_NEED_BANK && reply.pc==7 && g.pc==7);
        uint64_t cycles=hexagon_sim_read_pcycles()-t;
        if (!direct) memcpy(expected,rows,sizeof(rows));
        else assert(!memcmp(expected,rows,sizeof(rows)));
        for (unsigned i=0;i<128;++i) assert(area[i]==0xa7 && area[128+bytes+i]==0xa7);
        printf("resident dense rows=%u resume=%d direct=%u allocations=%u conversions=%u cycles=%llu\n",
               m,split,direct,allocations,conversions,(unsigned long long)cycles);
        fflush(stdout);
        assert(allocations==(direct?0:14));
        assert(conversions==m*(direct?4+split:7));
    }
    free(area);
}

int main(void) {
    sim_enable_hmx();
    qx_dsp_context ctx={0};
    int enabled=0;
    assert(!qx_dsp_dense64_workspace(&ctx,256,&enabled) && enabled);
    qx_dsp_begin(&ctx);
    worker_count=8;
    for (unsigned i=0;i<sizeof(weights)/sizeof(weights[0]);++i)
        weights[i]=(uint16_t)((sample()&1?0x8000:0)|0x3b00|sample());
    run(&ctx,1,QG_DECODE_START,0);
    run(&ctx,2,QG_REPLAY_START,0);
    run(&ctx,4,QG_VERIFY_START,1);
    run(&ctx,6,QG_VERIFY_START,0);
    ctx.verifying=1;
    for (unsigned m=7;m<=24;++m) {
        run(&ctx,m,QG_VERIFY_START,1);
        run(&ctx,m,QG_VERIFY_START,0);
    }
    assert(!qx_dsp_release(&ctx));
    puts("PASS resident dense allocation fallback, partial overwrites, resume and adjacent inputs");
    return 0;
}
