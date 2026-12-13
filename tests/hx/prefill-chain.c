/* Compare a grouped sequence with a suspension before every matrix.
   On each suspension poison the reusable workspace above the HMX bias. */
#define QX_SIM_HMX
#define QX_SIM_TABLE_PAGES
#define QX_SIM_TIME_WORKERS
#define QX_SIM_EXTENDED
#define QG_CLOCK_US() UINT64_C(0)
#include "standalone.inc"
#include "../../model/graph_dsp.c"

int qx_bank_release(qx_bank_lease *lease) { (void)lease;abort(); }
int qx_bank_acquire(const qx_bank_span *span,qx_bank_lease *lease) { (void)span;(void)lease;abort(); }
int HAP_mem_request(HAP_mem_req_payload_t *p) { (void)p;abort(); }

enum { PROJECTIONS=7, N=64, MAX=QX_GRAPH_MAX_ROWS };
static graph g;
static prefill_slab s;
static token_row rows[MAX];
static float reference[MAX][PROJECTIONS*N];
static uint16_t w[N*QG_H] __attribute__((aligned(128)));
static uint32_t seed=6714;
static unsigned sample(void) {
    seed=seed*1664525+1013904223;
    return seed>>24;
}

static void chain(qx_dsp_context *ctx,unsigned m,unsigned workers) {
    qg_instruction plan[PROJECTIONS+1]={0};
    unsigned start_seed=seed;
    for (unsigned mode=0;mode<3;++mode) {
        memset(&g,0,sizeof(g));memset(&s,0,sizeof(s));
        g.running=QG_SLAB_START;g.rows=rows;g.count=QG_CHUNK;g.active=1;g.last=39;g.limit=QG_CONTEXT;
        g.plan=plan;g.plan_count=PROJECTIONS+1;g.slab=&s;
        s.phase=SLAB_PREFIX;s.stage=SLAB_PANEL_ACTIVE;s.group_panels=m/QG_CHUNK;s.count=m;
        s.extra_rows=rows+QG_CHUNK;
        for (unsigned i=0;i<PROJECTIONS;++i) {
            unsigned k=i==6?1024:QG_H;
            plan[i]=(qg_instruction){.op=QG_COMPACT_MATRIX,.p={.layer=11+i,.id=i,
                .src=i==5?RESULT:MIXED,.dst=i==3?MIXED:QKV,.start=i==3?0:N*i,.rows=N,.cols=k}};
            g.bank[i]=(compact_bank){.bytes=N*k*2,.spec={.kind=QG_BANK_MATRIX,.key=11+i,.rows=N,.cols=k,.type={30}}};
        }
        plan[PROJECTIONS]=(qg_instruction){.op=QG_COMPACT_PARAM,.p={.src=QG_ROUTER,.layer=20,.start=77}};
        seed=start_seed;
        for (unsigned r=0;r<m;++r) {
            for (unsigned j=0;j<QG_H;++j) {
                rows[r].mixed[j]=((int)sample()-128)*0.002f;
                rows[r].result[j]=((int)sample()-128)*0.0091f;
            }
            memset(rows[r].qkv,0x61,PROJECTIONS*N*sizeof(float));
        }
        worker_count=workers;
        unsigned jobs=sim_worker_runs;
        uint64_t cycles=0,callbacks=worker_cycles;
        for (unsigned first=0;first<PROJECTIONS;) {
            unsigned end=mode==0 || (mode==2 && !first)?first+1:PROJECTIONS;
            for (unsigned j=first;j<end;++j) g.bank[j].data=(uint8_t *)w;
            memset(ctx->vtcm+65536,0xa5,m*QG_H*2);
            qg_slab_reply reply={0};
            uint64_t t=hexagon_sim_read_pcycles();
            assert(!slab_step(ctx,&g,&reply) && !pending);
            cycles+=hexagon_sim_read_pcycles()-t;
            assert(reply.step.kind==QG_NEED_BANK && reply.step.pc==end && g.pc==end);
            first=end;
        }
        for (unsigned r=0;r<m;++r) {
            memcpy(rows[r].qkv+3*N,rows[r].mixed,N*sizeof(float));
            if (!mode) memcpy(reference[r],rows[r].qkv,sizeof(reference[r]));
            else assert(!memcmp(reference[r],rows[r].qkv,sizeof(reference[r])));
        }
        printf("prefill chain rows=%u workers=%u mode=%u jobs=%u cycles=%llu callbacks=%llu\n",
               m,workers,mode,sim_worker_runs-jobs,(unsigned long long)cycles,
               (unsigned long long)(worker_cycles-callbacks));
        fflush(stdout);
        if (workers && mode) assert(sim_worker_runs-jobs==PROJECTIONS);
    }
}

static void check_rows(void) {
    memset(&g,0,sizeof(g));g.limit=QG_CONTEXT;g.last=39;
    assert(!prepare_rows(&g,2));
    g.rows[1].down[259]=71.0f;
    g.rows[0].core[4095]=-13.0f;
    assert(!prepare_rows(&g,QG_CHUNK));
    assert(g.rows[1].down[259]==71.0f && g.rows[0].core[4095]==-13.0f);
    uint64_t bytes=0;
    qg_request p={.rows=2*QG_CHUNK+1};
    assert(!slab_open(&g,&p,&bytes) && g.slab->extra_rows && g.slab->group_capacity==2);
    for (unsigned i=0;i<2*QG_CHUNK;++i) {
        token_row *r=i<QG_CHUNK?g.rows+i:g.slab->extra_rows+(i-QG_CHUNK);
        for (unsigned j=0;j<REGISTER_COUNT;++j) assert(!((uintptr_t)reg(r,j)&127));
    }
    free_slab(g.slab);free(g.rows);
    puts("PASS vector-aligned registers across allocation growth and disjoint panels");
}

int main(void) {
    sim_enable_hmx();
    check_rows();
    qx_dsp_context ctx={0};
    int enabled=0;
    assert(!qx_dsp_dense64_workspace(&ctx,QG_H,&enabled) && enabled);
    qx_dsp_begin(&ctx);
    for (unsigned i=0;i<N*QG_H;++i)
        w[i]=(uint16_t)((sample()&1?0x8000:0)|0x3b00|sample());
    chain(&ctx,64,8);
    chain(&ctx,128,0);
    chain(&ctx,MAX,8);
    assert(!qx_dsp_release(&ctx));
    puts("PASS grouped HMX projections across register writes, input shapes and poisoned resumes");
    return 0;
}
