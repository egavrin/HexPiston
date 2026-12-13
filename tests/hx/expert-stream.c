/* Verify complete-record DMA against ordinary pointer execution. The DMA
   stub touches the destination only at wait. Catch early reads, reordered
   expert sums, stale activations, skipped cache hits, partial grants, and
   release or reuse of a still-active DMA source on failure. */
#define QX_SIM_HMX
#define QX_SIM_EXTENDED
#include "standalone.inc"
#include "qx_k_panel.h"
#include "../../model/graph_dsp.c"

enum { N=4,LAYER=7,BYTES=1138688,GATE_UP=1024*672 };
static const unsigned ids[N]={4,7,19,202};
static const uint32_t types[]={QX_TYPE_Q2_K_TILED,QX_TYPE_Q2_K_TILED,QX_TYPE_Q3_K_TILED};
static uint8_t weights[N][BYTES] __attribute__((aligned(128)));
static token_row rows[QG_MTP_RESIDENT_ROWS];
static float expected[QG_MTP_RESIDENT_ROWS][QG_H];
static graph g;
static routed_batch batch;
static qx_dma bulk,stream[QX_WORKER_MAX];
static qg_instruction plan={.op=QG_COMPACT_EXPERT,.p={.layer=LAYER}};
static uint64_t counts[4];
int qx_bank_release(qx_bank_lease *lease) { (void)lease;abort(); }
static void setup(unsigned m,unsigned gap) {
    memset(&g,0,sizeof(g));memset(&batch,0,sizeof(batch));
    g.plan=&plan;g.plan_count=1;g.rows=rows;g.count=m;g.batch=&batch;
    g.running=m==1?QG_DECODE_START:QG_VERIFY_START;
    for (unsigned j=0;j<m;++j) {
        token_row *r=rows+j;
        memset(r->result,0,sizeof(r->result));
        for (unsigned k=0;k<QG_H;++k) r->mixed[k]=((int)((k+23*j)*719%509)-254)*0.001f;
        for (unsigned k=0;k<QG_TOP;++k) {
            r->experts[k]=k<N?ids[N-1-k]:240+k;
            r->route[k]=0.12f*(k+1);
        }
        if (j%2) r->experts[2]=230;
        if (gap) r->experts[N]=10;
    }
    for (unsigned i=0;i<N;++i) {
        routed_stage_record *r=batch.stage+N-1-i;
        r->spec.key=qg_expert_key(LAYER,ids[i]);
        memcpy(r->spec.type,types,sizeof(types));
        r->source=SIM_EXPERT_VA+(uint64_t)i*BYTES;
        r->length=BYTES;
    }
    batch.stage_remaining=N;
    sim_transfers=sim_read=sim_overlap=0;
    memset(counts,0,sizeof(counts));
}
static void check(unsigned m,unsigned grant,unsigned gap) {
    qx_dsp_context ctx={0};
    setup(m,gap);
    unsigned n=gap?2:N;
    for (unsigned i=0;i<n;++i) assert(!expert(&ctx,&g,ids[i],weights[i],types,0,BYTES));
    for (unsigned j=0;j<m;++j) {
        memcpy(expected[j],rows[j].result,sizeof(expected[j]));
        assert(isfinite(expected[j][0]) && expected[j][0]!=0);
    }
    assert(!qx_dsp_release(&ctx));
    setup(m,gap);
    ctx=(qx_dsp_context){.expert_dma=&bulk,.stream_dma=stream,.stream_rows=counts};
    available=grant;
    int enabled=0;
    assert(!qx_dsp_gdn_workspace(&ctx,&enabled) && enabled && ctx.vtcm_bytes==grant);
    uint64_t start=hexagon_sim_read_pcycles();
    for (unsigned i=0;i<n;) {
        g.expert_cursor=ids[i];
        routed_stage_record *r=stage_expert(&g,qg_expert_key(LAYER,ids[i]));
        assert(r && !consume_stage_expert(&ctx,&g,r,ids[i]));
        while (i<n && ids[i]<=g.expert_cursor) ++i;
    }
    uint64_t elapsed=hexagon_sim_read_pcycles()-start;
    for (unsigned j=0;j<m;++j) assert(!memcmp(expected[j],rows[j].result,sizeof(expected[j])));
    assert(batch.stage_remaining==N-n && g.resident_experts==n && sim_read==(size_t)n*BYTES);
    assert(counts[2]==n*3072 && !counts[3]);
    assert(!bulk.active && !sim_pending && !qx_dma_any_active(stream,QX_WORKER_MAX));
    assert(ctx.vtcm_bytes==grant && ctx.expert_dma==&bulk && ctx.stream_dma==stream);
    printf("expert_stream m=%u grant=%u records=%u transfers=%u overlap=%u cycles=%llu\n",
           m,grant,n,sim_transfers,sim_overlap,elapsed);
    if (grant>=4u<<20) assert(sim_transfers==n && sim_overlap>=n-1);
    else assert(sim_transfers>n && !sim_overlap);
    assert(!qx_dsp_release(&ctx));
}
static void failures(void) {
    available=VTCM_BYTES;
    for (unsigned wait=0;wait<2;++wait) {
        qx_dsp_context ctx={.expert_dma=&bulk,.stream_dma=stream};
        int enabled;
        assert(!qx_dsp_gdn_workspace(&ctx,&enabled) && enabled);
        setup(1,0);
        sim_fail_after=1;sim_start_fail=!wait;sim_wait_fail=wait;
        g.expert_cursor=ids[0];
        assert(consume_stage_expert(&ctx,&g,batch.stage+N-1,ids[0])!=0);
        assert(ctx.vtcm_bytes==VTCM_BYTES && ctx.expert_dma==&bulk && ctx.stream_dma==stream);
        sim_wait_fail=sim_start_fail=sim_fail_after=0;
        if (wait) {
            assert(bulk.active && sim_pending==&bulk && qx_dsp_release(&ctx)==AEE_EBADSTATE);
            assert(!qx_dma_wait(&bulk,100000));
        }
        assert(!sim_pending && !qx_dsp_release(&ctx));
    }
}
int main(void) {
    sim_enable_hmx();worker_count=4;
    uint32_t seed=54839;
    for (unsigned i=0;i<N;++i) {
        for (unsigned j=0;j<BYTES;++j) weights[i][j]=(seed=seed*1664525u+1013904223u)>>24;
        for (unsigned off=0;off<BYTES;off+=off<GATE_UP?32*84:32*220) {
            for (unsigned j=0;j<128;j+=2) {
                weights[i][off+j]=0;weights[i][off+j+1]=off<GATE_UP?0x1c:0x0c;
            }
        }
    }
    sim_expert=weights[0];sim_bytes=sizeof(weights);
    check(1,VTCM_BYTES,0);
    check(6,4u<<20,0);
    check(3,VTCM_BYTES,1);
    check(1,3u<<20,0);
    failures();
    puts("PASS record overlap, mixed routing, ordered accumulation, small grant, gap and failure ownership");
    return 0;
}
