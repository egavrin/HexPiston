/* Compare the complete causal sliding window to the existing float reducer
   on identical normalized queries. Exercise both sides of the window, the
   last context slot, a truncated verification round and a short grant.
   Poison unseen cache slots. Large values at the sliding left edge make
   off-by-one masks visible even when the remaining weights are uniform. */
#define QX_SIM_HMX
#include "standalone.inc"
#include "../../model/dflash_core.h"

enum { LIMIT=4096 };
static uint16_t kv[LIMIT*2*DF_K];
static float gain[DF_D],reference[DF_B*DF_H];
static uint32_t seed=673621;
static float sample(void) {
    seed=1664525*seed+1013904223;
    return (int32_t)seed*(1.0f/2147483648.0f);
}
static const struct { unsigned pos,n,workers,uniform; } cases[]={
    {0,2,8,0},{7,6,1,0},{29,5,4,0},{59,6,8,0},{255,3,0,1},
    {2046,6,8,1},{2051,5,4,0},{4094,2,8,0}
};
int main(void) {
    sim_enable_hmx();
    qx_dsp_context ctx={0};
    int enabled=0;
    assert(!qx_dsp_dense64_workspace(&ctx,2048,&enabled) && enabled);
    qx_df_work *w=memalign(128,sizeof(*w));
    assert(w);
    for (unsigned t=0;t<sizeof(cases)/sizeof(*cases);++t) {
        unsigned pos=cases[t].pos,n=cases[t].n,total=pos+n;
        unsigned first=pos+1>QX_DF_WINDOW?pos+1-QX_DF_WINDOW:0;
        worker_count=cases[t].workers;
        memset(kv,0xff,sizeof(kv));
        for (unsigned i=first;i<total;++i) for (unsigned d=0;d<2*DF_K;++d) {
            float v=d<DF_K ? 1.75f*sample() : sample();
            if (d>=DF_K && i<first+n && cases[t].uniform) v=12.0f*(i-first+1);
            kv[i*2*DF_K+d]=qx_half_bits(v);
        }
        for (unsigned i=0;i<n*DF_H;++i) w->q[i]=sample();
        for (unsigned i=0;i<DF_D;++i) gain[i]=cases[t].uniform?0:1.0f+0.25f*sample();
        df_angles(w,pos,n);
        df_attention_job job={w,kv,gain,pos,n};
        uint64_t start=hexagon_sim_read_pcycles();
        qx_workers_run(&ctx,df_attention,&job);
        uint64_t slow=hexagon_sim_read_pcycles()-start;
        memcpy(reference,w->attn,n*DF_H*4);
        memset(w->attn,0xff,sizeof(w->attn));
        unsigned grant=ctx.vtcm_bytes;
        ctx.vtcm_bytes=8192;
        assert(!qx_dsp_draft_attention(&ctx,kv,w->q,w->attn,pos,n));
        ctx.vtcm_bytes=grant;
        assert(!qx_dsp_draft_attention(&ctx,kv,w->q,w->attn,pos,1));
        assert(!qx_dsp_draft_attention(&ctx,kv,w->q,w->attn,LIMIT-n+1,n));
        assert(!qx_dsp_draft_attention(&ctx,kv,w->q,w->attn,0,DF_B+1));
        uint64_t tiles=ctx.tiles;
        start=hexagon_sim_read_pcycles();
        assert(qx_dsp_draft_attention(&ctx,kv,w->q,w->attn,pos,n)==1);
        uint64_t fast=hexagon_sim_read_pcycles()-start;
        assert(ctx.tiles>tiles);
        double norm=0,error=0;
        for (unsigned i=0;i<n*DF_H;++i) {
            double diff=w->attn[i]-reference[i];
            error+=diff*diff; norm+=(double)reference[i]*reference[i];
        }
        assert(isnan(w->attn[n*DF_H]));
        printf("draft_attn pos=%u rows=%u workers=%u rel_l2=%.7g hvx=%llu hmx=%llu\n",
               pos,n,worker_count,sqrt(error/norm),(unsigned long long)slow,(unsigned long long)fast);
        fflush(stdout);
        assert(norm>0 && sqrt(error/norm)<0.005);
    }
    puts("PASS causal DFlash2 attention, sliding edges, tails and fallback");
    free(w);
    return 0;
}
