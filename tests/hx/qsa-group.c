/* Reuse a full history across 2/4/6/8 panels. Match all FP32 output bits
   and the causal HMX tile count of the original 32-token calls. */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#define QX_SIM_HMX
#include "standalone.inc"

enum { MAX=512, N=4096, Q=8192, O=4096, PAD=32 };
static uint16_t kv[N][1024];
static float q[MAX][Q],out[MAX][O+PAD],ref[MAX][O+PAD];
static uint8_t keep[MAX][N/4];
static qx_qsa_row rows[MAX];
static unsigned seed=123;

static float sample(void) {
    seed=1664525u*seed+1013904223u;
    return ((int)(seed>>16)-32768)*(1.0f/32768);
}

static void fill(unsigned count,unsigned total) {
    /* Distinct projections within each head and at every panel boundary. */
    for (unsigned t=0;t<total;++t) {
        if (t<64) {
            for (unsigned d=0;d<1024;++d) {
                __fp16 x=sample();
                memcpy(kv[t]+d,&x,2);
            }
        } else memcpy(kv[t],kv[t%61],sizeof(kv[t]));
        __fp16 x=sample();
        for (unsigned h=0;h<4;++h) memcpy(kv[t]+h*256+t%256,&x,2);
    }
    for (unsigned i=0;i<count;++i) {
        if (i<8) for (unsigned d=0;d<Q;++d) q[i][d]=sample();
        else memcpy(q[i],q[i%7],sizeof(q[i]));
        for (unsigned h=0;h<16;++h) q[i][h*512+i]=sample();
        unsigned pos=total-count+i;
        for (unsigned g=0;g<N/4;++g)
            keep[i][g]=g<(pos+1)/4 && (g==0 || (g*17+i*3)%11<6);
        rows[i]=(qx_qsa_row){q[i],ref[i],keep[i],pos};
    }
    memset(ref,0xa5,sizeof(ref));
    memset(out,0xa5,sizeof(out));
}

static void compare(qx_dsp_context *ctx,unsigned count,unsigned total,unsigned workers) {
    worker_count=workers;
    fill(count,total);
    printf("panels=%u total=%u workers=%u narrow\n",count/32,total,workers);
    uint64_t begin=ctx->tiles;
    hexagon_sim_clear_timer();
    hexagon_sim_start_timer();
    for (unsigned i=0;i<count;i+=32) assert(qx_dsp_qsa_prefill(ctx,&kv[0][0],rows+i,32)==1);
    hexagon_sim_end_timer();
    hexagon_sim_show_timer(stdout);
    uint64_t tiles=ctx->tiles-begin;
    assert(tiles && !pending);
    for (unsigned i=0;i<count;++i) rows[i].out=out[i];
    unsigned grant=ctx->vtcm_bytes;
    ctx->vtcm_bytes=8192;
    assert(!qx_dsp_qsa_prefill(ctx,&kv[0][0],rows,count));
    ctx->vtcm_bytes=grant;
    unsigned saved=rows[32].pos;
    rows[32].pos=rows[31].pos;
    assert(!qx_dsp_qsa_prefill(ctx,&kv[0][0],rows,count));
    rows[32].pos=saved;
    assert(!qx_dsp_qsa_prefill(ctx,&kv[0][0],rows,288));
    assert(!qx_dsp_qsa_prefill(ctx,&kv[0][0],rows,MAX+64));
    assert(!qx_dsp_qsa_prefill(ctx,&kv[0][0],rows,33));
    for (unsigned i=0;i<sizeof(out);++i) assert(((const uint8_t *)out)[i]==0xa5);
    begin=ctx->tiles;
    hexagon_sim_clear_timer();
    hexagon_sim_start_timer();
    int rc=qx_dsp_qsa_prefill(ctx,&kv[0][0],rows,count);
    hexagon_sim_end_timer();
    printf("panels=%u total=%u workers=%u grouped rc=%d tiles=%llu reference=%llu\n",
           count/32,total,workers,rc,(unsigned long long)(ctx->tiles-begin),(unsigned long long)tiles);
    hexagon_sim_show_timer(stdout);
    fflush(stdout);
    assert(rc==1 && ctx->tiles-begin==tiles && !pending);
    assert(!memcmp(ref,out,sizeof(out)));
    for (unsigned i=0;i<count;++i) {
        for (unsigned d=0;d<O;++d) assert(isfinite(out[i][d]));
        for (unsigned d=O;d<O+PAD;++d) {
            unsigned bits;
            memcpy(&bits,out[i]+d,sizeof(bits));
            assert(bits==0xa5a5a5a5);
        }
    }
}

int main(void) {
    sim_enable_hmx();
    qx_dsp_context ctx={0};
    int enabled;
    assert(!qx_dsp_dense64_workspace(&ctx,2048,&enabled) && enabled && ctx.vtcm==vtcm);
    compare(&ctx,512,519,8);
    compare(&ctx,64,257,8);
    compare(&ctx,192,224,0);
    compare(&ctx,128,2063,4);
    compare(&ctx,256,4096,8);
    /* Overflow in the last head of the last panel must decline cleanly. */
    for (unsigned d=0;d<256;++d) {
        q[255][15*512+d]=8192.0f;
        kv[0][256+d]=0x4000;
    }
    assert(!qx_dsp_qsa_prefill(&ctx,&kv[0][0],rows,256) && !pending);
    assert(!qx_dsp_release(&ctx));
    puts("PASS grouped QSA matches independent 32-token HMX calls and guards");
    return 0;
}
