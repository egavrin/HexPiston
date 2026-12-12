/* Black-box v5 projection through the production DSP objects, including HMX.
   Compare the full activation-to-result path with unpacking GGUF rows, decoding
   them and running the original FP16 matrix routine. The simulator supplies a
   single HMX context, and no Android, QuRT scheduler or FastRPC service. */
#define QX_SIM_HMX
#include "standalone.inc"
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "qx_k_panel.h"

static uint32_t seed=27;
static uint8_t random_byte(void) {
    seed=seed*1664525u+1013904223u;
    return (uint8_t)(seed>>24);
}
static void write_half(void *dst,float x) {
    __fp16 h=x;
    memcpy(dst,&h,2);
}
static void projection(qx_dsp_context *ctx,unsigned base,unsigned m,unsigned n,unsigned k,unsigned workers) {
    size_t bytes=n*qx_dsp_row_bytes(base,k);
    uint8_t *gguf=memalign(128,bytes),*tiles=memalign(128,bytes+128);
    uint16_t *x=memalign(128,2*m*k),*w=memalign(128,2*n*k);
    float *expected=memalign(128,4*m*n),*actual=memalign(128,4*(m*n+32));
    assert(gguf && tiles && x && w && expected && actual);
    unsigned block=base==8 ? 34 : qx_k_block_bytes(base);
    for (size_t b=0;b<bytes;b+=block) {
        for (unsigned i=0;i<block;++i) gguf[b+i]=random_byte();
        unsigned offset=base==10?80:base==11?108:0;
        write_half(gguf+b+offset,((int)random_byte()-128)*0.000003f);
        if (base==10 || base==12) write_half(gguf+b+offset+2,random_byte()*0.00001f);
    }
    for (unsigned i=0;i<m*k;++i) write_half(x+i,((int)random_byte()-127)*0.003f);
    unsigned skew=(m&1);
    qx_k_tile_rows(base,n,k,tiles+skew,gguf,1);
    memset(gguf,0,bytes);
    memset(actual,0xa5,4*(m*n+32));
    printf("projection type=%u m=%u n=%u k=%u workers=%u\n",base,m,n,k,workers);
    hexagon_sim_clear_timer();
    hexagon_sim_start_timer();
    qx_k_tile_rows(base,n,k,tiles+skew,gguf,0);
    qx_compact_decode_rows(base,gguf,n,k,w);
    assert(!qx_dsp_matmul(ctx,m,n,k,x,w,expected));
    hexagon_sim_end_timer();
    printf("row decode + FP16 projection ");
    hexagon_sim_show_timer(stdout);

    unsigned type=qx_k_tile_type(base);
    worker_count=workers;
    uint64_t before=ctx->tiles;
    hexagon_sim_clear_timer();
    hexagon_sim_start_timer();
    int rc=qx_dsp_tiled_prefill(ctx,type,m,n,k,x,tiles+skew,actual);
    hexagon_sim_end_timer();
    printf("tiled projection ");
    hexagon_sim_show_timer(stdout);
    assert(rc==1 && !pending && ctx->tiles-before==((m+31)/32)*((n+31)/32)*(k/32));
    unsigned nonzero=0;
    for (unsigned i=0;i<m*n;++i) {
        if (actual[i]!=expected[i]) {
            printf("mismatch at %u expected=%g actual=%g\n",i,expected[i],actual[i]);
            abort();
        }
        nonzero+=actual[i]!=0;
    }
    assert(nonzero>m*n/2);
    for (unsigned i=0;i<32;++i) {
        unsigned bits;
        memcpy(&bits,actual+m*n+i,4);
        assert(bits==0xa5a5a5a5u);
    }
    unsigned grant=ctx->vtcm_bytes;
    ctx->vtcm_bytes=8192;
    assert(qx_dsp_tiled_prefill(ctx,type,m,n,k,x,tiles+skew,actual)==0 && !pending);
    ctx->vtcm_bytes=grant;
    assert(qx_dsp_tiled_prefill(ctx,type,6,n,k,x,tiles+skew,actual)==0 && !pending);
    assert(qx_dsp_tiled_prefill(ctx,type,65,n,k,x,tiles+skew,actual)==0 && !pending);
    worker_count=0;
    free(gguf); free(tiles); free(x); free(w); free(expected); free(actual);
    puts("PASS exact, nonzero, guard and fallback");
    fflush(stdout);
}
int main(void) {
    SIM_ACQUIRE_HVX;
    hexagon_sim_init_timer();
    /* Standalone simulator only. Enable its matrix unit (SSR.XE2) and map
       the first eight MiB of the VTCM reported by the simulated core. */
    assert(__rdcfg(__tcm_size)>=VTCM_BYTES/1024);
    unsigned ssr;
    __asm__ volatile("%0 = ssr":"=r"(ssr));
    __asm__ volatile("ssr = %0\n isync"::"r"(ssr|(1u<<26)):"memory");
    vtcm=(uint8_t *)(__rdcfg(__vtcm_base)<<16);
    for (unsigned off=0;off<VTCM_BYTES;off+=1048576) add_translation(vtcm+off,vtcm+off,6);
    qx_dsp_context ctx={0};
    int enabled;
    assert(!qx_dsp_dense64_workspace(&ctx,2048,&enabled) && enabled && ctx.vtcm==vtcm);
    const unsigned types[]={10,11,12,8};
    for (unsigned i=0;i<4;++i) {
        unsigned base=types[i];
        projection(&ctx,base,7,32,256,0);
        projection(&ctx,base,31,96,512,4);
        projection(&ctx,base,32,32,2048,8);
        projection(&ctx,base,33,544,256,8);
        projection(&ctx,base,63,1056,256,4);
        projection(&ctx,base,64,32,8192,8);
    }
    /* The Q8_0 hyperconnection down projection has a four-channel tail.
       It has no padding in the pack. Exercise a tail with every active width. */
    projection(&ctx,8,64,260,8192,8);
    for (unsigned n=33;n<64;++n) projection(&ctx,8,7,n,256,0);
    assert(!qx_dsp_release(&ctx));
    puts("PASS HMX prefill projections");
    return 0;
}
