/* Exercise the production draft graph. Only the DSP GEMM backend is replaced
   by the caller's FP16-input Torch oracle. Attention, convolution, layout,
   append/rewind ordering and scratch bounds remain native code. */
#include "qx_dsp.h"
#include "compact_workers.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>
typedef int (*gemm_fn)(unsigned,unsigned,unsigned,const void *,const void *,float *);
static gemm_fn gemm;
int qx_dsp_dense_matmul(qx_dsp_context *ctx,unsigned version,unsigned type,unsigned m,unsigned n,unsigned k,
                        const uint16_t *input,const void *encoded,size_t bytes,float *out) {
    assert(ctx && type==8 && version==1 && m && m<=32 && k<=8192 && (n<=6144 || n==2*6144));
    assert(bytes==(size_t)n*(k/32)*34);
    return gemm(m,n,k,input,encoded,out);
}
int qx_dsp_compact_matmul(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                          const uint16_t *input,const void *encoded,float *out) {
    assert(ctx && type==112 && m && m<=32 && k<=6144 && n<=12288);
    return gemm(m,n,k,input,encoded,out);
}
void qx_workers_run(qx_dsp_context *ctx,qx_worker_job job,void *arg) {
    assert(ctx);
    for (unsigned i=8;i;--i) job(arg,i-1,8);
}
#define QX_DF_TEST_WORKERS 1
#include "dflash_core.h"

int exercise(gemm_fn fn,const uint8_t *pack,unsigned start,unsigned count,unsigned rows,
             const uint16_t *taps,const float *embeddings,uint16_t *kv,float *hidden,float *feature) {
    qx_df_state state={.limit=4096,.projected=start,.q4=pack[8]==2};
    gemm=fn;
    state.work=malloc(sizeof(*state.work));
    assert(state.work);
    memset(state.work,0x7f,sizeof(*state.work));
    state.section[0]=pack+QX_DF_HEADER;
    for (unsigned l=0;l<5;++l) {
        state.section[l+1]=state.section[0]+QX_DF_GLOBAL_BYTES+l*(state.q4?QX_DF_Q4_LAYER_BYTES:QX_DF_LAYER_BYTES);
        state.kv[l]=kv+l*4096*512;
    }
    qx_dsp_context *ctx=(void *)&state;
    const uint16_t *in[5];
    for (unsigned l=0;l<5;++l) in[l]=taps+l*count*2048;
    unsigned base=start+count;
    assert(qx_df_append(ctx,&state,start+1,count,in));
    assert(qx_df_append(ctx,&state,start,0,in));
    int rc=qx_df_append(ctx,&state,start,count,in);
    if (!rc) {
        assert(state.projected==base);
        assert(qx_df_forward(ctx,&state,base-1,rows,embeddings,hidden,feature));
        assert(qx_df_forward(ctx,&state,base,1,embeddings,hidden,feature));
        assert(qx_df_forward(ctx,&state,base,9,embeddings,hidden,feature));
        rc=qx_df_forward(ctx,&state,base,rows,embeddings,hidden,feature);
        assert(state.projected==base);
    } else assert(state.projected==start);
    free(state.work);
    return rc;
}
