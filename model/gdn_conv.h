#ifndef QX_GDN_CONV_H
#define QX_GDN_CONV_H
#include "activation.h"

/* Schedule four independent tap chains before calling expf in the SiLU pass. */
__attribute__((noinline))
static void gdn_conv_block(float *restrict qkv,float history[4][8192],unsigned p,
                           const float *restrict w) {
    float *restrict next=history[p];
    const float *restrict h0=history[(p+1)%4], *restrict h1=history[(p+2)%4], *restrict h2=history[(p+3)%4];
    for (unsigned block=0;block<8192;block+=32) {
        #pragma clang loop unroll_count(4)
        for (unsigned c=block;c<block+32;++c) {
            float current=qkv[c];
            qkv[c]=w[c*4]*h0[c]+w[c*4+1]*h1[c]+w[c*4+2]*h2[c]+w[c*4+3]*current;
            next[c]=current;
        }
        for (unsigned c=block;c<block+32;++c) qkv[c]=qx_silu(qkv[c]);
    }
}
#endif
