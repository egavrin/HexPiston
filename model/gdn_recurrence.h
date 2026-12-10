#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <string.h>

/* Two independent columns reuse four key rows. Each column keeps its original FMA order. */
static void gdn_recurrence_hvx(float s[restrict 128][128], const float *restrict q,
        const float *restrict k,const float *restrict v,float beta,float decay,float *restrict out) {
    float delta[128]={0};
    int bits;
    memcpy(&bits,&decay,sizeof(bits));
    HVX_Vector factor=Q6_V_vsplat_R(bits);
    for (unsigned i=0;i<128;i+=4) {
        for (unsigned row=i;row<i+4;++row) for (unsigned d=0;d<128;d+=32) {
            HVX_UVector *p=(HVX_UVector *)(s[row]+d);
            *p=Q6_Vsf_vmpy_VsfVsf(*p,factor);
        }
#pragma clang loop unroll_count(2)
        for (unsigned d=0;d<128;++d) {
            float prediction=delta[d];
#pragma clang loop unroll(full)
            for (unsigned row=i;row<i+4;++row) prediction+=k[row]*s[row][d];
            delta[d]=prediction;
        }
    }
    for (unsigned d=0;d<128;++d) { delta[d]=(v[d]-delta[d])*beta; out[d]=0; }
    for (unsigned i=0;i<128;i+=4) {
#pragma clang loop unroll_count(2)
        for (unsigned d=0;d<128;++d) {
            float sum=out[d];
#pragma clang loop unroll(full)
            for (unsigned row=i;row<i+4;++row) {
                s[row][d]+=k[row]*delta[d];
                sum+=q[row]*s[row][d];
            }
            out[d]=sum;
        }
    }
}
