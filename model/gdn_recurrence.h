#include "gdn_conv.h"

/* One delta-rule step on a 128x128 FP32 head state with HVX float multiply and add (no FMA, so rounding differs
   from the scalar step). Pass 1 predicts k.(decay*S) from the old state. Pass 2 writes the new state and reads it
   with q while the row is in registers. Two accumulator sets per pass shorten the add chains. */
/* A speculative first row reads the committed state and writes a different
   buffer. Later rows and ordinary decode use the same buffer for both. */
static inline void gdn_recurrence_from_hvx(float s[128][128],const float initial[128][128],
        const float *restrict q,const float *restrict k,const float *restrict v,
        float beta,float decay,float *restrict out,float *restrict correction) {
    HVX_Vector a[2][4], g=gdn_float(decay);
    for (unsigned j=0;j<4;++j) a[0][j]=a[1][j]=Q6_V_vzero();
    for (unsigned i=0;i<128;i+=2) {
#pragma clang loop unroll(full)
        for (unsigned u=0;u<2;++u) {
            HVX_Vector key=gdn_float(k[i+u]);
            const HVX_UVector *row=(const HVX_UVector *)initial[i+u];
#pragma clang loop unroll(full)
            for (unsigned j=0;j<4;++j) a[u][j]=Q6_Vsf_vadd_VsfVsf(a[u][j],Q6_Vsf_vmpy_VsfVsf(row[j],key));
        }
    }
    HVX_Vector delta[4], b=gdn_float(beta);
    const HVX_UVector *value=(const HVX_UVector *)v;
    for (unsigned j=0;j<4;++j) {
        HVX_Vector prediction=Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(a[0][j],a[1][j]),g);
        delta[j]=Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(value[j],prediction),b);
        a[0][j]=a[1][j]=Q6_V_vzero();
    }
    if (correction) for (unsigned j=0;j<4;++j) ((HVX_UVector *)correction)[j]=delta[j];
    for (unsigned i=0;i<128;i+=2) {
#pragma clang loop unroll(full)
        for (unsigned u=0;u<2;++u) {
            HVX_Vector key=gdn_float(k[i+u]), query=gdn_float(q[i+u]);
            const HVX_UVector *old=(const HVX_UVector *)initial[i+u];
            HVX_UVector *row=(HVX_UVector *)s[i+u];
#pragma clang loop unroll(full)
            for (unsigned j=0;j<4;++j) {
                HVX_Vector next=Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(old[j],g),Q6_Vsf_vmpy_VsfVsf(delta[j],key));
                row[j]=next;
                a[u][j]=Q6_Vsf_vadd_VsfVsf(a[u][j],Q6_Vsf_vmpy_VsfVsf(next,query));
            }
        }
    }
    HVX_UVector *result=(HVX_UVector *)out;
    for (unsigned j=0;j<4;++j) result[j]=Q6_Vsf_vadd_VsfVsf(a[0][j],a[1][j]);
}

static inline void gdn_recurrence_hvx(float s[128][128],const float *restrict q,
        const float *restrict k,const float *restrict v,float beta,float decay,float *restrict out) {
    gdn_recurrence_from_hvx(s,s,q,k,v,beta,decay,out,NULL);
}
