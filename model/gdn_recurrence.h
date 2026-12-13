#include "gdn_conv.h"

/* The graph aligns every 128x128 head. The standalone single-step entry
   also accepts unaligned states. Both forms use the same reduction order. */
static inline HVX_Vector gdn_read_state(const float *row,unsigned d,int aligned) {
    return aligned?((const HVX_Vector *)row)[d]:((const HVX_UVector *)row)[d];
}

/* In a batch, accumulate the next key's dot product while this row of
   updated state is still in registers. No later token affects this row's
   readout. The last token and ordinary single-token decode omit the extra
   reduction. Separate even/odd accumulators match the initial prediction. */
static inline __attribute__((always_inline)) void gdn_write_state(float state[128][128],
        const float initial[128][128],const float *q,const float *k,const HVX_Vector delta[4],
        HVX_Vector decay,float *out,const float *next_k,HVX_Vector *carry,int aligned) {
    HVX_Vector a[2][4],b[2][4];
    for (unsigned j=0;j<4;++j) a[0][j]=a[1][j]=b[0][j]=b[1][j]=Q6_V_vzero();
    for (unsigned i=0;i<128;i+=2) {
#pragma clang loop unroll(full)
        for (unsigned u=0;u<2;++u) {
            HVX_Vector key=gdn_float(k[i+u]),query=gdn_float(q[i+u]);
            HVX_Vector future=next_k?gdn_float(next_k[i+u]):Q6_V_vzero();
#pragma clang loop unroll(full)
            for (unsigned j=0;j<4;++j) {
                HVX_Vector old=gdn_read_state(initial[i+u],j,aligned);
                HVX_Vector next=Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(old,decay),Q6_Vsf_vmpy_VsfVsf(delta[j],key));
                if (aligned) ((HVX_Vector *)state[i+u])[j]=next;
                else ((HVX_UVector *)state[i+u])[j]=next;
                a[u][j]=Q6_Vsf_vadd_VsfVsf(a[u][j],Q6_Vsf_vmpy_VsfVsf(next,query));
                if (next_k) b[u][j]=Q6_Vsf_vadd_VsfVsf(b[u][j],Q6_Vsf_vmpy_VsfVsf(next,future));
            }
        }
    }
    for (unsigned j=0;j<4;++j) {
        ((HVX_UVector *)out)[j]=Q6_Vsf_vadd_VsfVsf(a[0][j],a[1][j]);
        if (next_k) carry[j]=Q6_Vsf_vadd_VsfVsf(b[0][j],b[1][j]);
    }
}

/* A speculative first row reads the committed state into a different
   destination. Later rows read and write the same buffer. Carry stores
   k.S before decay and is local to this head and batch. */
static inline __attribute__((always_inline)) void gdn_recurrence_from_hvx(
        float state[128][128],const float initial[128][128],const float *q,const float *k,
        const float *v,float beta,float decay,float *out,float *correction,
        const float *next_k,HVX_Vector *carry,int ready,int aligned) {
    HVX_Vector a[2][4];
    if (!ready) {
        for (unsigned j=0;j<4;++j) a[0][j]=a[1][j]=Q6_V_vzero();
        for (unsigned i=0;i<128;i+=2) {
#pragma clang loop unroll(full)
            for (unsigned u=0;u<2;++u) {
                HVX_Vector key=gdn_float(k[i+u]);
#pragma clang loop unroll(full)
                for (unsigned j=0;j<4;++j) {
                    HVX_Vector old=gdn_read_state(initial[i+u],j,aligned);
                    a[u][j]=Q6_Vsf_vadd_VsfVsf(a[u][j],Q6_Vsf_vmpy_VsfVsf(old,key));
                }
            }
        }
    }
    HVX_Vector delta[4],b=gdn_float(beta),g=gdn_float(decay);
    for (unsigned j=0;j<4;++j) {
        HVX_Vector dot=ready?carry[j]:Q6_Vsf_vadd_VsfVsf(a[0][j],a[1][j]);
        HVX_Vector prediction=Q6_Vsf_vmpy_VsfVsf(dot,g);
        HVX_Vector value=((const HVX_UVector *)v)[j];
        delta[j]=Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(value,prediction),b);
        if (correction) ((HVX_UVector *)correction)[j]=delta[j];
    }
    if (next_k) gdn_write_state(state,initial,q,k,delta,g,out,next_k,carry,aligned);
    else gdn_write_state(state,initial,q,k,delta,g,out,NULL,NULL,aligned);
}

static inline void gdn_recurrence_hvx(float s[128][128],const float *q,const float *k,
        const float *v,float beta,float decay,float *out) {
    gdn_recurrence_from_hvx(s,s,q,k,v,beta,decay,out,NULL,NULL,NULL,0,0);
}
