#ifndef QX_GDN_CONV_H
#define QX_GDN_CONV_H
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <stdint.h>
#include <string.h>

static inline HVX_Vector gdn_word(uint32_t bits) { return Q6_V_vsplat_R((int)bits); }
static inline HVX_Vector gdn_float(float x) { uint32_t bits; memcpy(&bits,&x,4); return gdn_word(bits); }

/* exp(x) for x <= 0 with HVX IEEE float operations. Round x*log2(e) to n, reduce with a two-part ln(2), use the
   degree-7 Taylor polynomial on |r| <= 0.35, and add n to the exponent. Below -87 the result is 0.
   The relative error is a few float ulp (gdn-conv-v81 measures it). */
static inline HVX_Vector gdn_exp_nonpositive(HVX_Vector x) {
    const HVX_Vector magic=gdn_float(12582912.0f); /* 1.5*2^23: adding it rounds to an integer. */
    HVX_VectorPred tiny=Q6_Q_vcmp_gt_VsfVsf(gdn_float(-87.0f),x);
    x=Q6_Vsf_vmax_VsfVsf(x,gdn_float(-87.0f));
    HVX_Vector shifted=Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x,gdn_float(1.44269504f)),magic);
    HVX_Vector n=Q6_Vsf_vsub_VsfVsf(shifted,magic);
    HVX_Vector r=Q6_Vsf_vsub_VsfVsf(x,Q6_Vsf_vmpy_VsfVsf(n,gdn_float(0.693145751953125f)));
    r=Q6_Vsf_vsub_VsfVsf(r,Q6_Vsf_vmpy_VsfVsf(n,gdn_float(1.428606765330187e-06f)));
    static const float c[]={1/5040.0f,1/720.0f,1/120.0f,1/24.0f,1/6.0f,0.5f,1.0f,1.0f};
    HVX_Vector p=gdn_float(c[0]);
    for (unsigned i=1;i<8;++i) p=Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p,r),gdn_float(c[i]));
    HVX_Vector exponent=Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(shifted,magic),23);
    return Q6_V_vmux_QVV(tiny,Q6_V_vzero(),Q6_Vw_vadd_VwVw(p,exponent));
}

/* Newton reciprocal for d in [1,2], initial relative error <= 1/17. */
static inline HVX_Vector gdn_reciprocal(HVX_Vector d) {
    HVX_Vector two=gdn_float(2.0f);
    HVX_Vector y=Q6_Vsf_vsub_VsfVsf(gdn_float(24.0f/17),Q6_Vsf_vmpy_VsfVsf(d,gdn_float(8.0f/17)));
    for (unsigned i=0;i<3;++i) y=Q6_Vsf_vmpy_VsfVsf(y,Q6_Vsf_vsub_VsfVsf(two,Q6_Vsf_vmpy_VsfVsf(d,y)));
    return y;
}

/* sigmoid(x) from t=exp(-|x|): 1/(1+t) for x >= 0, t/(1+t) otherwise. */
static inline HVX_Vector gdn_sigmoid(HVX_Vector x) {
    HVX_Vector t=gdn_exp_nonpositive(Q6_V_vor_VV(x,gdn_word(0x80000000u)));
    HVX_Vector y=gdn_reciprocal(Q6_Vsf_vadd_VsfVsf(t,gdn_float(1.0f)));
    HVX_VectorPred negative=Q6_Q_vcmp_gt_VsfVsf(Q6_V_vzero(),x);
    return Q6_V_vmux_QVV(negative,Q6_Vsf_vmpy_VsfVsf(t,y),y);
}

/* Compute all 32 decays and update gates for one row. All pinned rates
   are negative. softplus(x) = max(x,0) + log(1+t), t=exp(-|x|).
   With z=t/(2+t) <= 1/3, the odd series 2*atanh(z) through z^13
   has remainder below 1.1e-8 and preserves small negative-tail inputs. */
static inline void gdn_factors(const float *rate,const float *alpha,const float *gate,float *decay,float *beta) {
    HVX_Vector x=*(const HVX_UVector *)alpha;
    HVX_Vector t=gdn_exp_nonpositive(Q6_V_vor_VV(x,gdn_word(0x80000000u)));
    HVX_Vector half=Q6_Vsf_vmpy_VsfVsf(t,gdn_float(0.5f));
    HVX_Vector z=Q6_Vsf_vmpy_VsfVsf(half,gdn_reciprocal(Q6_Vsf_vadd_VsfVsf(half,gdn_float(1))));
    HVX_Vector z2=Q6_Vsf_vmpy_VsfVsf(z,z);
    static const float coeff[]={2.0f/13,2.0f/11,2.0f/9,2.0f/7,2.0f/5,2.0f/3,2.0f};
    HVX_Vector y=gdn_float(coeff[0]);
    for (unsigned i=1;i<7;++i) y=Q6_Vsf_vadd_VsfVsf(gdn_float(coeff[i]),Q6_Vsf_vmpy_VsfVsf(y,z2));
    y=Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmax_VsfVsf(x,Q6_V_vzero()),Q6_Vsf_vmpy_VsfVsf(y,z));
    *(HVX_UVector *)decay=gdn_exp_nonpositive(Q6_Vsf_vmpy_VsfVsf(*(const HVX_UVector *)rate,y));
    *(HVX_UVector *)beta=gdn_sigmoid(*(const HVX_UVector *)gate);
}

/* out[i] *= sigmoid(z[i]) for n a multiple of 32. */
static inline void gdn_sigmoid_mul(float *restrict out,const float *restrict z,unsigned n) {
    HVX_UVector *o=(HVX_UVector *)out;
    const HVX_UVector *g=(const HVX_UVector *)z;
    for (unsigned i=0;i<n/32;++i) o[i]=Q6_Vsf_vmpy_VsfVsf(o[i],gdn_sigmoid(g[i]));
}

/* The PLE and GDN histories have different ring lengths and share the
   same four adjacent FP32 coefficients per channel. */
static inline HVX_Vector conv4_channels(const float *w,HVX_Vector h0,HVX_Vector h1,
                                        HVX_Vector h2,HVX_Vector current) {
    const HVX_UVector *wv=(const HVX_UVector *)w;
    HVX_VectorPair low=Q6_W_vdeal_VVR(wv[1],wv[0],-4), high=Q6_W_vdeal_VVR(wv[3],wv[2],-4);
    HVX_VectorPair even=Q6_W_vdeal_VVR(Q6_V_lo_W(high),Q6_V_lo_W(low),-4);
    HVX_VectorPair odd=Q6_W_vdeal_VVR(Q6_V_hi_W(high),Q6_V_hi_W(low),-4);
    HVX_Vector x=Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(even),h0);
    x=Q6_Vsf_vadd_VsfVsf(x,Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(odd),h1));
    x=Q6_Vsf_vadd_VsfVsf(x,Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(even),h2));
    x=Q6_Vsf_vadd_VsfVsf(x,Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(odd),current));
    return x;
}

/* Convolve channels first to end (multiples of 32) and apply SiLU, 32 channels per vector.
   The weights hold four taps per channel. Two deal steps split them into one vector per tap. */
__attribute__((noinline))
static void gdn_conv_block(float *restrict qkv,float history[4][8192],unsigned p,
                           const float *restrict w,unsigned first,unsigned end) {
    float *restrict next=history[p];
    const float *restrict h0=history[(p+1)%4], *restrict h1=history[(p+2)%4], *restrict h2=history[(p+3)%4];
    for (unsigned c=first;c<end;c+=32) {
        HVX_Vector current=*(const HVX_UVector *)(qkv+c);
        HVX_Vector x=conv4_channels(w+c*4,*(const HVX_UVector *)(h0+c),*(const HVX_UVector *)(h1+c),
                                    *(const HVX_UVector *)(h2+c),current);
        *(HVX_UVector *)(next+c)=current;
        *(HVX_UVector *)(qkv+c)=Q6_Vsf_vmpy_VsfVsf(x,gdn_sigmoid(x));
    }
}
#endif
