#ifndef QX_ACTIVATION_H
#define QX_ACTIVATION_H
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Beyond 87, exp(-x) can require a subnormal reciprocal on Hexagon. */
static inline float qx_sigmoid(float x) {
    if (x < -87.0f) return x < -104.0f ? 0.0f : expf(x);
    if (x > 87.0f) return 1.0f;
    return 1.0f/(1.0f+expf(-x));
}
static inline float qx_silu_negative(float x) {
    if (x < -112.0f) return -0.0f;
    float e=expf(0.5f*x);
    return (x*e)*e;
}
static inline float qx_silu(float x) {
    return x < -87.0f ? qx_silu_negative(x) : x*qx_sigmoid(x);
}
static inline float qx_expert_silu(float x) {
    if (x < -87.0f) return qx_silu_negative(x);
    if (x > 87.0f) return x;
    return x/(1.0f+expf(-x));
}
static inline uint16_t qx_half_bits(float x) {
    __fp16 h = (__fp16)x;
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

#if defined(__HVX__)
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

static inline HVX_Vector qx_hvx_float(float x) {
    int32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return Q6_V_vsplat_R(bits);
}
static inline HVX_Vector qx_hvx_load(const void *p) { HVX_Vector v; memcpy(&v, p, sizeof(v)); return v; }
static inline void qx_hvx_store(void *p, HVX_Vector v) { memcpy(p, &v, sizeof(v)); }

/* exp(-|x|) in 32 lanes. Reduce to [-ln2/2, ln2/2] and scale a degree-7
   polynomial by 2^n. Clamp the magnitude at 86 to keep 2^n normal. */
static inline HVX_Vector qx_exp_neg_hvx(HVX_Vector x) {
    const HVX_Vector magnitude = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector a = Q6_Vsf_vmin_VsfVsf(Q6_V_vand_VV(x, magnitude), qx_hvx_float(86.0f));
    HVX_Vector t = Q6_Vsf_vmpy_VsfVsf(a, qx_hvx_float(-1.44269504f));
    /* t <= 0: truncating t - 0.5 rounds t to the nearest integer n, so f = t - n is in [-0.5, 0.5]. */
    HVX_Vector n = Q6_Vw_equals_Vsf(Q6_Vsf_vsub_VsfVsf(t, qx_hvx_float(0.5f)));
    HVX_Vector g = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(t, Q6_Vsf_equals_Vw(n)), qx_hvx_float(0.693147181f));
    static const float taylor[8] = {1.0f/5040, 1.0f/720, 1.0f/120, 1.0f/24, 1.0f/6, 0.5f, 1.0f, 1.0f};
    HVX_Vector p = qx_hvx_float(taylor[0]);
    for (unsigned i = 1; i < 8; ++i) p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, g), qx_hvx_float(taylor[i]));
    return Q6_Vw_vadd_VwVw(p, Q6_Vw_vasl_VwR(n, 23));
}

/* The clamp changes the sigmoid by less than 5e-38. NaN stays NaN. */
static inline HVX_Vector qx_sigmoid_hvx(HVX_Vector x) {
    const HVX_Vector magnitude = Q6_V_vsplat_R(0x7fffffff), one = qx_hvx_float(1.0f), two = qx_hvx_float(2.0f);
    HVX_Vector e = qx_exp_neg_hvx(x);
    HVX_Vector d = Q6_Vsf_vadd_VsfVsf(one, e);
    /* 1/d for d in [1, 2]: the linear guess has an error below 1/17, and each step squares it. */
    HVX_Vector r = Q6_Vsf_vsub_VsfVsf(qx_hvx_float(24.0f/17), Q6_Vsf_vmpy_VsfVsf(d, qx_hvx_float(8.0f/17)));
    for (unsigned i = 0; i < 3; ++i) r = Q6_Vsf_vmpy_VsfVsf(r, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d, r)));
    HVX_Vector s = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, Q6_V_vzero()), r, Q6_Vsf_vmpy_VsfVsf(e, r));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(x, magnitude), Q6_V_vsplat_R(0x7f800000)), x, s);
}

/* x times its sigmoid. Below -112 the result is -0, as qx_silu_negative gives. Between -112 and -86 it stays a small
   nonzero value (below 1e-35), so that an infinite factor still gives infinity. */
static inline HVX_Vector qx_silu_hvx(HVX_Vector x) {
    HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(x, qx_sigmoid_hvx(x));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(qx_hvx_float(-112.0f), x), Q6_V_vsplat_R((int32_t)0x80000000), y);
}

/* Binary16 of 64 floats in order, rounded as the __fp16 conversion. */
static inline HVX_Vector qx_half_hvx(HVX_Vector low, HVX_Vector high) {
    return Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(low, high));
}
#endif

/* Unaligned, non-overlapping activation and state buffers. Keep every
   vector access within the requested span, including on short rows. */
static inline void qx_copy_bytes(void *dest,const void *source,size_t bytes) {
    unsigned char *dst=(unsigned char *)dest;
    const unsigned char *src=(const unsigned char *)source;
#if defined(__HVX__)
    for (;bytes>=512;bytes-=512,src+=512,dst+=512) {
        HVX_Vector a=qx_hvx_load(src),b=qx_hvx_load(src+128);
        HVX_Vector c=qx_hvx_load(src+256),d=qx_hvx_load(src+384);
        qx_hvx_store(dst,a); qx_hvx_store(dst+128,b);
        qx_hvx_store(dst+256,c); qx_hvx_store(dst+384,d);
    }
    for (;bytes>=128;bytes-=128,src+=128,dst+=128)
        qx_hvx_store(dst,qx_hvx_load(src));
#endif
    if (bytes) memcpy(dst,src,bytes);
}

/* out[i] = binary16 of x[i], for n values. */
static inline void qx_half_rows(const float *x, unsigned n, uint16_t *out) {
    unsigned i = 0;
#if defined(__HVX__)
    for (; i + 64 <= n; i += 64) qx_hvx_store(out + i, qx_half_hvx(qx_hvx_load(x + i), qx_hvx_load(x + i + 32)));
#endif
    for (; i < n; ++i) out[i] = qx_half_bits(x[i]);
}

/* out[i] = binary16 of qx_expert_silu(gate[i])*up[i], for n values. */
static inline void qx_swiglu_half(const float *gate, const float *up, unsigned n, uint16_t *out) {
    unsigned i = 0;
#if defined(__HVX__)
    for (; i + 64 <= n; i += 64) {
        HVX_Vector y[2];
        for (unsigned v = 0; v < 2; ++v)
            y[v] = Q6_Vsf_vmpy_VsfVsf(qx_silu_hvx(qx_hvx_load(gate + i + 32*v)), qx_hvx_load(up + i + 32*v));
        qx_hvx_store(out + i, qx_half_hvx(y[0], y[1]));
    }
#endif
    for (; i < n; ++i) out[i] = qx_half_bits(qx_expert_silu(gate[i])*up[i]);
}
#endif
