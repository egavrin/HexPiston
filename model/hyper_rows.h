#ifndef QX_HYPER_ROWS_H
#define QX_HYPER_ROWS_H
#include "activation.h"

/* The float loops of the hyperconnections over one head of n values (a multiple of 32 on HVX).
   The HVX sums add in a different order than the scalar loops, so the results differ by rounding only. */

#if defined(__HVX__)
static inline float hyper_total(HVX_Vector sum) {
    for (unsigned step = 64; step >= 4; step /= 2) sum = Q6_Vsf_vadd_VsfVsf(sum, Q6_V_vror_VR(sum, step));
    int32_t word = Q6_R_vextract_VR(sum, 0);
    float value;
    memcpy(&value, &word, sizeof(value));
    return value;
}
#endif

/* out = in*scale*weight, scale = 1/sqrt(sum/n + 1e-6). */
static inline void hyper_rms_finish(const float *in, float *out, const float *weight, unsigned n, float sum) {
    float scale = 1.0f / sqrtf(sum/n + 1e-6f);
    unsigned i = 0;
#if defined(__HVX__)
    HVX_Vector s = qx_hvx_float(scale);
    for (; i + 32 <= n; i += 32)
        qx_hvx_store(out + i, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qx_hvx_load(in + i), s), qx_hvx_load(weight + i)));
#endif
    for (; i < n; ++i) out[i] = in[i]*scale*weight[i];
}

/* Reductions over FP32 channels. Both inputs may refer to the same row. */
static inline float hyper_dot(const float *a,const float *b,unsigned n) {
    float sum=0;
    unsigned i=0;
#if defined(__HVX__)
    HVX_Vector acc=Q6_V_vzero();
    for (;i+32<=n;i+=32)
        acc=Q6_Vsf_vadd_VsfVsf(acc,Q6_Vsf_vmpy_VsfVsf(qx_hvx_load(a+i),qx_hvx_load(b+i)));
    sum=hyper_total(acc);
#endif
    for (;i<n;++i) sum+=a[i]*b[i];
    return sum;
}
static inline float hyper_squares(const float *in,unsigned n) {
    return hyper_dot(in,in,n);
}

static inline void row_scale(float *out,const float *in,float scale,unsigned n) {
    unsigned i=0;
#if defined(__HVX__)
    HVX_Vector weight=qx_hvx_float(scale);
    for (;i+32<=n;i+=32)
        qx_hvx_store(out+i,Q6_Vsf_vmpy_VsfVsf(weight,qx_hvx_load(in+i)));
#endif
    for (;i<n;++i) out[i]=scale*in[i];
}

/* RoPE rotates two contiguous halves, 32 lanes for QSA and 64 for the draft. */
static inline void row_rotate(float *v,const float *cosine,const float *sine,unsigned half) {
    unsigned i=0;
#if defined(__HVX__)
    for (;i+32<=half;i+=32) {
        HVX_Vector x=qx_hvx_load(v+i),y=qx_hvx_load(v+half+i);
        HVX_Vector c=qx_hvx_load(cosine+i),s=qx_hvx_load(sine+i);
        qx_hvx_store(v+i,Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(c,x),Q6_Vsf_vmpy_VsfVsf(s,y)));
        qx_hvx_store(v+half+i,Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s,x),Q6_Vsf_vmpy_VsfVsf(c,y)));
    }
#endif
    for (;i<half;++i) {
        float x=v[i],y=v[i+half],c=cosine[i],s=sine[i];
        v[i]=c*x-s*y;v[i+half]=s*x+c*y;
    }
}

/* in += injection*result. Returns the sum of squares of the new in. */
static inline __attribute__((always_inline)) float hyper_inject(float *in, float injection, const float *result, unsigned n) {
    float sum = 0;
    unsigned i = 0;
#if defined(__HVX__)
    HVX_Vector acc = Q6_V_vzero(), scale = qx_hvx_float(injection);
    for (; i + 32 <= n; i += 32) {
        HVX_Vector v = Q6_Vsf_vadd_VsfVsf(qx_hvx_load(in + i), Q6_Vsf_vmpy_VsfVsf(scale, qx_hvx_load(result + i)));
        qx_hvx_store(in + i, v);
        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(v, v));
    }
    sum = hyper_total(acc);
#endif
    for (; i < n; ++i) {
        in[i] += injection*result[i];
        sum += in[i]*in[i];
    }
    return sum;
}

/* mixed[i] = sum over the 4 heads h of 0.25*sigmoid(up[h*n+i])*norm[h*n+i]. */
static inline void hyper_mix_range(const float *up, const float *norm, float *mixed, unsigned n,
                                   unsigned i, unsigned end) {
#if defined(__HVX__)
    HVX_Vector quarter = qx_hvx_float(0.25f);
    for (; i + 32 <= end; i += 32) {
        HVX_Vector acc = Q6_V_vzero();
        for (unsigned h = 0; h < 4; ++h) {
            HVX_Vector gate = Q6_Vsf_vmpy_VsfVsf(quarter, qx_sigmoid_hvx(qx_hvx_load(up + h*n + i)));
            acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(gate, qx_hvx_load(norm + h*n + i)));
        }
        qx_hvx_store(mixed + i, acc);
    }
#endif
    for (; i < end; ++i) {
        mixed[i] = 0;
        for (unsigned h = 0; h < 4; ++h) mixed[i] += 0.25f*qx_sigmoid(up[h*n+i])*norm[h*n+i];
    }
}

static inline void hyper_mix(const float *up, const float *norm, float *mixed, unsigned n) {
    hyper_mix_range(up, norm, mixed, n, 0, n);
}

/* x[i] = qx_silu(x[i]*0.25) for n values. */
static inline void hyper_silu_quarter(float *x, unsigned n) {
    unsigned i = 0;
#if defined(__HVX__)
    HVX_Vector quarter = qx_hvx_float(0.25f);
    for (; i + 32 <= n; i += 32) qx_hvx_store(x + i, qx_silu_hvx(Q6_Vsf_vmpy_VsfVsf(qx_hvx_load(x + i), quarter)));
#endif
    for (; i < n; ++i) x[i] = qx_silu(x[i]*0.25f);
}
#endif
