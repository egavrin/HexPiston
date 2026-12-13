#ifndef QX_QSA_HVX_H
#define QX_QSA_HVX_H
#include "activation.h"
#include "int_row.h"

/* Keys and values have 256 FP16 channels. Widen directly into registers and
   accumulate in FP32. Callers still decide visibility and softmax order. */
static inline float qx_qsa_dot(const float *q,const uint16_t *key) {
    HVX_Vector a=Q6_V_vzero(),b=Q6_V_vzero();
#pragma clang loop unroll(full)
    for (unsigned d=0;d<256;d+=64) {
        HVX_VectorPair k=Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(qx_hvx_load(key+d)));
        a=Q6_Vsf_vadd_VsfVsf(a,Q6_Vsf_vmpy_VsfVsf(qx_hvx_load(q+d),Q6_V_lo_W(k)));
        b=Q6_Vsf_vadd_VsfVsf(b,Q6_Vsf_vmpy_VsfVsf(qx_hvx_load(q+d+32),Q6_V_hi_W(k)));
    }
    return qx_int_total(Q6_Vsf_vadd_VsfVsf(a,b));
}
static inline void qx_qsa_add(float *out,const uint16_t *value,float probability) {
    HVX_Vector p=qx_hvx_float(probability);
#pragma clang loop unroll(full)
    for (unsigned d=0;d<256;d+=64) {
        HVX_VectorPair v=Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(qx_hvx_load(value+d)));
        qx_hvx_store(out+d,Q6_Vsf_vadd_VsfVsf(qx_hvx_load(out+d),Q6_Vsf_vmpy_VsfVsf(p,Q6_V_lo_W(v))));
        qx_hvx_store(out+d+32,Q6_Vsf_vadd_VsfVsf(qx_hvx_load(out+d+32),Q6_Vsf_vmpy_VsfVsf(p,Q6_V_hi_W(v))));
    }
}
static inline HVX_Vector qx_qsa_gate_vec(HVX_Vector raw,HVX_Vector inv,const float *gate) {
    HVX_Vector scaled=Q6_Vsf_vmpy_VsfVsf(raw,inv);
    return Q6_Vsf_vmpy_VsfVsf(scaled,qx_sigmoid_hvx(qx_hvx_load(gate)));
}
static inline void qx_qsa_gate(float *out,const float *gate,float denominator) {
    HVX_Vector inv=qx_hvx_float(1.0f/denominator);
    for (unsigned d=0;d<256;d+=32)
        qx_hvx_store(out+d,qx_qsa_gate_vec(qx_hvx_load(out+d),inv,gate+d));
}
#endif
