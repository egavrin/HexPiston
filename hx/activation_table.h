#ifndef QX_ACTIVATION_TABLE_H
#define QX_ACTIVATION_TABLE_H

#include "activation.h"

enum { QX_GATE_TABLE_BYTES=65536*sizeof(float), QX_GATE_MIX=0, QX_GATE_SILU=1 };

/* HMX yields a binary16 gate. There are only 65,536 possible encodings.
   Use the FP32 operations of hyper_mix or expert SwiGLU for every entry.
   Even and odd half lanes become two consecutive 32-element vectors. */
static inline void qx_gate_table(HVX_Vector *table,unsigned index,unsigned workers,int silu) {
    static const uint16_t order[64] __attribute__((aligned(128)))={
         0,32, 1,33, 2,34, 3,35, 4,36, 5,37, 6,38, 7,39,
         8,40, 9,41,10,42,11,43,12,44,13,45,14,46,15,47,
        16,48,17,49,18,50,19,51,20,52,21,53,22,54,23,55,
        24,56,25,57,26,58,27,59,28,60,29,61,30,62,31,63
    };
    HVX_Vector low=qx_hvx_load(order),quarter=qx_hvx_float(0.25f);
    for (unsigned b=index;b<1024;b+=workers) {
        HVX_Vector packed=Q6_V_vor_VV(low,Q6_Vh_vsplat_R(b*64));
        HVX_VectorPair f=Q6_Wsf_vcvt_Vhf(packed);
        HVX_Vector a=Q6_V_lo_W(f),c=Q6_V_hi_W(f);
        table[2*b]=silu?qx_silu_hvx(a):Q6_Vsf_vmpy_VsfVsf(quarter,qx_sigmoid_hvx(a));
        table[2*b+1]=silu?qx_silu_hvx(c):Q6_Vsf_vmpy_VsfVsf(quarter,qx_sigmoid_hvx(c));
    }
}

/* HVX vgather uses byte offsets and an inclusive upper bound. Its entire
   source must be inside one VTCM page. Each worker owns a separate dst. */
static inline void qx_gate_pair(const HVX_Vector *table,HVX_Vector packed,HVX_Vector *dst) {
    HVX_Vector mask=Q6_V_vsplat_R(QX_GATE_TABLE_BYTES-4);
    HVX_Vector even=Q6_V_vand_VV(mask,Q6_Vw_vasl_VwR(packed,2));
    HVX_Vector odd=Q6_V_vand_VV(mask,Q6_Vuw_vlsr_VuwR(packed,14));
    Q6_vgather_ARMVw(dst,(uintptr_t)table,QX_GATE_TABLE_BYTES-1,even);
    Q6_vgather_ARMVw(dst+1,(uintptr_t)table,QX_GATE_TABLE_BYTES-1,odd);
}
#endif
