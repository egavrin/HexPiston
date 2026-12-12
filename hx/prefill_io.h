#ifndef QX_PREFILL_IO_H
#define QX_PREFILL_IO_H
#include "activation.h"

/* HMX interleaves two adjacent activation rows in each 128-byte vector.
   Pack two 32-column tiles at a time. K is a multiple of 64. */
static inline void qx_pack_prefill_input(uint16_t *dst,const uint16_t *src,unsigned m,unsigned k) {
    for (unsigned t=0;t<k;t+=64) {
        HVX_Vector *first=(HVX_Vector *)(dst+t*32);
        for (unsigned r=0;r<32;r+=2) {
            HVX_Vector a=r<m?qx_hvx_load(src+r*k+t):Q6_V_vzero();
            HVX_Vector b=r+1<m?qx_hvx_load(src+(r+1)*k+t):Q6_V_vzero();
            HVX_VectorPair rows=Q6_W_vshuff_VVR(b,a,-2);
            first[r/2]=Q6_V_lo_W(rows);
            first[16+r/2]=Q6_V_hi_W(rows);
        }
    }
}

/* The FP16 -> FP32 conversion separates the even and odd halfwords. */
static inline void qx_store_prefill_output(const uint16_t *tile,unsigned m,float *dst,unsigned stride) {
    const HVX_Vector *rows=(const HVX_Vector *)tile;
    for (unsigned r=0;r<m;r+=2) {
        HVX_VectorPair pair=Q6_Wsf_vcvt_Vhf(rows[r/2]);
        qx_hvx_store(dst+r*stride,Q6_V_lo_W(pair));
        if (r+1<m) qx_hvx_store(dst+(r+1)*stride,Q6_V_hi_W(pair));
    }
}
#endif
