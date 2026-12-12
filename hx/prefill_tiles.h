#ifndef QX_PREFILL_TILES_H
#define QX_PREFILL_TILES_H
#include "int_row.h"
#include "qx_k_panel.h"

/* Expand the existing decode layout directly into the HMX weight bank. One
   vector contains two successive depths interleaved across 32 output channels.
   Use float products with one final half conversion, as in the GGUF decoder. */
typedef uint32_t qx_tile_words __attribute__((ext_vector_type(32)));
static inline HVX_Vector qx_tile_float(qx_tile_words w) {
    return Q6_Vsf_equals_Vw((HVX_Vector)w);
}

static inline void qx_prefill_q8(const uint8_t *p,HVX_Vector *out) {
    HVX_Vector bytes=qx_int_load(p);
    HVX_Vector scales=Q6_Vb_vshuff_Vb(Q6_V_lo_W(Q6_W_vshuff_VVR(bytes,bytes,-1)));
    for (unsigned v=0;v<8;++v) {
        HVX_VectorPair codes=Q6_Wh_vunpack_Vb(qx_int_load(p+64+128*v));
        out[2*v]=Q6_Vhf_vmpy_VhfVhf(scales,Q6_Vh_vshuff_Vh(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(codes))));
        out[2*v+1]=Q6_Vhf_vmpy_VhfVhf(scales,Q6_Vh_vshuff_Vh(Q6_Vhf_vcvt_Vh(Q6_V_hi_W(codes))));
    }
}

static inline void qx_prefill_affine(qx_tile_words codes,unsigned mask,HVX_Vector scale,
                                     HVX_Vector minimum,HVX_Vector *out) {
    HVX_Vector x[4];
#pragma clang loop unroll(full)
    for (unsigned i=0;i<4;++i) {
        HVX_Vector q=qx_tile_float((codes>>(8*i))&mask);
        x[i]=Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(scale,q),minimum);
    }
    out[0]=Q6_Vhf_vcvt_VsfVsf(x[0],x[1]);
    out[1]=Q6_Vhf_vcvt_VsfVsf(x[2],x[3]);
}

static inline void qx_prefill_q2(const uint8_t *tile,HVX_Vector *out) {
    HVX_VectorPair d=Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(qx_int_load(tile)));
    for (unsigned g=0;g<16;++g) {
        qx_tile_words s=(qx_tile_words)qx_int_load(tile+QX_Q2_K_TILE_SCALES+128*(g/4));
        s>>=8*(g%4);
        HVX_Vector scale=Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(d),qx_tile_float(s&15u));
        HVX_Vector minimum=Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(d),qx_tile_float((s>>4)&15u));
        const uint8_t *p=tile+QX_Q2_K_TILE_CODES+128*(8*(g/8)+4*(g%2));
#pragma clang loop unroll(full)
        for (unsigned v=0;v<4;++v) {
            qx_tile_words codes=(qx_tile_words)qx_int_load(p+128*v);
            qx_prefill_affine(codes>>(2*((g/2)%4)),3,scale,minimum,out+8*g+2*v);
        }
    }
}

static inline void qx_prefill_q3(const uint8_t *tile,const uint8_t *d_values,HVX_Vector *out) {
    /* The scale header is followed by the tiles, even for one block. */
    HVX_Vector d=Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(qx_int_load(d_values))));
    qx_tile_words hi=(qx_tile_words)qx_int_load(tile+256);
    for (unsigned g=0;g<16;++g) {
        qx_tile_words lo=(qx_tile_words)qx_int_load(tile+128*((g/4)%2));
        unsigned shift=8*(g%4);
        qx_tile_words s=((lo>>(shift+4*(g/8)))&15u)|(((hi>>(shift+2*(g/4)))&3u)<<4);
        HVX_Vector scale=Q6_Vsf_vmpy_VsfVsf(d,qx_tile_float(s-32u));
        const uint8_t *low=tile+QX_Q3_K_TILE_LOW+128*(8*(g/8)+4*(g%2));
        const uint8_t *high=tile+QX_Q3_K_TILE_HIGH+128*4*(g%2);
#pragma clang loop unroll(full)
        for (unsigned v=0;v<4;++v) {
            qx_tile_words a=(qx_tile_words)qx_int_load(low+128*v);
            qx_tile_words b=(qx_tile_words)qx_int_load(high+128*v);
            qx_tile_words codes=((a>>(2*((g/2)%4)))&0x03030303u) | (((b>>(g/2))&0x01010101u)<<2);
            HVX_Vector x[4];
#pragma clang loop unroll(full)
            for (unsigned i=0;i<4;++i)
                x[i]=Q6_Vsf_vmpy_VsfVsf(scale,qx_tile_float(((codes>>(8*i))&7u)-4u));
            out[8*g+2*v]=Q6_Vhf_vcvt_VsfVsf(x[0],x[1]);
            out[8*g+2*v+1]=Q6_Vhf_vcvt_VsfVsf(x[2],x[3]);
        }
    }
}

static inline void qx_prefill_q4(const uint8_t *tile,HVX_Vector *out) {
    HVX_VectorPair d=Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(qx_int_load(tile)));
    qx_tile_words a=(qx_tile_words)qx_int_load(tile+128);
    qx_tile_words b=(qx_tile_words)qx_int_load(tile+256);
    qx_tile_words c=(qx_tile_words)qx_int_load(tile+384);
    for (unsigned g=0;g<8;++g) {
        unsigned shift=8*(g%4);
        qx_tile_words s=g<4 ? a&0x3f3f3f3fu : (c&0x0f0f0f0fu)|((a>>2)&0x30303030u);
        qx_tile_words m=g<4 ? b&0x3f3f3f3fu : ((c>>4)&0x0f0f0f0fu)|((b>>2)&0x30303030u);
        HVX_Vector scale=Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(d),qx_tile_float((s>>shift)&63u));
        HVX_Vector minimum=Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(d),qx_tile_float((m>>shift)&63u));
        const uint8_t *p=tile+QX_Q4_K_TILE_CODES+128*8*(g/2);
#pragma clang loop unroll_count(2)
        for (unsigned v=0;v<8;++v) {
            qx_tile_words codes=(qx_tile_words)qx_int_load(p+128*v);
            qx_prefill_affine(codes>>(4*(g%2)),15,scale,minimum,out+16*g+2*v);
        }
    }
}

/* One complete 32-row panel. K is a multiple of 256. The input may be an
   unaligned staged record. The caller provides 32*k halfwords in VTCM. */
static inline void qx_prefill_weights(unsigned base,const uint8_t *panel,unsigned k,uint16_t *dst) {
    HVX_Vector *out=(HVX_Vector *)dst;
    if (base==8) {
        for (unsigned i=0;i<k/32;++i) qx_prefill_q8(panel+32*34*i,out+16*i);
    } else if (base==10) {
        for (unsigned b=0;b<k/256;++b) qx_prefill_q2(panel+QX_Q2_K_TILE_BYTES*b,out+128*b);
    } else if (base==11) {
        const uint8_t *tiles=panel+64*(k/256);
        for (unsigned b=0;b<k/256;++b) qx_prefill_q3(tiles+QX_Q3_K_TILE_BYTES*b,panel+64*b,out+128*b);
    } else {
        for (unsigned b=0;b<k/256;++b) qx_prefill_q4(panel+QX_Q4_K_TILE_BYTES*b,out+128*b);
    }
}
#endif
