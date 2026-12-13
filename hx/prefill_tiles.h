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

static inline HVX_Vector qx_prefill_d(const uint8_t *p) {
    HVX_Vector d=qx_int_load(p);
    return Q6_V_lo_W(Q6_W_vshuff_VVR(d,d,-2));
}

/* Each output channel has four possible values for a group of 16
   weights. Round the four float results once, then select each half
   with the two code bits. This also preserves cancellation at dmin. */
static inline void qx_prefill_q2(const uint8_t *tile,HVX_Vector *out) {
    HVX_VectorPair d=Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(qx_int_load(tile)));
#pragma clang loop unroll_count(8)
    for (unsigned g=0;g<16;++g) {
        qx_tile_words s=(qx_tile_words)qx_int_load(tile+QX_Q2_K_TILE_SCALES+128*(g/4));
        s>>=8*(g%4);
        HVX_Vector scale=Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(d),qx_tile_float(s&15u));
        HVX_Vector minimum=Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(d),qx_tile_float((s>>4)&15u));
        HVX_Vector value[4];
        /* The half scale times a four-bit field and 0..3 fits exactly
           in float. Multiply by zero to preserve the sign of -0. */
        HVX_Vector twice=Q6_Vsf_vadd_VsfVsf(scale,scale);
        HVX_Vector products[]={Q6_Vsf_vmpy_VsfVsf(scale,Q6_V_vzero()),scale,twice,Q6_Vsf_vadd_VsfVsf(twice,scale)};
#pragma clang loop unroll(full)
        for (unsigned i=0;i<4;++i) {
            HVX_Vector val=Q6_Vsf_vsub_VsfVsf(products[i],minimum);
            value[i]=Q6_Vhf_vcvt_VsfVsf(val,val);
        }
        const uint8_t *p=tile+QX_Q2_K_TILE_CODES+128*(8*(g/8)+4*(g%2));
#pragma clang loop unroll(full)
        for (unsigned v=0;v<4;++v) {
            HVX_Vector codes=qx_int_load(p+128*v);
            unsigned shift=2*((g/2)%4);
#pragma clang loop unroll(full)
            for (unsigned j=0;j<2;++j) {
                /* Expand each word [a,b,c,d] to [a,a,b,b] or [c,c,d,d].
                   Both byte predicates for a half now select the same code. */
                HVX_Vector q=Q6_V_vdelta_VV(codes,Q6_V_vsplat_R(j?0x00010302:0x02030100));
                HVX_VectorPred low=Q6_Q_vand_VR(q,0x01010101u<<shift);
                HVX_VectorPred high=Q6_Q_vand_VR(q,0x02020202u<<shift);
                HVX_Vector a=Q6_V_vmux_QVV(low,value[1],value[0]),b=Q6_V_vmux_QVV(low,value[3],value[2]);
                out[8*g+2*v+j]=Q6_V_vmux_QVV(high,b,a);
            }
        }
    }
}

static inline void qx_prefill_q3(const uint8_t *tile,const uint8_t *d_values,HVX_Vector *out) {
    /* vlut16 uses the low half of consecutive words for indices 0..7.
       Multiply the exact half codes -4..3 by the signed integer scale
       before d. This preserves signed zero and the final rounding. */
    static const uint16_t palette[64] __attribute__((aligned(128)))={
        0xc400,0,0xc200,0,0xc000,0,0xbc00,0,0x0000,0,0x3c00,0,0x4000,0,0x4200,0 };
    /* The scale header is followed by the tiles, even for one block. */
    HVX_Vector d=qx_prefill_d(d_values);
    qx_tile_words hi=(qx_tile_words)qx_int_load(tile+256);
    /* Four groups use the same 2-bit words. Read each word and its
       sign bits once, then emit all four groups at their HMX offsets. */
#pragma clang loop unroll_count(2)
    for (unsigned block=0;block<4;++block) {
        unsigned first=8*(block/2)+block%2;
        HVX_Vector scales[4];
#pragma clang loop unroll(full)
        for (unsigned t=0;t<4;++t) {
            unsigned g=first+2*t,shift=8*(g%4);
            qx_tile_words lo=(qx_tile_words)qx_int_load(tile+128*(t/2));
            qx_tile_words s=((lo>>(shift+4*(g/8)))&15u)|(((hi>>(shift+2*(g/4)))&3u)<<4);
            HVX_Vector scale=(HVX_Vector)(s-32u);
            scales[t]=Q6_Vhf_vcvt_Vh(Q6_Vh_vshuffe_VhVh(scale,scale));
        }
#pragma clang loop unroll(full)
        for (unsigned v=0;v<4;++v) {
            qx_tile_words a=(qx_tile_words)qx_int_load(tile+QX_Q3_K_TILE_LOW+128*(4*block+v));
            HVX_Vector b=qx_int_load(tile+QX_Q3_K_TILE_HIGH+128*(4*(block%2)+v));
#pragma clang loop unroll(full)
            for (unsigned t=0;t<4;++t) {
                unsigned g=first+2*t;
                HVX_Vector low=(HVX_Vector)((a>>(2*t))&0x03030303u);
                HVX_Vector codes=Q6_V_vandor_VQR(low,Q6_Q_vand_VR(b,0x01010101u<<(g/2)),0x04040404);
                HVX_VectorPair half=Q6_Wh_vlut16_VbVhI(codes,qx_int_load(palette),0);
                HVX_VectorPair fields=Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(half),Q6_V_lo_W(half));
#pragma clang loop unroll(full)
                for (unsigned j=0;j<2;++j) {
                    HVX_Vector q=j?Q6_V_hi_W(fields):Q6_V_lo_W(fields);
                    out[8*g+2*v+j]=Q6_Vhf_vmpy_VhfVhf(d,Q6_Vhf_vmpy_VhfVhf(q,scales[t]));
                }
            }
        }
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

/* Keep conversion separate from the 32-register transpose. With both
   loops fully inlined, the v81 compiler corrupted complete channels in the
   production HMX object even though the standalone tile test passed. */
static __attribute__((noinline)) void qx_load_bf16_pairs(
        const uint8_t *src,unsigned rows,unsigned k,HVX_Vector *lane) {
    const HVX_Vector mask=Q6_V_vsplat_R(0xffff0000u);
#pragma clang loop unroll_count(4)
    for (unsigned r=0;r<32;++r) {
        HVX_Vector x=r<rows?qx_int_load(src+2*(size_t)r*k):Q6_V_vzero();
        HVX_Vector a=Q6_Vw_vasl_VwR(x,16),b=Q6_V_vand_VV(x,mask);
        HVX_Vector half=Q6_Vhf_vcvt_VsfVsf(a,b);
        HVX_Vector magnitude=Q6_V_vand_VV(x,Q6_Vh_vsplat_R(0x7fff));
        HVX_VectorPred is_nan=Q6_Q_vcmp_gt_VuhVuh(magnitude,Q6_Vh_vsplat_R(0x7f80));
        HVX_Vector nan=Q6_V_vor_VV(Q6_V_vand_VV(x,Q6_Vh_vsplat_R(0x8000)),Q6_Vh_vsplat_R(0x7e00));
        lane[r]=Q6_V_vmux_QVV(is_nan,nan,half);
    }
}

/* Raw v5 BF16 is row-major. Convert 64 adjacent depths per channel,
   then transpose their 32 pairs into two consecutive HMX tiles. As in
   the scalar packer, canonicalize NaNs while preserving the sign. */
static inline __attribute__((always_inline)) void qx_prefill_bf16(
        const uint8_t *src,unsigned rows,unsigned k,HVX_Vector *out,unsigned first,unsigned end) {
    for (unsigned i=first*256;i<end*256;i+=64) {
        HVX_Vector lane[32];
        qx_load_bf16_pairs(src+2*i,rows,k,lane);
        qx_int_transpose(lane,5);
#pragma clang loop unroll(full)
        for (unsigned d=0;d<32;++d) out[i/2+d]=lane[d];
    }
}

/* Expand [first,end) in units of 256 input channels. The original
   panel depth determines the BF16 row stride and the Q3_K scale prefix. */
static inline void qx_prefill_blocks(unsigned base,const uint8_t *panel,unsigned k,uint16_t *dst,
                                     unsigned first,unsigned end) {
    HVX_Vector *out=(HVX_Vector *)dst;
    if (base==30) qx_prefill_bf16(panel,32,k,out,first,end);
    else if (base==8) {
        for (unsigned i=8*first;i<8*end;++i) qx_prefill_q8(panel+32*34*i,out+16*i);
    } else if (base==10) {
        for (unsigned b=first;b<end;++b) qx_prefill_q2(panel+QX_Q2_K_TILE_BYTES*b,out+128*b);
    } else if (base==11) {
        const uint8_t *tiles=panel+64*(k/256);
        for (unsigned b=first;b<end;++b) qx_prefill_q3(tiles+QX_Q3_K_TILE_BYTES*b,panel+64*b,out+128*b);
    } else {
        for (unsigned b=first;b<end;++b) qx_prefill_q4(panel+QX_Q4_K_TILE_BYTES*b,out+128*b);
    }
}

static inline void qx_prefill_weights(unsigned base,const uint8_t *panel,unsigned k,uint16_t *dst) {
    qx_prefill_blocks(base,panel,k,dst,0,k/256);
}
#endif
