#ifndef QX_DENSE_INT_H
#define QX_DENSE_INT_H
#include "int_row.h"
#include "qx_dense_layout.h"

/* The rows of a final Q8_0 panel of fewer than 32 rows, in float. Its planes have one byte for each of its rows.
   This is the reference of dense_int_tail. */
static inline void dense_int_tail_scalar(unsigned rows,unsigned k,const uint8_t *panel,const uint16_t *input,unsigned m,float *out,unsigned stride) {
    for (unsigned j=0;j<m;++j) for (unsigned c=0;c<rows;++c) {
        float total=0;
        for (unsigned b=0;b<k/32;++b) {
            const uint8_t *plane=panel+(size_t)b*34*rows+c;
            uint16_t bits=(uint16_t)(plane[0]|plane[rows]<<8);
            __fp16 d; memcpy(&d,&bits,2);
            float sum=0;
            for (unsigned i=0;i<32;++i) {
                __fp16 x; memcpy(&x,input+(size_t)j*k+32*b+i,2);
                sum+=(float)(int8_t)plane[(2+i)*rows]*(float)x;
            }
            total+=(float)d*sum;
        }
        out[(size_t)j*stride+c]=total;
    }
}

#if defined(__HVX__)
/* dense_int_tail_scalar in float HVX for 4 rows (the 260-row hyperconnection projections): the 32 code planes of a block
   are one vector, whose word i holds value i of rows 0 to 3. The sums add in a different order.
   shortcut: other tail widths stay scalar, add a lane gather if a model has one. */
static inline void dense_int_tail(unsigned rows,unsigned k,const uint8_t *panel,const uint16_t *input,unsigned m,float *out,unsigned stride) {
    if (rows!=4) { dense_int_tail_scalar(rows,k,panel,input,m,out,stride); return; }
    for (unsigned j=0;j<m;++j) {
        const uint16_t *x=input+(size_t)j*k;
        HVX_Vector acc[4]={Q6_V_vzero(),Q6_V_vzero(),Q6_V_vzero(),Q6_V_vzero()};
        for (unsigned b=0;b<k/32;++b) {
            const uint8_t *block=panel+(size_t)b*136;
            HVX_Vector halves=Q6_V_vzero();
            memcpy(&halves,x+32*b,64);
            HVX_Vector values=Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(halves)));
            HVX_Vector codes=qx_int_load(block+8);
#pragma clang loop unroll(full)
            for (unsigned c=0;c<4;++c) {
                uint16_t bits=(uint16_t)(block[c]|block[4+c]<<8);
                HVX_Vector scale=Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vsplat_R(bits)));
                HVX_Vector code=Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(codes,24-8*c),24));
                acc[c]=Q6_Vsf_vadd_VsfVsf(acc[c],Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(code,values),scale));
            }
        }
        for (unsigned c=0;c<4;++c) out[(size_t)j*stride+c]=qx_int_total(acc[c]);
    }
}
#else
#define dense_int_tail dense_int_tail_scalar
#endif

#if defined(__HVX__)
#include "q5_head_tile.h"

/* Planes 0 and 1 hold the low and high bytes of one binary16 scale for each channel. */
static inline HVX_Vector dense_int_scale(const uint8_t *block) {
    HVX_Vector bytes = q5_load(block);
    HVX_Vector halves = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(bytes, 32), bytes, -1));
    return Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(halves)));
}

/* Multiply eight code vectors of one group by the activation words of each row (Q8_0 in plane order). Codes hold signed weights
   plus 128: each sum starts at the row bias, -128 times its code sum. Q8_0 (iq4 0) adds unit*dot times the scale
   of the group in float to accf. IQ4_XS adds multiplier*unit*dot to acc in integers.
   int32 bound for one IQ4_XS block: 127*127*32 * QX_INT_UNIT * 32 * 8 < 2^31. */
static inline __attribute__((always_inline)) void dense_int_group(int iq4, const HVX_Vector *codes, const unsigned *word,
                                                                  HVX_Vector factor, const qx_int_row *rows, unsigned m,
                                                                  unsigned group, HVX_Vector *acc) {
#pragma clang loop unroll(full)
    for (unsigned j = 0; j < m; ++j) {
        const int32_t *pair = (const int32_t *)__builtin_assume_aligned(rows[j].bias[group], 8);
        HVX_Vector dot = Q6_V_vsplat_R(pair[1]);
#pragma clang loop unroll(full)
        for (unsigned v = 0; v < 8; ++v) dot = Q6_Vw_vrmpyacc_VwVubRb(dot, codes[v], qx_int_word(rows + j, group, word[v], !iq4));
        HVX_Vector x = Q6_Vw_vmpyi_VwRb(dot, pair[0]);
        acc[j] = iq4 ? Q6_Vw_vmpyieacc_VwVwVh(acc[j], x, factor)
                     : Q6_Vsf_vadd_VsfVsf(acc[j], Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(x), factor));
    }
}

/* Project m rows (1 to QX_INT_MAX_ROWS per group) through versioned Q8_0 (type 8) or IQ4_XS (type 23) planes. n is a multiple of 32.
   Row j writes out[j*stride] to out[j*stride+n-1]. The output is not bit-equal to the HMX path.
   Each code vector is decoded once, as unsigned bytes, and multiplied by one activation word of each row.
   Each 256-value block of the activations adds its sums times its scale. */
static inline __attribute__((always_inline)) void dense_int_matmul_rows(unsigned type, unsigned n, unsigned k, const uint8_t *block,
                                    const qx_int_row *rows, unsigned m, float *out, size_t stride) {
    static const int8_t iq4_values[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    /* Codes 0 to 3 of a Q8_0 group take words 0 to 3, codes 4 to 7 words 4 to 7. An IQ4_XS group
       alternates low and high nibbles, which hold words v and 4+v. */
    static const unsigned q8_words[8] = {0,1,2,3,4,5,6,7}, iq4_words[8] = {0,4,1,5,2,6,3,7};
    /* Selector zero reads the even bytes of the table vector. */
    uint8_t entries[128] __attribute__((aligned(128))) = {0};
    for (unsigned i = 0; i < 16; ++i) entries[2*i] = (uint8_t)(iq4_values[i] + 128);
    const HVX_Vector table = *(const HVX_Vector *)entries, nibble = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector sign = Q6_V_vsplat_R(0x80808080);
    const size_t panel_bytes = type == 8 ? (size_t)k*34 : (size_t)k/8*136;
    for (unsigned first = 0; first < n; first += 32) {
        if (first+32 < n) qx_int_fetch(block + panel_bytes, panel_bytes);
        HVX_Vector total[QX_INT_MAX_ROWS], acc[QX_INT_MAX_ROWS], codes[8];
        for (unsigned j = 0; j < m; ++j) total[j] = Q6_V_vzero();
        if (type == 8) {
            for (unsigned b = 0; b < (k+255)/256; ++b) {
                for (unsigned j = 0; j < m; ++j) acc[j] = Q6_V_vzero();
                /* Expose independent plane shuffles and dot products for a
                   full activation block. Compact Q8 may end partway through. */
#pragma clang loop unroll_count(8)
                for (unsigned group = 8*b; group < k/32 && group < 8*b+8; ++group, block += 32*34) {
                    /* Plane order: codes 2t and 2t+1 hold the even and odd depths of values 8t to 8t+7. */
#pragma clang loop unroll(full)
                    for (unsigned t = 0; t < 4; ++t) qx_int_plane_pair(block + 32*(2+8*t), 0, codes + 2*t);
#pragma clang loop unroll(full)
                    for (unsigned v = 0; v < 8; ++v) codes[v] = Q6_V_vxor_VV(codes[v], sign);
                    dense_int_group(0, codes, q8_words, dense_int_scale(block), rows, m, group, acc);
                }
#pragma clang loop unroll(full)
                for (unsigned j = 0; j < m; ++j)
                    total[j] = Q6_Vsf_vadd_VsfVsf(total[j], Q6_Vsf_vmpy_VsfVsf(acc[j], qx_int_splat(rows[j].scale[b])));
            }
        } else {
            for (unsigned b = 0; b < k/256; ++b, block += 32*136) {
                HVX_Vector d = dense_int_scale(block);
                q5_words meta[8];
                q5_widen(q5_load(block + 32*2), meta);
                q5_widen(q5_load(block + 32*6), meta + 4);
                q5_words high = meta[0] | (meta[1] << 8);
                for (unsigned j = 0; j < m; ++j) acc[j] = Q6_V_vzero();
                for (unsigned g = 0; g < 8; ++g) {
                    for (unsigned v = 0; v < 4; ++v) {
                        HVX_Vector bytes = qx_int_lanes(block + 32*(8+16*g+4*v));
                        /* The low nibbles hold depths 0 to 15 of the group. The high nibbles hold 16 to 31. */
                        codes[2*v] = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(bytes, nibble), table, 0);
                        codes[2*v+1] = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(bytes, 4), nibble), table, 0);
                    }
                    /* The signed multiplier is in the low halfword of each word. */
                    q5_words multiplier = (((meta[2+g/2] >> (4*(g%2))) & 15u) | (((high >> (2*g)) & 3u) << 4)) - 32u;
                    dense_int_group(1, codes, iq4_words, (HVX_Vector)multiplier, rows, m, 8*b + g, acc);
                }
#pragma clang loop unroll(full)
                for (unsigned j = 0; j < m; ++j)
                    total[j] = Q6_Vsf_vadd_VsfVsf(total[j], Q6_Vsf_vmpy_VsfVsf(
                        Q6_Vsf_vmpy_VsfVsf(d, Q6_Vsf_equals_Vw(acc[j])), qx_int_splat(rows[j].scale[b])));
            }
        }
        for (unsigned j = 0; j < m; ++j) memcpy(out + j*stride + first, &total[j], sizeof(total[j]));
    }
}

/* A constant type and row count let the compiler keep the accumulators in registers. */
static inline void dense_int_matmul(unsigned type, unsigned n, unsigned k, const uint8_t *block,
                                    const qx_int_row *rows, unsigned m, float *out, size_t stride) {
#define DENSE_Q8(M) dense_int_matmul_rows(8, n, k, block, rows, M, out, stride)
#define DENSE_IQ4(M) dense_int_matmul_rows(23, n, k, block, rows, M, out, stride)
    if (type == 8) QX_INT_ROWS(m, DENSE_Q8, rows, 1, out, stride);
    else QX_INT_ROWS(m, DENSE_IQ4, rows, 1, out, stride);
#undef DENSE_Q8
#undef DENSE_IQ4
}
#endif
#endif
