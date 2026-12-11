#ifndef QX_DENSE_INT_H
#define QX_DENSE_INT_H
#include "int_row.h"
#include "qx_dense_layout.h"

/* The rows of a final Q8_0 panel of fewer than 32 rows, in float. Its planes have one byte for each of its rows. */
static inline void dense_int_tail(unsigned rows,unsigned k,const uint8_t *panel,const uint16_t *input,unsigned m,float *out,unsigned stride) {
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
#include "q5_head_tile.h"

/* Planes 0 and 1 hold the low and high bytes of one binary16 scale for each channel. */
static inline HVX_Vector dense_int_scale(const uint8_t *block) {
    HVX_Vector bytes = q5_load(block);
    HVX_Vector halves = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(bytes, 32), bytes, -1));
    return Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(halves)));
}

/* Codes hold signed weights plus 128. Remove the 128 times the activation sum before the scales. */
static inline HVX_Vector dense_int_sum(HVX_Vector total, HVX_Vector factor, HVX_Vector dot, HVX_Vector fine,
                                       const qx_int_row *row, unsigned group) {
    dot = Q6_Vw_vsub_VwVw(dot, Q6_V_vsplat_R(row->bias[0][group]));
    fine = Q6_Vw_vsub_VwVw(fine, Q6_V_vsplat_R(row->bias[1][group]));
    HVX_Vector sum = Q6_Vsf_vadd_VsfVsf(
        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot), qx_int_splat(row->scale[0][group])),
        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(fine), qx_int_splat(row->scale[1][group])));
    return Q6_Vsf_vadd_VsfVsf(total, Q6_Vsf_vmpy_VsfVsf(factor, sum));
}

/* Multiply eight code vectors of one group by the activation words of each row. */
static inline __attribute__((always_inline)) void dense_int_group(const HVX_Vector *codes, const unsigned *word,
                                                                  HVX_Vector factor, const qx_int_row *rows, unsigned m,
                                                                  unsigned group, HVX_Vector *total) {
#pragma clang loop unroll(full)
    for (unsigned j = 0; j < m; ++j) {
        HVX_Vector dot = Q6_V_vzero(), fine = Q6_V_vzero();
#pragma clang loop unroll(full)
        for (unsigned v = 0; v < 8; ++v) {
            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, codes[v], rows[j].q[0][8*group+word[v]]);
            fine = Q6_Vw_vrmpyacc_VwVubRb(fine, codes[v], rows[j].q[1][8*group+word[v]]);
        }
        total[j] = dense_int_sum(total[j], factor, dot, fine, rows+j, group);
    }
}

/* Project m rows (1 to QX_INT_MAX_ROWS) through versioned Q8_0 (type 8) or IQ4_XS (type 23) planes. n is a multiple of 32.
   Row j writes out[j*stride] to out[j*stride+n-1]. The output is not bit-equal to the HMX path.
   Each code vector is decoded once, as unsigned bytes, and multiplied by one activation word of each row. */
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
        HVX_Vector total[QX_INT_MAX_ROWS], codes[8];
        for (unsigned j = 0; j < m; ++j) total[j] = Q6_V_vzero();
        if (type == 8) {
            for (unsigned group = 0; group < k/32; ++group, block += 32*34) {
                for (unsigned v = 0; v < 8; ++v) codes[v] = Q6_V_vxor_VV(qx_int_lanes(block + 32*(2+4*v)), sign);
                dense_int_group(codes, q8_words, dense_int_scale(block), rows, m, group, total);
            }
        } else {
            for (unsigned base = 0; base < k/32; base += 8, block += 32*136) {
                HVX_Vector d = dense_int_scale(block);
                q5_words meta[8];
                q5_widen(q5_load(block + 32*2), meta);
                q5_widen(q5_load(block + 32*6), meta + 4);
                q5_words high = meta[0] | (meta[1] << 8);
                for (unsigned g = 0; g < 8; ++g) {
                    for (unsigned v = 0; v < 4; ++v) {
                        HVX_Vector bytes = qx_int_lanes(block + 32*(8+16*g+4*v));
                        /* The low nibbles hold depths 0 to 15 of the group. The high nibbles hold 16 to 31. */
                        codes[2*v] = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(bytes, nibble), table, 0);
                        codes[2*v+1] = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(bytes, 4), nibble), table, 0);
                    }
                    q5_words multiplier = (((meta[2+g/2] >> (4*(g%2))) & 15u) | (((high >> (2*g)) & 3u) << 4)) - 32u;
                    HVX_Vector factor = Q6_Vsf_vmpy_VsfVsf(d, Q6_Vsf_equals_Vw((HVX_Vector)multiplier));
                    dense_int_group(codes, iq4_words, factor, rows, m, base + g, total);
                }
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
    if (type == 8) QX_INT_ROWS(m, DENSE_Q8);
    else QX_INT_ROWS(m, DENSE_IQ4);
#undef DENSE_Q8
#undef DENSE_IQ4
}
#endif
#endif
