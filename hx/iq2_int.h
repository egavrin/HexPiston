#ifndef QX_IQ2_INT_H
#define QX_IQ2_INT_H
#include "int_row.h"

/* One activation row in natural order. Lane w of vector v carries the pass scales of group 4v+w/8. */
typedef struct {
    int8_t q[QX_INT_ROW_K/128][2][128];
    float scale[QX_INT_ROW_K/128][2][32];
} __attribute__((aligned(128))) qx_iq2_int_row;

static inline void qx_iq2_int_prepare(const qx_int_row *row, unsigned k, qx_iq2_int_row *out) {
    for (unsigned v = 0; v < k/128; ++v) {
        for (unsigned pass = 0; pass < 2; ++pass) {
            memcpy(out->q[v][pass], row->q[pass] + 32*v, 128);
            for (unsigned w = 0; w < 32; ++w) out->scale[v][pass][w] = row->scale[pass][4*v + w/8];
        }
    }
}

#if defined(__HVX__)
#include <hexagon_protos.h>

/* The includer supplies qz_grid_iq2_xxs and qz_grid_iq2_s, because decode.inc already defines them in compact.cpp. */
static inline uint64_t qx_iq2_int_signed(uint64_t grid, unsigned signs) {
    return (uint64_t)Q6_P_vmux_pPP(Q6_p_equals_R(signs), Q6_P_vsubub_PP(0, (long long)grid), (long long)grid);
}

/* Project m rows through n raw GGUF rows of IQ2_XXS (type 16) or IQ2_S (type 22).
   Row j writes out[j*stride] to out[j*stride+n-1]. The output is not bit-equal to the HMX path. */
static inline __attribute__((always_inline)) void iq2_int_matmul_rows(unsigned type, unsigned n, unsigned k,
        const uint8_t *raw, const qx_iq2_int_row *rows, unsigned m, float *out, size_t stride) {
    enum { MAX_ROWS = QX_INT_MAX_ROWS };
    const unsigned block_bytes = type == 22 ? 82 : 66;
    /* Word w of vector h takes scale entry 8h+w/4. A table selector above 31 gives zero. */
    uint8_t select[2][128] __attribute__((aligned(128)));
    uint8_t table[128] __attribute__((aligned(128))) = {0};
    uint64_t codes[32] __attribute__((aligned(128)));
    memset(select, 0xff, sizeof(select));
    for (unsigned w = 0; w < 32; ++w) {
        select[0][4*w] = w/4;
        select[1][4*w] = 8 + w/4;
    }
    for (unsigned r = 0; r < n; ++r) {
        HVX_Vector total[MAX_ROWS];
        for (unsigned j = 0; j < m; ++j) total[j] = Q6_V_vzero();
        for (unsigned b = 0; b < k/256; ++b, raw += block_bytes) {
            uint16_t half;
            memcpy(&half, raw, sizeof(half));
            for (unsigned g = 0; g < 8; ++g) {
                unsigned index[4], signs[4];
                uint32_t w[2];
                uint16_t pair;
                if (type == 22) {
                    unsigned high = raw[66+g], scales = raw[74+g];
                    memcpy(&w[0], raw + 2 + 4*g, 4);
                    memcpy(&w[1], raw + 34 + 4*g, 4);
                    pair = (2*(scales & 15) + 1) | (2*(scales >> 4) + 1) << 8;
                    for (unsigned s = 0; s < 4; ++s) {
                        index[s] = ((w[0] >> 8*s) & 255) | ((high >> 2*s) & 3) << 8;
                        signs[s] = (w[1] >> 8*s) & 255;
                    }
                } else {
                    memcpy(w, raw + 2 + 8*g, sizeof(w));
                    pair = (2*(w[1] >> 28) + 1) * 0x101;
                    for (unsigned s = 0; s < 4; ++s) {
                        index[s] = (w[0] >> 8*s) & 255;
                        signs[s] = (w[1] >> 7*s) & 127;
                        /* Bit 7 makes the count of negative values even. */
                        signs[s] |= (unsigned)__builtin_parity(signs[s]) << 7;
                    }
                }
                memcpy(table + 2*g, &pair, sizeof(pair));
                /* Load all four grid entries before the first store, so that the loads overlap. */
                uint64_t grid[4];
                for (unsigned s = 0; s < 4; ++s) grid[s] = (type == 22 ? qz_grid_iq2_s : qz_grid_iq2_xxs)[index[s]];
                for (unsigned s = 0; s < 4; ++s) codes[4*g+s] = qx_iq2_int_signed(grid[s], signs[s]);
            }
            /* Entry e of the table is byte 2e. The scale of 16 weights is d*(2s+1)/8. */
            HVX_Vector entries = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(qx_int_load(table)));
            HVX_Vector d = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vsplat_R(half))), qx_int_splat(0.125f));
            HVX_Vector factor[2], weights[2];
            for (unsigned h = 0; h < 2; ++h) {
                factor[h] = Q6_Vsf_vmpy_VsfVsf(d, Q6_Vsf_equals_Vw(Q6_Vb_vlut32_VbVbI(qx_int_load(select[h]), entries, 0)));
                weights[h] = qx_int_load(codes + 16*h);
            }
#pragma clang loop unroll(full)
            for (unsigned j = 0; j < m; ++j) {
                const qx_iq2_int_row *row = rows+j;
                HVX_Vector sum = total[j];
                for (unsigned h = 0; h < 2; ++h) {
                    unsigned v = 2*b + h;
                    HVX_Vector dot = Q6_Vw_vrmpy_VbVb(weights[h], *(const HVX_Vector *)row->q[v][0]);
                    HVX_Vector fine = Q6_Vw_vrmpy_VbVb(weights[h], *(const HVX_Vector *)row->q[v][1]);
                    HVX_Vector value = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot), *(const HVX_Vector *)row->scale[v][0]),
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(fine), *(const HVX_Vector *)row->scale[v][1]));
                    sum = Q6_Vsf_vadd_VsfVsf(sum, Q6_Vsf_vmpy_VsfVsf(factor[h], value));
                }
                total[j] = sum;
            }
        }
        for (unsigned j = 0; j < m; ++j) {
            HVX_Vector sum = total[j];
            for (unsigned step = 64; step >= 4; step /= 2) sum = Q6_Vsf_vadd_VsfVsf(sum, Q6_V_vror_VR(sum, step));
            int32_t word = Q6_R_vextract_VR(sum, 0);
            memcpy(out + j*stride + r, &word, sizeof(word));
        }
    }
}

/* A constant type and row count let the compiler keep the accumulators in registers. */
static inline void iq2_int_matmul(unsigned type, unsigned n, unsigned k, const uint8_t *raw,
                                  const qx_iq2_int_row *rows, unsigned m, float *out, size_t stride) {
#define IQ2_XXS(M) iq2_int_matmul_rows(16, n, k, raw, rows, M, out, stride)
#define IQ2_S(M) iq2_int_matmul_rows(22, n, k, raw, rows, M, out, stride)
    if (type == 16) QX_INT_ROWS(m, IQ2_XXS);
    else QX_INT_ROWS(m, IQ2_S);
#undef IQ2_XXS
#undef IQ2_S
}
#endif
#endif
