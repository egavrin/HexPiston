#ifndef QX_Q5_HEAD_INT_H
#define QX_Q5_HEAD_INT_H
#include "int_row.h"
#include "qx_q5_head.h"

#if defined(__HVX__)
#include "q5_head_tile.h"

/* rows is a multiple of 32. Input row j (m is 1 to 3) writes logits[j*stride] to logits[j*stride+rows-1]. */
static inline __attribute__((always_inline)) void q5_int_window_rows(const uint8_t *tile, unsigned rows, const qx_int_row *in, unsigned m,
                                 float *logits, size_t stride) {
    enum { MAX_ROWS = 3 };
    const HVX_Vector low_mask = Q6_V_vsplat_R(0x0f0f0f0f), high_mask = Q6_V_vsplat_R(0x10101010);
    const size_t panel_bytes = 32*QX_Q5_HEAD_ROW_BYTES;
    for (unsigned first = 0; first < rows; first += 32) {
        if (first+32 < rows) qx_int_fetch(tile + panel_bytes, panel_bytes);
        HVX_Vector total[MAX_ROWS];
        for (unsigned j = 0; j < m; ++j) total[j] = Q6_V_vzero();
        for (unsigned block = 0; block < QX_Q5_HEAD_K/256; ++block, tile += 32*QX_Q5_HEAD_BLOCK_BYTES) {
            q5_tile_params p;
            q5_load_params(tile, &p);
            HVX_Vector high[8];
            for (unsigned v = 0; v < 8; ++v) high[v] = qx_int_lanes(tile + 32*(16+4*v));
            for (unsigned g = 0; g < 8; ++g) {
                unsigned group = 8*block + g;
                HVX_Vector dot[MAX_ROWS], fine[MAX_ROWS];
                for (unsigned j = 0; j < m; ++j) dot[j] = fine[j] = Q6_V_vzero();
                for (unsigned v = 0; v < 8; ++v) {
                    HVX_Vector low = qx_int_lanes(tile + 32*(48+32*(g/2)+4*v));
                    if (g&1) low = Q6_Vuw_vlsr_VuwR(low, 4);
                    /* Bit g of the high plane becomes bit 4 of the same byte. */
                    HVX_Vector bit = g < 4 ? Q6_Vw_vasl_VwR(high[v], 4-g) : Q6_Vuw_vlsr_VuwR(high[v], g-4);
                    HVX_Vector codes = Q6_V_vor_VV(Q6_V_vand_VV(low, low_mask), Q6_V_vand_VV(bit, high_mask));
                    for (unsigned j = 0; j < m; ++j) {
                        dot[j] = Q6_Vw_vrmpyacc_VwVubVb(dot[j], codes, Q6_V_vsplat_R(in[j].q[0][8*group+v]));
                        fine[j] = Q6_Vw_vrmpyacc_VwVubVb(fine[j], codes, Q6_V_vsplat_R(in[j].q[1][8*group+v]));
                    }
                }
                q5_words scale = g < 4 ? p.scales[g] & 63u : (p.scales[g+4] & 15u) | ((p.scales[g-4] >> 6) << 4);
                q5_words minimum = g < 4 ? p.scales[g+4] & 63u : (p.scales[g+4] >> 4) | ((p.scales[g] >> 6) << 4);
                HVX_Vector factor = Q6_Vsf_vmpy_VsfVsf(p.d, Q6_Vsf_equals_Vw((HVX_Vector)scale));
                HVX_Vector offset = Q6_Vsf_vmpy_VsfVsf(p.dmin, Q6_Vsf_equals_Vw((HVX_Vector)minimum));
                for (unsigned j = 0; j < m; ++j) {
                    const qx_int_row *row = in + j;
                    HVX_Vector sum = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot[j]), qx_int_splat(row->scale[0][group])),
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(fine[j]), qx_int_splat(row->scale[1][group])));
                    HVX_Vector product = Q6_Vsf_vmpy_VsfVsf(factor, sum);
                    total[j] = Q6_Vsf_vadd_VsfVsf(total[j], Q6_Vsf_vsub_VsfVsf(
                        product, Q6_Vsf_vmpy_VsfVsf(offset, qx_int_splat(row->sum[group]))));
                }
            }
        }
        for (unsigned j = 0; j < m; ++j) memcpy(logits + j*stride + first, &total[j], sizeof(total[j]));
    }
}

/* A constant row count lets the compiler keep the accumulators in registers. */
static inline void q5_int_window(const uint8_t *tile, unsigned rows, const qx_int_row *in, unsigned m,
                                 float *logits, size_t stride) {
    if (m == 1) q5_int_window_rows(tile, rows, in, 1, logits, stride);
    else if (m == 2) q5_int_window_rows(tile, rows, in, 2, logits, stride);
    else q5_int_window_rows(tile, rows, in, 3, logits, stride);
}
#endif
#endif
