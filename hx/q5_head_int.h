#ifndef QX_Q5_HEAD_INT_H
#define QX_Q5_HEAD_INT_H
#include "int_row.h"
#include "qx_q5_head.h"

#if defined(__HVX__)
#include "q5_head_tile.h"

/* rows is a multiple of 32. logits receives one value for each row. */
static inline void q5_int_window(const uint8_t *tile, unsigned rows, const qx_int_row *row, float *logits) {
    const HVX_Vector low_mask = Q6_V_vsplat_R(0x0f0f0f0f), high_mask = Q6_V_vsplat_R(0x10101010);
    for (unsigned first = 0; first < rows; first += 32) {
        HVX_Vector total = Q6_V_vzero();
        for (unsigned block = 0; block < QX_Q5_HEAD_K/256; ++block, tile += 32*QX_Q5_HEAD_BLOCK_BYTES) {
            q5_tile_params p;
            q5_load_params(tile, &p);
            HVX_Vector high[8];
            for (unsigned v = 0; v < 8; ++v) high[v] = qx_int_lanes(tile + 32*(16+4*v));
            for (unsigned g = 0; g < 8; ++g) {
                unsigned group = 8*block + g;
                HVX_Vector dot = Q6_V_vzero(), fine = Q6_V_vzero();
                for (unsigned v = 0; v < 8; ++v) {
                    HVX_Vector low = qx_int_lanes(tile + 32*(48+32*(g/2)+4*v));
                    if (g&1) low = Q6_Vuw_vlsr_VuwR(low, 4);
                    /* Bit g of the high plane becomes bit 4 of the same byte. */
                    HVX_Vector bit = g < 4 ? Q6_Vw_vasl_VwR(high[v], 4-g) : Q6_Vuw_vlsr_VuwR(high[v], g-4);
                    HVX_Vector codes = Q6_V_vor_VV(Q6_V_vand_VV(low, low_mask), Q6_V_vand_VV(bit, high_mask));
                    dot = Q6_Vw_vrmpyacc_VwVubVb(dot, codes, Q6_V_vsplat_R(row->q[0][8*group+v]));
                    fine = Q6_Vw_vrmpyacc_VwVubVb(fine, codes, Q6_V_vsplat_R(row->q[1][8*group+v]));
                }
                q5_words scale = g < 4 ? p.scales[g] & 63u : (p.scales[g+4] & 15u) | ((p.scales[g-4] >> 6) << 4);
                q5_words minimum = g < 4 ? p.scales[g+4] & 63u : (p.scales[g+4] >> 4) | ((p.scales[g] >> 6) << 4);
                HVX_Vector factor = Q6_Vsf_vmpy_VsfVsf(p.d, Q6_Vsf_equals_Vw((HVX_Vector)scale));
                HVX_Vector offset = Q6_Vsf_vmpy_VsfVsf(p.dmin, Q6_Vsf_equals_Vw((HVX_Vector)minimum));
                HVX_Vector sum = Q6_Vsf_vadd_VsfVsf(
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot), qx_int_splat(row->scale[0][group])),
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(fine), qx_int_splat(row->scale[1][group])));
                HVX_Vector product = Q6_Vsf_vmpy_VsfVsf(factor, sum);
                total = Q6_Vsf_vadd_VsfVsf(total, Q6_Vsf_vsub_VsfVsf(
                    product, Q6_Vsf_vmpy_VsfVsf(offset, qx_int_splat(row->sum[group]))));
            }
        }
        memcpy(logits + first, &total, sizeof(total));
    }
}
#endif
#endif
