#ifndef QX_Q5_HEAD_INT_H
#define QX_Q5_HEAD_INT_H
#include "k_tile_int.h"
#include "qx_q5_head.h"

#if defined(__HVX__)
#include "q5_head_tile.h"

/* rows is a multiple of 32. Input row j (m is 1 to QX_INT_MAX_ROWS) writes logits[j*stride] to logits[j*stride+rows-1].
   Each code vector is decoded once and multiplied by one activation word of each row.
   The low plane of groups 2t and 2t+1 loads twice, so that one group of codes stays in registers. */
static inline __attribute__((always_inline)) void q5_int_window_rows(int aligned, const uint8_t *tile, unsigned rows,
                                 const qx_int_row *in, unsigned m, float *logits, size_t stride) {
    const HVX_Vector low_mask = Q6_V_vsplat_R(0x0f0f0f0f), high_mask = Q6_V_vsplat_R(0x10101010);
    const size_t panel_bytes = 32*QX_Q5_HEAD_ROW_BYTES;
    for (unsigned first = 0; first < rows; first += 32) {
        /* The first panel of each worker asks for itself too: the head kernel went from 19.8 to 21.2 GB/s on the phone. */
        if (first+32 < rows) qx_int_fetch(tile + (first ? panel_bytes : 0), (first ? 1 : 2)*panel_bytes);
        HVX_Vector total[QX_INT_MAX_ROWS], acc[QX_INT_MAX_ROWS], low[QX_INT_MAX_ROWS];
        for (unsigned j = 0; j < m; ++j) total[j] = Q6_V_vzero();
        for (unsigned block = 0; block < QX_Q5_HEAD_K/256; ++block, tile += 32*QX_Q5_HEAD_BLOCK_BYTES) {
            q5_tile_params p;
            q5_load_params(tile, &p);
            /* Plane order: code vectors 2t and 2t+1 hold the even and odd depths of values 8t to 8t+7. */
            HVX_Vector high[8];
            for (unsigned t = 0; t < 4; ++t) qx_int_plane_pair(tile + 32*(16+8*t), aligned, high + 2*t);
            for (unsigned j = 0; j < m; ++j) acc[j] = low[j] = Q6_V_vzero();
#pragma clang loop unroll(full)
            for (unsigned g = 0; g < 8; ++g) {
                HVX_Vector codes[8], lows[8];
#pragma clang loop unroll(full)
                for (unsigned t = 0; t < 4; ++t) qx_int_plane_pair(tile + 32*(48+32*(g/2)+8*t), aligned, lows + 2*t);
#pragma clang loop unroll(full)
                for (unsigned v = 0; v < 8; ++v) {
                    HVX_Vector low_bits = lows[v];
                    if (g&1) low_bits = Q6_Vuw_vlsr_VuwR(low_bits, 4);
                    /* Bit g of the high plane becomes bit 4 of the same byte. */
                    HVX_Vector bit = g < 4 ? Q6_Vw_vasl_VwR(high[v], 4-g) : Q6_Vuw_vlsr_VuwR(high[v], g-4);
                    codes[v] = Q6_V_vor_VV(Q6_V_vand_VV(low_bits, low_mask), Q6_V_vand_VV(bit, high_mask));
                }
                q5_words scale = g < 4 ? p.scales[g] & 63u : (p.scales[g+4] & 15u) | ((p.scales[g-4] >> 6) << 4);
                q5_words minimum = g < 4 ? p.scales[g+4] & 63u : (p.scales[g+4] >> 4) | ((p.scales[g] >> 6) << 4);
                /* int32 bound for one block: 31*127*32 * 63 * QX_INT_UNIT * 8 < 2^29. */
                k_tile_group(0, 1, codes, (HVX_Vector)scale, (HVX_Vector)scale, (HVX_Vector)minimum, in, m, 8*block + g, acc, low);
            }
            k_tile_block(p.d, p.dmin, in, m, block, acc, low, total);
        }
        for (unsigned j = 0; j < m; ++j) memcpy(logits + j*stride + first, &total[j], sizeof(total[j]));
    }
}

/* A constant row count lets the compiler keep the accumulators in registers. */
static inline void q5_int_window(const uint8_t *tile, unsigned rows, const qx_int_row *in, unsigned m,
                                 float *logits, size_t stride) {
    /* The pack aligns each 32-row tile to 128 bytes. */
    int aligned = !((uintptr_t)tile & 127);
#define Q5_INT_ROWS(M) (aligned ? q5_int_window_rows(1, tile, rows, in, M, logits, stride) \
                                : q5_int_window_rows(0, tile, rows, in, M, logits, stride))
    QX_INT_ROWS(m, Q5_INT_ROWS);
#undef Q5_INT_ROWS
}
#endif
#endif
