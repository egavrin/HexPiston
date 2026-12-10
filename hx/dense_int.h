#ifndef QX_DENSE_INT_H
#define QX_DENSE_INT_H
#include "int_row.h"
#include "qx_dense_layout.h"

#if defined(__HVX__)
#include "q5_head_tile.h"

/* Planes 0 and 1 hold the low and high bytes of one binary16 scale for each channel. */
static inline HVX_Vector dense_int_scale(const uint8_t *block) {
    HVX_Vector bytes = q5_load(block);
    HVX_Vector halves = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(bytes, 32), bytes, -1));
    return Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(halves)));
}

static inline HVX_Vector dense_int_sum(HVX_Vector total, HVX_Vector factor, HVX_Vector dot, HVX_Vector fine,
                                       const qx_int_row *row, unsigned group) {
    HVX_Vector sum = Q6_Vsf_vadd_VsfVsf(
        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot), qx_int_splat(row->scale[0][group])),
        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(fine), qx_int_splat(row->scale[1][group])));
    return Q6_Vsf_vadd_VsfVsf(total, Q6_Vsf_vmpy_VsfVsf(factor, sum));
}

/* Project m rows (1 to 3) through versioned Q8_0 (type 8) or IQ4_XS (type 23) planes. n is a multiple of 32.
   Row j writes out[j*stride] to out[j*stride+n-1]. The output is not bit-equal to the HMX path. */
static inline __attribute__((always_inline)) void dense_int_matmul_rows(unsigned type, unsigned n, unsigned k, const uint8_t *block,
                                    const qx_int_row *rows, unsigned m, float *out, size_t stride) {
    enum { MAX_ROWS = 3 };
    static const int8_t iq4_values[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    /* Selector zero reads the even bytes of the table vector. */
    int8_t entries[128] __attribute__((aligned(128))) = {0};
    for (unsigned i = 0; i < 16; ++i) entries[2*i] = iq4_values[i];
    const HVX_Vector table = *(const HVX_Vector *)entries, nibble = Q6_V_vsplat_R(0x0f0f0f0f);
    const size_t panel_bytes = type == 8 ? (size_t)k*34 : (size_t)k/8*136;
    for (unsigned first = 0; first < n; first += 32) {
        if (first+32 < n) qx_int_fetch(block + panel_bytes, panel_bytes);
        HVX_Vector total[MAX_ROWS], dot[MAX_ROWS], fine[MAX_ROWS];
        for (unsigned j = 0; j < m; ++j) total[j] = Q6_V_vzero();
        if (type == 8) {
            for (unsigned group = 0; group < k/32; ++group, block += 32*34) {
                for (unsigned j = 0; j < m; ++j) dot[j] = fine[j] = Q6_V_vzero();
                for (unsigned v = 0; v < 8; ++v) {
                    HVX_Vector codes = qx_int_lanes(block + 32*(2+4*v));
                    for (unsigned j = 0; j < m; ++j) {
                        dot[j] = Q6_Vw_vrmpyacc_VwVbVb(dot[j], codes, Q6_V_vsplat_R(rows[j].q[0][8*group+v]));
                        fine[j] = Q6_Vw_vrmpyacc_VwVbVb(fine[j], codes, Q6_V_vsplat_R(rows[j].q[1][8*group+v]));
                    }
                }
                HVX_Vector d = dense_int_scale(block);
                for (unsigned j = 0; j < m; ++j) total[j] = dense_int_sum(total[j], d, dot[j], fine[j], rows+j, group);
            }
        } else {
            for (unsigned base = 0; base < k/32; base += 8, block += 32*136) {
                HVX_Vector d = dense_int_scale(block);
                q5_words meta[8];
                q5_widen(q5_load(block + 32*2), meta);
                q5_widen(q5_load(block + 32*6), meta + 4);
                q5_words high = meta[0] | (meta[1] << 8);
                for (unsigned g = 0; g < 8; ++g) {
                    unsigned group = base + g;
                    for (unsigned j = 0; j < m; ++j) dot[j] = fine[j] = Q6_V_vzero();
                    for (unsigned v = 0; v < 4; ++v) {
                        HVX_Vector bytes = qx_int_lanes(block + 32*(8+16*g+4*v));
                        /* The low nibbles hold depths 0 to 15 of the group. The high nibbles hold 16 to 31. */
                        HVX_Vector low = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(bytes, nibble), table, 0);
                        HVX_Vector top = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(bytes, 4), nibble), table, 0);
                        for (unsigned j = 0; j < m; ++j) {
                            const qx_int_row *row = rows + j;
                            dot[j] = Q6_Vw_vrmpyacc_VwVbVb(dot[j], low, Q6_V_vsplat_R(row->q[0][8*group+v]));
                            dot[j] = Q6_Vw_vrmpyacc_VwVbVb(dot[j], top, Q6_V_vsplat_R(row->q[0][8*group+4+v]));
                            fine[j] = Q6_Vw_vrmpyacc_VwVbVb(fine[j], low, Q6_V_vsplat_R(row->q[1][8*group+v]));
                            fine[j] = Q6_Vw_vrmpyacc_VwVbVb(fine[j], top, Q6_V_vsplat_R(row->q[1][8*group+4+v]));
                        }
                    }
                    q5_words multiplier = (((meta[2+g/2] >> (4*(g%2))) & 15u) | (((high >> (2*g)) & 3u) << 4)) - 32u;
                    HVX_Vector factor = Q6_Vsf_vmpy_VsfVsf(d, Q6_Vsf_equals_Vw((HVX_Vector)multiplier));
                    for (unsigned j = 0; j < m; ++j) total[j] = dense_int_sum(total[j], factor, dot[j], fine[j], rows+j, group);
                }
            }
        }
        for (unsigned j = 0; j < m; ++j) memcpy(out + j*stride + first, &total[j], sizeof(total[j]));
    }
}

/* A constant type and row count let the compiler keep the accumulators in registers. */
static inline void dense_int_matmul(unsigned type, unsigned n, unsigned k, const uint8_t *block,
                                    const qx_int_row *rows, unsigned m, float *out, size_t stride) {
    if (type == 8) {
        if (m == 1) dense_int_matmul_rows(8, n, k, block, rows, 1, out, stride);
        else if (m == 2) dense_int_matmul_rows(8, n, k, block, rows, 2, out, stride);
        else dense_int_matmul_rows(8, n, k, block, rows, 3, out, stride);
    } else {
        if (m == 1) dense_int_matmul_rows(23, n, k, block, rows, 1, out, stride);
        else if (m == 2) dense_int_matmul_rows(23, n, k, block, rows, 2, out, stride);
        else dense_int_matmul_rows(23, n, k, block, rows, 3, out, stride);
    }
}
#endif
#endif
