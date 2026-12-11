#ifndef QX_K_TILE_INT_H
#define QX_K_TILE_INT_H
#include "int_row.h"
#include "qx_k_panel.h"

#if defined(__HVX__)
/* d (low) and dmin (high) of the 32 rows of a tile as float lanes. */
static inline HVX_VectorPair k_tile_scales(const uint8_t *tile) {
    return Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(qx_int_load(tile)));
}

static inline HVX_Vector k_tile_field(HVX_Vector words, unsigned shift, unsigned mask) {
    return Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(words, shift), Q6_V_vsplat_R(mask));
}

/* Multiply eight code vectors of 32-value group G by both 8-bit passes of each row.
   Q2_K (half) gives each 16-value half its own integer scale before the float scales. */
static inline __attribute__((always_inline)) void k_tile_group(
        int q2, const HVX_Vector *codes, HVX_Vector scale0, HVX_Vector scale1, HVX_Vector factor,
        HVX_Vector offset0, HVX_Vector offset1, const qx_int_row *rows, unsigned m, unsigned G, HVX_Vector *total) {
#pragma clang loop unroll(full)
    for (unsigned j = 0; j < m; ++j) {
        const qx_int_row *row = rows + j;
        const int32_t *q0 = row->q[0] + 8*G, *q1 = row->q[1] + 8*G;
        HVX_Vector dot, fine;
        if (q2) {
            HVX_Vector a0 = Q6_V_vzero(), a1 = a0, b0 = a0, b1 = a0;
#pragma clang loop unroll(full)
            for (unsigned v = 0; v < 4; ++v) {
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, codes[v], q0[v]);
                a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, codes[v], q1[v]);
                b0 = Q6_Vw_vrmpyacc_VwVubRb(b0, codes[4+v], q0[4+v]);
                b1 = Q6_Vw_vrmpyacc_VwVubRb(b1, codes[4+v], q1[4+v]);
            }
            dot = Q6_Vw_vmpyieacc_VwVwVuh(Q6_Vw_vmpyie_VwVuh(a0, scale0), b0, scale1);
            fine = Q6_Vw_vmpyieacc_VwVwVuh(Q6_Vw_vmpyie_VwVuh(a1, scale0), b1, scale1);
        } else {
            dot = Q6_V_vzero(); fine = dot;
#pragma clang loop unroll(full)
            for (unsigned v = 0; v < 8; ++v) {
                dot = Q6_Vw_vrmpyacc_VwVubRb(dot, codes[v], q0[v]);
                fine = Q6_Vw_vrmpyacc_VwVubRb(fine, codes[v], q1[v]);
            }
        }
        HVX_Vector sum = Q6_Vsf_vadd_VsfVsf(
            Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot), qx_int_splat(row->scale[0][G])),
            Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(fine), qx_int_splat(row->scale[1][G])));
        HVX_Vector minimum = q2 ? Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(offset0, qx_int_splat(row->half_sum[2*G])),
                                                     Q6_Vsf_vmpy_VsfVsf(offset1, qx_int_splat(row->half_sum[2*G+1])))
                                : Q6_Vsf_vmpy_VsfVsf(offset0, qx_int_splat(row->sum[G]));
        total[j] = Q6_Vsf_vadd_VsfVsf(total[j], Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(factor, sum), minimum));
    }
}

/* Project m rows (1 to QX_INT_MAX_ROWS) through n tiled rows (a multiple of 32) of Q2_K (base 10) or Q4_K (base 12).
   Row j writes out[j*stride] to out[j*stride+n-1]. Each code vector is decoded once for all rows. */
static inline __attribute__((always_inline)) void k_tile_matmul_rows(unsigned base, unsigned n, unsigned k, const uint8_t *tile,
                                const qx_int_row *rows, unsigned m, float *out, size_t stride) {
    const int q2 = base == 10;
    const size_t tile_bytes = q2 ? QX_Q2_K_TILE_BYTES : QX_Q4_K_TILE_BYTES, panel_bytes = k/256*tile_bytes;
    const HVX_Vector two_bits = Q6_V_vsplat_R(0x03030303), nibble = Q6_V_vsplat_R(0x0f0f0f0f);
    for (unsigned first = 0; first < n; first += 32) {
        if (first+32 < n) qx_int_fetch(tile + panel_bytes, panel_bytes);
        HVX_Vector total[QX_INT_MAX_ROWS], codes[8];
        for (unsigned j = 0; j < m; ++j) total[j] = Q6_V_vzero();
        for (unsigned b = 0; b < k/256; ++b, tile += tile_bytes) {
            HVX_VectorPair dd = k_tile_scales(tile);
            HVX_Vector d = Q6_V_lo_W(dd), dmin = Q6_V_hi_W(dd);
            if (q2) {
                const uint8_t *scales = tile + QX_Q2_K_TILE_SCALES, *code = tile + QX_Q2_K_TILE_CODES;
#pragma clang loop unroll(full)
                for (unsigned g = 0; g < 8; ++g) {
                    HVX_Vector fields = qx_int_load(scales + 128*(g/2));
                    unsigned at = 16*(g%2);
                    HVX_Vector scale0 = k_tile_field(fields, at, 15), scale1 = k_tile_field(fields, at+8, 15);
                    HVX_Vector offset0 = Q6_Vsf_vmpy_VsfVsf(dmin, Q6_Vsf_equals_Vw(k_tile_field(fields, at+4, 15)));
                    HVX_Vector offset1 = Q6_Vsf_vmpy_VsfVsf(dmin, Q6_Vsf_equals_Vw(k_tile_field(fields, at+12, 15)));
                    for (unsigned v = 0; v < 8; ++v) {
                        HVX_Vector bytes = qx_int_load(code + 128*(8*(g/4)+v));
                        codes[v] = Q6_V_vand_VV(g%4 ? Q6_Vuw_vlsr_VuwR(bytes, 2*(g%4)) : bytes, two_bits);
                    }
                    k_tile_group(1, codes, scale0, scale1, d, offset0, offset1, rows, m, 8*b+g, total);
                }
            } else {
                const uint8_t *scales = tile + QX_Q4_K_TILE_SCALES, *code = tile + QX_Q4_K_TILE_CODES;
                HVX_Vector w0 = qx_int_load(scales), w1 = qx_int_load(scales + 128), w2 = qx_int_load(scales + 256);
                const HVX_Vector six = Q6_V_vsplat_R(0x3f3f3f3f), top = Q6_V_vsplat_R(0x30303030);
                /* Bytes 0 to 3 of each word: scales 0 to 3, scales 4 to 7, minimums 0 to 3, minimums 4 to 7. */
                HVX_Vector fields[4] = {
                    Q6_V_vand_VV(w0, six),
                    Q6_V_vor_VV(Q6_V_vand_VV(w2, nibble), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w0, 2), top)),
                    Q6_V_vand_VV(w1, six),
                    Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 4), nibble), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 2), top))};
#pragma clang loop unroll(full)
                for (unsigned g = 0; g < 8; ++g) {
                    unsigned at = 8*(g%4);
                    HVX_Vector factor = Q6_Vsf_vmpy_VsfVsf(d, Q6_Vsf_equals_Vw(k_tile_field(fields[g/4], at, 255)));
                    HVX_Vector offset = Q6_Vsf_vmpy_VsfVsf(dmin, Q6_Vsf_equals_Vw(k_tile_field(fields[2+g/4], at, 255)));
                    for (unsigned v = 0; v < 8; ++v) {
                        HVX_Vector bytes = qx_int_load(code + 128*(8*(g/2)+v));
                        codes[v] = Q6_V_vand_VV(g%2 ? Q6_Vuw_vlsr_VuwR(bytes, 4) : bytes, nibble);
                    }
                    k_tile_group(0, codes, offset, offset, factor, offset, offset, rows, m, 8*b+g, total);
                }
            }
        }
        for (unsigned j = 0; j < m; ++j) memcpy(out + j*stride + first, &total[j], sizeof(total[j]));
    }
}

/* A constant type and row count let the compiler keep the accumulators in registers. */
static inline void k_tile_matmul(unsigned base, unsigned n, unsigned k, const uint8_t *tile,
                                 const qx_int_row *rows, unsigned m, float *out, size_t stride) {
#define K_TILE_Q2(M) k_tile_matmul_rows(10, n, k, tile, rows, M, out, stride)
#define K_TILE_Q4(M) k_tile_matmul_rows(12, n, k, tile, rows, M, out, stride)
    if (base == 10) QX_INT_ROWS(m, K_TILE_Q2);
    else QX_INT_ROWS(m, K_TILE_Q4);
#undef K_TILE_Q2
#undef K_TILE_Q4
}
#endif
#endif
