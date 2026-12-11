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

/* Multiply eight code vectors of 32-value group G by the codes of each row, in integers.
   acc gets scale*unit*dot and low gets minimum*unit*sum, both for the 32 tile rows.
   Q2_K (q2) gives each 16-value half its own scale (scale0, scale1). minimum holds its two
   minimums as halfwords. planes reads the codes in plane order (the head). int32 bound for one block of Q4_K:
   15*127*32 * 63 * QX_INT_UNIT * 8 < 2^29. */
static inline __attribute__((always_inline)) void k_tile_group(
        int q2, int planes, const HVX_Vector *codes, HVX_Vector scale0, HVX_Vector scale1, HVX_Vector minimum,
        const qx_int_row *rows, unsigned m, unsigned G, HVX_Vector *acc, HVX_Vector *low) {
#pragma clang loop unroll(full)
    for (unsigned j = 0; j < m; ++j) {
        const qx_int_row *row = rows + j;
        const int32_t *pair = (const int32_t *)__builtin_assume_aligned(q2 ? row->uhalf[G] : row->usum[G], 8);
        HVX_Vector part;
        if (q2) {
            HVX_Vector a = Q6_Vw_vrmpy_VubRb(codes[0], qx_int_word(row, G, 0, planes)), b = Q6_Vw_vrmpy_VubRb(codes[4], qx_int_word(row, G, 4, planes));
#pragma clang loop unroll(full)
            for (unsigned v = 1; v < 4; ++v) {
                a = Q6_Vw_vrmpyacc_VwVubRb(a, codes[v], qx_int_word(row, G, v, planes));
                b = Q6_Vw_vrmpyacc_VwVubRb(b, codes[4+v], qx_int_word(row, G, 4+v, planes));
            }
            part = Q6_Vw_vmpyieacc_VwVwVuh(Q6_Vw_vmpyie_VwVuh(a, scale0), b, scale1);
            low[j] = Q6_Vw_vdmpyacc_VwVhRh_sat(low[j], minimum, pair[1]);
        } else {
            /* Two sums halve the chain of dependent vrmpy for one row. */
            HVX_Vector a = Q6_Vw_vrmpy_VubRb(codes[0], qx_int_word(row, G, 0, planes)), b = Q6_Vw_vrmpy_VubRb(codes[1], qx_int_word(row, G, 1, planes));
#pragma clang loop unroll(full)
            for (unsigned v = 2; v < 8; v += 2) {
                a = Q6_Vw_vrmpyacc_VwVubRb(a, codes[v], qx_int_word(row, G, v, planes));
                b = Q6_Vw_vrmpyacc_VwVubRb(b, codes[v+1], qx_int_word(row, G, v+1, planes));
            }
            part = Q6_Vw_vmpyie_VwVuh(Q6_Vw_vadd_VwVw(a, b), scale0);
            low[j] = Q6_Vw_vmpyiacc_VwVwRh(low[j], minimum, pair[1]);
        }
        acc[j] = Q6_Vw_vmpyiacc_VwVwRb(acc[j], part, pair[0]);
        /* A barrier after each two rows: tiled Q4_K with four rows took 15933 simulator cycles with it, 20274 without. */
        if (j%2 && j+1 < m) __asm__ volatile("" ::: "memory");
    }
}

/* Add d*acc - dmin*low of block b, times the activation scale of the block, to the total of each row. */
static inline __attribute__((always_inline)) void k_tile_block(HVX_Vector d, HVX_Vector dmin, const qx_int_row *rows, unsigned m,
                                                               unsigned b, const HVX_Vector *acc, const HVX_Vector *low, HVX_Vector *total) {
#pragma clang loop unroll(full)
    for (unsigned j = 0; j < m; ++j) {
        HVX_Vector block = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d, Q6_Vsf_equals_Vw(acc[j])),
                                              Q6_Vsf_vmpy_VsfVsf(dmin, Q6_Vsf_equals_Vw(low[j])));
        total[j] = Q6_Vsf_vadd_VsfVsf(total[j], Q6_Vsf_vmpy_VsfVsf(block, qx_int_splat(rows[j].scale[b])));
    }
}

/* Q3_K: the signed scales of the two 16-value halves of group G as halfwords (half 0 low), from the three
   scale vectors (the 12 packed bytes of each row). Scale i takes its low nibble from byte i%8 (high nibble for
   i >= 8) and its top bits from byte 8+i%4, bits 2(i/4). minimum gets -4 times each scale. */
static inline __attribute__((always_inline)) HVX_Vector k_tile_q3_scales(HVX_Vector w0, HVX_Vector w1, HVX_Vector w2,
                                                                         unsigned G, HVX_Vector *minimum) {
    HVX_Vector t = Q6_Vuw_vlsr_VuwR((G/2)%2 ? w1 : w0, 16*(G%2) + 4*(G/4)), u = Q6_Vuw_vlsr_VuwR(w2, 16*(G%2) + 2*(G/2));
    HVX_Vector low = Q6_V_vor_VV(Q6_V_vand_VV(t, Q6_V_vsplat_R(0x0000000f)), Q6_V_vand_VV(Q6_Vw_vasl_VwR(t, 8), Q6_V_vsplat_R(0x000f0000)));
    HVX_Vector high = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vw_vasl_VwR(u, 4), Q6_V_vsplat_R(0x00000030)),
                                  Q6_V_vand_VV(Q6_Vw_vasl_VwR(u, 12), Q6_V_vsplat_R(0x00300000)));
    HVX_Vector stored = Q6_V_vor_VV(low, high);
    *minimum = Q6_Vh_vsub_VhVh(Q6_V_vsplat_R(0x00800080), Q6_Vh_vasl_VhR(stored, 2));
    return Q6_Vh_vsub_VhVh(stored, Q6_V_vsplat_R(0x00200020));
}

/* Q3_K group G for m rows: acc gets unit * (s0*dot0 + s1*dot1 - 4*(s0*sum0 + s1*sum1)) for the 32 tile rows,
   with codes 0 to 7 (code - 4 is the value). int32 bound for one block: 8 groups of
   (2*16*7*127*32 + 2*4*32*16*127) * QX_INT_UNIT < 2^27. */
static inline __attribute__((always_inline)) void k_tile_q3_group(const HVX_Vector *codes, HVX_Vector scale, HVX_Vector minimum,
                                                                  const qx_int_row *rows, unsigned m, unsigned G, HVX_Vector *acc) {
#pragma clang loop unroll(full)
    for (unsigned j = 0; j < m; ++j) {
        const qx_int_row *row = rows + j;
        const int32_t *pair = (const int32_t *)__builtin_assume_aligned(row->uhalf[G], 8);
        HVX_Vector a = Q6_Vw_vrmpy_VubRb(codes[0], qx_int_word(row, G, 0, 0)), b = Q6_Vw_vrmpy_VubRb(codes[4], qx_int_word(row, G, 4, 0));
#pragma clang loop unroll(full)
        for (unsigned v = 1; v < 4; ++v) {
            a = Q6_Vw_vrmpyacc_VwVubRb(a, codes[v], qx_int_word(row, G, v, 0));
            b = Q6_Vw_vrmpyacc_VwVubRb(b, codes[4+v], qx_int_word(row, G, 4+v, 0));
        }
        HVX_Vector part = Q6_Vw_vmpyieacc_VwVwVh(Q6_Vw_vmpyio_VwVh(b, scale), a, scale);
        acc[j] = Q6_Vw_vdmpyacc_VwVhRh_sat(Q6_Vw_vmpyiacc_VwVwRb(acc[j], part, pair[0]), minimum, pair[1]);
        if (j%2 && j+1 < m) __asm__ volatile("" ::: "memory");
    }
}

/* Project m rows (1 to QX_INT_MAX_ROWS) through n tiled rows (a multiple of 32) of Q2_K (base 10), Q3_K (11) or Q4_K (12).
   Row j writes out[j*stride] to out[j*stride+n-1]. Each code vector is decoded once for all rows.
   Each block takes d*acc - dmin*low in float, times the activation scale of the block. */
static inline __attribute__((always_inline)) void k_tile_matmul_rows(unsigned base, int aligned, unsigned n, unsigned k,
                                const uint8_t *tile, const qx_int_row *rows, unsigned m, float *out, size_t stride) {
    const int q2 = base == 10, q3 = base == 11;
    const size_t tile_bytes = q2 ? QX_Q2_K_TILE_BYTES : q3 ? QX_Q3_K_TILE_BYTES : QX_Q4_K_TILE_BYTES;
    const size_t d_bytes = q3 ? k/256*64 : 0, panel_bytes = k/256*tile_bytes + d_bytes;
    const HVX_Vector two_bits = Q6_V_vsplat_R(0x03030303), nibble = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector high = Q6_V_vsplat_R(0x000f0000);
    for (unsigned first = 0; first < n; first += 32) {
        if (first+32 < n) qx_int_fetch(tile + panel_bytes, panel_bytes);
        HVX_Vector total[QX_INT_MAX_ROWS], acc[QX_INT_MAX_ROWS], low[QX_INT_MAX_ROWS], codes[8];
        for (unsigned j = 0; j < m; ++j) total[j] = Q6_V_vzero();
        /* Q3_K: the d values of the panel come first. */
        const uint8_t *d_values = tile;
        tile += d_bytes;
        for (unsigned b = 0; b < k/256; ++b, tile += tile_bytes) {
            for (unsigned j = 0; j < m; ++j) acc[j] = low[j] = Q6_V_vzero();
            /* Rolled loops over the code vectors, each loaded once: the unrolled block spilled vectors at one row.
               The shifts are by register. */
            if (q3) {
                const uint8_t *scales = tile, *low_bits = tile + QX_Q3_K_TILE_LOW, *high_bits = tile + QX_Q3_K_TILE_HIGH;
                HVX_Vector w0 = qx_int_load_at(scales, aligned), w1 = qx_int_load_at(scales + 128, aligned);
                HVX_Vector w2 = qx_int_load_at(scales + 256, aligned);
                /* Low-bit vector v of groups 4c to 4c+3 holds four 2-bit codes in each byte. Bit G of a high-bit byte
                   goes to bit 2 of the code of group G. */
                /* The scales of all groups first, so that their constants leave the registers before the codes. */
                HVX_Vector scale[8], minimum[8];
#pragma clang loop unroll(full)
                for (unsigned G = 0; G < 8; ++G) scale[G] = k_tile_q3_scales(w0, w1, w2, G, minimum + G);
#pragma clang loop unroll(disable) pipeline(disable)
                for (unsigned c = 0; c < 2; ++c) {
#pragma clang loop unroll(full)
                    for (unsigned i = 0; i < 4; ++i) {
                        const unsigned G = 4*c+i;
#pragma clang loop unroll(full)
                        for (unsigned v = 0; v < 8; ++v) {
                            HVX_Vector bytes = qx_int_load_at(low_bits + 128*(8*c+v), aligned);
                            /* A byte predicate on bit G adds 4 without a second shift. */
                            codes[v] = Q6_V_vandor_VQR(Q6_V_vand_VV(i ? Q6_Vuw_vlsr_VuwR(bytes, 2*i) : bytes, two_bits),
                                                       Q6_Q_vand_VR(qx_int_load_at(high_bits + 128*v, aligned), 0x01010101u << G),
                                                       0x04040404);
                        }
                        k_tile_q3_group(codes, scale[G], minimum[G], rows, m, 8*b+G, acc);
                    }
                }
                HVX_Vector halves;
                memcpy(&halves, d_values + 64*b, sizeof(halves));
                HVX_Vector d = Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(halves)));
#pragma clang loop unroll(full)
                for (unsigned j = 0; j < m; ++j)
                    total[j] = Q6_Vsf_vadd_VsfVsf(total[j], Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d, Q6_Vsf_equals_Vw(acc[j])),
                                                                               qx_int_splat(rows[j].scale[b])));
                continue;
            }
            if (q2) {
                /* Code vector v of groups 4c to 4c+3 holds the four 2-bit codes of each byte. */
                const uint8_t *scales = tile + QX_Q2_K_TILE_SCALES, *code = tile + QX_Q2_K_TILE_CODES;
#pragma clang loop unroll(disable) pipeline(disable)
                for (unsigned c = 0; c < 2; ++c) {
                    HVX_Vector bytes[8];
#pragma clang loop unroll(full)
                    for (unsigned v = 0; v < 8; ++v) bytes[v] = qx_int_load_at(code + 128*(8*c+v), aligned);
#pragma clang loop unroll(full)
                    for (unsigned i = 0; i < 4; ++i) {
                        /* Nibbles at+0 and at+8 are the scales of the halves, at+4 and at+12 their minimums. */
                        HVX_Vector fields = qx_int_load_at(scales + 128*(2*c+i/2), aligned);
                        unsigned at = 16*(i%2);
                        HVX_Vector scale0 = k_tile_field(fields, at, 15), scale1 = k_tile_field(fields, at+8, 15);
                        HVX_Vector minimum = Q6_V_vor_VV(k_tile_field(fields, at+4, 15),
                                                         Q6_V_vand_VV(Q6_Vw_vasl_VwR(Q6_Vuw_vlsr_VuwR(fields, at+12), 16), high));
#pragma clang loop unroll(full)
                        for (unsigned v = 0; v < 8; ++v)
                            codes[v] = Q6_V_vand_VV(i ? Q6_Vuw_vlsr_VuwR(bytes[v], 2*i) : bytes[v], two_bits);
                        k_tile_group(1, 0, codes, scale0, scale1, minimum, rows, m, 8*b+4*c+i, acc, low);
                    }
                }
            } else {
                const uint8_t *scales = tile + QX_Q4_K_TILE_SCALES, *code = tile + QX_Q4_K_TILE_CODES;
                HVX_Vector w0 = qx_int_load_at(scales, aligned), w1 = qx_int_load_at(scales + 128, aligned);
                HVX_Vector w2 = qx_int_load_at(scales + 256, aligned);
                const HVX_Vector six = Q6_V_vsplat_R(0x3f3f3f3f), top = Q6_V_vsplat_R(0x30303030);
                /* Bytes 0 to 3 of each word: scales 0 to 3, scales 4 to 7, minimums 0 to 3, minimums 4 to 7. */
                HVX_Vector fields[4] = {
                    Q6_V_vand_VV(w0, six),
                    Q6_V_vor_VV(Q6_V_vand_VV(w2, nibble), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w0, 2), top)),
                    Q6_V_vand_VV(w1, six),
                    Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 4), nibble), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 2), top))};
                /* Code vector v of groups 2c and 2c+1 holds their codes in the low and high nibbles. */
#pragma clang loop unroll_count(2) pipeline(disable)
                for (unsigned c = 0; c < 4; ++c) {
                    unsigned at = 16*(c%2);
#pragma clang loop unroll(full)
                    for (unsigned i = 0; i < 2; ++i) {
                        HVX_Vector scale = k_tile_field(fields[c/2], at+8*i, 255), minimum = k_tile_field(fields[2+c/2], at+8*i, 255);
                        /* Group 2c+1 takes the high nibbles of the same code vectors. */
#pragma clang loop unroll(full)
                        for (unsigned v = 0; v < 8; ++v) {
                            HVX_Vector bytes = qx_int_load_at(code + 128*(8*c+v), aligned);
                            codes[v] = i ? Q6_Vub_vlsr_VubR(bytes, 4) : Q6_V_vand_VV(bytes, nibble);
                        }
                        k_tile_group(0, 0, codes, scale, scale, minimum, rows, m, 8*b+2*c+i, acc, low);
                    }
                }
            }
            HVX_VectorPair dd = k_tile_scales(tile);
            k_tile_block(Q6_V_lo_W(dd), Q6_V_hi_W(dd), rows, m, b, acc, low, total);
        }
        for (unsigned j = 0; j < m; ++j) memcpy(out + j*stride + first, &total[j], sizeof(total[j]));
    }
}

/* A constant type and row count let the compiler keep the accumulators in registers.
   The pack aligns each tile to 128 bytes, and a copy to VTCM keeps that alignment. Other tiles take unaligned loads. */
static inline void k_tile_matmul(unsigned base, unsigned n, unsigned k, const uint8_t *tile,
                                 const qx_int_row *rows, unsigned m, float *out, size_t stride) {
    /* Q3_K tiles follow the d values of the panel. A panel of an odd block count leaves every second panel unaligned. */
    const size_t d_bytes = base == 11 ? k/256*64 : 0;
    int aligned = !((uintptr_t)(tile + d_bytes) & 127) && (n <= 32 || !(d_bytes%128));
#define K_TILE_Q2(M) (aligned ? k_tile_matmul_rows(10, 1, n, k, tile, rows, M, out, stride) \
                              : k_tile_matmul_rows(10, 0, n, k, tile, rows, M, out, stride))
#define K_TILE_Q4(M) (aligned ? k_tile_matmul_rows(12, 1, n, k, tile, rows, M, out, stride) \
                              : k_tile_matmul_rows(12, 0, n, k, tile, rows, M, out, stride))
#define K_TILE_Q3(M) (aligned ? k_tile_matmul_rows(11, 1, n, k, tile, rows, M, out, stride) \
                              : k_tile_matmul_rows(11, 0, n, k, tile, rows, M, out, stride))
    if (base == 10) QX_INT_ROWS(m, K_TILE_Q2);
    else if (base == 11) QX_INT_ROWS(m, K_TILE_Q3);
    else QX_INT_ROWS(m, K_TILE_Q4);
#undef K_TILE_Q3
#undef K_TILE_Q2
#undef K_TILE_Q4
}
#endif
#endif
