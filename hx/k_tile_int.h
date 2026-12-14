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
   Q2_K (q2) packs the two 16-value scales and minima as halfword pairs.
   Each signed half-dot fits in 16 bits (16*3*127), as does Q3_K below (16*7*127).
   planes selects the vocabulary head layout. The int32 bound for one block of Q4_K is
   15*127*32 * 63 * QX_INT_UNIT * 8 < 2^29. */
static inline __attribute__((always_inline)) void k_tile_group(
        int q2, int planes, const HVX_Vector *codes, HVX_Vector scale, HVX_Vector minimum,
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
            part = Q6_Vw_vdmpy_VhVh_sat(Q6_Vh_vshuffe_VhVh(b, a), scale);
            low[j] = Q6_Vw_vdmpyacc_VwVhRh_sat(low[j], minimum, pair[1]);
        } else {
            /* Two sums halve the chain of dependent vrmpy for one row. */
            HVX_Vector a = Q6_Vw_vrmpy_VubRb(codes[0], qx_int_word(row, G, 0, planes)), b = Q6_Vw_vrmpy_VubRb(codes[1], qx_int_word(row, G, 1, planes));
#pragma clang loop unroll(full)
            for (unsigned v = 2; v < 8; v += 2) {
                a = Q6_Vw_vrmpyacc_VwVubRb(a, codes[v], qx_int_word(row, G, v, planes));
                b = Q6_Vw_vrmpyacc_VwVubRb(b, codes[v+1], qx_int_word(row, G, v+1, planes));
            }
            part = Q6_Vw_vmpyie_VwVuh(Q6_Vw_vadd_VwVw(a, b), scale);
            low[j] = Q6_Vw_vmpyiacc_VwVwRh(low[j], minimum, pair[1]);
        }
        acc[j] = Q6_Vw_vmpyiacc_VwVwRb(acc[j], part, pair[0]);
        /* Schedule the Q4_K dots in groups of at most three rows. */
        if (!q2 && !planes && j==2 && j+1 < m) __asm__ volatile("" ::: "memory");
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

/* Expand four packed 6-bit scales per word, debias in bytes, then
   sign-extend the low and high pair into separate halfword vectors. */
static inline __attribute__((always_inline)) void k_tile_q3_scales(HVX_Vector w, HVX_Vector high, unsigned pair,
                                                                    HVX_Vector *scales) {
    if (pair>=2) w=Q6_Vuw_vlsr_VuwR(w,4);
    high=pair<2 ? Q6_Vw_vasl_VwR(high,4-2*pair) : Q6_Vuw_vlsr_VuwR(high,2*pair-4);
    HVX_Vector stored=Q6_V_vor_VV(Q6_V_vand_VV(w,Q6_V_vsplat_R(0x0f0f0f0f)),
                                   Q6_V_vand_VV(high,Q6_V_vsplat_R(0x30303030)));
    HVX_Vector signed_bytes=Q6_Vb_vsub_VbVb(stored,Q6_V_vsplat_R(0x20202020));
    HVX_Vector even=Q6_Vh_vasl_VhR(signed_bytes,8);
    scales[0]=Q6_Vh_vasr_VhR(Q6_Vh_vshuffe_VhVh(signed_bytes,even),8);
    scales[1]=Q6_Vh_vasr_VhR(Q6_Vh_vshuffo_VhVh(signed_bytes,even),8);
}

/* Apply the code offset with the same signed scales. Both the
   16-value sums and the scaled dot now share one accumulator per row.
   Even before cancellation, 8*32*127*(7+4)*32*QX_INT_UNIT < 2^27. */
static inline __attribute__((always_inline)) HVX_Vector k_tile_q3_row(
        const HVX_Vector *codes, HVX_Vector scale, HVX_Vector offset,
        const qx_int_row *row, unsigned G, HVX_Vector acc) {
    const int32_t *pair = (const int32_t *)__builtin_assume_aligned(row->uhalf[G], 8);
    HVX_Vector a = Q6_Vw_vrmpy_VubRb(codes[0], qx_int_word(row, G, 0, 0)), b = Q6_Vw_vrmpy_VubRb(codes[4], qx_int_word(row, G, 4, 0));
#pragma clang loop unroll(full)
    for (unsigned v = 1; v < 4; ++v) {
        a = Q6_Vw_vrmpyacc_VwVubRb(a, codes[v], qx_int_word(row, G, v, 0));
        b = Q6_Vw_vrmpyacc_VwVubRb(b, codes[4+v], qx_int_word(row, G, 4+v, 0));
    }
    HVX_Vector part = Q6_Vw_vdmpy_VhVh_sat(Q6_Vh_vshuffe_VhVh(b, a), scale);
    acc = Q6_Vw_vdmpyacc_VwVhRh_sat(acc, offset, pair[1]);
    acc = Q6_Vw_vmpyiacc_VwVwRb(acc, part, pair[0]);
    return acc;
}

static inline __attribute__((always_inline)) void k_tile_q3_group(const HVX_Vector *codes, HVX_Vector scale,
                                                                  const qx_int_row *rows, unsigned m, unsigned G, HVX_Vector *acc) {
    HVX_Vector offset = Q6_Vh_vmpyi_VhRb(scale, 0xfcfcfcfc); /* four signed bytes of -4 */
    /* Unpack each code vector once across a long verification. Short
       batches have a constant row count and keep the sums in registers. */
    if (m > QX_INT_MAX_ROWS) {
#pragma clang loop unroll(disable)
        for (unsigned j = 0; j < m; ++j)
            acc[j] = k_tile_q3_row(codes, scale, offset, rows + j, G, acc[j]);
        return;
    }
#pragma clang loop unroll(full)
    for (unsigned j = 0; j < m; ++j)
        acc[j] = k_tile_q3_row(codes, scale, offset, rows + j, G, acc[j]);
}

/* Project m rows (1 to QX_INT_MAX_ROWS per group) through n tiled rows (a multiple of 32) of Q2_K (base 10), Q3_K (11) or Q4_K (12).
   Row j writes out[j*stride] to out[j*stride+n-1]. Each code vector is decoded once for all rows.
   Each block takes d*acc - dmin*low in float, times the activation scale of the block. */
static inline __attribute__((always_inline)) void k_tile_matmul_rows(unsigned base, int aligned, unsigned n, unsigned k,
                                const uint8_t *tile, const qx_int_row *rows, unsigned m, float *out, size_t stride) {
    const int q2 = base == 10, q3 = base == 11;
    const size_t tile_bytes = q2 ? QX_Q2_K_TILE_BYTES : q3 ? QX_Q3_K_TILE_BYTES : QX_Q4_K_TILE_BYTES;
    const size_t d_bytes = q3 ? k/256*64 : 0, panel_bytes = k/256*tile_bytes + d_bytes;
    const HVX_Vector two_bits = Q6_V_vsplat_R(0x03030303), nibble = Q6_V_vsplat_R(0x0f0f0f0f);
    for (unsigned first = 0; first < n; first += 32) {
        if (first+32 < n) qx_int_fetch(tile + panel_bytes, panel_bytes);
        HVX_Vector total[QX_INT_VERIFY_ROWS], acc[QX_INT_VERIFY_ROWS], low[QX_INT_MAX_ROWS], codes[8];
        for (unsigned j = 0; j < m; ++j) total[j] = Q6_V_vzero();
        /* Q3_K: the d values of the panel come first. */
        const uint8_t *d_values = tile;
        tile += d_bytes;
        for (unsigned b = 0; b < k/256; ++b, tile += tile_bytes) {
            for (unsigned j = 0; j < m; ++j) acc[j] = Q6_V_vzero();
            if (!q3) for (unsigned j = 0; j < m; ++j) low[j] = Q6_V_vzero();
            if (q3) {
                const uint8_t *scales = tile, *low_bits = tile + QX_Q3_K_TILE_LOW, *high_bits = tile + QX_Q3_K_TILE_HIGH;
                HVX_Vector w0 = qx_int_load_at(scales, aligned), w1 = qx_int_load_at(scales + 128, aligned);
                HVX_Vector w2 = qx_int_load_at(scales + 256, aligned);
                /* Low-bit vector v of groups 4c to 4c+3 holds four 2-bit codes in each byte. Bit G of a high-bit byte
                   goes to bit 2 of the code of group G. */
                /* The scales of all groups first, so that their constants leave the registers before the codes. */
                HVX_Vector scale[8];
#pragma clang loop unroll(full)
                for (unsigned i=0;i<4;++i) k_tile_q3_scales(i&1?w1:w0,w2,i,scale+2*i);
                HVX_Vector high_bytes[8];
#pragma clang loop unroll(full)
                for (unsigned v=0;v<8;++v) high_bytes[v]=qx_int_load_at(high_bits+128*v,aligned);
#pragma clang loop unroll(full) pipeline(disable)
                for (unsigned c = 0; c < 2; ++c) {
#pragma clang loop unroll(full)
                    for (unsigned i = 0; i < 4; ++i) {
                        const unsigned G = 4*c+i;
#pragma clang loop unroll(full)
                        for (unsigned v = 0; v < 8; ++v) {
                            HVX_Vector bytes = qx_int_load_at(low_bits + 128*(8*c+v), aligned);
                            /* A byte predicate on bit G adds 4 without a second shift. */
                            HVX_Vector lo=i==3 ? Q6_Vub_vlsr_VubR(bytes,6) :
                                Q6_V_vand_VV(i ? Q6_Vuw_vlsr_VuwR(bytes,2*i) : bytes,two_bits);
                            codes[v] = Q6_V_vandor_VQR(lo,
                                                       Q6_Q_vand_VR(high_bytes[v], 0x01010101u << G),
                                                       0x04040404);
                        }
                        k_tile_q3_group(codes, scale[G], rows, m, 8*b+G, acc);
                    }
                }
                HVX_Vector halves;
                memcpy(&halves, d_values + 64*b, sizeof(halves));
                HVX_Vector d = Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(halves)));
#pragma clang loop unroll(enable)
                for (unsigned j = 0; j < m; ++j) {
                    HVX_Vector block=Q6_Vsf_vmpy_VsfVsf(d,Q6_Vsf_equals_Vw(acc[j]));
                    total[j]=Q6_Vsf_vadd_VsfVsf(total[j],Q6_Vsf_vmpy_VsfVsf(block,qx_int_splat(rows[j].scale[b])));
                }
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
                        HVX_Vector odd = Q6_Vuh_vlsr_VuhR(fields, 8);
                        HVX_Vector pair = i&1 ? Q6_Vh_vshuffo_VhVh(odd, fields) : Q6_Vh_vshuffe_VhVh(odd, fields);
                        HVX_Vector mask = Q6_V_vsplat_R(0x000f000f);
                        HVX_Vector scale = Q6_V_vand_VV(pair, mask);
                        HVX_Vector minimum = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(pair, 4), mask);
#pragma clang loop unroll(full)
                        for (unsigned v = 0; v < 8; ++v)
                            codes[v] = i==3 ? Q6_Vub_vlsr_VubR(bytes[v], 6) :
                                Q6_V_vand_VV(i ? Q6_Vuw_vlsr_VuwR(bytes[v], 2*i) : bytes[v], two_bits);
                        k_tile_group(1, 0, codes, scale, minimum, rows, m, 8*b+4*c+i, acc, low);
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
#pragma clang loop unroll(full) pipeline(disable)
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
                        k_tile_group(0, 0, codes, scale, minimum, rows, m, 8*b+2*c+i, acc, low);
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
    if (base == 10) QX_INT_ROWS(m, K_TILE_Q2, rows, 1, out, stride);
    else if (base == 11 && aligned && m > QX_INT_MAX_ROWS && m <= QX_INT_VERIFY_ROWS)
        k_tile_matmul_rows(11, 1, n, k, tile, rows, m, out, stride);
    else if (base == 11) QX_INT_ROWS(m, K_TILE_Q3, rows, 1, out, stride);
    else QX_INT_ROWS(m, K_TILE_Q4, rows, 1, out, stride);
#undef K_TILE_Q3
#undef K_TILE_Q2
#undef K_TILE_Q4
}
#endif
#endif
