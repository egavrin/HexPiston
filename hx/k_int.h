#ifndef QX_K_INT_H
#define QX_K_INT_H
#include "int_row.h"

enum { QX_K_INT_BLOCKS = QX_INT_ROW_K/256 };

/* One activation row in the depth order of the Q4_K and Q5_K code bytes. Half 0 holds the
   even 32-value groups of a block. Their codes are the low nibbles. Half 1 holds the odd groups.
   For Q6_K, half 0 holds groups 0, 1, 4 and 5 (the low nibbles) and half 1 holds groups 2, 3, 6 and 7. */
typedef struct {
    int8_t q[QX_K_INT_BLOCKS][2][2][128];
    float scale[QX_K_INT_BLOCKS][2][2][32];
    /* Lanes 0 to 7 hold the group sums. The other lanes are zero. */
    float sum[QX_K_INT_BLOCKS][32];
} __attribute__((aligned(128))) qx_k_int_row;

static inline void qx_k_int_prepare(unsigned type, const qx_int_row *row, unsigned k, qx_k_int_row *out) {
    memset(out->sum, 0, sizeof(out->sum));
    for (unsigned b = 0; b < k/256; ++b) {
        for (unsigned g = 0; g < 8; ++g) {
            unsigned h = type == 14 ? g/2%2 : g&1, slot = type == 14 ? 2*(g/4)+g%2 : g/2;
            out->sum[b][g] = row->sum[8*b+g];
            for (unsigned pass = 0; pass < 2; ++pass) {
                memcpy(out->q[b][h][pass] + 32*slot, row->q[pass] + 8*(8*b+g), 32);
                for (unsigned w = 0; w < 8; ++w) out->scale[b][h][pass][8*slot+w] = row->scale[pass][8*b+g];
            }
        }
    }
}

#if defined(__HVX__)
/* Project m rows through n raw GGUF rows of Q4_K (type 12), Q5_K (type 13) or Q6_K (type 14).
   Row j writes out[j*stride] to out[j*stride+n-1]. The output is not bit-equal to the HMX path. */
static inline __attribute__((always_inline)) void k_int_matmul_rows(unsigned type, unsigned n, unsigned k, const uint8_t *raw,
                                const qx_k_int_row *rows, unsigned m, float *out, size_t stride) {
    enum { MAX_ROWS = 3 };
    const unsigned block_bytes = type == 14 ? 210 : type == 13 ? 176 : 144, codes_at = block_bytes-128;
    /* A table selector above 31 gives zero. */
    uint8_t select[5][128] __attribute__((aligned(128)));
    uint8_t bits[2][128] __attribute__((aligned(128))), table[128] __attribute__((aligned(128))) = {0};
    memset(select, 0xff, sizeof(select));
    for (unsigned w = 0; w < 32; ++w) {
        select[0][4*w] = 2*(w/8);
        select[1][4*w] = 2*(w/8)+1;
        if (w < 8) select[2][4*w] = 8+w;
        /* Q6_K: the scale of lane w goes to the top byte for a sign extension. */
        select[3][4*w+3] = 8*(w/16)+(w%16)/4;
        select[4][4*w+3] = 8*(w/16)+4+(w%16)/4;
    }
    for (unsigned i = 0; i < 128; ++i) {
        bits[0][i] = 1u << (2*(i/32));
        bits[1][i] = 2u << (2*(i/32));
    }
    const HVX_Vector nibble = Q6_V_vsplat_R(0x0f0f0f0f), sixteen = Q6_V_vsplat_R(0x10101010);
    const HVX_Vector first = Q6_V_vand_QR(Q6_Q_vsetq_R(32), -1);
    const HVX_Vector two_bits = Q6_V_vsplat_R(0x30303030), bias = Q6_V_vsplat_R(0x20202020);
    /* Bytes 0 to 31 and 64 to 95 of a Q6_K ql vector take bit pairs 0 and 2. The other bytes take 1 and 3. */
    const HVX_VectorPred low_pairs = Q6_Q_vand_VR(qx_int_load(bits[0]), 0x11111111);
    const HVX_VectorPred lower = Q6_Q_vsetq_R(32), middle = Q6_Q_vsetq_R(96);
    const size_t row_bytes = (size_t)k/256*block_bytes;
    for (unsigned r = 0; r < n; ++r) {
        if (r%8 == 0 && r+8 < n) qx_int_fetch(raw + 8*row_bytes, (n-r-8 < 8 ? n-r-8 : 8)*row_bytes);
        HVX_Vector total[MAX_ROWS];
        for (unsigned j = 0; j < m; ++j) total[j] = Q6_V_vzero();
        for (unsigned b = 0; b < k/256; ++b, raw += block_bytes) {
            HVX_Vector head = qx_int_load(raw), bytes = qx_int_load(raw + codes_at);
            HVX_Vector codes[2], factor[2], minimum = Q6_V_vzero();
            if (type == 14) {
                /* head holds ql. bytes ends at the block end: qh at byte 46, scales at 110, d at 126. */
                HVX_Vector qh = Q6_V_vror_VR(bytes, 46), shifted = Q6_V_vror_VR(qh, 96);
                /* Byte p of each ql half uses qh byte 32*(p/64)+p%32. */
                HVX_Vector high = Q6_V_vmux_QVV(middle, Q6_V_vmux_QVV(lower, qh, shifted), Q6_V_vror_VR(qh, 64));
                HVX_Vector top[2] = {
                    Q6_V_vmux_QVV(low_pairs, Q6_Vh_vasl_VhR(high, 4), Q6_Vh_vasl_VhR(high, 2)),
                    Q6_V_vmux_QVV(low_pairs, high, Q6_Vuh_vlsr_VuhR(high, 2))};
                codes[0] = Q6_V_vand_VV(head, nibble);
                codes[1] = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(head, 4), nibble);
                HVX_Vector entries = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(Q6_V_vror_VR(bytes, 110)));
                __fp16 scale;
                memcpy(&scale, raw + 208, sizeof(scale));
                HVX_Vector d = qx_int_splat((float)scale);
                for (unsigned h = 0; h < 2; ++h) {
                    codes[h] = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(codes[h], Q6_V_vand_VV(top[h], two_bits)), bias);
                    HVX_Vector sc = Q6_Vw_vasr_VwR(Q6_Vb_vlut32_VbVbI(qx_int_load(select[3+h]), entries, 0), 24);
                    factor[h] = Q6_Vsf_vmpy_VsfVsf(d, Q6_Vsf_equals_Vw(sc));
                }
            } else {
                codes[0] = Q6_V_vand_VV(bytes, nibble);
                codes[1] = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(bytes, 4), nibble);
                if (type == 13) {
                    /* Bit 2t+h of high byte l is bit 4 of the code at byte 32t+l of half h. */
                    HVX_Vector high = Q6_V_vand_VV(Q6_V_vror_VR(head, 16), first);
                    high = Q6_V_vor_VV(Q6_V_vor_VV(high, Q6_V_vror_VR(high, 96)),
                                       Q6_V_vor_VV(Q6_V_vror_VR(high, 64), Q6_V_vror_VR(high, 32)));
                    for (unsigned h = 0; h < 2; ++h)
                        codes[h] = Q6_Vb_condacc_QVbVb(
                            Q6_Q_vcmp_gt_VubVub(Q6_V_vand_VV(high, qx_int_load(bits[h])), Q6_V_vzero()), codes[h], sixteen);
                }
                uint32_t q[3], fields[4];
                memcpy(q, raw+4, sizeof(q));
                fields[0] = q[0] & 0x3f3f3f3fu;
                fields[1] = (q[2] & 0x0f0f0f0fu) | ((q[0] >> 2) & 0x30303030u);
                fields[2] = q[1] & 0x3f3f3f3fu;
                fields[3] = ((q[2] >> 4) & 0x0f0f0f0fu) | ((q[1] >> 2) & 0x30303030u);
                memcpy(table, fields, sizeof(fields));
                /* Entry e of the table is byte 2e: scales 0 to 7, then minimums 0 to 7. */
                HVX_Vector entries = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(qx_int_load(table)));
                HVX_VectorPair scales = Q6_Wsf_vcvt_Vhf(head);
                HVX_Vector d = Q6_V_vsplat_R(Q6_R_vextract_VR(Q6_V_lo_W(scales), 0));
                HVX_Vector dmin = Q6_V_vsplat_R(Q6_R_vextract_VR(Q6_V_hi_W(scales), 0));
                minimum = Q6_Vsf_vmpy_VsfVsf(
                    dmin, Q6_Vsf_equals_Vw(Q6_Vb_vlut32_VbVbI(qx_int_load(select[2]), entries, 0)));
                for (unsigned h = 0; h < 2; ++h)
                    factor[h] = Q6_Vsf_vmpy_VsfVsf(d, Q6_Vsf_equals_Vw(Q6_Vb_vlut32_VbVbI(qx_int_load(select[h]), entries, 0)));
            }
            for (unsigned j = 0; j < m; ++j) {
                const qx_k_int_row *row = rows+j;
                HVX_Vector sum = Q6_Vsf_vmpy_VsfVsf(minimum, *(const HVX_Vector *)row->sum[b]);
                sum = Q6_Vsf_vsub_VsfVsf(Q6_V_vzero(), sum);
                for (unsigned h = 0; h < 2; ++h) {
                    HVX_Vector q0 = *(const HVX_Vector *)row->q[b][h][0], q1 = *(const HVX_Vector *)row->q[b][h][1];
                    /* Q6_K codes are signed. */
                    HVX_Vector dot = type == 14 ? Q6_Vw_vrmpy_VbVb(codes[h], q0) : Q6_Vw_vrmpy_VubVb(codes[h], q0);
                    HVX_Vector fine = type == 14 ? Q6_Vw_vrmpy_VbVb(codes[h], q1) : Q6_Vw_vrmpy_VubVb(codes[h], q1);
                    HVX_Vector value = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot), *(const HVX_Vector *)row->scale[b][h][0]),
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(fine), *(const HVX_Vector *)row->scale[b][h][1]));
                    sum = Q6_Vsf_vadd_VsfVsf(sum, Q6_Vsf_vmpy_VsfVsf(factor[h], value));
                }
                total[j] = Q6_Vsf_vadd_VsfVsf(total[j], sum);
            }
        }
        for (unsigned j = 0; j < m; ++j) out[j*stride + r] = qx_int_total(total[j]);
    }
}

/* A constant type and row count let the compiler keep the accumulators in registers. */
static inline void k_int_matmul(unsigned type, unsigned n, unsigned k, const uint8_t *raw,
                                const qx_k_int_row *rows, unsigned m, float *out, size_t stride) {
#define K_INT_ROWS(t) (m == 1 ? k_int_matmul_rows(t, n, k, raw, rows, 1, out, stride) : \
                       m == 2 ? k_int_matmul_rows(t, n, k, raw, rows, 2, out, stride) : \
                                k_int_matmul_rows(t, n, k, raw, rows, 3, out, stride))
    if (type == 12) K_INT_ROWS(12);
    else if (type == 13) K_INT_ROWS(13);
    else K_INT_ROWS(14);
#undef K_INT_ROWS
}
#endif
#endif
