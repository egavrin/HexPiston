#ifndef QX_INT_ROW_H
#define QX_INT_ROW_H
#include <math.h>
#include <stdint.h>
#include <string.h>

/* The integer kernels take one to QX_INT_MAX_ROWS activation rows in one weight pass. */
enum { QX_INT_ROW_K = 8192, QX_INT_MAX_ROWS = 6 };

/* Expand call(M) for a constant M equal to m (1 to QX_INT_MAX_ROWS), so that the compiler keeps
   the accumulators of each row count in registers. */
#define QX_INT_ROWS(m, call) do { switch (m) { \
    case 1: call(1); break; case 2: call(2); break; case 3: call(3); break; \
    case 4: call(4); break; case 5: call(5); break; default: call(6); break; } } while (0)

/* One activation row as two 8-bit passes for each group of 32 values. Pass 1 holds
   the rounding error of pass 0. One pass alone gave logit errors near 0.1 on a real row. */
typedef struct {
    int32_t q[2][QX_INT_ROW_K/4];
    float scale[2][QX_INT_ROW_K/32], sum[QX_INT_ROW_K/32];
    /* 128 times the sum of the 32 bytes of each group and pass. A kernel that multiplies
       signed codes plus 128 subtracts it. */
    int32_t bias[2][QX_INT_ROW_K/32];
    /* The sum of each 16 values after quantization, both passes, for the tiled Q2_K minimums.
       qx_int_quantize writes it. */
    float half_sum[QX_INT_ROW_K/16];
    /* Working space of the HVX qx_int_quantize. */
    float work[1024+256+64] __attribute__((aligned(128)));
} qx_int_row;

/* Sum each 16 quantized values over both passes, in the order of qx_k_int_prepare for Q2_K. */
static inline void qx_int_half_sums(qx_int_row *row, unsigned k) {
#pragma clang fp contract(off)
    for (unsigned h = 0; h < k/16; ++h) {
        float sum = 0;
        for (unsigned pass = 0; pass < 2; ++pass) {
            const int8_t *q = (const int8_t *)row->q[pass] + 16*h;
            for (unsigned i = 0; i < 16; ++i) sum += row->scale[pass][h/2]*(float)q[i];
        }
        row->half_sum[h] = sum;
    }
}

/* k is a multiple of 32, at most QX_INT_ROW_K. Returns nonzero for a non-finite input.
   The caller then uses the FP16 path. This is the reference of qx_int_quantize. Each operation
   rounds once: a fused multiply-subtract gives other residuals, and HVX has none. */
static inline int qx_int_quantize_scalar(const uint16_t *input, unsigned k, qx_int_row *row) {
#pragma clang fp contract(off)
    for (unsigned g = 0; g < k/32; ++g) {
        float values[32], peak = 0, sum = 0;
        for (unsigned i = 0; i < 32; ++i) {
            __fp16 half;
            memcpy(&half, input + 32*g + i, sizeof(half));
            values[i] = (float)half;
            if (!isfinite(values[i])) return 1;
            peak = fmaxf(peak, fabsf(values[i]));
            sum += values[i];
        }
        row->sum[g] = sum;
        for (unsigned pass = 0; pass < 2; ++pass) {
            float inverse = peak ? 127.0f/peak : 0, step = peak*(1.0f/127), next = 0;
            int8_t bytes[32];
            int32_t total = 0;
            for (unsigned i = 0; i < 32; ++i) {
                float q = values[i]*inverse;
                bytes[i] = (int8_t)(q + (q < 0 ? -0.5f : 0.5f));
                total += bytes[i];
                values[i] -= (float)bytes[i]*step;
                next = fmaxf(next, fabsf(values[i]));
            }
            memcpy(row->q[pass] + 8*g, bytes, sizeof(bytes));
            row->bias[pass][g] = 128*total;
            row->scale[pass][g] = step;
            peak = next;
        }
    }
    qx_int_half_sums(row, k);
    return 0;
}

#if defined(__HVX__)
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

static inline HVX_Vector qx_int_load(const void *p) {
    HVX_Vector v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline HVX_Vector qx_int_splat(float value) {
    int32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return Q6_V_vsplat_R(bits);
}

/* Rotate the bits of an index below rows = 2^bits one place to the right. */
static inline __attribute__((always_inline)) unsigned qx_int_rotate(unsigned index, unsigned bits, unsigned times) {
#pragma clang loop unroll(full)
    for (unsigned t = 0; t < times; ++t) index = index >> 1 | (index & 1) << (bits-1);
    return index;
}

/* Transpose in place rows = 2^bits vectors of 32 words, bits 3 or 5: word w of row r goes to word r of row w.
   Each stage interleaves rows L and L+rows/2 into rows 2L and 2L+1. Row L of stage s is in vector
   rotate(L, s), so the result is in order after bits stages. */
static inline __attribute__((always_inline)) void qx_int_transpose(HVX_Vector *v, unsigned bits) {
    unsigned rows = 1u << bits;
#pragma clang loop unroll(full)
    for (unsigned s = 0; s < bits; ++s) {
#pragma clang loop unroll(full)
        for (unsigned r = 0; r < rows/2; ++r) {
            unsigned a = qx_int_rotate(r, bits, s), b = qx_int_rotate(r + rows/2, bits, s);
            HVX_VectorPair w = Q6_W_vshuff_VVR(v[b], v[a], -4);
            v[a] = Q6_V_lo_W(w);
            v[b] = Q6_V_hi_W(w);
        }
    }
}

/* qx_int_quantize_scalar for 32 groups at a time, bit for bit: lane g holds group g, so the sums keep their order.
   The division stays scalar. The values live in row->work: the RPC thread has a small stack. */
static inline int qx_int_quantize(const uint16_t *input, unsigned k, qx_int_row *row) {
    const HVX_Vector zero = Q6_V_vzero(), magnitude = Q6_V_vsplat_R(0x7fffffff), byte = Q6_V_vsplat_R(255);
    const HVX_Vector exponent = Q6_Vh_vsplat_R(0x7c00), unit = qx_int_splat(1.0f/127);
    const HVX_Vector up = qx_int_splat(0.5f), down = qx_int_splat(-0.5f);
    HVX_Vector *x = (HVX_Vector *)row->work, *words = x + 32;
    float *peaks = row->work + 1280, *inverses = peaks + 32;
    for (unsigned g0 = 0; g0 < k/32; g0 += 32) {
        unsigned groups = k/32 - g0 < 32 ? k/32 - g0 : 32;
        HVX_Vector bad = zero;
        for (unsigned v = 0; v < 16; ++v) {
            /* Lanes past the last group hold zeros. */
            HVX_Vector h = zero;
            if (2*v < groups) memcpy(&h, input + 32*(g0 + 2*v), 2*v + 1 < groups ? 128 : 64);
            bad = Q6_V_vor_VV(bad, Q6_V_vand_QR(Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(h, exponent), exponent), -1));
            HVX_VectorPair f = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(h));
            x[2*v] = Q6_V_lo_W(f);
            x[2*v+1] = Q6_V_hi_W(f);
        }
        for (unsigned step = 64; step >= 4; step /= 2) bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, step));
        if (Q6_R_vextract_VR(bad, 0)) return 1;
        qx_int_transpose(x, 5);
        HVX_Vector peak = zero, sum = zero, low = zero, high = zero;
        for (unsigned i = 0; i < 32; ++i) {
            peak = Q6_Vw_vmax_VwVw(peak, Q6_V_vand_VV(x[i], magnitude));
            sum = Q6_Vsf_vadd_VsfVsf(sum, x[i]);
        }
        memcpy(row->sum + g0, &sum, 4*groups);
        for (unsigned pass = 0; pass < 2; ++pass) {
            memcpy(peaks, &peak, 128);
            for (unsigned g = 0; g < 32; ++g) inverses[g] = peaks[g] ? 127.0f/peaks[g] : 0;
            HVX_Vector inverse = qx_int_load(inverses), step = Q6_Vsf_vmpy_VsfVsf(peak, unit), next = zero, total = zero;
            /* Word c of group g holds values 4c to 4c+3. */
            for (unsigned i = 0; i < 32; ++i) {
                HVX_Vector q = Q6_Vsf_vmpy_VsfVsf(x[i], inverse);
                HVX_Vector b = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(q, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(zero, q), down, up)));
                total = Q6_Vw_vadd_VwVw(total, b);
                HVX_Vector product = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(b), step);
                x[i] = Q6_Vsf_vsub_VsfVsf(x[i], product);
                next = Q6_Vw_vmax_VwVw(next, Q6_V_vand_VV(x[i], magnitude));
                if (i < 16) low = Q6_Vsf_vadd_VsfVsf(low, product);
                else high = Q6_Vsf_vadd_VsfVsf(high, product);
                HVX_Vector part = Q6_Vw_vasl_VwR(Q6_V_vand_VV(b, byte), 8*(i%4));
                words[i/4] = i%4 ? Q6_V_vor_VV(words[i/4], part) : part;
            }
            qx_int_transpose(words, 3);
            memcpy(row->q[pass] + 8*g0, words, 32*groups);
            HVX_Vector bias = Q6_Vw_vasl_VwR(total, 7);
            memcpy(row->bias[pass] + g0, &bias, 4*groups);
            memcpy(row->scale[pass] + g0, &step, 4*groups);
            peak = next;
        }
        HVX_VectorPair halves = Q6_W_vshuff_VVR(high, low, -4);
        memcpy(row->half_sum + 2*g0, &halves, 8*groups);
    }
    return 0;
}
#else
static inline int qx_int_quantize(const uint16_t *input, unsigned k, qx_int_row *row) {
    return qx_int_quantize_scalar(input, k, row);
}
#endif

#if defined(__HVX__)

/* Move four byte planes of 32 channels so that each word holds one channel. */
static inline HVX_Vector qx_int_lanes(const uint8_t *planes) {
    return Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(qx_int_load(planes)));
}

/* The DSP has no hardware prefetch. Ask for the next bytes of a weight stream before their use. */
static inline void qx_int_fetch(const uint8_t *next, size_t bytes) {
    uint32_t width = bytes < 16384 ? (uint32_t)bytes : 16384;
    if (bytes) Q6_l2fetch_AP((void *)next, Q6_P_combine_RR(width, Q6_R_combine_RlRl(width, (bytes+width-1)/width)));
}

/* Returns the sum of the 32 float lanes. */
static inline float qx_int_total(HVX_Vector sum) {
    for (unsigned step = 64; step >= 4; step /= 2) sum = Q6_Vsf_vadd_VsfVsf(sum, Q6_V_vror_VR(sum, step));
    int32_t word = Q6_R_vextract_VR(sum, 0);
    float value;
    memcpy(&value, &word, sizeof(value));
    return value;
}
#endif
#endif
