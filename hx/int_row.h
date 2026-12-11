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
       Only qx_int_half_sums writes it. */
    float half_sum[QX_INT_ROW_K/16];
} qx_int_row;

/* k is a multiple of 32, at most QX_INT_ROW_K. Returns nonzero for a non-finite input.
   The caller then uses the FP16 path. */
static inline int qx_int_quantize(const uint16_t *input, unsigned k, qx_int_row *row) {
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
    return 0;
}

/* Sum each 16 quantized values over both passes, in the order of qx_k_int_prepare for Q2_K. */
static inline void qx_int_half_sums(qx_int_row *row, unsigned k) {
    for (unsigned h = 0; h < k/16; ++h) {
        float sum = 0;
        for (unsigned pass = 0; pass < 2; ++pass) {
            const int8_t *q = (const int8_t *)row->q[pass] + 16*h;
            for (unsigned i = 0; i < 16; ++i) sum += row->scale[pass][h/2]*(float)q[i];
        }
        row->half_sum[h] = sum;
    }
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
