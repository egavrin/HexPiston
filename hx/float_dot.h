#ifndef QX_FLOAT_DOT_H
#define QX_FLOAT_DOT_H
#include "int_row.h"

/* Convert count FP16 activation values to float32. */
static inline void qx_float_rows(const uint16_t *input, unsigned count, float *out) {
#if defined(__HVX__)
    for (; count >= 64; input += 64, out += 64, count -= 64) {
        HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(qx_int_load(input)));
        HVX_Vector v[2] = {Q6_V_lo_W(p), Q6_V_hi_W(p)};
        memcpy(out, v, sizeof(v));
    }
#endif
    for (unsigned i = 0; i < count; ++i) {
        __fp16 half;
        memcpy(&half, input + i, sizeof(half));
        out[i] = (float)half;
    }
}

#if defined(__HVX__)
/* Use each activation load for two adjacent outputs. Keep the original
   accumulation order within each dot, including the five reduction steps.
   channels and m are constants at each call site. */
static inline __attribute__((always_inline)) void qx_float_dots(
        unsigned type, unsigned channels, unsigned k, const uint8_t *raw, const float *x,
        unsigned m, float *out, size_t stride) {
    HVX_Vector total[2][QX_INT_MAX_ROWS];
#pragma clang loop unroll(full)
    for (unsigned h = 0; h < channels; ++h)
        for (unsigned j = 0; j < m; ++j) total[h][j] = Q6_V_vzero();
    for (unsigned i = 0; i < k; i += 64) {
#pragma clang loop unroll(full)
        for (unsigned h = 0; h < channels; ++h) {
            const uint8_t *row = raw + (size_t)h*(type == 30 ? 2*k : 4*k);
            HVX_Vector w[2];
            if (type == 30) {
                /* BF16 is exactly the upper half of the F32 word. */
                HVX_VectorPair words = Q6_W_vshuff_VVR(qx_int_load(row + 2*i), Q6_V_vzero(), -2);
                w[0] = Q6_V_lo_W(words);
                w[1] = Q6_V_hi_W(words);
            } else {
                w[0] = qx_int_load(row + 4*i);
                w[1] = qx_int_load(row + 4*i + 128);
            }
#pragma clang loop unroll(full)
            for (unsigned j = 0; j < m; ++j) {
                const HVX_Vector *a = (const HVX_Vector *)(x + (size_t)j*k + i);
                total[h][j] = Q6_Vsf_vadd_VsfVsf(total[h][j], Q6_Vsf_vmpy_VsfVsf(w[0], a[0]));
                total[h][j] = Q6_Vsf_vadd_VsfVsf(total[h][j], Q6_Vsf_vmpy_VsfVsf(w[1], a[1]));
            }
        }
    }
#pragma clang loop unroll(full)
    for (unsigned j = 0; j < m; ++j) {
        if (channels == 1) {
            out[j*stride] = qx_int_total(total[0][j]);
            continue;
        }
        /* After the first add, the low and high halves each hold 16
           partials. Only lanes 0 and 16 survive the remaining rotations. */
        HVX_VectorPair halves = Q6_W_vshuff_VVR(total[1][j], total[0][j], 64);
        HVX_Vector sum = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(halves), Q6_V_hi_W(halves));
        for (unsigned step = 32; step >= 4; step /= 2)
            sum = Q6_Vsf_vadd_VsfVsf(sum, Q6_V_vror_VR(sum, step));
        int32_t lo = Q6_R_vextract_VR(sum, 0), hi = Q6_R_vextract_VR(sum, 64);
        memcpy(out + j*stride, &lo, sizeof(lo));
        memcpy(out + j*stride + 1, &hi, sizeof(hi));
    }
}

/* Project m float32 rows (1 to QX_INT_MAX_ROWS per group, k values each, 128-byte aligned) through n raw GGUF rows of F32 (type 0)
   or BF16 (type 30). k is a multiple of 64. Row j writes out[j*stride] to out[j*stride+n-1]. */
static inline __attribute__((always_inline)) void float_dot_matmul_rows(unsigned type, unsigned n, unsigned k, const uint8_t *raw,
                                    const float *x, unsigned m, float *out, size_t stride) {
    const unsigned row_bytes = type == 30 ? 2*k : 4*k;
    unsigned r = 0;
    /* Skip prefetch for the short BF16 up projection. Its fixed depth
       lets the compiler schedule all four vector pairs together. */
    if (type == 30 && k == 256) {
        for (; r+2 <= n; r += 2, raw += 2*row_bytes)
            qx_float_dots(30, 2, 256, raw, x, m, out + r, stride);
    }
    for (; r+2 <= n; r += 2, raw += 2*row_bytes) {
        if (r%8 == 0 && r+8 < n) qx_int_fetch(raw + 8*(size_t)row_bytes, (n-r-8 < 8 ? n-r-8 : 8)*(size_t)row_bytes);
        qx_float_dots(type, 2, k, raw, x, m, out + r, stride);
    }
    if (r < n) qx_float_dots(type, 1, k, raw, x, m, out + r, stride);
}

/* A constant type and row count let the compiler keep the accumulators in registers. */
static inline void float_dot_matmul(unsigned type, unsigned n, unsigned k, const uint8_t *raw,
                                    const float *x, unsigned m, float *out, size_t stride) {
#define FLOAT_F32(M) float_dot_matmul_rows(0, n, k, raw, x, M, out, stride)
#define FLOAT_BF16(M) float_dot_matmul_rows(30, n, k, raw, x, M, out, stride)
    if (type == 0) QX_INT_ROWS(m, FLOAT_F32, x, k, out, stride);
    else {
        /* Four rows keep long BF16 dots in registers. Leave the final
           two to five rows to the existing fixed-size kernels. */
        if (k >= 2048) {
            while (m >= 6) {
                FLOAT_BF16(4);
                m -= 4;
                x += 4*k;
                out += 4*stride;
            }
        }
        QX_INT_ROWS(m, FLOAT_BF16, x, k, out, stride);
    }
#undef FLOAT_F32
#undef FLOAT_BF16
}

/* Split output channels, never the dot-product reduction. The last
   channel of a router is its shared gate, so n need not divide count. */
typedef struct {
    const uint8_t *weights;
    const float *input;
    float *out;
    unsigned type,m,n,k,stride;
} qx_float_batch;
static inline void qx_float_batch_run(void *arg,unsigned index,unsigned count) {
    const qx_float_batch *b=(const qx_float_batch *)arg;
    unsigned lo=b->n*index/count,hi=b->n*(index+1)/count;
    size_t bytes=b->k*(b->type==30?2u:4u);
    if (lo<hi) float_dot_matmul(b->type,hi-lo,b->k,b->weights+lo*bytes,
                                b->input,b->m,b->out+lo,b->stride);
}
#endif
#endif
