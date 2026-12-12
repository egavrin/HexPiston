#ifndef QX_FLOAT_DOT_H
#define QX_FLOAT_DOT_H
#include "int_row.h"

/* Convert count FP16 activation values to float32. */
static inline void qx_float_rows(const uint16_t *input, unsigned count, float *out) {
    for (unsigned i = 0; i < count; ++i) {
        __fp16 half;
        memcpy(&half, input + i, sizeof(half));
        out[i] = (float)half;
    }
}

#if defined(__HVX__)
/* Project m float32 rows (1 to QX_INT_MAX_ROWS, k values each, 128-byte aligned) through n raw GGUF rows of F32 (type 0)
   or BF16 (type 30). k is a multiple of 64. Row j writes out[j*stride] to out[j*stride+n-1]. */
static inline __attribute__((always_inline)) void float_dot_matmul_rows(unsigned type, unsigned n, unsigned k, const uint8_t *raw,
                                    const float *x, unsigned m, float *out, size_t stride) {
    enum { MAX_ROWS = QX_INT_MAX_ROWS };
    const unsigned row_bytes = type == 30 ? 2*k : 4*k;
    for (unsigned r = 0; r < n; ++r, raw += row_bytes) {
        if (r%8 == 0 && r+8 < n) qx_int_fetch(raw + 8*(size_t)row_bytes, (n-r-8 < 8 ? n-r-8 : 8)*(size_t)row_bytes);
        HVX_Vector total[MAX_ROWS];
        for (unsigned j = 0; j < m; ++j) total[j] = Q6_V_vzero();
        for (unsigned i = 0; i < k; i += 64) {
            HVX_Vector w[2];
            if (type == 30) {
                HVX_VectorPair words = Q6_Wuw_vunpack_Vuh(qx_int_load(raw + 2*i));
                w[0] = Q6_Vw_vasl_VwR(Q6_V_lo_W(words), 16);
                w[1] = Q6_Vw_vasl_VwR(Q6_V_hi_W(words), 16);
            } else {
                w[0] = qx_int_load(raw + 4*i);
                w[1] = qx_int_load(raw + 4*i + 128);
            }
#pragma clang loop unroll(full)
            for (unsigned j = 0; j < m; ++j) {
                const HVX_Vector *a = (const HVX_Vector *)(x + (size_t)j*k + i);
                total[j] = Q6_Vsf_vadd_VsfVsf(total[j], Q6_Vsf_vmpy_VsfVsf(w[0], a[0]));
                total[j] = Q6_Vsf_vadd_VsfVsf(total[j], Q6_Vsf_vmpy_VsfVsf(w[1], a[1]));
            }
        }
        for (unsigned j = 0; j < m; ++j) out[j*stride + r] = qx_int_total(total[j]);
    }
}

/* A constant type and row count let the compiler keep the accumulators in registers. */
static inline void float_dot_matmul(unsigned type, unsigned n, unsigned k, const uint8_t *raw,
                                    const float *x, unsigned m, float *out, size_t stride) {
#define FLOAT_F32(M) float_dot_matmul_rows(0, n, k, raw, x, M, out, stride)
#define FLOAT_BF16(M) float_dot_matmul_rows(30, n, k, raw, x, M, out, stride)
    if (type == 0) QX_INT_ROWS(m, FLOAT_F32);
    else QX_INT_ROWS(m, FLOAT_BF16);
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
