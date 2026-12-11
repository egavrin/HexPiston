#ifndef QX_WIRE_H
#define QX_WIRE_H
#include "qx_hmx.h"

/* QX_OP_COUNTERS takes no input and writes one qx_dsp_counters. */
enum { QX_OP_MATMUL = 1, QX_OP_EXPERT = 2, QX_OP_COUNTERS = 3 };
typedef struct { uint32_t m,n,k; } qx_dims;

/* Reject each product before conversion to DSP size_t. */
static inline size_t qx_bytes(uint32_t rows, uint32_t cols, uint32_t element_bytes) {
    uint64_t count = (uint64_t)rows * cols;
    return count && count <= QX_HMX_SLOT_BYTES / element_bytes ? (size_t)count * element_bytes : 0;
}
#endif
