#ifndef QX_WIRE_H
#define QX_WIRE_H
#include "qx_hmx.h"
#include "prefill_profile.h"

/* QX_OP_COUNTERS takes no input and writes one qx_dsp_counters.
   QX_OP_RESET returns the session to its state after open. */
enum { QX_OP_MATMUL = 1, QX_OP_EXPERT = 2, QX_OP_COUNTERS = 3, QX_OP_RESET = 4 };

/* One command on the DSP packet queue. The input slot (ni > 0) and then the output slot (no > 0)
   go as buffer references. The reply returns the output slot reference. */
typedef struct { uint32_t seq, op, ni, no, profile, reserved; } qx_queue_request;
typedef struct {
    uint32_t seq; int32_t rc;
    uint64_t tiles, dsp_time_us;
    uint64_t profile[QX_DSP_PROFILE_COUNT];
} qx_queue_reply;
typedef struct { uint32_t m,n,k; } qx_dims;

/* Reject each product before conversion to DSP size_t. */
static inline size_t qx_bytes(uint32_t rows, uint32_t cols, uint32_t element_bytes) {
    uint64_t count = (uint64_t)rows * cols;
    return count && count <= QX_HMX_SLOT_BYTES / element_bytes ? (size_t)count * element_bytes : 0;
}
#endif
