#ifndef QX_KERNEL_H
#define QX_KERNEL_H
#include "qx_dsp.h"
#include "dma.h"
#include <HAP_compute_res.h>
enum { QX_EXPERT_AUTO, QX_EXPERT_REFERENCE, QX_EXPERT_FORCE };
struct qx_dsp_context {
    compute_res_attr_t res;
    unsigned resource, vtcm_bytes;
    uint8_t *vtcm;
    int powered, locked;
    uint64_t tiles;
    uint16_t *expert_banks;
    qx_dma *expert_dma;
    size_t expert_heap_peak;
    void *worker_owner;
    int worker_probe, expert_pipeline_mode;
    unsigned workers_used, expert_packed_panels;
    void *heap_owner;
    int (*release_optional_heap)(void *);
};
static inline int qx_dsp_release_optional_heap(qx_dsp_context *ctx) {
    return ctx->release_optional_heap && ctx->release_optional_heap(ctx->heap_owner);
}
int qx_dsp_release(qx_dsp_context *ctx);
#endif
