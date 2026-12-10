#ifndef QX_PREFILL_PROFILE_H
#define QX_PREFILL_PROFILE_H
#include "qx_hmx.h"

enum {
    QX_DSP_ACQUIRE, QX_DSP_RELEASE, QX_DSP_WORKER_WAIT, QX_DSP_DMA_WAIT,
    QX_DSP_ACTIVATION, QX_DSP_PLE, QX_DSP_GROUPS, QX_DSP_ADVANCE,
    QX_DSP_BANK_SYNC, QX_DSP_SLAB_REDUCE,
    /* Panel and fallback tile packs. Projection I/O covers register copies and FP16 conversions. */
    QX_DSP_ACTIVATION_PACK, QX_DSP_PROJECTION_IO,
    /* Hyperconnection instructions. Slab advance accounts for its own injection. */
    QX_DSP_HYPER, QX_DSP_COMPUTE, QX_DSP_PROFILE_COUNT
};
typedef struct {
    uint64_t rpc_ns, slot_copy_ns, bank_sync_ns;
    uint64_t dsp_us[QX_DSP_PROFILE_COUNT];
    double storage_s, serial_reader_s, reader_wait_s, reader_dispatch_s;
    uint64_t reader_wall_us;
    struct {
        unsigned layer,first,attempted,transition_seen;
        uint64_t pack_bytes,pack_ranges,supplied_hits,supplied_bytes;
        uint64_t reader_wait_us,reader_wall_us,overlap_us;
        uint64_t transition_resume_us,demand_refill_us,demand_reader_wait_us;
        uint64_t demand_pack_bytes,demand_pack_ranges;
    } slab_replay;
} qx_prefill_profile;

#ifdef __cplusplus
extern "C" {
#endif
/* Pass NULL to stop collection. The caller owns the counters. */
void qx_hmx_set_prefill_profile(qx_hmx *session,qx_prefill_profile *profile);
struct qx_model;
void qx_model_set_prefill_profile(struct qx_model *model,qx_prefill_profile *profile);
#ifdef __cplusplus
}
#endif
#endif
