#ifndef QX_KERNEL_H
#define QX_KERNEL_H
#include "qx_dsp.h"
#include "dma.h"
#include <HAP_compute_res.h>
#include <HAP_perf.h>
#include "qx_hmx.h"
#include "row_cache.h"
#include "int_row.h"
#ifdef QX_PREFILL_PROFILE
#include "prefill_profile.h"
#include <HAP_perf.h>
#define QX_PROFILE_START(ctx, name) uint64_t name=(ctx)->profile ? HAP_perf_get_time_us() : 0
#define QX_PROFILE_END(ctx, name, field) do { \
    if ((ctx)->profile) (ctx)->profile[field]+=HAP_perf_get_time_us()-name; \
} while (0)
/* The compute interval contains some of the detailed timers. Charge each interval once. */
static inline uint64_t qx_profile_details(const uint64_t *profile) {
    uint64_t sum=0;
    for (unsigned i=0;i<QX_DSP_COMPUTE;++i) sum+=profile[i];
    return sum;
}
#define QX_PROFILE_COMPUTE_BEGIN(ctx, enabled, name) \
    uint64_t name=(ctx)->profile && (enabled) ? qx_profile_details((ctx)->profile) : 0
#define QX_PROFILE_COMPUTE_END(ctx, name, elapsed) do { \
    if ((ctx)->profile) (ctx)->profile[QX_DSP_COMPUTE]+=(elapsed)-(qx_profile_details((ctx)->profile)-name); \
} while (0)
#else
#define QX_PROFILE_START(ctx, name) ((void)(ctx))
#define QX_PROFILE_END(ctx, name, field) ((void)(ctx))
#define QX_PROFILE_COMPUTE_BEGIN(ctx, enabled, name) ((void)(ctx))
#define QX_PROFILE_COMPUTE_END(ctx, name, elapsed) ((void)(ctx))
#endif
enum { QX_HMX_TILE_BYTES=32*32*2 };
/* Hexagon v81 HMX manual §4.2.1. The deep instruction accepts 1..32
   adjacent activation tiles. The weight range must end at the same depth. */
static inline void hmx_mac_span(const void *act,const void *weight,unsigned count) {
    unsigned activation_control=((count-1)<<11)|(14u<<7)|(31u<<2);
    unsigned weight_range=count*QX_HMX_TILE_BYTES-1;
    __asm__ volatile("{ activation.hf = mxmem(%0,%2):deep\n\t"
                     "  weight.hf = mxmem(%1,%3) }"
                     : : "r"((uintptr_t)act),"r"((uintptr_t)weight),
                         "r"(activation_control),"r"(weight_range) : "memory");
}

enum { QX_EXPERT_AUTO, QX_EXPERT_REFERENCE, QX_EXPERT_FORCE };
struct qx_dsp_context {
    compute_res_attr_t res;
    unsigned resource, vtcm_bytes, vtcm_page;
#ifdef QX_PREFILL_PROFILE
    uint64_t *profile;
#endif
    uint8_t *vtcm;
    int powered, locked, vtcm_verified;
    uint64_t tiles;
    uint16_t *expert_banks;
    qx_dma *expert_dma,*stream_dma;
    /* Weight rows of the integer kernels: dense from VTCM, dense from DDR, expert from VTCM, expert from DDR. */
    uint64_t *stream_rows;
    /* Null or the session counters. The time fields hold qtimer ticks until the service reports them. */
    qx_dsp_counters *counters;
    qx_row_cache *row_cache;
    /* Null or QX_Q5_HEAD_WINDOW session floats, 128-byte aligned, for the logits of one head window. */
    float *head_logits;
    int stream_expert,staged_expert;
    /* Borrowed only for the current routed Q2_K gate/up call. */
    const void *expert_gate_rows;
    /* Reserved above both DMA slots until the ordered prefill stream drains. */
    void *expert_silu;
    /* Nonzero during qx_dsp_extended_expert: the 40-bit DSP address of QX_EXTENDED_BASE. */
    uint64_t extended;
    size_t expert_heap_peak;
    void *worker_owner;
    int worker_probe, expert_pipeline_mode;
    unsigned workers_used, expert_packed_panels;
    void *heap_owner;
    int (*release_optional_heap)(void *);
    /* A command sets this to keep the VTCM and HMX resource for the next command of the session. */
    int keep_workspace, verifying;
};
static inline int qx_dsp_release_optional_heap(qx_dsp_context *ctx) {
    return ctx->release_optional_heap && ctx->release_optional_heap(ctx->heap_owner);
}
/* The session keeps one context for all its commands, because the HAP power vote uses the address of res. */
/* Clear the fields of one command. A held resource stays. */
void qx_dsp_begin(qx_dsp_context *ctx);
/* End one command. The resource stays only if the command succeeded and set keep_workspace. */
int qx_dsp_finish(qx_dsp_context *ctx,int rc);
int qx_dsp_release(qx_dsp_context *ctx);
/* Prepared row formats of the row cache. */
enum { QX_ROWS_INT=1, QX_ROWS_FLOAT, QX_ROWS_IQ2, QX_ROWS_K45, QX_ROWS_K6, QX_ROWS_K2, QX_ROWS_TILED };
/* Add the time since start, from qx_dsp_ticks, to the total of one kernel class. */
static inline uint64_t qx_dsp_ticks(void) { return HAP_perf_get_qtimer_count(); }
static inline void qx_dsp_count_total(qx_dsp_context *ctx,unsigned kind,uint64_t start) {
    if (ctx->counters) ctx->counters->kernel[kind].total_us+=qx_dsp_ticks()-start;
}
#ifdef __cplusplus
extern "C" {
#endif
/* Run ordered consumers on two alternating packed records. An unsupported
   grant leaves handled clear and the caller can stream individual panels. */
typedef int (*qx_record_consumer)(void *owner,unsigned index,const uint8_t *data);
int qx_dsp_record_stream(qx_dsp_context *ctx,const uint64_t *sources,unsigned n,unsigned bytes,unsigned prefill_rows,
                         qx_record_consumer consume,void *owner,int *handled);
enum { QX_EXPERT_INPUTS=QX_INT_VERIFY_ROWS };
/* Verification and replay must use the arithmetic of a single decode,
   including a partial final group. Prefill keeps its existing cutover. */
static inline unsigned qx_int_limit(const qx_dsp_context *ctx) {
    return ctx && ctx->verifying ? QX_EXPERT_INPUTS : QX_INT_MAX_ROWS;
}
/* Strictly increasing token indices and their matching router weights.
   A successful call can consume a prefix. Resume at the first unused ID. */
typedef struct {
    unsigned count;
    uint8_t pick[QX_EXPERT_INPUTS];
    float scale[QX_EXPERT_INPUTS];
} qx_expert_route;
int qx_dsp_expert_union(qx_dsp_context *ctx,const uint64_t *sources,unsigned n,unsigned bytes,
                        const qx_expert_route *routes,const void *prepared,float *const *output,unsigned *done);
/* Each decoder requires 32 lanes and a 128-byte aligned VTCM destination. */
void qx_dsp_q8_narrow_tile(const uint8_t *block,uint16_t *out);
void qx_dsp_dense_iq4_block(const uint8_t *block,uint16_t *out);
#ifdef __cplusplus
}
#endif
#endif
