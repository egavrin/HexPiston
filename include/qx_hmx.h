#ifndef QX_HMX_H
#define QX_HMX_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct qx_hmx qx_hmx;
typedef struct qx_hmx_bank qx_hmx_bank;
#define QX_HMX_BANK_MAX_PAYLOAD ((64u * 1024u * 1024u) - 4096u)

/* Copy this descriptor into a synchronous graph request. The transport owns its fields. */
typedef struct {
    uint64_t identity,generation;
    int32_t fd;
    uint32_t offset,length,reserved;
} qx_bank_span;

/* One owner per bank and session. Close each bank before its session.
   After begin, fill at most capacity bytes. Publish the initialized prefix or cancel.
   The payload pointer belongs to the write interval. Never submit an old span
   after begin, cancel, or close. A failed end or close permits a cleanup retry. */
int qx_hmx_bank_open(qx_hmx *session,uint32_t capacity,qx_hmx_bank **bank);
int qx_hmx_bank_begin(qx_hmx_bank *bank,void **payload);
int qx_hmx_bank_publish(qx_hmx_bank *bank,uint32_t used);
int qx_hmx_bank_cancel(qx_hmx_bank *bank);
int qx_hmx_bank_slice(const qx_hmx_bank *bank,uint32_t offset,uint32_t length,qx_bank_span *span);
int qx_hmx_bank_close(qx_hmx_bank **bank);
/* Host memory that a graph maps in the extended DSP address space and reads only by DMA. It takes no 32-bit
   DSP address space. Free it after the DSP state that maps it is reset. */
int qx_hmx_extended_alloc(qx_hmx *session,uint32_t bytes,void **base,int32_t *fd);
int qx_hmx_extended_free(void *base,int32_t fd,uint32_t bytes);
#define QX_HMX_SLOT_BYTES (8u * 1024u * 1024u)
#define QX_HMX_GRAPH_BASE 256u

typedef struct {
    uint64_t commands, input_bytes, output_bytes, hmx_tiles;
    uint32_t slot_bytes, mapped_slots;
    /* DSP service time for successful commands since open or reset, in microseconds. */
    uint64_t dsp_time_us;
} qx_hmx_stats;

/* Integer HVX kernel classes: vocabulary head, dense projections, routed and shared experts. */
enum { QX_KERNEL_HEAD, QX_KERNEL_DENSE, QX_KERNEL_EXPERT, QX_KERNEL_CLASSES };
typedef struct {
    /* total: the whole call with row preparation. acquire: VTCM and HMX acquisition inside the call.
       run: worker wake to join. kernel: the slowest worker. dma_wait: the sum over workers. All times in microseconds. */
    uint64_t calls, bytes, total_us, acquire_us, run_us, kernel_us, dma_wait_us;
} qx_kernel_counters;
/* Votes and workers count from session open. The other fields count from the last reset. */
typedef struct {
    uint32_t power_vote_failures, workers, hvx_units, vtcm_max_bytes;
    /* Weight rows of the integer kernels: dense from VTCM, dense from DDR, expert from VTCM, expert from DDR. */
    uint64_t stream_rows[4];
    qx_kernel_counters kernel[QX_KERNEL_CLASSES];
    /* Matrix calls that reused or prepared their activation rows. */
    uint64_t row_hits, row_misses;
    /* VTCM and HMX resource grants and returns. A held resource serves later commands without a grant. */
    uint64_t workspace_acquires, workspace_releases;
    /* Arithmetic fallbacks: QSA rows that did not fit in VTCM took HVX instead of HMX, and
       integer HVX rows whose row allocation failed took HMX. */
    uint64_t qsa_vtcm_fallbacks, int_alloc_fallbacks;
} qx_dsp_counters;
/* One RPC that does not change qx_hmx_stats. */
int qx_hmx_dsp_counters(qx_hmx *session, qx_dsp_counters *counters);

/* Initialize *session to NULL. One owner per session. All calls are synchronous.
   If open or close fails and *session remains set, call close again to release it.
   A session with pending cleanup accepts only close. */
int qx_hmx_open(qx_hmx **session);
int qx_hmx_reset(qx_hmx *session);
/* Stop the DSP queue thread. 0 confirms that no command runs and that the DSP released its session state.
   A busy DSP fails the stop and keeps the queue. After a stop, only close succeeds. */
int qx_hmx_stop(qx_hmx *session);
int qx_hmx_close(qx_hmx **session);
int qx_hmx_get_stats(qx_hmx *session, qx_hmx_stats *stats);

/* A[m,k] and B[n,k] hold binary16 bits. C[m,n] holds float32 results. */
int qx_hmx_matmul(qx_hmx *session, uint32_t m, uint32_t n, uint32_t k,
                  const uint16_t *a, const uint16_t *b, float *c);
/* X[m,hidden], gate/up[intermediate,hidden], down[hidden,intermediate], Y[m,hidden]. */
int qx_hmx_expert(qx_hmx *session, uint32_t m, uint32_t hidden, uint32_t intermediate,
                  const uint16_t *x, const uint16_t *gate, const uint16_t *up,
                  const uint16_t *down, float *y);

/* Graph-specific commands use opcodes >= QX_HMX_GRAPH_BASE. Each buffer fits one slot. */
int qx_hmx_command(qx_hmx *session, uint32_t opcode, const void *input,
                   size_t input_bytes, void *output, size_t output_bytes);
#ifdef __cplusplus
}
#endif
#endif
