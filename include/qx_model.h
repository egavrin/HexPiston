#ifndef QX_MODEL_H
#define QX_MODEL_H
#include "qx_hmx.h"
#include "qx_pack.h"
#include "qx_dflash.h"
#ifdef __cplusplus
extern "C" {
#endif

enum { QX_OPPO_MTP_WIDTH=2 };

typedef struct qx_model qx_model;
typedef struct {
    uint64_t routed_batches, routed_reads, routed_groups, routed_ready_experts, routed_overlap_us, routed_peak_batch;
    uint64_t routed_read_wall_us, routed_ready_rpc_us, routed_staged_bytes, routed_rpc_bytes, routed_map_fallbacks;
    /* Reads ahead of the next layer and the host time of each expert wait (refill_us includes the READY RPC). */
    uint64_t prefetch_reads, prefetch_used, prefetch_wasted, prefetch_joined, prefetch_dropped, prefetch_join_us, routed_refill_us;
    uint64_t resident_head_us,resident_dense_us,resident_moe_us,resident_gdn_us,resident_qsa_us;
    uint64_t fixed_windows, fixed_window_bytes, fixed_window_extent, fixed_records, fixed_head_bytes, direct_head_bytes;
    uint64_t fixed_read_bytes, fixed_upload_bytes, fixed_window_stops;
    uint64_t prefill_slabs, slab_panels, slab_experts, slab_peak_bytes;
    uint64_t ple_read_ranges, ple_rows, expert_sets, weight_rows;
    double unpack_seconds, rpc_seconds;
    uint64_t weight_map_attempts, weight_maps_live, weight_maps_peak;
    uint64_t compact_mapped_bytes, mapped_live_bytes, mapped_peak_bytes, copy_peak_bytes, resident_steps, resident_misses, resident_yields;
    uint64_t compact_read_bytes, compact_evicted_bytes, compact_fixed_evictions, compact_pressure_retries;
    double compact_read_seconds;
    uint64_t compact_uploads, compact_upload_bytes, compact_evictions, compact_experts, compact_head_windows;
    /* Successfully read expert bytes, including completed speculative reads. */
    uint64_t routed_source_bytes;
} qx_model_stats;
/* The caller owns the device pack (qx_pack_open) and the exclusive DSP session, and closes the pack after
   the model. Layer range is inclusive. Context must be 4096. Layers must be 0..39. */
/* Benchmarks only: request a routed expert budget of 720 to 5760 MiB in steps of 40 before open. 0 sizes it
   from free memory. */
void qx_model_cache_budget(unsigned mib);
int qx_model_open(qx_model **out, qx_pack *pack, qx_hmx *hmx,
                  unsigned context, unsigned first_layer, unsigned last_layer);
/* Optional DFlash2. The caller keeps the companion pack alive through
   model close. Enable before the first prefill slab. The known anchor is
   consumed but not returned. Only target predictions are emitted. */
int qx_model_dflash_enable(qx_model *model,const qx_df_pack *pack);
int qx_model_dflash_step(qx_model *model,uint32_t anchor,unsigned remaining,int stop_at_eos,
                         uint32_t out[QX_DF_VERIFY],unsigned *emitted);
/* Enable before prefill. The verified step consumes the known anchor and returns up to
   three canonical IDs. Width must be 2. */
int qx_model_mtp_enable(qx_model *model);
int qx_model_mtp_step(qx_model *model,uint32_t anchor,unsigned width,unsigned remaining,
                      int stop_at_eos,uint32_t out[5],unsigned *emitted);
/* Process 1–32 consecutive tokens. The final three arguments must be NULL.
   After an error close the model and open a fresh one. A new model resets the DSP session. */
int qx_model_forward(qx_model *model, const uint32_t *ids, unsigned count,
                     const float *hyper_input, float *hyper_output, float *last_logits);
/* Select the finite maximum logit on the cDSP. trace_logits must be NULL. */
int qx_model_predict(qx_model *model,const uint32_t *ids,unsigned count,float *trace_logits,uint32_t *next);
/* Process up to 4096 tokens in layer order, using smaller slabs under memory pressure.
   Panel must be 32. Logits must be NULL.
   With next==NULL, advance all caches and omit the head. Otherwise return the final greedy token. */
int qx_model_prefill_slab(qx_model *model,const uint32_t *ids,unsigned count,unsigned panel,float *logits,uint32_t *next);
qx_model_stats qx_model_get_stats(const qx_model *model);
/* Successful cDSP heap requests. Includes graph-owned cache, activations, and transient scratch. */
int qx_model_dsp_memory(qx_model *model, uint64_t *retained_bytes, uint64_t *peak_bytes);
/* Largest successful HMX workspace request on this graph. */
int qx_model_dsp_vtcm(qx_model *model,uint64_t *peak_bytes);
/* A failed close retains ownership. Retry close before releasing the DSP session. */
int qx_model_close(qx_model *model);
#ifdef __cplusplus
}
#endif
#endif
