#ifndef QX_MODEL_H
#define QX_MODEL_H
#include "qx_hmx.h"
#include "qx_weights.h"
#ifdef __cplusplus
extern "C" {
#endif

#ifdef QX_OPPO_PRODUCTION
enum { QX_OPPO_MTP_WIDTH=2 };
#endif

/* GGUF type IDs occupy 0..31. Index 32 reports expanded FP16 input. */
enum { QX_DENSE_FORMATS=33 };
typedef struct {
    uint64_t calls,direct_calls,us,input_rows,output_channels,weight_bytes;
} qx_dense_counter;
typedef struct { qx_dense_counter by_type[QX_DENSE_FORMATS]; } qx_dense_profile;

typedef struct qx_model qx_model;
typedef struct {
    uint64_t routed_batches, routed_reads, routed_groups, routed_ready_experts, routed_overlap_us, routed_peak_batch;
    uint64_t routed_read_wall_us, routed_ready_rpc_us, routed_staged_bytes, routed_rpc_bytes, routed_map_fallbacks;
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
} qx_model_stats;
/* The caller owns both shards and the exclusive DSP session. Layer range is inclusive.
   Production requires context 4096, layers 0..39, and a verified QX_EXPERT_PACK path.
   Diagnostic builds accept context 1..4096 and any valid layer range. */
int qx_model_open(qx_model **out, qx_weights *trunk, qx_weights *ple, qx_hmx *hmx,
                  unsigned context, unsigned first_layer, unsigned last_layer);
/* Enable before prefill. The verified step consumes the known anchor and returns up to
   width+1 canonical IDs. Width is 2 in production and 2..4 in diagnostic builds. */
int qx_model_mtp_enable(qx_model *model);
int qx_model_mtp_step(qx_model *model,uint32_t anchor,unsigned width,unsigned remaining,
                      int stop_at_eos,uint32_t out[5],unsigned *emitted);
/* Process 1–32 consecutive tokens. Optional hyper inputs and outputs are [count,8192].
   Optional logits cover the last token only, and require last_layer == 39. Production
   requires all three optional arguments to be NULL. After an error close the model
   and open a fresh one. A new model resets the DSP session. */
int qx_model_forward(qx_model *model, const uint32_t *ids, unsigned count,
                     const float *hyper_input, float *hyper_output, float *last_logits);
/* Select the finite maximum logit on the cDSP in compact mode. Production requires
   trace_logits to be NULL. Diagnostic builds can return one full logit row. */
int qx_model_predict(qx_model *model,const uint32_t *ids,unsigned count,float *trace_logits,uint32_t *next);
/* Layer-major compact prefill for up to 2048 tokens. Production requires panel 32
   and NULL logits. Diagnostic builds accept panel sizes 1..32 and optional logits.
   With next==NULL, advance all caches and omit the head. Otherwise return the final greedy token. */
int qx_model_prefill_slab(qx_model *model,const uint32_t *ids,unsigned count,unsigned panel,float *logits,uint32_t *next);
#ifndef QX_OPPO_PRODUCTION
/* Optional layer fixture capture. The directory must exist and outlive the model. */
void qx_model_trace(qx_model *model, const char *directory);
/* Capture each layer's last-token residual and routing IDs, plus the final projection input and logits. */
void qx_model_prefill_trace(qx_model *model, const char *directory);
/* Enable cumulative dense profiling and read the current counters. */
int qx_model_dense_profile(qx_model *model,qx_dense_profile *profile);
#endif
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
