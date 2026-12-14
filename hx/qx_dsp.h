#ifndef QX_DSP_H
#define QX_DSP_H
#include <stdint.h>
#include <stddef.h>
#include "qx_q5_head.h"
#include "qx_dense_layout.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qx_dsp_context qx_dsp_context;
/* Private compute descriptor. The pack and wire validators still accept
   only individual v1 windows. A run never uses the one-window pick buffer. */
enum { QX_DSP_Q5_RUN=0x51585231, QX_DSP_Q5_WINDOWS=8 };
static inline size_t qx_dsp_q5_bytes(const qx_q5_head_window *w) {
    if (!w || w->version!=QX_DSP_Q5_RUN) return qx_q5_head_bytes(w);
    if (w->first_row%QX_Q5_HEAD_WINDOW || w->first_row>=QX_Q5_HEAD_ROWS ||
        w->rows<2*QX_Q5_HEAD_WINDOW || w->rows>QX_DSP_Q5_WINDOWS*QX_Q5_HEAD_WINDOW ||
        w->rows%QX_Q5_HEAD_WINDOW || w->rows>QX_Q5_HEAD_ROWS-w->first_row) return 0;
    return (size_t)w->rows*QX_Q5_HEAD_ROW_BYTES;
}
/* Read immediately after a successful expert call. Excludes VTCM and session worker buffers. */
size_t qx_dsp_expert_heap_bytes(const qx_dsp_context *ctx);
unsigned qx_dsp_workspace_bytes(const qx_dsp_context *ctx);

/* One GDN head uses up to 48 operand tiles and six temporary tiles. */
enum { QX_GDN_TOKENS=64, QX_GDN_WIDTH=128, QX_GDN_HMX_WORKSPACE=112*1024 };
int qx_dsp_gdn_workspace(qx_dsp_context *ctx,int *enabled);
void qx_dsp_gdn_matmul(qx_dsp_context *ctx,unsigned m,unsigned n,unsigned k,
                        const float *a,const float *b,float *dst);
/* Compute both products with one packing of the shared right input b. */
void qx_dsp_gdn_matmul_pair(qx_dsp_context *ctx,unsigned m,unsigned n,unsigned k,
                            const float *a0,const float *a1,const float *b,float *dst0,float *dst1);

/* A normalized, rotated Qwen4 query with 16 interleaved 256-channel
   query/gate pairs. keep selects complete four-token groups at this position.
   Supply 1..32 rows or 2/4/6/8 consecutive complete 32-row panels.
   On zero, retry smaller panels or FP32 using these same prepared queries.
   A declined call can already have written part of the output. */
typedef struct {
    const float *q;
    float *out;
    const uint8_t *keep;
    unsigned pos;
} qx_qsa_row;
int qx_dsp_qsa_prefill(qx_dsp_context *ctx,const uint16_t *kv,const qx_qsa_row *rows,unsigned count);
/* DFlash2 has 16 ungated heads of width 128 and a causal sliding window.
   q is already normalized and rotated. Zero requests FP32 fallback. */
int qx_dsp_draft_attention(qx_dsp_context *ctx,const uint16_t *kv,const float *q,float *out,unsigned pos,unsigned count);

/* These functions run on the DSP during a synchronous graph or matrix command. */
/* Prepare at most 32 activation rows. Consume the panel before another prepare on this context. */
typedef struct {
    const uint16_t *input;
    unsigned rows, k;
    int prepacked;
} qx_activation_panel;
int qx_dsp_prepare_panel(qx_dsp_context *ctx,unsigned rows,unsigned k,const uint16_t *a,qx_activation_panel *panel);
void qx_dsp_panel_matmul(qx_dsp_context *ctx,const qx_activation_panel *panel,unsigned n,
                         const uint16_t *weights,float *out,unsigned stride);
int qx_dsp_matmul(qx_dsp_context *ctx, uint32_t m, uint32_t n, uint32_t k,
                  const uint16_t *a, const uint16_t *b, float *c);
int qx_dsp_expert(qx_dsp_context *ctx, uint32_t m, uint32_t hidden, uint32_t intermediate,
                  const uint16_t *x, const uint16_t *gate, const uint16_t *up,
                  const uint16_t *down, float *y);

/* Materialized inputs and outputs retain their original bounds. Scattered
   projections and expert reductions can use a larger grant without extra DDR. */
enum { QX_PREFILL_MAX_ROWS=256, QX_GRAPH_MAX_ROWS=512 };
/* Tiled Q8_0/K or raw BF16 weights. Return 1 after writing all m*n results,
   0 for the small-workspace fallback, or a negative workspace error.
   Accepts 7..QX_PREFILL_MAX_ROWS rows. */
int qx_dsp_tiled_prefill(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                         const uint16_t *input,const uint8_t *weights,float *out);
/* Disjoint FP32 result rows and FP32 source rows, up to QX_GRAPH_MAX_ROWS.
   All inputs are packed before the first result, so in-place use is safe.
   A nonzero packed flag requires the preceding call to have completed on
   the same locked grant, with the same unchanged rows, m and k, and no
   intervening workspace users. */
int qx_dsp_tiled_rows(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                      const float *const *input,const uint8_t *weights,float *const *output,int packed);
/* Complete RMS, 8192 x 260 projection and activated gates for full graph
   panels. The RMS factor of each 2048-channel stream goes to scale.
   The normalized rows themselves are not stored. With a result row, first
   add down[256+h]*result to stream h of hyper, as the previous mixer's
   injection. If one row has a result, all rows must have one. All row
   buffers are disjoint and 128-byte aligned. */
typedef struct { float *hyper; const float *result; float scale[4]; float *down; } qx_hyper_row;
int qx_dsp_hyper_down(qx_dsp_context *ctx,unsigned type,unsigned m,qx_hyper_row *rows,
                      const float *gain,const uint8_t *weights);
/* Complete 256-to-8192 expansion for up to QX_GRAPH_MAX_ROWS. Consume the four
   2048-channel streams in order and write only the final mixed rows.
   With a gain, the normalized input is (hyper*scale)*gain, as rounded by
   qx_dsp_hyper_down. A NULL gain reads the hyper rows as normalized input.
   Inputs, outputs and weights must be disjoint. */
int qx_dsp_tiled_mix(qx_dsp_context *ctx,unsigned type,unsigned m,const float *const *down,
                     const uint8_t *weights,const qx_hyper_row *norm,const float *gain,float *const *mixed);
/* Supply disjoint 2048-element accumulators. If every partial is
   128-byte aligned and non-null, store the unscaled HMX output there
   instead. A zero return leaves all destinations untouched for retry. */
typedef struct {
    const uint16_t *input;
    float *result;
    float scale;
    uint16_t *partial; /* Optional aligned HMX row for a later ordered sum. */
} qx_expert_row;
int qx_dsp_accumulate_expert(qx_dsp_context *ctx,unsigned m,const qx_expert_row *rows,
                             const uint8_t *weights,const uint32_t types[3]);
/* Native compact rows use GGUF type IDs. Matmul expands at most 32 rows at a time. */
int qx_dsp_compact_matmul(qx_dsp_context *ctx, unsigned type, unsigned m, unsigned n, unsigned k,
                          const uint16_t *a, const void *weights, float *y);
/* Caller supplies a panel prepared on this context with K divisible by 256. */
int qx_dsp_compact_panel_matmul(qx_dsp_context *ctx,const qx_activation_panel *activations,
                                unsigned type,unsigned n,const void *weights,float *y);
/* Project m rows (1..32) from a versioned Q5_K head window. Logits are contiguous
   float[m][window->rows]. logit_count is the available output element count.
   Pass NULL or reuse an initially empty panel within one command with unchanged input. */
typedef struct { float logit; uint32_t token; } qx_q5_head_pick;
int qx_dsp_q5_head_matmul(qx_dsp_context *ctx, const qx_q5_head_window *window,
                          unsigned m, const uint16_t *input, const void *encoded,
                          size_t encoded_bytes, float *logits, size_t logit_count,
                          qx_activation_panel *panel,qx_q5_head_pick *pick);
int qx_dsp_dense_matmul(qx_dsp_context *ctx,unsigned version,unsigned type,unsigned m,unsigned n,unsigned k,
                        const uint16_t *input,const void *encoded,size_t bytes,float *out);
/* Prepare shared activations with optional workspace for eight IQ4_XS weight tiles. */
int qx_dsp_prepare_dense_panel(qx_dsp_context *ctx,unsigned rows,unsigned k,const uint16_t *a,qx_activation_panel *panel);
/* Consume a panel prepared on this context in the same graph command. */
int qx_dsp_dense_panel_matmul(qx_dsp_context *ctx,const qx_activation_panel *panel,
                              unsigned version,unsigned type,unsigned n,const void *encoded,size_t bytes,float *out);
/* Acquire or check the staging workspace for a valid versioned dense input width. */
int qx_dsp_dense64_workspace(qx_dsp_context *ctx,unsigned k,int *enabled);
int qx_dsp_dense_matmul64(qx_dsp_context *ctx,unsigned version,unsigned type,unsigned m,unsigned n,unsigned k,
                          const uint16_t *input,const void *encoded,size_t bytes,float *out,
                          int stage_weights,uint32_t *prepared);
/* Benchmark-only extension for 65 to 128 activation rows. */
int qx_dsp_dense_matmul128(qx_dsp_context *ctx,unsigned version,unsigned type,unsigned m,unsigned n,unsigned k,
                           const uint16_t *input,const void *encoded,size_t bytes,float *out,
                           int stage_weights,uint32_t *prepared);
int qx_dsp_dense_hvx(unsigned version,unsigned type,unsigned n,unsigned k,const uint16_t *input,
                     const uint8_t *encoded,size_t bytes,float *out);
void qx_dsp_dense_tile(unsigned type,const uint8_t *block,unsigned lanes,unsigned group,uint16_t *out);
int qx_dsp_compact_expert(qx_dsp_context *ctx, unsigned m, const uint16_t *x,
                          const uint8_t *weights,const uint32_t types[3],float *y);
/* An expert record at a 40-bit DSP address of an extended FD mapping, which only DMA reads.
   A failed transfer fails the call. A record that the integer path declines goes to the heap through VTCM first. */
int qx_dsp_extended_expert(qx_dsp_context *ctx,unsigned m,const uint16_t *x,uint64_t source,uint32_t bytes,
                           const uint32_t types[3],float *y);
typedef struct { unsigned panels,handoffs; } qx_expert_dma_counts;
/* The caller holds a mapped bank lease until this call and its DMA transfers finish. */
int qx_dsp_staged_expert(qx_dsp_context *ctx,unsigned m,const uint16_t *x,
                         const uint8_t *weights,const uint32_t types[3],float *y,qx_expert_dma_counts *counts);
/* Routed experts of build A (IQ2_XXS, IQ2_XXS, IQ3_S) or build B (Q2_K, Q2_K, and Q2_K, Q3_K or Q4_K) stream
   through worker tiles. */
static inline int qx_dsp_routed_tile_types(const uint32_t types[3]) {
    return (types[0]==16 && types[1]==16 && types[2]==21) ||
           (types[0]==10 && types[1]==10 && types[2]>=10 && types[2]<=12);
}
/* Pass counts when the slab holds a mapped bank lease and can use staged DMA.
   For a qualified wide batch, wide_tiles counts the weight tiles prepared once across all panels. */
int qx_dsp_slab_expert(qx_dsp_context *ctx,unsigned m,int shared,const uint16_t *x,
                       const uint8_t *weights,const uint32_t types[3],float *y,qx_expert_dma_counts *counts,
                       uint32_t *wide_tiles);
/* Benchmark-only prototype for two activation panels of one compact expert. */
int qx_dsp_wide_expert(qx_dsp_context *ctx,unsigned m,int shared,const uint16_t *x,const uint8_t *weights,
                       const uint32_t types[3],float *y,int stage_weights,uint32_t *prepared);
unsigned qx_dsp_row_bytes(unsigned type,unsigned cols);
int qx_dsp_decode_f32(unsigned type,const void *src,unsigned count,float *out);

/* The graph module supplies strong definitions. Each DSP session owns one state pointer. */
int qx_dsp_graph_command(qx_dsp_context *ctx, void **state, uint32_t opcode,
                         const void *input, size_t input_bytes, void *output, size_t output_bytes);
int qx_dsp_graph_close(void *state);
#ifdef __cplusplus
}
#endif
#endif
