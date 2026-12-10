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
/* Read immediately after a successful expert call. Excludes VTCM and session worker buffers. */
size_t qx_dsp_expert_heap_bytes(const qx_dsp_context *ctx);
unsigned qx_dsp_workspace_bytes(const qx_dsp_context *ctx);

/* One GDN head uses up to 48 operand tiles and six temporary tiles. */
enum { QX_GDN_TOKENS=64, QX_GDN_WIDTH=128, QX_GDN_HMX_WORKSPACE=112*1024 };
int qx_dsp_gdn_workspace(qx_dsp_context *ctx,int *enabled);
void qx_dsp_gdn_matmul(qx_dsp_context *ctx,unsigned m,unsigned n,unsigned k,
                        const float *a,const float *b,float *dst);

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

/* Native compact rows use GGUF type IDs. Matmul expands at most 32 rows at a time. */
int qx_dsp_compact_matmul(qx_dsp_context *ctx, unsigned type, unsigned m, unsigned n, unsigned k,
                          const uint16_t *a, const void *weights, float *y);
/* Caller supplies a panel prepared on this context with K divisible by 256. */
int qx_dsp_compact_panel_matmul(qx_dsp_context *ctx,const qx_activation_panel *activations,
                                unsigned type,unsigned n,const void *weights,float *y);
/* Project m rows (1..32) from a versioned Q5_K head window. Logits are contiguous
   float[m][window->rows]. logit_count is the available output element count. */
int qx_dsp_q5_head_matmul(qx_dsp_context *ctx, const qx_q5_head_window *window,
                          unsigned m, const uint16_t *input, const void *encoded,
                          size_t encoded_bytes, float *logits, size_t logit_count);
int qx_dsp_dense_matmul(qx_dsp_context *ctx,unsigned version,unsigned type,unsigned m,unsigned n,unsigned k,
                        const uint16_t *input,const void *encoded,size_t bytes,float *out);
int qx_dsp_dense_hvx(unsigned version,unsigned type,unsigned n,unsigned k,const uint16_t *input,
                     const uint8_t *encoded,size_t bytes,float *out);
void qx_dsp_dense_tile(unsigned type,const uint8_t *block,unsigned lanes,unsigned group,uint16_t *out);
int qx_dsp_compact_expert(qx_dsp_context *ctx, unsigned m, const uint16_t *x,
                          const uint8_t *weights,const uint32_t types[3],float *y);
typedef struct { unsigned panels,handoffs; } qx_expert_dma_counts;
/* The caller holds a mapped bank lease until this call and its DMA transfers finish. */
int qx_dsp_staged_expert(qx_dsp_context *ctx,unsigned m,const uint16_t *x,
                         const uint8_t *weights,const uint32_t types[3],float *y,qx_expert_dma_counts *counts);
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
