#ifndef QX_COMPACT_WORKERS_H
#define QX_COMPACT_WORKERS_H
#include "qx_dsp.h"
#ifdef __cplusplus
extern "C" {
#endif
/* The FP16 decode paths use QX_WORKER_COUNT threads. qx_workers_run uses one thread for each HVX context. */
enum { QX_WORKER_PANEL=128, QX_WORKER_COUNT=4, QX_WORKER_MAX=8 };
typedef struct qx_compact_workers qx_compact_workers;
typedef void (*qx_decode_rows)(unsigned type,const uint8_t *raw,unsigned rows,unsigned k,uint16_t *out);
void qx_compact_decode_rows(unsigned type,const uint8_t *raw,unsigned rows,unsigned k,uint16_t *out);
qx_compact_workers *qx_workers_for_matrix(qx_dsp_context *,unsigned type,unsigned m,unsigned n,unsigned k);
uint16_t *qx_workers_submit(qx_compact_workers *,qx_decode_rows,unsigned type,const uint8_t *raw,
                            unsigned rows,unsigned k,unsigned stride,unsigned buffer,uint16_t *bank);
qx_compact_workers *qx_workers_for_dense(qx_dsp_context *);
void qx_workers_submit_dense(qx_compact_workers *,unsigned type,const uint8_t *raw,unsigned k,uint16_t *bank);
uint16_t *qx_expert_bank(qx_dsp_context *,unsigned k,unsigned buffer);
void qx_pack_expert_tiles(const uint16_t *,unsigned rows,unsigned k,uint16_t *bank);
void qx_consume_expert_tiles(qx_dsp_context *,const qx_activation_panel *,unsigned n,const uint16_t *bank,
                             float *dst,unsigned stride);
void qx_compact_expert_pair(qx_dsp_context *,const qx_activation_panel *,qx_compact_workers *,
                            const void *gate,const void *up,uint16_t *middle);
int qx_compact_expert_dma(qx_dsp_context *,const qx_activation_panel *,qx_compact_workers *,
                          const uint8_t *const weights[3],const uint32_t types[3],uint16_t *middle,float *y,
                          qx_expert_dma_counts *counts);
void qx_consume_expert_pair(qx_dsp_context *,const qx_activation_panel *,const uint16_t *bank,
                            __fp16 *gate,uint16_t *middle,unsigned stride);
void qx_workers_finish(qx_compact_workers *);
/* Run job(arg,index,count) for each index below count, and wait. Without a worker pool, count is 1. */
typedef void (*qx_worker_job)(void *arg,unsigned index,unsigned count);
/* An asynchronous job uses all available HVX contexts. The owner must join
   it before changing the argument, reusing a bank or dispatching another job. */
void qx_workers_start_job(qx_compact_workers *,qx_worker_job,void *);
void qx_workers_join_job(qx_compact_workers *);
void qx_workers_run(qx_dsp_context *,qx_worker_job,void *arg);
/* Convert m half rows to qx_int_row storage. Nonzero declines the
   entire batch, including rows completed before a non-finite input. */
int qx_dsp_prepare_int_rows(qx_dsp_context *,const uint16_t *input,unsigned m,unsigned k,void *rows);
/* Project m prepared rows (1 to QX_INT_MAX_ROWS per group) through n raw GGUF rows of an integer or float type with an HVX row kernel.
   Row j writes out[j*stride] to out[j*stride+n-1]. */
void qx_int_rows_matmul(unsigned type,unsigned n,unsigned k,const uint8_t *raw,const void *rows,unsigned m,
                        float *out,size_t stride);
/* Run qx_int_rows_matmul on the workers and stream the weight rows through VTCM when it is available. */
int qx_dsp_int_rows(qx_dsp_context *,unsigned type,unsigned n,unsigned k,const uint8_t *raw,size_t row_bytes,
                    const void *rows,unsigned m,float *y);
/* Run k_tile_matmul over n tiled rows (a multiple of 32) on the workers. row_bytes is the GGUF row size. */
int qx_dsp_int_tiles(qx_dsp_context *,unsigned type,unsigned n,unsigned k,const uint8_t *tiles,size_t row_bytes,
                     const void *rows,unsigned m,float *y);
/* Project m FP16 rows (1 to QX_INT_MAX_ROWS per group) on the integer or float HVX path. Returns nonzero when it wrote y or set *rc.
   Returns zero for a type without that path, a non-finite row, or a failed allocation.
   For a tiled matrix, temporary may supply m aligned qx_int_row slots for
   a one-use input. NULL uses the session's prepared-row cache. */
int qx_dsp_int_matmul(qx_dsp_context *,unsigned type,unsigned m,unsigned n,unsigned k,const uint16_t *input,
                      const uint8_t *raw,unsigned stride,float *y,int *rc,void *temporary);
#ifdef __cplusplus
}
#endif
#endif
