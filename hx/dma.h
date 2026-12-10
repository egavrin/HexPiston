#ifndef QX_DMA_H
#define QX_DMA_H
#include <stddef.h>
#include <stdint.h>
/* One owner on one DSP thread. Keep this object and both buffers live while active.
   The caller owns a valid VTCM lease and publishes the DDR source before submission. */
typedef struct __attribute__((aligned(128))) {
    uint32_t next;
    volatile uint32_t control;
    uint32_t source,destination;
    unsigned ready,active,engine_status;
} qx_dma;
#ifdef __cplusplus
extern "C" {
#endif
int qx_dma_open(qx_dma *dma);
int qx_dma_start(qx_dma *dma,const void *source,size_t source_bytes,size_t source_offset,
                 void *vtcm,size_t grant_bytes,size_t vtcm_offset,size_t length);
int qx_dma_wait(qx_dma *dma,unsigned timeout_us);
static inline int qx_dma_any_active(const qx_dma *dma,unsigned count) {
    for (unsigned i=0;i<count;++i) if (dma[i].active) return 1;
    return 0;
}
#ifdef __cplusplus
}
#endif
#endif
