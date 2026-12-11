#ifndef QX_DMA_H
#define QX_DMA_H
#include <stddef.h>
#include <stdint.h>
/* One owner on one DSP thread. Keep this object and both buffers live while active.
   The caller owns a valid VTCM lease and publishes the DDR source before submission.
   The transfer bypasses the DSP data cache and reads DDR. A buffer that the DSP CPU wrote is a valid source
   only after qx_dma_publish, and it stays allocated until no descriptor that reads it is active.
   Host-written FastRPC buffers need no publish. */
typedef struct __attribute__((aligned(128))) {
    uint32_t next;
    volatile uint32_t control;
    uint32_t source,destination;
    /* Words 4 to 7 of a v81 2-D descriptor. Only qx_dma_start64 uses them. */
    uint32_t type,rows,stride,offset;
    unsigned ready,active,engine_status;
} qx_dma;
#ifdef __cplusplus
extern "C" {
#endif
int qx_dma_open(qx_dma *dma);
int qx_dma_start(qx_dma *dma,const void *source,size_t source_bytes,size_t source_offset,
                 void *vtcm,size_t grant_bytes,size_t vtcm_offset,size_t length);
/* Kernels see the weights of an extended record as offsets from this address, which the CPU never reads.
   shortcut: a sentinel pointer keeps the kernel interfaces, pass offsets if more kernels take extended records. */
#define QX_EXTENDED_BASE ((const uint8_t *)(uintptr_t)4096)
/* Move length bytes from a 40-bit DSP address, such as an extended FD mapping that the CPU cannot read. */
int qx_dma_start64(qx_dma *dma,uint64_t source,void *vtcm,size_t grant_bytes,size_t vtcm_offset,size_t length);
int qx_dma_wait(qx_dma *dma,unsigned timeout_us);
/* Write the dirty cache lines of a DSP-written buffer to DDR, rounded out to whole 128-byte lines. */
int qx_dma_publish(const void *data,size_t bytes);
static inline int qx_dma_any_active(const qx_dma *dma,unsigned count) {
    for (unsigned i=0;i<count;++i) if (dma[i].active) return 1;
    return 0;
}
#ifdef __cplusplus
}
#endif
#endif
