#include "dma.h"
#include <AEEStdErr.h>
#include <HAP_perf.h>
#include <hexagon_protos.h>
#include <qurt_user_dma.h>
#pragma weak qurt_user_dma_dmsyncht

enum { DMA_IDLE=0, DMA_RUNNING=1, DMA_STATUS_MASK=3 };
_Static_assert(offsetof(qx_dma,source)==8 && offsetof(qx_dma,destination)==12,"v81 1-D descriptor layout");

int qx_dma_open(qx_dma *dma) {
    if (!dma || ((uintptr_t)dma&127) || dma->active) return AEE_EBADPARM;
    dma->ready=0;
    if (!qurt_user_dma_dmsyncht) return AEE_EUNSUPPORTED;
    int rc=qurt_user_dma_dmsyncht();
    if (rc) return rc;
    dma->engine_status=Q6_R_dmpoll();
    if ((dma->engine_status&DMA_STATUS_MASK)!=DMA_IDLE) return AEE_EBADSTATE;
    dma->ready=1;
    return 0;
}

static int range(const void *base,size_t extent,size_t offset,size_t length) {
    return base && offset<=extent && length<=extent-offset &&
           (uintptr_t)base<=UINTPTR_MAX-(extent-1) && !(((uintptr_t)base+offset)&127);
}
int qx_dma_start(qx_dma *dma,const void *source,size_t source_bytes,size_t source_offset,
                 void *vtcm,size_t grant_bytes,size_t vtcm_offset,size_t length) {
    if (!dma || !dma->ready || dma->active || !length || (length&127) || length>0xffffffu ||
        !range(source,source_bytes,source_offset,length) || !range(vtcm,grant_bytes,vtcm_offset,length))
        return AEE_EBADPARM;
    uintptr_t src=(uintptr_t)source+source_offset,dst=(uintptr_t)vtcm+vtcm_offset;
    if ((src<=dst && dst-src<length) || (dst<src && src-dst<length)) return AEE_EBADPARM;
    dma->engine_status=Q6_R_dmpoll();
    if ((dma->engine_status&DMA_STATUS_MASK)!=DMA_IDLE) return AEE_EBADSTATE;
    dma->next=0;
    // The length and the two cache bypass bits describe one uncompressed 1-D transfer.
    dma->control=(uint32_t)length | (3u<<28);
    dma->source=src;
    dma->destination=dst;
    dma->active=1;
    __asm__ volatile("release(%0):at" : : "r"(dma) : "memory");
    Q6_dmstart_A(dma);
    return 0;
}
int qx_dma_wait(qx_dma *dma,unsigned timeout_us) {
    if (!dma || !dma->active || !timeout_us) return AEE_EBADPARM;
    uint64_t start=HAP_perf_get_time_us();
    do {
        dma->engine_status=Q6_R_dmpoll();
        unsigned status=dma->engine_status&DMA_STATUS_MASK;
        if (status==DMA_IDLE && (dma->control>>31)) {
            int rc=qurt_user_dma_dmsyncht();
            if (!rc) dma->active=0;
            return rc;
        }
        if (status!=DMA_IDLE && status!=DMA_RUNNING) return AEE_EFAILED;
    } while (HAP_perf_get_time_us()-start<timeout_us);
    return AEE_EEXPIRED;
}
