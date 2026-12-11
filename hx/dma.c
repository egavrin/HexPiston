#include "dma.h"
#include <AEEStdErr.h>
#include <HAP_perf.h>
#include <hexagon_protos.h>
#include <qurt_memory.h>
#pragma weak qurt_mem_cache_clean

enum { DMA_IDLE=0, DMA_RUNNING=1, DMA_STATUS_MASK=3 };
_Static_assert(offsetof(qx_dma,source)==8 && offsetof(qx_dma,destination)==12 && offsetof(qx_dma,offset)==28,
               "v81 1-D and 2-D descriptor layout");

int qx_dma_open(qx_dma *dma) {
    if (!dma || ((uintptr_t)dma&127) || dma->active) return AEE_EBADPARM;
    dma->ready=0;
    // The unsigned PD exports no qurt_user_dma_dmsyncht (weak NULL, AEE_EUNSUPPORTED); the dm* instructions need no open.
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
/* One row of a type-10 2-D descriptor carries bits 32 to 39 of the source address. */
int qx_dma_start64(qx_dma *dma,uint64_t source,void *vtcm,size_t grant_bytes,size_t vtcm_offset,size_t length) {
    if (!dma || !dma->ready || dma->active || !length || (length&127) || length>0xffffffu || !source ||
        (source&127) || (source>>40) || source+length-1<source || !range(vtcm,grant_bytes,vtcm_offset,length))
        return AEE_EBADPARM;
    dma->engine_status=Q6_R_dmpoll();
    if ((dma->engine_status&DMA_STATUS_MASK)!=DMA_IDLE) return AEE_EBADSTATE;
    dma->next=0;
    dma->control=(uint32_t)length | (1u<<24) | (3u<<28);
    dma->source=(uint32_t)source;
    dma->destination=(uint32_t)((uintptr_t)vtcm+vtcm_offset);
    dma->type=10u | (uint32_t)(source>>32)<<8;
    dma->rows=(uint32_t)length | (1u<<24);
    dma->stride=(uint32_t)length<<8;
    dma->offset=0;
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
            dma->active=0;
            return 0;
        }
        if (status!=DMA_IDLE && status!=DMA_RUNNING) return AEE_EFAILED;
    } while (HAP_perf_get_time_us()-start<timeout_us);
    return AEE_EEXPIRED;
}
int qx_dma_publish(const void *data,size_t bytes) {
    uintptr_t begin=(uintptr_t)data&~(uintptr_t)127,end=((uintptr_t)data+bytes+127)&~(uintptr_t)127;
    if (!qurt_mem_cache_clean) return AEE_EUNSUPPORTED;
    return qurt_mem_cache_clean((qurt_addr_t)begin,end-begin,QURT_MEM_CACHE_FLUSH,QURT_MEM_DCACHE);
}
