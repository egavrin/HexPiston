#include "wire.h"
#include "../dma.h"
#include <HAP_compute_res.h>
#include <HAP_perf.h>
#include <AEEStdErr.h>
#include <qurt_memory.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#pragma weak qurt_mem_cache_clean

static int consume(const uint32_t *buffer,unsigned words,unsigned seed,qb_dma_result *r) {
    for (unsigned j=0;j<words;++j) {
        uint32_t observed=buffer[j];
        if (observed!=seed+r->checked_words) return AEE_EFAILED;
        r->checksum+=observed;
        ++r->checked_words;
    }
    return 0;
}
int qb_dma_probe(const void *input,size_t ni,void *output,size_t no) {
    if (ni!=sizeof(qb_dma_request) || no!=sizeof(qb_dma_result)) return AEE_EBADPARM;
    qb_dma_request q;
    memcpy(&q,input,ni);
    if ((q.tile!=16384 && q.tile!=262144 && q.tile!=1048576) || (q.buffers!=1 && q.buffers!=2) ||
        q.seed>65535) return AEE_EBADPARM;
    qb_dma_result r={0};
    qx_dma *dma=memalign(128,sizeof(*dma));
    uint32_t *source=NULL;
    void *vtcm=NULL;
    compute_res_attr_t attr;
    unsigned resource=0,grant=0;
    r.stage=1;
    if (!dma) { r.status=AEE_ENOMEMORY; goto cleanup; }
    memset(dma,0,sizeof(*dma));
    if ((r.status=qx_dma_open(dma))) goto cleanup;
    r.stage=2;
    if ((r.status=HAP_compute_res_attr_init(&attr))) goto cleanup;
    if ((r.status=HAP_compute_res_attr_set_vtcm_param_v2(&attr,q.tile*q.buffers,0,0))) goto cleanup;
    resource=HAP_compute_res_acquire(&attr,100000);
    if (!resource) { r.status=AEE_ENOMEMORY; goto cleanup; }
    if ((r.status=HAP_compute_res_attr_get_vtcm_ptr_v2(&attr,&vtcm,&grant))) goto cleanup;
    r.grant=grant;
    if (!vtcm || grant<q.tile*q.buffers || ((uintptr_t)vtcm&127)) { r.status=AEE_EBADSTATE; goto cleanup; }
    r.stage=3;
    source=memalign(128,QB_DMA_BYTES);
    if (!source) { r.status=AEE_ENOMEMORY; goto cleanup; }
    for (unsigned i=0;i<QB_DMA_BYTES/4;++i) source[i]=q.seed+i;
    r.status=qurt_mem_cache_clean?qurt_mem_cache_clean((qurt_addr_t)source,QB_DMA_BYTES,
                                      QURT_MEM_CACHE_FLUSH_INVALIDATE,QURT_MEM_DCACHE):AEE_EUNSUPPORTED;
    if (r.status) goto cleanup;
    uint64_t start=HAP_perf_get_time_us();
    unsigned previous=0;
    for (unsigned offset=0;offset<QB_DMA_BYTES;offset+=q.tile) {
        unsigned dest=((offset/q.tile)%q.buffers)*q.tile;
        r.stage=4;
        uint64_t submitted=HAP_perf_get_time_us();
        if ((r.status=qx_dma_start(dma,source,QB_DMA_BYTES,offset,vtcm,grant,dest,q.tile))) break;
        unsigned verify=0;
        if (q.buffers==2 && offset)
            verify=consume((const uint32_t *)((uint8_t *)vtcm+previous),q.tile/4,q.seed,&r);
        r.stage=5;
        uint64_t waiting=HAP_perf_get_time_us();
        r.status=qx_dma_wait(dma,100000);
        uint64_t done=HAP_perf_get_time_us();
        r.wait_us+=done-waiting;
        r.transfer_us+=done-submitted;
        if (r.status) break;
        r.stage=6;
        if (q.buffers==1) verify=consume((const uint32_t *)((uint8_t *)vtcm+dest),q.tile/4,q.seed,&r);
        if (verify) { r.status=verify; break; }
        previous=dest;
    }
    if (!r.status && q.buffers==2)
        r.status=consume((const uint32_t *)((uint8_t *)vtcm+previous),q.tile/4,q.seed,&r);
    r.pipeline_us=HAP_perf_get_time_us()-start;
cleanup:
    if (dma) { r.engine_status=dma->engine_status; r.retained=dma->active; }
    if (!r.retained) {
        free(dma);
        free(source);
        if (resource) r.release_status=HAP_compute_res_release(resource);
    }
    // A timed-out engine can still access these allocations. The isolated PD owns them until teardown.
    memcpy(output,&r,sizeof(r));
    return 0;
}
