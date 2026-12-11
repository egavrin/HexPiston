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

/* QB_DMA64. The mapping table lives for the session. A worker owns dma64[i] and two chunks of VTCM. */
#include <HAP_mem.h>
#include <hexagon_protos.h>
#include "../compact_workers.h"
enum { D64_MAPS=64, D64_TIMEOUT_US=100000 };
static struct { int fd; uint64_t va,bytes; } d64_map[D64_MAPS];
static qx_dma d64_dma[8];
typedef struct {
    qb_dma64_request q;
    uint64_t source;
    const uint8_t *heap;
    uint8_t *vtcm;
    unsigned grant;
    uint64_t hash[8];
    uint32_t status[8],bad[8],observed[8],words[8],ran;
} d64_job;

static int d64_start(d64_job *j,qx_dma *dma,uint64_t offset,unsigned length,size_t dest) {
    if (j->heap) return qx_dma_start(dma,j->heap,j->q.bytes,offset,j->vtcm,j->grant,dest,length);
    return qx_dma_start64(dma,j->source+offset,j->vtcm,j->grant,dest,length);
}
static void d64_consume(d64_job *j,unsigned w,const uint32_t *v,uint64_t offset,unsigned length) {
    if (j->q.mode==QB_D64_RATE || j->q.mode==QB_D64_RATE32) { j->hash[w]+=v[0]; return; }
    for (unsigned i=0;i<length/4;++i) {
        uint64_t index=offset/4+i;
        if (j->q.mode==QB_D64_VERIFY) {
            if (v[i]!=j->q.seed+(uint32_t)index && !j->status[w]) {
                j->status[w]=AEE_EFAILED; j->bad[w]=(uint32_t)index; j->observed[w]=v[i];
            }
        } else j->hash[w]+=qb_d64_mix(v[i],index);
    }
    j->words[w]+=length/4;
}
static void d64_work(void *arg,unsigned w,unsigned count) {
    d64_job *j=arg;
    qx_dma *dma=d64_dma+w;
    unsigned chunk=j->q.chunk,chunks=(unsigned)(j->q.length/chunk);
    unsigned begin=chunks*w/count,end=chunks*(w+1)/count;
    size_t half[2]={(size_t)w*2*chunk,(size_t)w*2*chunk+chunk};
    __atomic_fetch_add(&j->ran,1,__ATOMIC_RELAXED);
    if (begin==end) return;
    int rc=qx_dma_open(dma);
    for (unsigned rep=0;!rc && rep<j->q.reps;++rep) {
        unsigned at=begin,which=0;
        rc=d64_start(j,dma,j->q.offset+(uint64_t)at*chunk,chunk,half[0]);
        while (!rc) {
            rc=qx_dma_wait(dma,D64_TIMEOUT_US);
            if (rc) break;
            unsigned next=at+1;
            if (next<end) rc=d64_start(j,dma,j->q.offset+(uint64_t)next*chunk,chunk,half[which^1]);
            d64_consume(j,w,(const uint32_t *)(j->vtcm+half[which]),j->q.offset+(uint64_t)at*chunk,chunk);
            if (next==end) break;
            at=next; which^=1;
        }
    }
    if (rc && !j->status[w]) j->status[w]=rc;
}
int qb_dma64_probe(qx_dsp_context *ctx,const void *input,size_t ni,void *output,size_t no) {
    if (ni!=sizeof(qb_dma64_request) || no!=sizeof(qb_dma64_result)) return AEE_EBADPARM;
    d64_job *j=memalign(128,sizeof(*j));
    if (!j) return AEE_ENOMEMORY;
    memset(j,0,sizeof(*j));
    memcpy(&j->q,input,ni);
    qb_dma64_result r={0};
    unsigned slot=D64_MAPS;
    for (unsigned i=0;i<D64_MAPS;++i) if (d64_map[i].va && d64_map[i].fd==j->q.fd) slot=i;
    if (j->q.mode==QB_D64_MAP) {
        r.stage=1;
        if (slot!=D64_MAPS) r.status=AEE_EBADSTATE;
        for (unsigned i=0;!r.status && i<D64_MAPS && slot==D64_MAPS;++i) if (!d64_map[i].va) slot=i;
        if (!r.status && slot==D64_MAPS) r.status=AEE_ENOMEMORY;
        if (!r.status) {
            HAP_mem_req_payload_t p;
            memset(&p,0,sizeof(p));
            p.request_id=HAP_MEM_MAP;
            p.mmap.len=j->q.bytes;
            p.mmap.prot=HAP_MEM_CACHE_NON_SHARED|HAP_PROT_READ|HAP_PROT_WRITE;
            p.mmap.flags=HAP_MEM_FLAGS_EXTENDED_MAP;
            p.mmap.fd=j->q.fd;
            uint64_t start=HAP_perf_get_time_us();
            r.status=HAP_mem_request(&p);
            r.map_us=HAP_perf_get_time_us()-start;
            if (!r.status && !p.mmap.dsp_va) r.status=AEE_EFAILED;
            if (!r.status) { d64_map[slot].fd=j->q.fd; d64_map[slot].va=p.mmap.dsp_va; d64_map[slot].bytes=j->q.bytes; }
            r.va=p.mmap.dsp_va;
        }
    } else if (j->q.mode==QB_D64_UNMAP) {
        r.stage=2;
        if (slot==D64_MAPS) r.status=AEE_EBADPARM;
        else {
            HAP_mem_req_payload_t p;
            memset(&p,0,sizeof(p));
            p.request_id=HAP_MEM_UNMAP;
            p.munmap.dsp_va=d64_map[slot].va;
            p.munmap.len=d64_map[slot].bytes;
            uint64_t start=HAP_perf_get_time_us();
            r.status=HAP_mem_request(&p);
            r.map_us=HAP_perf_get_time_us()-start;
            r.va=d64_map[slot].va;
            if (!r.status) memset(&d64_map[slot],0,sizeof(d64_map[slot]));
        }
    } else {
        compute_res_attr_t attr;
        unsigned resource=0,workers=j->q.workers,chunk=j->q.chunk;
        void *vtcm=NULL;
        uint8_t *heap=NULL;
        r.stage=3;
        if ((workers!=1 && workers!=8) || !chunk || (chunk&127) || chunk>65536 || !j->q.length ||
            j->q.length%chunk || !j->q.reps || j->q.mode>QB_D64_RATE32) r.status=AEE_EBADPARM;
        else if (j->q.mode==QB_D64_RATE32) {
            if (j->q.offset || j->q.length>j->q.bytes || j->q.bytes>(64u<<20)) r.status=AEE_EBADPARM;
            else if (!(heap=memalign(128,j->q.bytes))) r.status=AEE_ENOMEMORY;
            else { memset(heap,1,j->q.bytes); qurt_mem_cache_clean((qurt_addr_t)heap,j->q.bytes,QURT_MEM_CACHE_FLUSH,QURT_MEM_DCACHE); }
            j->heap=heap;
        } else if (slot==D64_MAPS || j->q.offset>d64_map[slot].bytes || j->q.length>d64_map[slot].bytes-j->q.offset)
            r.status=AEE_EBADPARM;
        else { j->source=d64_map[slot].va; r.va=j->source; }
        if (!r.status) {
            r.stage=4;
            if (!(r.status=HAP_compute_res_attr_init(&attr)) &&
                !(r.status=HAP_compute_res_attr_set_vtcm_param_v2(&attr,16u*chunk,0,0))) {
                resource=HAP_compute_res_acquire(&attr,100000);
                if (!resource) r.status=AEE_ENOMEMORY;
                else if (!(r.status=HAP_compute_res_attr_get_vtcm_ptr_v2(&attr,&vtcm,&j->grant)) && j->grant<16u*chunk)
                    r.status=AEE_EBADSTATE;
            }
        }
        if (!r.status) {
            r.stage=5;
            j->vtcm=vtcm;
            uint64_t start=HAP_perf_get_time_us();
            if (workers==1) d64_work(j,0,1);
            else qx_workers_run(ctx,d64_work,j);
            r.us=HAP_perf_get_time_us()-start;
            r.ran=j->ran;
            for (unsigned i=0;i<8;++i) {
                r.hash+=j->hash[i]; r.words+=j->words[i];
                if (j->status[i] && !r.status) { r.status=j->status[i]; r.bad_word=j->bad[i]; r.observed=j->observed[i]; }
            }
        }
        r.retained=qx_dma_any_active(d64_dma,8);
        r.engine_status=Q6_R_dmpoll();
        // A timed-out engine can still write VTCM. The PD keeps the lease until teardown.
        if (resource && !r.retained) HAP_compute_res_release(resource);
        if (!r.retained) free(heap);
    }
    for (unsigned i=0;i<D64_MAPS;++i) r.mappings+=d64_map[i].va!=0;
    memcpy(output,&r,sizeof(r));
    free(j);
    return 0;
}
