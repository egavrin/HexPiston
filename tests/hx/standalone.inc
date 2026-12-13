/* Standalone simulation stubs for the QuRT resource and worker APIs. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <AEEStdErr.h>
#include <HAP_compute_res.h>
#include <HAP_power.h>
#include "kernel.h"
#include "compact_workers.h"

enum { VTCM_BYTES=8u<<20, RESOURCE=5 };
#ifdef QX_SIM_HMX
static uint8_t *vtcm;
#else
static uint8_t vtcm[VTCM_BYTES] __attribute__((aligned(4096)));
#endif
static unsigned held,available=VTCM_BYTES,acquires,releases,locks,unlocks,power_up,power_down;
static void *power_context;
int compute_resource_attr_init(compute_res_attr_t *attr) { memset(attr,0,sizeof(*attr)); return 0; }
int compute_resource_attr_set_vtcm_param(compute_res_attr_t *attr,unsigned size,unsigned char single) {
    (void)single; memcpy(attr,&size,sizeof(size)); return 0;
}
int compute_resource_attr_set_hmx_param(compute_res_attr_t *attr,unsigned char enable) { (void)attr; (void)enable; return 0; }
#ifdef QX_SIM_TABLE_PAGES
static unsigned large_pages,wide_grants,reject_pages;
int compute_resource_attr_set_vtcm_param_v2(compute_res_attr_t *attr,unsigned size,unsigned page,unsigned minimum) {
    assert(size==VTCM_BYTES && page==(256u<<10) && !minimum);
    ++large_pages;
    if (reject_pages) return AEE_EUNSUPPORTED;
    memcpy(attr,&size,sizeof(size));
    return 0;
}
int compute_resource_attr_get_vtcm_ptr_v2(compute_res_attr_t *attr,void **ptr,unsigned *bytes) {
    memcpy(bytes,attr,sizeof(*bytes));
    assert(*bytes==VTCM_BYTES && !reject_pages);
    *ptr=vtcm; ++wide_grants;
    return 0;
}
#endif
void *compute_resource_attr_get_vtcm_ptr(compute_res_attr_t *attr) { (void)attr; return vtcm; }
int compute_resource_query_VTCM(unsigned app,unsigned *total,compute_res_vtcm_page_t *total_layout,
                                unsigned *avail,compute_res_vtcm_page_t *avail_layout) {
    (void)app; (void)total_layout; (void)avail_layout;
    *total=VTCM_BYTES;
    *avail=held?0:available;
#ifdef QX_SIM_TABLE_PAGES
    *avail_layout=(compute_res_vtcm_page_t){.block_size=available,.page_list_len=1,
                    .page_list={{.page_size=1048576,.num_pages=8}}};
#endif
    return 0;
}
unsigned compute_resource_acquire(compute_res_attr_t *attr,unsigned timeout) {
    unsigned size;
    memcpy(&size,attr,sizeof(size));
    (void)timeout;
    assert(!held && size<=available);
    ++acquires;
    return held=RESOURCE;
}
int compute_resource_release(unsigned id) { assert(held==id); held=0; ++releases; return 0; }
int compute_resource_hmx_lock2(unsigned id,compute_res_hmx_type_t type) { (void)type; assert(held==id); ++locks; return 0; }
int compute_resource_hmx_unlock2(unsigned id,compute_res_hmx_type_t type) { (void)type; assert(held==id); ++unlocks; return 0; }
/* The HMX power vote must come and go from one client context. */
int HAP_power_set(void *context,HAP_power_request_t *request) {
    if (request->type!=HAP_power_set_HMX) return 0;
    if (request->hmx.power_up) {
        assert(!power_context);
        power_context=context;
        ++power_up;
    } else {
        assert(context==power_context);
        power_context=NULL;
        ++power_down;
    }
    return 0;
}
int qx_dma_open(qx_dma *d) { (void)d; return 0; }
int qx_dma_publish(const void *data,size_t bytes) { (void)data; (void)bytes; return 0; }
#ifdef QX_SIM_EXTENDED
#define SIM_EXPERT_VA (UINT64_C(1)<<36)
static const uint8_t *sim_expert;
static size_t sim_bytes,sim_read;
static unsigned sim_transfers,sim_start_fail,sim_wait_fail;
static unsigned sim_fail_after,sim_overlap,sim_async_jobs;
static int sim_poison_dma;
static qx_dma *sim_pending;
static uint8_t *sim_dst;
static size_t sim_from,sim_length;
#ifdef QX_SIM_TIME_WORKERS
#include <hexagon_sim_timer.h>
static uint64_t sim_dma_begin;
static unsigned sim_during_work,sim_largest_next;
#endif
int qx_dma_start64(qx_dma *d,uint64_t s,void *v,size_t gb,size_t vo,size_t n) {
    assert(d && !d->active && sim_expert && s>=SIM_EXPERT_VA && s+n<=SIM_EXPERT_VA+sim_bytes);
    assert(!((s|vo|n)&127) && n && vo+n<=gb && (uint8_t *)v>=vtcm && (uint8_t *)v+gb<=vtcm+VTCM_BYTES);
    if (sim_start_fail && sim_transfers>=sim_fail_after) return AEE_EFAILED;
    assert(!sim_pending);
    sim_pending=d;
    ++sim_transfers;
    sim_dst=(uint8_t *)v+vo;
    /* A DMA write can destroy the previous record immediately. Its
       replacement is not guaranteed to be complete until the wait. */
    if (sim_poison_dma) memset(sim_dst,0xc3,n);
    sim_from=(size_t)(s-SIM_EXPERT_VA);
    sim_length=n;
    d->active=1;
#ifdef QX_SIM_TIME_WORKERS
    if (sim_transfers>1 && n>sim_largest_next) sim_largest_next=n;
    sim_dma_begin=hexagon_sim_read_pcycles();
#endif
    return 0;
}
int qx_dma_wait(qx_dma *d,unsigned timeout_us) {
    assert(d->active && timeout_us);
    assert(sim_pending==d);
    if (sim_wait_fail && sim_transfers>sim_fail_after) return AEE_EEXPIRED;
#ifdef QX_SIM_TIME_WORKERS
    /* A worker projection takes thousands of cycles. Reject back-to-back
       starts and waits that leave the entire DMA on the critical path. */
    if (sim_transfers>1 && hexagon_sim_read_pcycles()-sim_dma_begin>500) ++sim_during_work;
#endif
    sim_pending=NULL;
    memcpy(sim_dst,sim_expert+sim_from,sim_length);
    sim_read+=sim_length;
    d->active=0;
    return 0;
}
#else
int qx_dma_start64(qx_dma *d,uint64_t s,void *v,size_t gb,size_t vo,size_t n) { abort(); }
int qx_dma_wait(qx_dma *d,unsigned timeout_us) { abort(); }
#endif
int qx_dma_start(qx_dma *d,const void *s,size_t sb,size_t so,void *v,size_t gb,size_t vo,size_t n) { abort(); }
qx_compact_workers *qx_workers_for_matrix(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k) { return NULL; }
/* In the projection test, defer writes until join. This checks bank lifetime
   and panel partitioning without relying on QuRT scheduling in the simulator. */
#ifdef QX_SIM_TIME_WORKERS
#include <hexagon_sim_timer.h>
static uint64_t worker_cycles,async_longest,async_total;
/* The callback runs at join in this fixture. Tile progress during the
   interval measures whether the owner had independent HMX work. */
static const qx_dsp_context *watch_tiles;
static uint64_t submitted_tiles,uncovered_cycles;
static unsigned idle_dispatches;
#endif
static unsigned worker_count,sim_worker_runs;
static qx_worker_job pending;
static void *pending_arg;
void qx_workers_run(qx_dsp_context *ctx,qx_worker_job job,void *arg) {
    assert(!pending && job);
    ++sim_worker_runs;
#ifdef QX_SIM_EXTENDED
    if (sim_pending) ++sim_overlap;
#endif
    unsigned count=worker_count ? worker_count : 1;
#ifdef QX_SIM_TIME_WORKERS
    uint64_t start=hexagon_sim_read_pcycles();
#endif
    for (unsigned i=count;i;--i) job(arg,i-1,count);
#ifdef QX_SIM_TIME_WORKERS
    if (worker_count) worker_cycles+=hexagon_sim_read_pcycles()-start;
#endif
}
qx_compact_workers *qx_workers_for_dense(qx_dsp_context *ctx) {
    return worker_count ? (qx_compact_workers *)&worker_count : NULL;
}
void qx_workers_start_job(qx_compact_workers *p,qx_worker_job j,void *arg) {
    assert(worker_count && !pending && j);
    ++sim_worker_runs;
#ifdef QX_SIM_EXTENDED
    ++sim_async_jobs;
    if (sim_pending) ++sim_overlap;
#endif
#ifdef QX_SIM_TIME_WORKERS
    if (watch_tiles) submitted_tiles=watch_tiles->tiles;
#endif
    pending=j; pending_arg=arg;
}
void qx_workers_join_job(qx_compact_workers *p) {
    assert(pending);
#ifdef QX_SIM_TIME_WORKERS
    uint64_t start=hexagon_sim_read_pcycles(),longest=0;
#endif
    for (unsigned i=worker_count;i;--i) {
#ifdef QX_SIM_TIME_WORKERS
        uint64_t before=hexagon_sim_read_pcycles();
#endif
        pending(pending_arg,i-1,worker_count);
#ifdef QX_SIM_TIME_WORKERS
        uint64_t elapsed=hexagon_sim_read_pcycles()-before;
        if (elapsed>longest) longest=elapsed;
        async_total+=elapsed;
#endif
    }
#ifdef QX_SIM_TIME_WORKERS
    if (watch_tiles && submitted_tiles==watch_tiles->tiles) {
        ++idle_dispatches;
        uncovered_cycles+=longest;
    }
    async_longest+=longest;
    worker_cycles+=hexagon_sim_read_pcycles()-start;
#endif
    pending=NULL;
    pending_arg=NULL;
}
uint16_t *qx_workers_submit(qx_compact_workers *p,qx_decode_rows d,unsigned type,const uint8_t *raw,
                            unsigned count,unsigned k,unsigned stride,unsigned buffer,uint16_t *bank) { abort(); }
void qx_workers_submit_dense(qx_compact_workers *p,unsigned type,const uint8_t *raw,unsigned k,uint16_t *bank) { abort(); }
void qx_workers_finish(qx_compact_workers *p) { abort(); }

#ifdef QX_SIM_HMX
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
static void sim_enable_hmx(void) {
    SIM_ACQUIRE_HVX;
    hexagon_sim_init_timer();
    /* Standalone simulator only. Enable its matrix unit (SSR.XE2) and map
       the first eight MiB of the VTCM reported by the simulated core. */
    assert(__rdcfg(__tcm_size)>=VTCM_BYTES/1024);
    unsigned ssr;
    __asm__ volatile("%0 = ssr":"=r"(ssr));
    __asm__ volatile("ssr = %0\n isync"::"r"(ssr|(1u<<26)):"memory");
    vtcm=(uint8_t *)(__rdcfg(__vtcm_base)<<16);
    for (unsigned off=0;off<VTCM_BYTES;off+=1048576) add_translation(vtcm+off,vtcm+off,6);
}
#endif
