#include "kernel.h"
#include "wire.h"
#include "qx_rpc.h"
#include <AEEStdErr.h>
#include <HAP_dcvs.h>
#include <HAP_farf.h>
#include <HAP_perf.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#ifdef QX_BUILD_BENCH
#include "bench/wire.h"
int qb_dsp(qx_dsp_context *,uint32_t,const void *,size_t,void *,size_t);
#endif

#include "compact_workers.h"
typedef struct {
    void *graph;
    qx_compact_workers *workers;
    int workers_disabled;
    atomic_uint busy;
    qx_dma expert_dma;
    qx_dma stream_dma[QX_WORKER_MAX];
    qx_dsp_counters counters;
    qx_row_cache rows;
    qx_dsp_context ctx;
    float head_logits[QX_Q5_HEAD_WINDOW] __attribute__((aligned(128)));
} session;
#include "compact_workers.inc"

__attribute__((weak)) int qx_dsp_graph_command(qx_dsp_context *ctx,void **state,uint32_t op,
                                               const void *input,size_t ni,void *output,size_t no) {
    (void)ctx; (void)state; (void)op; (void)input; (void)ni; (void)output; (void)no;
    return AEE_EUNSUPPORTED;
}
__attribute__((weak)) int qx_dsp_graph_close(void *state) { (void)state; return 0; }

/* Maximum clocks and no sleep for the session. A failed vote sets its bit and leaves the default policy. */
static unsigned burst_votes(session *s) {
    HAP_power_request_t votes[4];
    memset(votes,0,sizeof(votes));
    votes[0].type=HAP_power_set_apptype;
    votes[0].apptype=HAP_POWER_COMPUTE_CLIENT_CLASS;
    HAP_power_dcvs_v3_payload *dcvs=&votes[1].dcvs_v3;
    votes[1].type=HAP_power_set_DCVS_v3;
    dcvs->set_dcvs_enable=TRUE;
    dcvs->dcvs_enable=FALSE;
    dcvs->set_bus_params=TRUE;
    dcvs->bus_params.target_corner=dcvs->bus_params.min_corner=dcvs->bus_params.max_corner=HAP_DCVS_VCORNER_MAX;
    dcvs->set_core_params=TRUE;
    dcvs->core_params.target_corner=dcvs->core_params.min_corner=dcvs->core_params.max_corner=HAP_DCVS_VCORNER_MAX;
    dcvs->set_sleep_disable=TRUE;
    dcvs->sleep_disable=HAP_DCVS_LPM_LEVEL1;
    votes[2].type=HAP_power_set_HVX;
    votes[2].hvx.power_up=TRUE;
    HAP_power_hmx_payload_v2 *hmx=&votes[3].hmx_v2;
    votes[3].type=HAP_power_set_HMX_v2;
    hmx->set_power=TRUE;
    hmx->power_up=TRUE;
    hmx->set_clock=TRUE;
    hmx->target_corner=hmx->min_corner=hmx->max_corner=HAP_DCVS_EXP_VCORNER_MAX;
    hmx->perf_mode=HAP_CLK_PERF_HIGH;
    /* Without this flag the bus vote stops at TURBO_PLUS. */
    unsigned failed=HAP_set_dcvs_v3_protected_bus_corners(&votes[1],1) ? 1u<<4 : 0;
    for (unsigned i=0;i<4;++i) if (HAP_power_set(s,&votes[i])) failed|=1u<<i;
    return failed;
}
int qx_rpc_open(const char *uri, remote_handle64 *handle) {
    (void)uri;
    session *s=memalign(128,sizeof(*s));
    if (!s) return AEE_ENOMEMORY;
    memset(s,0,sizeof(*s));
    atomic_init(&s->busy,0);
    *handle=(uintptr_t)s;
    s->counters.power_vote_failures=burst_votes(s);
    FARF(ALWAYS,"QX_V81 cDSP session open power_vote_failures=0x%x",s->counters.power_vote_failures);
    return 0;
}
static int dma_active(const session *s) {
    return s->expert_dma.active || qx_dma_any_active(s->stream_dma,QX_WORKER_MAX);
}
static int reset_session(session *s) {
    if (dma_active(s)) return AEE_EBADSTATE;
    int rc=qx_dsp_release(&s->ctx);
    if (rc) return rc;
    rc=compact_workers_close(&s->workers);
    if (rc) return rc;
    s->workers_disabled=0;
    qx_dsp_counters *c=&s->counters;
    memset(c->stream_rows,0,sizeof(*c)-offsetof(qx_dsp_counters,stream_rows));
    c->vtcm_max_bytes=0;
    qx_row_cache_free(&s->rows);
    rc=qx_dsp_graph_close(s->graph);
    if (rc) return rc;
    s->graph=NULL;
    return 0;
}
static int close_session(remote_handle64 handle,int close) {
    session *s=(session *)(uintptr_t)handle;
    if (!s) return AEE_EBADPARM;
    if (atomic_exchange_explicit(&s->busy,1,memory_order_acquire)) return AEE_EBADSTATE;
    int rc=reset_session(s);
    if (!rc && close) {
        int power=HAP_power_destroy(s);
        if (power) FARF(ALWAYS,"QX_V81 cDSP power vote release failed rc=%d",power);
        free(s);
    } else atomic_store_explicit(&s->busy,0,memory_order_release);
    return rc;
}
int qx_rpc_reset(remote_handle64 handle) { return close_session(handle,0); }
int qx_rpc_close(remote_handle64 handle) { return close_session(handle,1); }
static int matrix_command(qx_dsp_context *ctx,uint32_t op,const uint8_t *in,size_t ni,
                          uint8_t *out,size_t no) {
    qx_dims d;
    if (ni<sizeof(d)) return AEE_EBADPARM;
    memcpy(&d,in,sizeof(d));
    const uint16_t *x=(const uint16_t *)(in+sizeof(d));
    size_t xi=qx_bytes(d.m,d.k,2), wi=qx_bytes(d.n,d.k,2);
    size_t yo=qx_bytes(d.m,op==QX_OP_EXPERT?d.k:d.n,4);
    if (!xi || !wi || !yo || no!=yo || ni!=sizeof(d)+xi+wi*(op==QX_OP_EXPERT?3:1))
        return AEE_EBADPARM;
    const uint16_t *w=x+xi/2;
    if (op==QX_OP_MATMUL) return qx_dsp_matmul(ctx,d.m,d.n,d.k,x,w,(float *)out);
    return qx_dsp_expert(ctx,d.m,d.k,d.n,x,w,w+wi/2,w+wi,(float *)out);
}
static int report_counters(const session *s,size_t ni,uint8_t *out,size_t no) {
    if (ni || no!=sizeof(qx_dsp_counters)) return AEE_EBADPARM;
    qx_dsp_counters c=s->counters;
    c.row_hits=s->rows.hits;
    c.row_misses=s->rows.misses;
    for (unsigned i=0;i<QX_KERNEL_CLASSES;++i) {
        qx_kernel_counters *k=&c.kernel[i];
        uint64_t *times[]={&k->total_us,&k->acquire_us,&k->run_us,&k->kernel_us,&k->dma_wait_us};
        /* The qtimer counts at 19.2 MHz. */
        for (unsigned t=0;t<5;++t) *times[t]=*times[t]*10/192;
    }
    memcpy(out,&c,sizeof(c));
    return 0;
}
static int run(remote_handle64 handle, unsigned int op, const unsigned char *in,int ni,
               unsigned char *out,int no,uint64 *tiles,uint64 *dsp_time_us,uint64_t *profile) {
    session *s=(session *)(uintptr_t)handle;
    if (!s || !tiles || !dsp_time_us || ni<0 || no<0 || (unsigned)ni>QX_HMX_SLOT_BYTES ||
        (unsigned)no>QX_HMX_SLOT_BYTES || (ni && !in) || (no && !out)) return AEE_EBADPARM;
    if (atomic_exchange_explicit(&s->busy,1,memory_order_acquire)) return AEE_EBADSTATE;
    if (dma_active(s)) {
        atomic_store_explicit(&s->busy,0,memory_order_release);
        return AEE_EBADSTATE;
    }
    uint64 start=HAP_perf_get_time_us();
    qx_dsp_context *ctx=&s->ctx;
    qx_dsp_begin(ctx);
#ifdef QX_PREFILL_PROFILE
    ctx->profile=profile;
#else
    (void)profile;
#endif
    ctx->expert_dma=&s->expert_dma;
    ctx->stream_dma=s->stream_dma;
    ctx->stream_rows=s->counters.stream_rows;
    ctx->counters=&s->counters;
    ctx->row_cache=&s->rows;
    ctx->head_logits=s->head_logits;
    ctx->worker_owner=s;
    int rc=AEE_EUNSUPPORTED;
    if (op==QX_OP_MATMUL || op==QX_OP_EXPERT)
        rc=matrix_command(ctx,op,in,(size_t)ni,out,(size_t)no);
    else if (op==QX_OP_COUNTERS)
        rc=report_counters(s,(size_t)ni,out,(size_t)no);
#ifdef QX_BUILD_BENCH
    else if (qb_valid_opcode(op))
        rc=qb_dsp(ctx,op,in,(size_t)ni,out,(size_t)no);
#endif
    else if (op>=QX_HMX_GRAPH_BASE)
        rc=qx_dsp_graph_command(ctx,&s->graph,op,in,(size_t)ni,out,(size_t)no);
    int release=qx_dsp_finish(ctx,rc);
    *dsp_time_us=HAP_perf_get_time_us()-start;
    *tiles=ctx->tiles;
    atomic_store_explicit(&s->busy,0,memory_order_release);
    return rc ? rc : release;
}

int qx_rpc_run(remote_handle64 handle,unsigned int op,const unsigned char *in,int ni,
               unsigned char *out,int no,uint64 *tiles,uint64 *dsp_time_us) {
    return run(handle,op,in,ni,out,no,tiles,dsp_time_us,NULL);
}

int qx_rpc_run_profile(remote_handle64 handle,unsigned int op,const unsigned char *in,int ni,
                       unsigned char *out,int no,uint64 *tiles,uint64 *dsp_time_us,
                       unsigned char *profile,int profile_size) {
#ifdef QX_PREFILL_PROFILE
    uint64 start=HAP_perf_get_time_us();
    uint64_t times[QX_DSP_PROFILE_COUNT]={0};
    if (!profile || profile_size!=(int)sizeof(times)) return AEE_EBADPARM;
    int rc=run(handle,op,in,ni,out,no,tiles,dsp_time_us,times);
    if (!rc) {
        memcpy(profile,times,sizeof(times));
        *dsp_time_us=HAP_perf_get_time_us()-start;
    }
    return rc;
#else
    (void)handle; (void)op; (void)in; (void)ni; (void)out; (void)no;
    (void)tiles; (void)dsp_time_us; (void)profile; (void)profile_size;
    return AEE_EUNSUPPORTED;
#endif
}
