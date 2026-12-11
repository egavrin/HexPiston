#include "kernel.h"
#include "wire.h"
#include "qx_rpc.h"
#include <AEEStdErr.h>
#include <HAP_dcvs.h>
#include <HAP_farf.h>
#include <HAP_perf.h>
#include <dspqueue.h>
#include <qurt_thread.h>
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
    /* One fixed thread serves the queue, so the HMX unlock comes from the thread that locked. */
    dspqueue_t queue;
    qurt_thread_t thread;
    atomic_int stop;
    int stop_rc;
    void *stack;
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
static int stop_queue(session *s);
static int close_session(remote_handle64 handle,int close) {
    session *s=(session *)(uintptr_t)handle;
    if (!s) return AEE_EBADPARM;
    if (close) {
        /* Without a queue thread, reset_session below checks again what failed the stop. */
        int rc=stop_queue(s);
        if (rc && s->queue) return rc;
    }
    if (atomic_exchange_explicit(&s->busy,1,memory_order_acquire)) return AEE_EBADSTATE;
    int rc=reset_session(s);
    if (!rc && close) {
        int power=HAP_power_destroy(s);
        if (power) FARF(ALWAYS,"QX_V81 cDSP power vote release failed rc=%d",power);
        free(s);
    } else atomic_store_explicit(&s->busy,0,memory_order_release);
    return rc;
}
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
enum { QUEUE_DRAIN_US=100000 };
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
    /* The host releases its slot pins and lease sources at the reply. Drain each transfer of this command first;
       one that stays active fails the release below and the reply. */
    if (s->expert_dma.active) qx_dma_wait(&s->expert_dma,QUEUE_DRAIN_US);
    for (unsigned i=0;i<QX_WORKER_MAX;++i) if (s->stream_dma[i].active) qx_dma_wait(&s->stream_dma[i],QUEUE_DRAIN_US);
    int release=qx_dsp_finish(ctx,rc);
#ifdef QX_PREFILL_PROFILE
    /* The profile is in the reply on the stack of serve_one. A later release must not write it. */
    ctx->profile=NULL;
#endif
    *dsp_time_us=HAP_perf_get_time_us()-start;
    *tiles=ctx->tiles;
    atomic_store_explicit(&s->busy,0,memory_order_release);
    return rc ? rc : release;
}

enum { QUEUE_STACK_BYTES=256u<<10, QUEUE_READ_US=100000, QUEUE_WRITE_US=1000000 };

static void serve_one(session *s,const qx_queue_request *q,uint32_t length,uint32_t count,
                      const struct dspqueue_buffer *b) {
    qx_queue_reply r;
    memset(&r,0,sizeof(r));
    r.seq=q->seq;
    uint8_t *in=NULL,*out=NULL;
    struct dspqueue_buffer reply_buffer;
    if (length!=sizeof(*q) || count!=(q->ni!=0)+(q->no!=0) || (q->ni && b[0].size<q->ni) ||
        (q->no && b[count-1].size<q->no)) r.rc=AEE_EBADPARM;
    else {
        if (q->ni) in=b[0].ptr;
        if (q->no) {
            out=b[count-1].ptr;
            reply_buffer=b[count-1];
            reply_buffer.size=q->no;
            reply_buffer.flags=DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER|DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
        }
        if (q->op==QX_OP_RESET) r.rc=q->ni || q->no ? AEE_EBADPARM : close_session((uintptr_t)s,0);
        else r.rc=run((uintptr_t)s,q->op,in,(int)q->ni,out,(int)q->no,&r.tiles,&r.dsp_time_us,
                      q->profile?r.profile:NULL);
    }
    int rc=dspqueue_write(s->queue,0,out?1:0,out?&reply_buffer:NULL,sizeof(r),(const uint8_t *)&r,QUEUE_WRITE_US);
    if (rc) FARF(ALWAYS,"QX_V81 cDSP queue reply failed rc=0x%x",rc);
}

static void serve(void *arg) {
    session *s=arg;
    qx_queue_request q;
    struct dspqueue_buffer b[2];
    while (!atomic_load(&s->stop)) {
        uint32_t flags=0,count=0,length=0;
        int rc=dspqueue_read(s->queue,&flags,2,&count,b,sizeof(q),&length,(uint8_t *)&q,QUEUE_READ_US);
        if (rc==(int)AEE_EEXPIRED || rc==(int)AEE_EWOULDBLOCK) continue;
        if (rc) {
            FARF(ALWAYS,"QX_V81 cDSP queue read failed rc=0x%x",rc);
            break;
        }
        serve_one(s,&q,length,count,b);
    }
    /* Release the VTCM and HMX on the thread that locked them. */
    s->stop_rc=close_session((uintptr_t)s,0);
    qurt_thread_exit(0);
}

/* A command in flight keeps the thread: the call fails and the host keeps its slots.
   A failed release of the stopped thread stays the result of later stops, so a retry cannot report idle. */
static int stop_queue(session *s) {
    if (!s->queue) return s->stop_rc;
    if (atomic_load_explicit(&s->busy,memory_order_acquire)) return AEE_EBADSTATE;
    atomic_store(&s->stop,1);
    int status=0;
    /* As in compact_workers_close: a thread that can still run keeps its queue and its stack. */
    int join=qurt_thread_join(s->thread,&status);
    if (join!=QURT_EOK && join!=QURT_ENOTHREAD) return join;
    int rc=dspqueue_close(s->queue);
    s->queue=NULL;
    free(s->stack);
    s->stack=NULL;
    return s->stop_rc ? s->stop_rc : rc;
}

int qx_rpc_start(remote_handle64 handle,uint64 queue_id) {
    session *s=(session *)(uintptr_t)handle;
    if (!s) return AEE_EBADPARM;
    if (s->queue) return AEE_EBADSTATE;
    s->stack=memalign(128,QUEUE_STACK_BYTES);
    if (!s->stack) return AEE_ENOMEMORY;
    /* No callbacks: the framework starts no thread of its own. */
    int rc=dspqueue_import(queue_id,NULL,NULL,NULL,&s->queue);
    if (!rc) {
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_detachstate(&attr,QURT_THREAD_ATTR_CREATE_JOINABLE);
        qurt_thread_attr_set_stack_addr(&attr,s->stack);
        qurt_thread_attr_set_stack_size(&attr,QUEUE_STACK_BYTES);
        qurt_thread_attr_set_priority(&attr,qurt_thread_get_priority(qurt_thread_get_id()));
        qurt_thread_attr_set_name(&attr,"qx_queue");
        atomic_store(&s->stop,0);
        s->stop_rc=0;
        rc=qurt_thread_create(&s->thread,&attr,serve,s);
        if (rc) dspqueue_close(s->queue);
    }
    FARF(ALWAYS,"QX_V81 cDSP queue start rc=0x%x",rc);
    if (rc) {
        s->queue=NULL;
        free(s->stack);
        s->stack=NULL;
    }
    return rc;
}

int qx_rpc_stop(remote_handle64 handle) {
    session *s=(session *)(uintptr_t)handle;
    return s ? stop_queue(s) : AEE_EBADPARM;
}
