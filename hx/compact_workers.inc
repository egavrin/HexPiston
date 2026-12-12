// The session has one synchronous owner. Each worker writes disjoint rows or tiles.
#include "compact_workers.h"
#include <qurt_thread.h>
#include <qurt_sem.h>
#include <qurt_error.h>
#include <qurt_event.h>
#include <qurt_hvx.h>
#pragma weak qurt_thread_create
#pragma weak qurt_thread_join
#pragma weak qurt_thread_exit
#pragma weak qurt_thread_get_id
#pragma weak qurt_thread_get_priority
#pragma weak qurt_sem_init_val
#pragma weak qurt_sem_down
#pragma weak qurt_sem_add
#pragma weak qurt_sem_destroy
#pragma weak qurt_hvx_get_units
#pragma weak qurt_sysenv_get_max_hw_threads

enum { WORKERS=QX_WORKER_COUNT, MAX_K=2048, STACK_BYTES=32768 };
struct compact_thread {
    qx_compact_workers *pool;
    unsigned index;
    qurt_thread_t tid;
    qurt_sem_t wake;
    void *stack;
};
struct qx_compact_workers {
    struct compact_thread threads[QX_WORKER_MAX];
    qurt_sem_t done;
    uint16_t *buffers,*out,*bank;
    const uint8_t *raw;
    qx_decode_rows decode;
    qx_worker_job job;
    void *arg;
    unsigned type,rows,k,stride,stopping,count;
};
static void pack_dense_tiles(struct compact_thread *w) {
    qx_compact_workers *p=w->pool;
    unsigned tiles=p->k/32;
    unsigned begin=tiles*w->index/WORKERS,end=tiles*(w->index+1)/WORKERS;
    unsigned groups=qx_dense_block_width(p->type)/32;
    unsigned block_bytes=32*qx_dense_block_bytes(p->type);
    for (unsigned tile=begin;tile<end;++tile) {
        const uint8_t *raw=p->raw+tile/groups*block_bytes;
        qx_dsp_dense_tile(p->type,raw,32,tile%groups,p->bank+tile*32*32);
    }
}
static void compact_worker_entry(void *arg) {
    struct compact_thread *w=arg;
    qx_compact_workers *p=w->pool;
    for (;;) {
        qurt_sem_down(&w->wake);
        if (p->stopping) break;
        if (p->job) {
            p->job(p->arg,w->index,p->count);
        } else if (p->decode) {
            unsigned begin=p->rows*w->index/WORKERS,end=p->rows*(w->index+1)/WORKERS;
            p->decode(p->type,p->raw+begin*p->stride,end-begin,p->k,p->out+begin*p->k);
            if (p->bank) qx_pack_expert_tiles(p->out+begin*p->k,end-begin,p->k,p->bank+begin*p->k);
        } else {
            pack_dense_tiles(w);
        }
        qurt_sem_up(&p->done);
    }
    qurt_thread_exit(0);
}
static int compact_workers_close(qx_compact_workers **slot) {
    qx_compact_workers *p=*slot;
    if (!p) return 0;
    if (!p->stopping) {
        p->stopping=1;
        for (unsigned i=0;i<QX_WORKER_MAX;++i)
            if (p->threads[i].stack) qurt_sem_up(&p->threads[i].wake);
    }
    int error=0;
    for (unsigned i=0;i<QX_WORKER_MAX;++i) {
        struct compact_thread *w=&p->threads[i];
        if (!w->stack) continue;
        int status=0;
        int rc=qurt_thread_join(w->tid,&status);
        if (rc && rc!=QURT_ENOTHREAD) { error=rc; continue; }
        qurt_sem_destroy(&w->wake);
        free(w->stack);
        w->stack=NULL;
    }
    if (error) return error;
    qurt_sem_destroy(&p->done);
    free(p->buffers);
    free(p);
    *slot=NULL;
    return 0;
}
/* One worker for each 128-byte HVX context, with one hardware thread left for the caller. */
static unsigned worker_count(void) {
    qurt_sysenv_max_hthreads_t threads;
    unsigned count=0;
    if (qurt_hvx_get_units && qurt_sysenv_get_max_hw_threads && !qurt_sysenv_get_max_hw_threads(&threads)) {
        count=((unsigned)qurt_hvx_get_units()>>8)&255u;
        if (threads.max_hthreads && count>threads.max_hthreads-1) count=threads.max_hthreads-1;
    }
    return count<WORKERS ? WORKERS : count>QX_WORKER_MAX ? QX_WORKER_MAX : count;
}
static int compact_workers_open(qx_compact_workers **slot) {
    if (!qurt_thread_create || !qurt_thread_join || !qurt_thread_exit || !qurt_thread_get_id ||
        !qurt_thread_get_priority || !qurt_sem_init_val || !qurt_sem_down || !qurt_sem_add ||
        !qurt_sem_destroy) return AEE_EUNSUPPORTED;
    qx_compact_workers *p=calloc(1,sizeof(*p));
    if (!p) return AEE_ENOMEMORY;
    *slot=p;
    qurt_sem_init_val(&p->done,0);
    p->buffers=memalign(128,2*QX_WORKER_PANEL*MAX_K*sizeof(uint16_t));
    if (!p->buffers) return AEE_ENOMEMORY;
    unsigned count=worker_count();
    int rc=0;
    for (unsigned i=0;i<count;++i) {
        struct compact_thread *w=&p->threads[i];
        w->pool=p; w->index=i;
        void *stack=memalign(128,STACK_BYTES);
        if (!stack) { rc=AEE_ENOMEMORY; break; }
        qurt_sem_init_val(&w->wake,0);
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_detachstate(&attr,QURT_THREAD_ATTR_CREATE_JOINABLE);
        qurt_thread_attr_set_stack_addr(&attr,stack);
        qurt_thread_attr_set_stack_size(&attr,STACK_BYTES);
        qurt_thread_attr_set_priority(&attr,qurt_thread_get_priority(qurt_thread_get_id()));
        qurt_thread_attr_set_name(&attr,"qx_iq_decode");
        rc=qurt_thread_create(&w->tid,&attr,compact_worker_entry,w);
        if (rc) { qurt_sem_destroy(&w->wake); free(stack); break; }
        w->stack=stack;
        p->count=i+1;
    }
    FARF(ALWAYS,"QX_V81 cDSP workers=%u of %u hvx_units=0x%x rc=%d",p->count,count,
         qurt_hvx_get_units?qurt_hvx_get_units():0,rc);
    /* The FP16 decode paths need QX_WORKER_COUNT threads. Extra threads only widen qx_workers_run. */
    return p->count<WORKERS ? (rc?rc:AEE_EFAILED) : 0;
}
static qx_compact_workers *compact_workers_get(session *s) {
    if (s->workers) return s->workers;
    if (compact_workers_open(&s->workers)) {
        s->workers_disabled=1;
        compact_workers_close(&s->workers);
        return NULL;
    }
    s->counters.workers=s->workers->count;
    s->counters.hvx_units=qurt_hvx_get_units?(uint32_t)qurt_hvx_get_units():0;
    return s->workers;
}
qx_compact_workers *qx_workers_for_matrix(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k) {
    session *s=ctx->worker_owner;
    int packed=ctx->expert_banks && n%QX_WORKER_PANEL==0;
    if (!s || s->workers_disabled || n<512 || (k!=512 && k!=2048) || ctx->worker_probe<0) return NULL;
    if (!packed && ((type!=16 && type!=21 && type!=10 && type!=12) || (m!=32 && !ctx->worker_probe))) return NULL;
    qx_compact_workers *p=compact_workers_get(s);
    if (p) ctx->workers_used=WORKERS;
    return p;
}
qx_compact_workers *qx_workers_for_dense(qx_dsp_context *ctx) {
    session *s=ctx->worker_owner;
    return s && !s->workers_disabled && ctx->worker_probe>=0 ? compact_workers_get(s) : NULL;
}
uint16_t *qx_workers_submit(qx_compact_workers *p,qx_decode_rows decode,unsigned type,
                            const uint8_t *raw,unsigned rows,unsigned k,unsigned stride,unsigned buffer,uint16_t *bank) {
    p->bank=bank;
    p->decode=decode; p->type=type; p->raw=raw; p->rows=rows; p->k=k; p->stride=stride;
    p->out=p->buffers+buffer*QX_WORKER_PANEL*MAX_K;
    for (unsigned i=0;i<WORKERS;++i) qurt_sem_up(&p->threads[i].wake);
    return p->out;
}
void qx_workers_submit_dense(qx_compact_workers *p,unsigned type,const uint8_t *raw,unsigned k,uint16_t *bank) {
    p->decode=NULL; p->type=type; p->raw=raw; p->k=k; p->bank=bank;
    for (unsigned i=0;i<WORKERS;++i) qurt_sem_up(&p->threads[i].wake);
}
void qx_workers_start_job(qx_compact_workers *p,qx_worker_job job,void *arg) {
    p->job=job; p->arg=arg;
    for (unsigned i=0;i<p->count;++i) qurt_sem_up(&p->threads[i].wake);
}
void qx_workers_join_job(qx_compact_workers *p) {
    for (unsigned i=0;i<p->count;++i) qurt_sem_down(&p->done);
    p->job=NULL; p->arg=NULL;
}
void qx_workers_run(qx_dsp_context *ctx,qx_worker_job job,void *arg) {
    qx_compact_workers *p=qx_workers_for_dense(ctx);
    if (!p) { job(arg,0,1); return; }
    qx_workers_start_job(p,job,arg);
    qx_workers_join_job(p);
}
void qx_workers_finish(qx_compact_workers *p) {
    for (unsigned i=0;i<WORKERS;++i) qurt_sem_down(&p->done);
    p->raw=NULL; p->out=NULL; p->bank=NULL;
}
