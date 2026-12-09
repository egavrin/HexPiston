// The session has one synchronous owner. Each worker writes disjoint rows.
#include "compact_workers.h"
#include <qurt_thread.h>
#include <qurt_sem.h>
#include <qurt_error.h>
#pragma weak qurt_thread_create
#pragma weak qurt_thread_join
#pragma weak qurt_thread_exit
#pragma weak qurt_thread_get_id
#pragma weak qurt_thread_get_priority
#pragma weak qurt_sem_init_val
#pragma weak qurt_sem_down
#pragma weak qurt_sem_add
#pragma weak qurt_sem_destroy

enum { WORKERS=4, MAX_K=2048, STACK_BYTES=32768 };
struct compact_thread {
    qx_compact_workers *pool;
    unsigned index;
    qurt_thread_t tid;
    qurt_sem_t wake;
    void *stack;
};
struct qx_compact_workers {
    struct compact_thread threads[WORKERS];
    qurt_sem_t done;
    uint16_t *buffers,*out,*bank;
    const uint8_t *raw;
    qx_decode_rows decode;
    unsigned type,rows,k,stride,stopping;
};
static void compact_worker_entry(void *arg) {
    struct compact_thread *w=arg;
    qx_compact_workers *p=w->pool;
    for (;;) {
        qurt_sem_down(&w->wake);
        if (p->stopping) break;
        unsigned begin=p->rows*w->index/WORKERS,end=p->rows*(w->index+1)/WORKERS;
        p->decode(p->type,p->raw+begin*p->stride,end-begin,p->k,p->out+begin*p->k);
        if (p->bank) qx_pack_expert_tiles(p->out+begin*p->k,end-begin,p->k,p->bank+begin*p->k);
        qurt_sem_up(&p->done);
    }
    qurt_thread_exit(0);
}
static int compact_workers_close(qx_compact_workers **slot) {
    qx_compact_workers *p=*slot;
    if (!p) return 0;
    if (!p->stopping) {
        p->stopping=1;
        for (unsigned i=0;i<WORKERS;++i)
            if (p->threads[i].stack) qurt_sem_up(&p->threads[i].wake);
    }
    int error=0;
    for (unsigned i=0;i<WORKERS;++i) {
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
    for (unsigned i=0;i<WORKERS;++i) {
        struct compact_thread *w=&p->threads[i];
        w->pool=p; w->index=i;
        void *stack=memalign(128,STACK_BYTES);
        if (!stack) return AEE_ENOMEMORY;
        qurt_sem_init_val(&w->wake,0);
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_detachstate(&attr,QURT_THREAD_ATTR_CREATE_JOINABLE);
        qurt_thread_attr_set_stack_addr(&attr,stack);
        qurt_thread_attr_set_stack_size(&attr,STACK_BYTES);
        qurt_thread_attr_set_priority(&attr,qurt_thread_get_priority(qurt_thread_get_id()));
        qurt_thread_attr_set_name(&attr,"qx_iq_decode");
        int rc=qurt_thread_create(&w->tid,&attr,compact_worker_entry,w);
        if (rc) { qurt_sem_destroy(&w->wake); free(stack); return rc; }
        w->stack=stack;
    }
    return 0;
}
qx_compact_workers *qx_workers_for_matrix(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k) {
    session *s=ctx->worker_owner;
    int packed=ctx->expert_banks && n%QX_WORKER_PANEL==0;
    if (!s || s->workers_disabled || n<512 || (k!=512 && k!=2048) || ctx->worker_probe<0) return NULL;
    if (!packed && ((type!=16 && type!=21) || (m!=32 && !ctx->worker_probe))) return NULL;
    if (!s->workers && compact_workers_open(&s->workers)) {
        s->workers_disabled=1;
        compact_workers_close(&s->workers);
        return NULL;
    }
    ctx->workers_used=WORKERS;
    return s->workers;
}
uint16_t *qx_workers_submit(qx_compact_workers *p,qx_decode_rows decode,unsigned type,
                            const uint8_t *raw,unsigned rows,unsigned k,unsigned stride,unsigned buffer,uint16_t *bank) {
    p->bank=bank;
    p->decode=decode; p->type=type; p->raw=raw; p->rows=rows; p->k=k; p->stride=stride;
    p->out=p->buffers+buffer*QX_WORKER_PANEL*MAX_K;
    for (unsigned i=0;i<WORKERS;++i) qurt_sem_up(&p->threads[i].wake);
    return p->out;
}
void qx_workers_finish(qx_compact_workers *p) {
    for (unsigned i=0;i<WORKERS;++i) qurt_sem_down(&p->done);
    p->raw=NULL; p->out=NULL; p->bank=NULL;
}
