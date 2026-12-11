#ifndef QX_QUEUE_CALL_H
#define QX_QUEUE_CALL_H
#include "wire.h"
#include <errno.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

/* One synchronous command on the DSP packet queue, one in flight per session.
   The host blocks in the queue until QX_QUEUE_GUARD_US before the last DSP time of the opcode.
   Then it polls for at most QX_QUEUE_SPIN_US and blocks in slices until QX_QUEUE_TIMEOUT_US.
   A long call thus costs one host core only for the spin window. */
enum { QX_QUEUE_EMPTY = -1 };
enum { QX_QUEUE_GUARD_US = 300, QX_QUEUE_SPIN_US = 800, QX_QUEUE_SLICE_US = 100000, QX_QUEUE_OPS = 1024 };
/* Longer than any one command. A DSP that stops answering fails the call here. */
#define QX_QUEUE_TIMEOUT_US (120ull * 1000000u)

typedef struct {
    /* read with timeout_us 0 polls once. It returns 0 with a reply, QX_QUEUE_EMPTY, or an error. */
    int (*write)(void *queue, const qx_queue_request *request);
    int (*read)(void *queue, uint32_t timeout_us, qx_queue_reply *reply);
    uint64_t (*now_us)(void);
    void *queue;
    atomic_int failed;   /* The queue error callback sets it. */
    int poisoned;        /* After a transport fault the DSP can still own the slots. */
    uint32_t seq;
    uint32_t expect_us[QX_QUEUE_OPS];
} qx_queue_client;

static inline int qx_queue_wait(qx_queue_client *c, uint32_t expect_us, qx_queue_reply *r) {
    uint64_t start = c->now_us();
    int rc = QX_QUEUE_EMPTY;
    if (expect_us > QX_QUEUE_GUARD_US) rc = c->read(c->queue, expect_us - QX_QUEUE_GUARD_US, r);
    for (uint64_t spin = c->now_us() + QX_QUEUE_SPIN_US;
         rc == QX_QUEUE_EMPTY && !atomic_load(&c->failed) && c->now_us() < spin;)
        rc = c->read(c->queue, 0, r);
    while (rc == QX_QUEUE_EMPTY && !atomic_load(&c->failed) && c->now_us() - start < QX_QUEUE_TIMEOUT_US)
        rc = c->read(c->queue, QX_QUEUE_SLICE_US, r);
    if (rc == QX_QUEUE_EMPTY) return atomic_load(&c->failed) ? EPIPE : ETIMEDOUT;
    return rc;
}

/* After a transport fault the DSP can still read the mapped slots. Each entry point that writes a slot
   calls this before its first write. */
static inline int qx_queue_closed(qx_queue_client *c) {
    return c->poisoned || atomic_load(&c->failed) ? EPIPE : 0;
}
static inline int qx_queue_fill(qx_queue_client *c, void *slot, const void *in, size_t bytes) {
    int rc = qx_queue_closed(c);
    if (!rc && bytes) memcpy(slot, in, bytes);
    return rc;
}

/* A transport fault poisons the session: each later call fails without a write. */
static inline int qx_queue_call(qx_queue_client *c, qx_queue_request *q, qx_queue_reply *r) {
    if (qx_queue_closed(c)) return EPIPE;
    q->seq = ++c->seq;
    uint32_t *expect = q->op < QX_QUEUE_OPS ? &c->expect_us[q->op] : NULL;
    int rc = c->write(c->queue, q);
    if (!rc) rc = qx_queue_wait(c, expect ? *expect : 0, r);
    if (!rc && r->seq != q->seq) rc = EPROTO;
    if (rc) {
        c->poisoned = 1;
        return rc;
    }
    if (expect) *expect = r->dsp_time_us > UINT32_MAX ? UINT32_MAX : (uint32_t)r->dsp_time_us;
    return 0;
}
#endif
