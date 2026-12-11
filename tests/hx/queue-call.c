/* Host side of the DSP packet queue against a fake queue with a virtual clock.
   Run: cc -std=gnu11 -Wall -Wextra -Iinclude -Ihx tests/hx/queue-call.c -o /tmp/queue-call && /tmp/queue-call */
#include "queue_call.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

/* The fake DSP answers each request at ready_us. A fault replaces the reply. */
static struct {
    uint64_t now, ready;
    int pending, writes, polls, blocks, fail_write, read_error, stale, set_failed_at_block;
    uint32_t seq, dsp_us, first_block_timeout;
    uint64_t poll_us;                 /* Virtual time spent in polls for the current call. */
    qx_queue_client *client;
} f;

static uint64_t now_us(void) { return f.now; }
static int fake_write(void *queue,const qx_queue_request *q) {
    (void)queue;
    ++f.writes;
    if (f.fail_write) return f.fail_write;
    f.seq=q->seq;
    f.pending=1;
    return 0;
}
static int deliver(qx_queue_reply *r) {
    memset(r,0,sizeof(*r));
    r->seq=f.stale?f.seq-1:f.seq;
    r->dsp_time_us=f.dsp_us;
    f.pending=0;
    return 0;
}
static int fake_read(void *queue,uint32_t timeout_us,qx_queue_reply *r) {
    (void)queue;
    if (f.read_error) return f.read_error;
    if (!timeout_us) {
        ++f.polls;
        f.now+=1;
        f.poll_us+=1;
    } else {
        if (!f.blocks++) f.first_block_timeout=timeout_us;
        if (f.set_failed_at_block && f.blocks==f.set_failed_at_block) atomic_store(&f.client->failed,1);
        uint64_t end=f.now+timeout_us;
        if (f.pending && f.ready<end) end=f.ready;
        f.now=end;
    }
    return f.pending && f.now>=f.ready ? deliver(r) : QX_QUEUE_EMPTY;
}

static qx_queue_client *fresh(void) {
    static qx_queue_client c;
    memset(&f,0,sizeof(f));
    memset(&c,0,sizeof(c));
    c.write=fake_write; c.read=fake_read; c.now_us=now_us;
    f.client=&c;
    return &c;
}
static int call(qx_queue_client *c,uint32_t op,uint32_t dsp_us,qx_queue_reply *r) {
    qx_queue_request q={.op=op};
    f.dsp_us=dsp_us;
    f.ready=f.now+dsp_us;
    f.polls=f.blocks=0;
    f.poll_us=0;
    f.first_block_timeout=0;
    return qx_queue_call(c,&q,r);
}

int main(void) {
    qx_queue_reply r;

    /* A short call is answered in the poll window without a block. */
    qx_queue_client *c=fresh();
    assert(!call(c,300,40,&r) && r.seq==1 && !f.blocks && f.polls>=40);
    /* A long first call polls at most the spin window, then blocks. */
    assert(!call(c,301,15000,&r) && f.poll_us<=QX_QUEUE_SPIN_US+1 && f.blocks);
    /* The next call of that opcode blocks until the guard before the expected end, then polls. */
    assert(!call(c,301,15000,&r));
    assert(f.first_block_timeout==15000-QX_QUEUE_GUARD_US && f.now>=f.ready && f.poll_us<=QX_QUEUE_GUARD_US+1);
    /* A call that ends before the expectation wakes from the block. */
    assert(!call(c,301,2000,&r) && f.blocks==1 && !f.polls);
    /* An opcode outside the table has no expectation. */
    assert(!call(c,QX_QUEUE_OPS+5,40,&r) && !f.blocks);

    /* A DSP that never answers fails the call at the timeout and poisons the session. */
    c=fresh();
    qx_queue_request q={.op=301};
    f.ready=UINT64_MAX;
    assert(qx_queue_call(c,&q,&r)==ETIMEDOUT);
    assert(f.now>=QX_QUEUE_TIMEOUT_US && f.now<QX_QUEUE_TIMEOUT_US+QX_QUEUE_SLICE_US+QX_QUEUE_SPIN_US+1);
    assert(c->poisoned);
    /* A late reply never answers the next call: the poisoned session sends nothing. */
    int writes=f.writes;
    f.ready=f.now;
    assert(qx_queue_call(c,&q,&r)==EPIPE && f.writes==writes);

    /* A reply past the deadline poisons the session. The DSP can still read the input slot, so the next call
       must fail before it writes the slot. */
    c=fresh();
    uint8_t slot[8],request[8]={1,2,3,4,5,6,7,8};
    memset(slot,0xa5,sizeof(slot));
    assert(!qx_queue_fill(c,slot,request,sizeof(request)) && !memcmp(slot,request,sizeof(slot)));
    f.ready=QX_QUEUE_TIMEOUT_US+QX_QUEUE_SLICE_US*4;
    assert(qx_queue_call(c,&q,&r)==ETIMEDOUT && c->poisoned);
    memset(slot,0xa5,sizeof(slot));
    writes=f.writes;
    assert(qx_queue_fill(c,slot,request,sizeof(request))==EPIPE);
    for (unsigned i=0;i<sizeof(slot);++i) assert(slot[i]==0xa5);
    assert(qx_queue_call(c,&q,&r)==EPIPE && f.writes==writes);
    /* The queue error callback alone also stops the write. */
    c=fresh();
    atomic_store(&c->failed,1);
    assert(qx_queue_fill(c,slot,request,sizeof(request))==EPIPE && slot[0]==0xa5);
    /* An empty request writes nothing. */
    c=fresh();
    assert(!qx_queue_fill(c,slot,NULL,0));

    /* The queue error callback ends a blocked wait at the next slice. */
    c=fresh();
    f.set_failed_at_block=2;
    f.ready=UINT64_MAX;
    assert(qx_queue_call(c,&q,&r)==EPIPE && c->poisoned);
    assert(f.now<QX_QUEUE_SPIN_US+2*QX_QUEUE_SLICE_US+1);

    /* A reply with a different sequence number is a protocol fault. */
    c=fresh();
    f.stale=1;
    f.ready=10;
    assert(qx_queue_call(c,&q,&r)==EPROTO && c->poisoned);

    /* A write fault and a read fault fail the call and poison the session. */
    c=fresh();
    f.fail_write=EAGAIN;
    assert(qx_queue_call(c,&q,&r)==EAGAIN && c->poisoned);
    c=fresh();
    f.read_error=0x27;
    f.ready=10;
    assert(qx_queue_call(c,&q,&r)==0x27 && c->poisoned);

    puts("queue-call: PASS");
    return 0;
}
