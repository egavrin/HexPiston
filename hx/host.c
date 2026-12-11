#include "qx_hmx.h"
#include "queue_call.h"
#include "qx_rpc.h"
#include "bank_wire.h"
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <stdatomic.h>
#include "remote.h"
#include "rpcmem.h"
#include "dspqueue.h"
#include "AEEStdErr.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct slot { uint8_t *base; int fd, mapped; };
struct qx_hmx {
    remote_handle64 remote;
    dspqueue_t queue;
    int closing,started;
    qx_queue_client client;
    unsigned banks;
    struct slot input,output;
    qx_hmx_stats stats;
#ifdef QX_PREFILL_PROFILE
    qx_prefill_profile *profile;
#endif
};

static uint64_t host_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
#ifdef QX_PREFILL_PROFILE
void qx_hmx_set_prefill_profile(qx_hmx *session,qx_prefill_profile *profile) {
    session->profile=profile;
}
#endif

struct qx_hmx_bank {
    qx_hmx *session;
    qx_bank_header *header;
    uint64_t identity,generation;
    uint32_t extent,capacity,used;
    int fd,writing,published,closing;
};

static _Atomic uint64_t bank_sequence=0;

static int bank_sync(qx_hmx_bank *bank,uint64_t action) {
    struct dma_buf_sync sync={.flags=action|DMA_BUF_SYNC_WRITE};
    int rc;
#ifdef QX_PREFILL_PROFILE
    qx_prefill_profile *profile=bank->session->profile;
    uint64_t start=profile?host_ns():0;
#endif
    do { rc=ioctl(bank->fd,DMA_BUF_IOCTL_SYNC,&sync); } while (rc<0 && (errno==EINTR || errno==EAGAIN));
    int status=rc<0?errno:0;
#ifdef QX_PREFILL_PROFILE
    if (profile) profile->bank_sync_ns+=host_ns()-start;
#endif
    return status;
}

int qx_hmx_bank_open(qx_hmx *s,uint32_t capacity,qx_hmx_bank **out) {
    if (!s || s->closing || !out || *out || !capacity || capacity>QX_HMX_BANK_MAX_PAYLOAD) return EINVAL;
    qx_hmx_bank *bank=calloc(1,sizeof(*bank));
    if (!bank) return ENOMEM;
    uint64_t id=atomic_load(&bank_sequence);
    do {
        if (id==UINT64_MAX) { free(bank); return EOVERFLOW; }
    } while (!atomic_compare_exchange_weak(&bank_sequence,&id,id+1));
    bank->identity=id+1;
    bank->session=s;
    bank->capacity=capacity;
    bank->extent=QX_BANK_PAGE+((capacity+QX_BANK_PAGE-1)&~(QX_BANK_PAGE-1));
    bank->header=rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM,RPCMEM_DEFAULT_FLAGS,bank->extent);
    if (!bank->header) { free(bank); return ENOMEM; }
    bank->fd=rpcmem_to_fd(bank->header);
    int rc=bank->fd<0?ENODEV:fastrpc_mmap(CDSP_DOMAIN_ID,bank->fd,bank->header,0,bank->extent,FASTRPC_MAP_FD);
    if (rc) { rpcmem_free(bank->header); free(bank); return rc; }
    ++s->banks;
    *out=bank;
    return 0;
}

int qx_hmx_extended_alloc(qx_hmx *s,uint32_t bytes,void **base,int32_t *fd) {
    if (!s || !bytes || bytes>INT32_MAX || !base || !fd) return EINVAL;
    void *p=rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM,RPCMEM_DEFAULT_FLAGS,(int)bytes);
    if (!p) return ENOMEM;
    int f=rpcmem_to_fd(p);
    int rc=f<0?ENODEV:fastrpc_mmap(CDSP_DOMAIN_ID,f,p,0,bytes,FASTRPC_MAP_FD_DELAYED_EXTENDED);
    if (rc) { rpcmem_free(p); return rc; }
    *base=p; *fd=f;
    return 0;
}
int qx_hmx_extended_free(void *base,int32_t fd,uint32_t bytes) {
    if (!base) return 0;
    int rc=fastrpc_munmap(CDSP_DOMAIN_ID,fd,base,bytes);
    if (!rc) rpcmem_free(base); // A failed unmap keeps the buffer until process teardown.
    return rc;
}

int qx_hmx_bank_begin(qx_hmx_bank *bank,void **payload) {
    if (!bank || !payload || bank->closing || bank->writing) return EINVAL;
    if (bank->generation==UINT64_MAX) return EOVERFLOW;
    int rc=bank_sync(bank,DMA_BUF_SYNC_START);
    if (rc) return rc;
    bank->writing=1;
    bank->published=0;
    bank->used=0;
    ++bank->generation;
    bank->header->magic=0;
    *payload=(uint8_t *)bank->header+QX_BANK_PAGE;
    return 0;
}

int qx_hmx_bank_publish(qx_hmx_bank *bank,uint32_t used) {
    if (!bank || bank->closing || !bank->writing || !used || used>bank->capacity) return EINVAL;
    *bank->header=(qx_bank_header){.magic=QX_BANK_MAGIC,.version=1,.fd=bank->fd,.extent=bank->extent,
        .identity=bank->identity,.generation=bank->generation,.capacity=bank->capacity,.used=used};
    int rc=bank_sync(bank,DMA_BUF_SYNC_END);
    if (rc) return rc;
    bank->writing=0;
    bank->published=1;
    bank->used=used;
    return 0;
}

int qx_hmx_bank_cancel(qx_hmx_bank *bank) {
    if (!bank || !bank->writing) return EINVAL;
    bank->header->magic=0;
    int rc=bank_sync(bank,DMA_BUF_SYNC_END);
    if (!rc) bank->writing=0;
    return rc;
}

int qx_hmx_bank_slice(const qx_hmx_bank *bank,uint32_t offset,uint32_t length,qx_bank_span *out) {
    if (!bank || bank->closing || !out || !bank->published || !length || offset>bank->used ||
        length>bank->used-offset) return EINVAL;
    *out=(qx_bank_span){.fd=bank->fd,.identity=bank->identity,.generation=bank->generation,
                        .offset=offset,.length=length};
    return 0;
}

int qx_hmx_bank_close(qx_hmx_bank **handle) {
    if (!handle) return EINVAL;
    qx_hmx_bank *bank=*handle;
    if (!bank) return 0;
    bank->closing=1;
    if (bank->writing) {
        int rc=qx_hmx_bank_cancel(bank);
        if (rc) return rc;
    }
    int rc=fastrpc_munmap(CDSP_DOMAIN_ID,bank->fd,bank->header,bank->extent);
    if (rc) return rc;
    rpcmem_free(bank->header);
    --bank->session->banks;
    free(bank);
    *handle=NULL;
    return 0;
}

static int slot_open(struct slot *slot) {
    slot->base=rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM,RPCMEM_DEFAULT_FLAGS,QX_HMX_SLOT_BYTES);
    if (!slot->base) return ENOMEM;
    slot->fd=rpcmem_to_fd(slot->base);
    if (slot->fd<0) return ENODEV;
    /* A dspqueue buffer reference needs an FD mapping. */
    int rc=fastrpc_mmap(CDSP_DOMAIN_ID,slot->fd,slot->base,0,QX_HMX_SLOT_BYTES,FASTRPC_MAP_FD);
    if (!rc) slot->mapped=1;
    fprintf(stderr,"FastRPC fd map fd=%d bytes=%u rc=0x%x\n",slot->fd,QX_HMX_SLOT_BYTES,rc);
    return rc;
}
static int slot_close(struct slot *slot) {
    if (slot->mapped) {
        int rc=fastrpc_munmap(CDSP_DOMAIN_ID,slot->fd,slot->base,QX_HMX_SLOT_BYTES);
        if (rc) return rc;
        slot->mapped=0;
    }
    if (slot->base) {
        rpcmem_free(slot->base);
        slot->base=NULL;
    }
    return 0;
}

enum { QUEUE_BYTES=16384, QUEUE_WRITE_US=1000000 };
static uint64_t queue_now_us(void) { return host_ns()/1000; }
static void queue_error(dspqueue_t queue,AEEResult error,void *context) {
    (void)queue;
    fprintf(stderr,"DSP queue error rc=0x%x\n",(unsigned)error);
    atomic_store(&((qx_hmx *)context)->client.failed,1);
}
static int queue_write(void *context,const qx_queue_request *q) {
    qx_hmx *s=context;
    struct dspqueue_buffer b[2];
    uint32_t count=0;
    memset(b,0,sizeof(b));
    if (q->ni) b[count++]=(struct dspqueue_buffer){.fd=s->input.fd,.size=q->ni,.ptr=s->input.base,
        .flags=DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER|DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT};
    if (q->no) b[count++]=(struct dspqueue_buffer){.fd=s->output.fd,.size=q->no,.ptr=s->output.base};
    return dspqueue_write(s->queue,0,count,b,sizeof(*q),(const uint8_t *)q,QUEUE_WRITE_US);
}
static int queue_read(void *context,uint32_t timeout_us,qx_queue_reply *r) {
    qx_hmx *s=context;
    uint32_t flags=0,count=0,length=0;
    struct dspqueue_buffer b[2];
    int rc=timeout_us ? dspqueue_read(s->queue,&flags,2,&count,b,sizeof(*r),&length,(uint8_t *)r,timeout_us)
                      : dspqueue_read_noblock(s->queue,&flags,2,&count,b,sizeof(*r),&length,(uint8_t *)r);
    if (rc==AEE_EWOULDBLOCK || rc==AEE_EEXPIRED) return QX_QUEUE_EMPTY;
    return rc ? rc : length==sizeof(*r) ? 0 : EPROTO;
}
static int queue_open(qx_hmx *s) {
    int rc=dspqueue_create(CDSP_DOMAIN_ID,0,QUEUE_BYTES,QUEUE_BYTES,NULL,queue_error,s,&s->queue);
    if (rc) {
        s->queue=NULL;
        return rc;
    }
    uint64_t id=0;
    rc=dspqueue_export(s->queue,&id);
    if (!rc) rc=qx_rpc_start(s->remote,id);
    if (rc) return rc;
    s->started=1;
    s->client.write=queue_write;
    s->client.read=queue_read;
    s->client.now_us=queue_now_us;
    s->client.queue=s;
    return 0;
}
/* Stop the DSP queue thread before the slots go. A command in flight fails the stop and keeps the slots. */
static int queue_close(qx_hmx *s) {
    if (s->started) {
        int rc=qx_rpc_stop(s->remote);
        if (rc) return rc;
        s->started=0;
    }
    if (s->queue) {
        int rc=dspqueue_close(s->queue);
        if (rc) return rc;
        s->queue=NULL;
    }
    return 0;
}

int qx_hmx_stop(qx_hmx *s) {
    if (!s) return EINVAL;
    s->client.poisoned=1;
    return queue_close(s);
}

int qx_hmx_close(qx_hmx **session) {
    if (!session) return EINVAL;
    qx_hmx *s=*session;
    if (!s) return 0;
    if (s->banks) return EBUSY;
    s->closing=1;
    int rc=queue_close(s);
    if (rc) return rc;
    rc=slot_close(&s->output);
    int status=slot_close(&s->input);
    if (rc || status) return rc ? rc : status;
    if (s->remote) {
        rc=qx_rpc_close(s->remote);
        if (rc) return rc;
    }
    free(s);
    *session=NULL;
    return rc;
}
int qx_hmx_open(qx_hmx **session) {
    if (!session || *session) return EINVAL;
    qx_hmx *s=calloc(1,sizeof(*s));
    if (!s) return ENOMEM;
    struct remote_rpc_control_unsigned_module request={CDSP_DOMAIN_ID,1};
    int rc=remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE,&request,sizeof(request));
    if (!rc) rc=qx_rpc_open(qx_rpc_URI CDSP_DOMAIN,&s->remote);
    if (!rc) {
        /* The latency vote keeps the CPU out of deep idle states between calls. A failed vote leaves the session as it was. */
        struct remote_rpc_control_latency latency={RPC_PM_QOS,100};
        int vote=remote_handle64_control(s->remote,DSPRPC_CONTROL_LATENCY,&latency,sizeof(latency));
        fprintf(stderr,"FastRPC latency vote mode=pm_qos us=100 rc=0x%x\n",vote);
    }
    if (!rc) rc=slot_open(&s->input);
    if (!rc) rc=slot_open(&s->output);
    if (!rc) rc=queue_open(s);
    if (rc) {
        int cleanup=qx_hmx_close(&s);
        *session=s;
        return cleanup ? cleanup : rc;
    }
    s->stats.slot_bytes=QX_HMX_SLOT_BYTES;
    s->stats.mapped_slots=s->input.mapped+s->output.mapped;
    *session=s;
    return 0;
}
static int call(qx_hmx *s,uint32_t op,size_t ni,size_t no,qx_queue_reply *r) {
    qx_queue_request q={.op=op,.ni=(uint32_t)ni,.no=(uint32_t)no};
#ifdef QX_PREFILL_PROFILE
    q.profile=s->profile!=NULL;
#endif
    int rc=qx_queue_call(&s->client,&q,r);
    return rc ? rc : r->rc;
}
int qx_hmx_reset(qx_hmx *s) {
    if (!s || s->closing) return EINVAL;
    qx_queue_reply r;
    int rc=call(s,QX_OP_RESET,0,0,&r);
    if (!rc) {
        s->stats.commands=s->stats.input_bytes=s->stats.output_bytes=s->stats.hmx_tiles=0;
        s->stats.dsp_time_us=0;
    }
    return rc;
}
int qx_hmx_get_stats(qx_hmx *s,qx_hmx_stats *stats) {
    if (!s || s->closing || !stats) return EINVAL;
    *stats=s->stats;
    return 0;
}
int qx_hmx_dsp_counters(qx_hmx *s,qx_dsp_counters *counters) {
    if (!s || s->closing || !counters) return EINVAL;
    qx_queue_reply r;
    int rc=call(s,QX_OP_COUNTERS,0,sizeof(*counters),&r);
    if (!rc) memcpy(counters,s->output.base,sizeof(*counters));
    return rc;
}
static int run(qx_hmx *s,uint32_t op,size_t ni,size_t no) {
    qx_queue_reply r;
#ifdef QX_PREFILL_PROFILE
    uint64_t start=s->profile?host_ns():0;
#endif
    int rc=call(s,op,ni,no,&r);
#ifdef QX_PREFILL_PROFILE
    if (s->profile) {
        s->profile->rpc_ns+=host_ns()-start;
        if (!rc) for (unsigned i=0;i<QX_DSP_PROFILE_COUNT;++i) s->profile->dsp_us[i]+=r.profile[i];
    }
#endif
    if (!rc) {
        s->stats.commands++;
        s->stats.input_bytes+=ni; s->stats.output_bytes+=no;
        s->stats.hmx_tiles+=r.tiles;
        s->stats.dsp_time_us+=r.dsp_time_us;
    }
    return rc;
}
#ifdef QX_BUILD_BENCH
#include "bench/wire.h"
int qb_mapped_slots(qx_hmx *s, uint8_t **in, uint8_t **out) {
    if (!s || s->closing || !in || !out) return EINVAL;
    if (qx_queue_closed(&s->client)) return EPIPE;
    *in=s->input.base;
    *out=s->output.base;
    return 0;
}
int qb_mapped_run(qx_hmx *s,unsigned op,size_t ni,size_t no) {
    if (!s || s->closing || !qb_valid_opcode(op)) return EINVAL;
    if (ni>QX_HMX_SLOT_BYTES || no>QX_HMX_SLOT_BYTES) return E2BIG;
    return run(s,op,ni,no);
}
#endif
int qx_hmx_command(qx_hmx *s,uint32_t op,const void *in,size_t ni,void *out,size_t no) {
    if (!s || s->closing || (ni && !in) || (no && !out)) return EINVAL;
    if (ni>QX_HMX_SLOT_BYTES || no>QX_HMX_SLOT_BYTES) return E2BIG;
#ifdef QX_PREFILL_PROFILE
    uint64_t start=s->profile?host_ns():0;
#endif
    int rc=qx_queue_fill(&s->client,s->input.base,in,ni);
    if (rc) return rc;
#ifdef QX_PREFILL_PROFILE
    if (s->profile) s->profile->slot_copy_ns+=host_ns()-start;
#endif
    rc=run(s,op,ni,no);
    if (!rc && no) {
#ifdef QX_PREFILL_PROFILE
        if (s->profile) start=host_ns();
#endif
        memcpy(out,s->output.base,no);
#ifdef QX_PREFILL_PROFILE
        if (s->profile) s->profile->slot_copy_ns+=host_ns()-start;
#endif
    }
    return rc;
}

int qx_hmx_matmul(qx_hmx *s,uint32_t m,uint32_t n,uint32_t k,const uint16_t *a,
                  const uint16_t *b,float *c) {
    if (!s || s->closing || !m || !n || !k || !a || !b || !c) return EINVAL;
    if ((uint64_t)m*k > SIZE_MAX/2 || (uint64_t)n*k > SIZE_MAX/2 ||
        (uint64_t)m*n > SIZE_MAX/4) return EOVERFLOW;
    size_t row=(size_t)k*2, available=QX_HMX_SLOT_BYTES-sizeof(qx_dims);
    if (row>available/2) return E2BIG;
    if (qx_queue_closed(&s->client)) return EPIPE;
    uint32_t max_m=available/row-1;
    if (max_m>32) max_m=32;
    for (uint32_t i=0; i<m;) {
        uint32_t rows=m-i<max_m?m-i:max_m;
        size_t asz=(size_t)rows*row;
        uint32_t max_n=(available-asz)/row;
        uint32_t max_out=QX_HMX_SLOT_BYTES/(rows*4);
        if (max_n>max_out) max_n=max_out;
        memcpy(s->input.base+sizeof(qx_dims),a+(size_t)i*k,asz);
        for (uint32_t j=0; j<n;) {
            uint32_t cols=n-j<max_n?n-j:max_n;
            qx_dims d={rows,cols,k};
            size_t bsz=(size_t)cols*row, osz=(size_t)rows*cols*4;
            memcpy(s->input.base,&d,sizeof(d));
            memcpy(s->input.base+sizeof(d)+asz,b+(size_t)j*k,bsz);
            int rc=run(s,QX_OP_MATMUL,sizeof(d)+asz+bsz,osz);
            if (rc) return rc;
            const float *out=(const float *)s->output.base;
            for (unsigned r=0; r<rows; ++r)
                memcpy(c+(size_t)(i+r)*n+j,out+(size_t)r*cols,(size_t)cols*4);
            j+=cols;
        }
        i+=rows;
    }
    return 0;
}
int qx_hmx_expert(qx_hmx *s,uint32_t m,uint32_t h,uint32_t f,const uint16_t *x,
                  const uint16_t *gate,const uint16_t *up,const uint16_t *down,float *y) {
    if (!s || s->closing || !m || !h || !f || !x || !gate || !up || !down || !y) return EINVAL;
    size_t xi=qx_bytes(m,h,2), wi=qx_bytes(f,h,2), yo=qx_bytes(m,h,4);
    qx_dims d={m,f,h};
    if (!xi || !wi || !yo || sizeof(d)+xi+3*wi>QX_HMX_SLOT_BYTES) return E2BIG;
    if (qx_queue_closed(&s->client)) return EPIPE;
    uint8_t *in=s->input.base;
    memcpy(in,&d,sizeof(d)); in+=sizeof(d);
    memcpy(in,x,xi); in+=xi;
    memcpy(in,gate,wi); memcpy(in+wi,up,wi); memcpy(in+2*wi,down,wi);
    int rc=run(s,QX_OP_EXPERT,sizeof(d)+xi+3*wi,yo);
    if (!rc) memcpy(y,s->output.base,yo);
    return rc;
}
