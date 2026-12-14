/* Compare the integer kernels with weights streamed through a VTCM ring against direct DDR reads, bit for bit.
   The DMA stub copies memory on wait and can fail one start, one wait, or every wait from one on.
   The row-major kernel and the routed expert run the production code of compact.o and kernel.o. */
#include <assert.h>
#include <hexagon_sim_timer.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <AEEStdErr.h>
#include <HAP_compute_res.h>
#include <HAP_power.h>
#include "../../weights/vendor/iq_tables.inc"
#include "int_panels.h"
#include "k_int.h"
#include "iq2_int.h"
#include "float_dot.h"
#include "kernel.h"
#include "compact_workers.h"
#include "../model/int_fixture.h"

/* Wait wait_failure fails, and the repeat waits after it, or every later wait when persistent. */
static unsigned starts,waits,start_failure,wait_failure,repeat,persistent;
static const uint8_t *source_begin,*source_end;
static const uint8_t *ring_begin,*ring_end;

int qx_dma_open(qx_dma *d) { return d->active ? AEE_EBADPARM : 0; }
int qx_dma_publish(const void *data,size_t bytes) { (void)data; (void)bytes; return 0; }
int qx_dma_start(qx_dma *d,const void *source,size_t source_bytes,size_t source_offset,
                 void *vtcm,size_t grant_bytes,size_t vtcm_offset,size_t length) {
    assert(!d->active && length && length%128==0);
    assert(source_offset+length<=source_bytes && vtcm_offset+length<=grant_bytes);
    const uint8_t *src=(const uint8_t *)source+source_offset;
    uint8_t *dst=(uint8_t *)vtcm+vtcm_offset;
    assert(src>=source_begin && src+length<=source_end && dst>=ring_begin && dst+length<=ring_end);
    assert(!((uintptr_t)src%128) && !((uintptr_t)dst%128));
    if (++starts==start_failure) return AEE_EBADPARM;
    d->source=(uint32_t)(uintptr_t)src;
    d->destination=(uint32_t)(uintptr_t)dst;
    d->control=(uint32_t)length;
    d->active=1;
    return 0;
}
int qx_dma_wait(qx_dma *d,unsigned timeout_us) {
    assert(d->active && timeout_us);
    ++waits;
    if (wait_failure && waits>=wait_failure && (persistent || waits<=wait_failure+repeat)) return AEE_EEXPIRED;
    memcpy((void *)(uintptr_t)d->destination,(const void *)(uintptr_t)d->source,d->control);
    d->active=0;
    return 0;
}

/* An extended record is EXTENDED_VA..+EXPERT_BYTES. The stub moves it from tiled[], which the CPU path never reads. */
#define EXTENDED_VA (UINT64_C(1)<<36)
static uint8_t *extended_bytes;
static unsigned start64_failure;
int qx_dma_start64(qx_dma *d,uint64_t source,void *vtcm,size_t grant_bytes,size_t vtcm_offset,size_t length) {
    assert(!d->active && length && length%128==0 && source%128==0 && vtcm_offset+length<=grant_bytes);
    assert(source>=EXTENDED_VA && source+length<=EXTENDED_VA+1277952);
    uint8_t *dst=(uint8_t *)vtcm+vtcm_offset;
    assert(!((uintptr_t)dst%128));
    if (++starts==start64_failure) return AEE_EBADPARM;
    d->source=(uint32_t)(uintptr_t)(extended_bytes+(source-EXTENDED_VA));
    d->destination=(uint32_t)(uintptr_t)dst;
    d->control=(uint32_t)length;
    d->active=1;
    return 0;
}

/* Weights end where a guard region starts, so a DMA past the last row fails the stub check. */
enum { PANELS=11, WORKERS=2, MAX_K=512, GUARD=256, ROWS=37, EXPERT_BYTES=1277952 };
static uint8_t source[EXPERT_BYTES+128+GUARD] __attribute__((aligned(128)));
static uint8_t ring[(4*32*QX_Q5_HEAD_ROW_BYTES+256)*WORKERS] __attribute__((aligned(128)));
static uint16_t input[24*QX_Q5_HEAD_K];
static qx_int_row rows[INT_INPUTS] __attribute__((aligned(128)));
static qx_k_int_row k_rows[INT_INPUTS];
static qx_iq2_int_row iq2_rows[INT_INPUTS];
static float float_rows[INT_INPUTS*MAX_K] __attribute__((aligned(128)));
static float expected[INT_INPUTS*PANELS*32],actual[INT_INPUTS*PANELS*32];
static qx_dma dma[QX_WORKER_MAX];

static void run(int_panels *job,int stream,uint8_t poison) {
    job->out=stream ? actual : expected;
    job->dma=stream ? dma : NULL;
    job->ring=stream ? ring : NULL;
    job->streamed=job->direct=0;
    starts=waits=0;
    /* A stale slot would give a different result. */
    memset(ring,poison,sizeof(ring));
    memset(job->out,0,sizeof(actual));
    for (unsigned i=0;i<WORKERS;++i) int_panels_job(job,i,WORKERS);
}

static void check(unsigned type,unsigned k,unsigned m,unsigned skew) {
    uint8_t *weights=source+skew;
    size_t panel_bytes=type==13 ? 32*QX_Q5_HEAD_ROW_BYTES : qx_dense_bytes(QX_DENSE_V1,type,32,k);
    size_t block=type==13 ? 32*QX_Q5_HEAD_BLOCK_BYTES : 32*qx_dense_block_bytes(type);
    uint32_t state=7;
    for (size_t i=0;i<PANELS*panel_bytes;++i) weights[i]=lcg(&state)>>24;
    /* Keep the binary16 scales finite and small. The head stores d and dmin as byte pairs. Dense planes 0 and 1 hold the low and high bytes. */
    for (size_t b=0;b<PANELS*panel_bytes;b+=block)
        for (unsigned c=0;c<(type==13?64:32);++c) weights[b+(type==13?2*c+1:32+c)]=0x20;
    int_inputs(&state,k,input);
    for (unsigned j=0;j<m;++j) assert(!qx_int_quantize(input+j*k,k,rows+j));
    source_begin=weights; source_end=weights+PANELS*panel_bytes;
    /* Each half-slot holds two panels plus alignment slack. Larger
       panels travel one at a time. Fail the second transfer in both cases. */
    unsigned burst=panel_bytes>16384?1:2;
    unsigned descriptors=burst==1?PANELS:6;
    int_panels job={type,PANELS*32,k,weights,panel_bytes,rows,m,NULL,PANELS*32,NULL,NULL,WORKERS*(4*panel_bytes+256),0,0,
                    QX_INT_PANEL_ROWS,int_panels_matmul};
    ring_begin=ring; ring_end=ring+job.ring_bytes;
    assert(job.ring_bytes<=sizeof(ring));
    run(&job,0,0xff);
    assert(job.direct==PANELS && !job.streamed);

    run(&job,1,0xff);
    assert(!memcmp(expected,actual,m*PANELS*32*sizeof(float)));
    assert(job.streamed==PANELS && !job.direct && starts==descriptors && waits==descriptors);

    start_failure=2;
    run(&job,1,0xff);
    assert(!memcmp(expected,actual,m*PANELS*32*sizeof(float)));
    assert(job.streamed==burst+PANELS-PANELS/2 && job.direct==PANELS/2-burst);
    start_failure=0;

    /* The second wait drains the late transfer. Its slot stays unread. */
    wait_failure=2;
    run(&job,1,0xff);
    assert(!memcmp(expected,actual,m*PANELS*32*sizeof(float)));
    assert(job.streamed==burst+PANELS-PANELS/2 && job.direct==PANELS/2-burst && !dma[0].active && !dma[1].active);

    persistent=1;
    run(&job,1,0xff);
    assert(!memcmp(expected,actual,m*PANELS*32*sizeof(float)));
    assert(job.streamed==burst && job.direct==PANELS-burst && dma[0].active && dma[1].active);
    wait_failure=persistent=0;

    /* A descriptor that is still active keeps its worker on DDR. */
    run(&job,1,0xff);
    assert(!memcmp(expected,actual,m*PANELS*32*sizeof(float)));
    assert(job.direct==PANELS && !job.streamed && !starts);
    dma[0].active=dma[1].active=0;
}

/* Random blocks with small finite binary16 scales, or small float values. */
static void fill_rows(unsigned type,unsigned k,uint8_t *raw,size_t count,uint32_t *state) {
    size_t stride=qx_dsp_row_bytes(type,k),bytes=count*stride;
    for (size_t i=0;i<bytes;++i) raw[i]=lcg(state)>>24;
    if (type==0 || type==30) {
        for (size_t i=0;i<bytes/(type?2:4);++i) {
            float value=((int)(lcg(state)>>16)-32768)/65536.0f;
            uint32_t bits;
            memcpy(&bits,&value,4);
            if (type) { uint16_t high=bits>>16; memcpy(raw+2*i,&high,2); }
            else memcpy(raw+4*i,&bits,4);
        }
        return;
    }
    unsigned block=stride/(k/256),at=type==10?80:type==11?108:type==14?208:0;
    unsigned count_d=type==11||type==14||type==16||type==22?1:2;
    for (size_t b=0;b<bytes;b+=block)
        for (unsigned c=0;c<count_d;++c) { raw[b+at+2*c]=0; raw[b+at+2*c+1]=0x20; }
}

static const void *prepare(unsigned type,unsigned k,unsigned m) {
    if (type==0 || type==30) { qx_float_rows(input,m*k,float_rows); return float_rows; }
    for (unsigned j=0;j<m;++j) {
        assert(!qx_int_quantize(input+j*k,k,rows+j));
        if (type==16 || type==22) qx_iq2_int_prepare(rows+j,k,iq2_rows+j);
        else qx_k_int_prepare(type,rows+j,k,k_rows+j);
    }
    return type==16 || type==22 ? (const void *)iq2_rows : (const void *)k_rows;
}

/* Two workers take 18 and 19 rows in chunks of 5, so each has a short last chunk. Worker 0 starts DMA 1 to 4. */
static void check_rows(unsigned type,unsigned m,unsigned skew) {
    const unsigned k=type==16 ? 256 : MAX_K,stride=qx_dsp_row_bytes(type,k);
    uint8_t *end=source+sizeof(source)-GUARD-skew,*weights=end-ROWS*stride;
    uint32_t state=11+type;
    fill_rows(type,k,weights,ROWS,&state);
    int_inputs(&state,k,input);
    source_begin=weights; source_end=end;
    int_panels job={type,ROWS,k,weights,stride,prepare(type,k,m),m,NULL,ROWS,NULL,NULL,WORKERS*2*(8*stride+256),0,0,
                    1,qx_int_rows_matmul};
    ring_begin=ring; ring_end=ring+job.ring_bytes;
    assert(job.ring_bytes<=sizeof(ring));
    size_t out=m*ROWS*sizeof(float);
    memset(end,0xa5,GUARD);
    run(&job,0,0xff);
    assert(job.direct==ROWS && !job.streamed);

    /* Other ring and guard bytes give the same result. */
    for (unsigned poison=0;poison<2;++poison) {
        memset(end,poison?0x5a:0xa5,GUARD);
        run(&job,1,poison?0x00:0xff);
        assert(!memcmp(expected,actual,out));
        assert(job.streamed==ROWS && !job.direct && starts==8 && waits==8);
    }

    start_failure=2;
    run(&job,1,0xff);
    assert(!memcmp(expected,actual,out) && job.streamed==5+19 && job.direct==13);
    start_failure=0;

    wait_failure=2;
    run(&job,1,0xff);
    assert(!memcmp(expected,actual,out) && job.streamed==5+19 && job.direct==13 && !dma[0].active && !dma[1].active);

    persistent=1;
    run(&job,1,0xff);
    assert(!memcmp(expected,actual,out) && job.streamed==5 && job.direct==ROWS-5 && dma[0].active && dma[1].active);
    wait_failure=persistent=0;

    run(&job,1,0xff);
    assert(!memcmp(expected,actual,out) && job.direct==ROWS && !job.streamed && !starts);
    dma[0].active=dma[1].active=0;

    /* A chunk without one aligned 128-byte block stays in DDR. */
    if (type==16) {
        job.n=1;
        job.encoded=end-stride;
        source_begin=job.encoded;
        run(&job,0,0xff);
        run(&job,1,0xff);
        assert(!memcmp(expected,actual,out) && job.direct==1 && !job.streamed && !starts);
    }
}

/* Simulated compute resource: one VTCM block, an HMX lock, and no power votes. */
enum { VTCM_BYTES=4u<<20 };
static uint8_t vtcm[VTCM_BYTES] __attribute__((aligned(4096)));
static unsigned held;
int compute_resource_attr_init(compute_res_attr_t *attr) { memset(attr,0,sizeof(*attr)); return 0; }
int compute_resource_attr_set_vtcm_param(compute_res_attr_t *attr,unsigned size,unsigned char single) {
    (void)single; memcpy(attr,&size,sizeof(size)); return 0;
}
int compute_resource_attr_set_hmx_param(compute_res_attr_t *attr,unsigned char enable) { (void)attr; (void)enable; return 0; }
void *compute_resource_attr_get_vtcm_ptr(compute_res_attr_t *attr) { (void)attr; return vtcm; }
int compute_resource_query_VTCM(unsigned app,unsigned *total,compute_res_vtcm_page_t *total_layout,
                                unsigned *avail,compute_res_vtcm_page_t *avail_layout) {
    (void)app; (void)total_layout; (void)avail_layout;
    *total=*avail=VTCM_BYTES;
    return 0;
}
unsigned compute_resource_acquire(compute_res_attr_t *attr,unsigned timeout) {
    unsigned size;
    memcpy(&size,attr,sizeof(size));
    (void)timeout;
    assert(!held && size<=VTCM_BYTES);
    return held=1;
}
int compute_resource_release(unsigned id) { assert(held==id); held=0; return 0; }
int compute_resource_hmx_lock2(unsigned id,compute_res_hmx_type_t type) { (void)type; assert(held==id); return 0; }
int compute_resource_hmx_unlock2(unsigned id,compute_res_hmx_type_t type) { (void)type; assert(held==id); return 0; }
int HAP_power_set(void *context,HAP_power_request_t *request) { (void)context; (void)request; return 0; }

static unsigned test_workers,dispatches;
static unsigned long long job_cycles,longest;
void qx_workers_run(qx_dsp_context *ctx,qx_worker_job job,void *arg) {
    (void)ctx;
    if (!test_workers) {
        for (unsigned i=0;i<WORKERS;++i) job(arg,i,WORKERS);
        return;
    }
    for (unsigned i=test_workers;i;--i) {
        uint64_t start=hexagon_sim_read_pcycles();
        job(arg,i-1,test_workers);
        uint64_t used=hexagon_sim_read_pcycles()-start;
        if (!dispatches) {
            job_cycles+=used;
            if (used>longest) longest=used;
        }
    }
    ++dispatches;
}
qx_compact_workers *qx_workers_for_matrix(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k) {
    (void)ctx; (void)type; (void)m; (void)n; (void)k; return NULL;
}
/* Defer the full panels until join. Only the last columns may have
   changed between submission and join, even with a cached input. */
static struct {
    int active;
    qx_worker_job launch;
    int_panels *span;
    const float *expected;
    unsigned tail,visits;
} delay;
qx_compact_workers *qx_workers_for_dense(qx_dsp_context *ctx) {
    (void)ctx;
    return delay.active ? (qx_compact_workers *)&delay : NULL;
}
uint16_t *qx_workers_submit(qx_compact_workers *p,qx_decode_rows d,unsigned type,const uint8_t *raw,
                            unsigned count,unsigned k,unsigned stride,unsigned buffer,uint16_t *bank) { abort(); }
void qx_workers_submit_dense(qx_compact_workers *p,unsigned type,const uint8_t *raw,unsigned k,uint16_t *bank) { abort(); }
void qx_workers_finish(qx_compact_workers *p) { abort(); }
void qx_workers_start_job(qx_compact_workers *p,qx_worker_job j,void *arg) {
    assert(p==(qx_compact_workers *)&delay && delay.active && !delay.launch);
    delay.launch=j; delay.span=arg;
    int_panels *a=arg;
    assert(a->stride==a->n+delay.tail && a->type==8 && a->kind==QX_KERNEL_DENSE);
    for (unsigned i=0;i<a->m*a->stride;++i) assert(a->out[i]==1234567.0f);
}
void qx_workers_join_job(qx_compact_workers *p) {
    assert(p==(qx_compact_workers *)&delay && delay.launch);
    int_panels *a=delay.span;
    for (unsigned i=0;i<a->m;++i) {
        unsigned n=i*a->stride+a->n;
        assert(!memcmp(a->out+n,delay.expected+n,delay.tail*sizeof(float)));
        assert(a->out[n-1]==1234567.0f);
    }
    qx_workers_run(NULL,delay.launch,a);
    delay.launch=NULL; ++delay.visits;
}

static float reference[INT_INPUTS*2048],streamed[INT_INPUTS*2048],fused[INT_INPUTS*1024],split[INT_INPUTS*1024];
static uint64_t counters[4];
static qx_dsp_counters kernels;

static int expert(unsigned m,const uint8_t *record,float *y,int stream) {
    static const uint32_t types[3]={10,10,12};
    qx_dsp_context ctx={0};
    ctx.stream_dma=stream ? dma : NULL;
    ctx.stream_rows=counters;
    ctx.counters=&kernels;
    memset(counters,0,sizeof(counters));
    memset(&kernels,0,sizeof(kernels));
    starts=waits=0;
    memset(vtcm,0xff,sizeof(vtcm));
    /* The expert itself reports a transfer that is still active, so its caller keeps the source. */
    int rc=qx_dsp_compact_expert(&ctx,m,input,record,types,y);
    assert(rc==(qx_dma_any_active(dma,QX_WORKER_MAX)?AEE_EBADSTATE:0));
    int release=qx_dsp_release(&ctx);
    return rc?rc:release;
}

/* One routed record of Q2_K gate and up and Q4_K down. Gate and up take one 1024-row call. */
static void check_expert(unsigned m,unsigned skew) {
    const size_t gate=512*672;
    uint8_t *end=source+sizeof(source)-GUARD-skew,*record=end-EXPERT_BYTES;
    uint32_t state=5+m;
    fill_rows(10,2048,record,1024,&state);
    fill_rows(12,512,record+2*gate,2048,&state);
    int_inputs(&state,2048,input);
    source_begin=record; source_end=end;
    ring_begin=vtcm+(2u<<20); ring_end=vtcm+VTCM_BYTES;

    /* The fused call equals two calls of 512 rows. Outside an expert, the rows count as dense. */
    qx_dsp_context ctx={0};
    ctx.stream_dma=dma;
    ctx.stream_rows=counters;
    ctx.counters=&kernels;
    /* The three calls share one input. The second and third reuse its prepared rows. */
    qx_row_cache cache={0};
    ctx.row_cache=&cache;
    memset(counters,0,sizeof(counters));
    memset(&kernels,0,sizeof(kernels));
    assert(!qx_dsp_compact_matmul(&ctx,10,m,1024,2048,input,record,fused));
    assert(!qx_dsp_compact_matmul(&ctx,10,m,512,2048,input,record,split));
    assert(!qx_dsp_compact_matmul(&ctx,10,m,512,2048,input,record+gate,split+m*512));
    assert(cache.hits==2 && cache.misses==1);
    assert(counters[0]==2048 && !counters[1] && !counters[2] && !counters[3]);
    /* Each call counts its weight bytes once in its class, and its run time is inside its total time. */
    const qx_kernel_counters *dense=&kernels.kernel[QX_KERNEL_DENSE];
    assert(dense->calls==3 && dense->bytes==4*gate && !kernels.kernel[QX_KERNEL_EXPERT].calls);
    assert(dense->run_us<=dense->total_us && dense->kernel_us<=dense->run_us);
    /* A changed input value or another format prepares new rows. */
    input[m*2048-1]^=1;
    assert(!qx_dsp_compact_matmul(&ctx,10,m,512,2048,input,record,reference));
    input[m*2048-1]^=1;
    assert(!qx_dsp_compact_matmul(&ctx,12,m,512,2048,input,record,reference));
    assert(cache.hits==2 && cache.misses==3);
    assert(!qx_dsp_compact_matmul(&ctx,10,m,512,2048,input,record,reference));
    assert(cache.hits==3 && !memcmp(reference,split,m*512*sizeof(float)));
    qx_row_cache_free(&cache);
    assert(!qx_dsp_release(&ctx));

    for (unsigned j=0;j<m;++j)
        for (unsigned h=0;h<2;++h) assert(!memcmp(fused+j*1024+h*512,split+h*m*512+j*512,512*sizeof(float)));

    assert(!expert(m,record,reference,0));
    assert(!counters[0] && !counters[1] && !counters[2] && counters[3]==3072);
    const qx_kernel_counters *routed=&kernels.kernel[QX_KERNEL_EXPERT];
    assert(routed->calls==2 && routed->bytes==EXPERT_BYTES && !kernels.kernel[QX_KERNEL_DENSE].calls && !routed->dma_wait_us);
    assert(!expert(m,record,streamed,1));
    assert(!memcmp(reference,streamed,m*2048*sizeof(float)));
    /* Each worker moves four chunks of gate and up, then four chunks of down. */
    assert(!counters[0] && !counters[1] && counters[2]==3072 && !counters[3] && starts==16 && waits==16);

    start_failure=6;
    assert(!expert(m,record,streamed,1));
    assert(!memcmp(reference,streamed,m*2048*sizeof(float)) && counters[2]+counters[3]==3072 && counters[3]);
    start_failure=0;

    wait_failure=3;
    assert(!expert(m,record,streamed,1));
    assert(!memcmp(reference,streamed,m*2048*sizeof(float)) && counters[2]+counters[3]==3072 && counters[3]);

    /* Two failed waits in a row leave the transfer of worker 0 active. The expert fails at once. */
    repeat=1;
    assert(expert(m,record,streamed,1)==AEE_EBADSTATE);
    assert(dma[0].active && !dma[1].active && waits==3+repeat+4);
    repeat=0;
    held=0;
    dma[0].active=0;

    /* An undrained descriptor keeps the resource held. */
    persistent=1;
    assert(expert(m,record,streamed,1)==AEE_EBADSTATE);
    assert(dma[0].active && dma[1].active);
    wait_failure=persistent=0;
    held=0;
    dma[0].active=dma[1].active=0;
}

/* The same record as tiles at an extended address takes DMA only and equals the pointer path, bit for bit.
   A failed start or wait fails the call: no unit falls back to a CPU read. */
static uint8_t tiled[EXPERT_BYTES] __attribute__((aligned(4096)));
static int extended_expert(unsigned m,float *y,qx_dma *expert_dma,const uint32_t types[3]) {
    qx_dsp_context ctx={0};
    ctx.stream_dma=dma;
    ctx.expert_dma=expert_dma;
    ctx.stream_rows=counters;
    memset(counters,0,sizeof(counters));
    starts=waits=0;
    memset(vtcm,0xff,sizeof(vtcm));
    int rc=qx_dsp_extended_expert(&ctx,m,input,EXTENDED_VA,EXPERT_BYTES,types,y);
    int released=qx_dsp_release(&ctx);
    assert(!ctx.extended);
    return rc?rc:released;
}
static void check_extended(unsigned m) {
    static const uint32_t types[3]={QX_TYPE_Q2_K_TILED,QX_TYPE_Q2_K_TILED,QX_TYPE_Q4_K_TILED};
    static uint8_t gguf[EXPERT_BYTES] __attribute__((aligned(128)));
    static qx_dma copy_dma;
    const size_t gate=512*672;
    uint32_t state=9+m;
    fill_rows(10,2048,gguf,1024,&state);
    fill_rows(12,512,gguf+2*gate,2048,&state);
    qx_k_tile_rows(10,1024,2048,tiled,gguf,1);
    qx_k_tile_rows(12,2048,512,tiled+2*gate,gguf+2*gate,1);
    int_inputs(&state,2048,input);
    extended_bytes=tiled;
    source_begin=tiled; source_end=tiled+EXPERT_BYTES;
    ring_begin=vtcm+(2u<<20); ring_end=vtcm+VTCM_BYTES;

    qx_dsp_context ctx={0};
    ctx.stream_dma=dma;
    ctx.stream_rows=counters;
    memset(counters,0,sizeof(counters));
    assert(!qx_dsp_compact_expert(&ctx,m,input,tiled,types,reference));
    assert(!qx_dsp_release(&ctx));

    assert(!extended_expert(m,streamed,NULL,types));
    assert(!memcmp(reference,streamed,m*2048*sizeof(float)));
    /* Each of the two workers receives 16 gate/up panels of 21,504
       bytes and 32 down panels of 9,216 bytes, in groups of three. */
    assert(counters[2]==3072 && !counters[3] && starts==54 && waits==54);

    start64_failure=6;
    assert(extended_expert(m,streamed,NULL,types)==AEE_EFAILED && !counters[3]);
    start64_failure=0;
    wait_failure=3;
    assert(extended_expert(m,streamed,NULL,types)==AEE_EFAILED && !counters[3] && !dma[0].active && !dma[1].active);
    wait_failure=0;
    /* An unaligned record never reaches the kernels. */
    qx_dsp_context bad={0};
    assert(qx_dsp_extended_expert(&bad,m,input,EXTENDED_VA+64,EXPERT_BYTES,types,streamed)==AEE_EBADPARM);

    /* A record that the integer path declines (here an untiled type) goes to the heap through VTCM, then takes the pointer path. */
    static const uint32_t untiled[3]={10,10,12};
    source_begin=gguf; source_end=gguf+EXPERT_BYTES;
    assert(!expert(m,gguf,reference,1));
    /* The heap copy is the source of the pointer path. */
    source_begin=NULL; source_end=(const uint8_t *)UINTPTR_MAX;
    extended_bytes=gguf;
    assert(!extended_expert(m,streamed,&copy_dma,untiled));
    assert(!memcmp(reference,streamed,m*2048*sizeof(float)) && !copy_dma.active);
}

/* The phone's v5 layout uses the Q3_K down projection. Gate/up see
   the same input across experts, while every intermediate is different.
   Compare an uncached pointer with a resident session and a 40-bit source.
   Scratch must not escape into the live DMA ring, or displace the cached
   activation with a unique intermediate. */
static void check_v5(void) {
    enum { BYTES=1138688, GATE_UP=1024*672 };
    static const uint32_t types[3]={QX_TYPE_Q2_K_TILED,QX_TYPE_Q2_K_TILED,QX_TYPE_Q3_K_TILED};
    static uint8_t other[BYTES] __attribute__((aligned(4096)));
    static float second[INT_INPUTS*2048];
    uint32_t state=897;
    assert(qx_dsp_row_bytes(11,512)*2048+GATE_UP==BYTES);
    fill_rows(10,2048,source,1024,&state);
    fill_rows(11,512,source+GATE_UP,2048,&state);
    qx_k_tile_rows(10,1024,2048,tiled,source,1);
    qx_k_tile_rows(11,2048,512,tiled+GATE_UP,source+GATE_UP,1);
    fill_rows(10,2048,source,1024,&state);
    qx_k_tile_rows(10,1024,2048,other,source,1);
    memcpy(other+GATE_UP,tiled+GATE_UP,BYTES-GATE_UP);
    ring_begin=vtcm+(2u<<20);ring_end=vtcm+VTCM_BYTES;
    unsigned defects=0;
    for (unsigned m=1;m<=QX_INT_MAX_ROWS;++m) {
        qx_dsp_context ref={.expert_pipeline_mode=QX_EXPERT_REFERENCE};
        int_inputs(&state,2048,input);
        assert(!qx_dsp_compact_expert(&ref,m,input,tiled,types,reference));
        assert(!qx_dsp_compact_expert(&ref,m,input,other,types,second));
        assert(memcmp(reference,second,m*2048*sizeof(float)));
        assert(!qx_dsp_release(&ref));
        qx_row_cache cache={0};
        qx_dsp_context ctx={.stream_dma=dma,.stream_rows=counters,.row_cache=&cache};
        memset(vtcm,0x5d,sizeof(vtcm));
        memset(counters,0,sizeof(counters));starts=waits=0;
        uint64_t cycles=0;
        for (unsigned pass=0;pass<2;++pass) {
            extended_bytes=pass?other:tiled;
            uint64_t start=hexagon_sim_read_pcycles();
            assert(!qx_dsp_extended_expert(&ctx,m,input,EXTENDED_VA,BYTES,types,streamed));
            cycles+=hexagon_sim_read_pcycles()-start;
            assert(!memcmp(pass?second:reference,streamed,m*2048*sizeof(float)));
            assert(!ctx.extended && !ctx.stream_expert && !ctx.expert_banks);
        }
        /* Two passes, two workers each. A worker takes 16 gate/up
           panels and eight groups of four 7,040-byte down panels. */
        assert(starts==96 && waits==96 && counters[2]==6144 && !counters[3]);
        printf("v5 m=%u cycles2=%llu heap=%u row_hits=%u row_misses=%u\n",m,
               (unsigned long long)cycles,(unsigned)qx_dsp_expert_heap_bytes(&ctx),
               (unsigned)cache.hits,(unsigned)cache.misses);
        defects+=qx_dsp_expert_heap_bytes(&ctx)!=0 || cache.hits!=1 || cache.misses!=1;
        assert(!qx_dsp_release(&ctx));
        qx_row_cache_free(&cache);
    }
    assert(!defects);
    puts("PASS v5 Q2_K/Q3_K expert, 1..6 rows, no intermediate heap allocation or row-cache pollution");
}

/* The head pick equals a scalar scan of the window logits: the first row with the largest value. */
static void check_pick(void) {
    static float logits[512] __attribute__((aligned(128)));
    const qx_q5_head_window window={QX_Q5_HEAD_V1,QX_Q5_HEAD_ROWS-512,512};
    const size_t bytes=qx_q5_head_bytes(&window),block=32*QX_Q5_HEAD_BLOCK_BYTES;
    assert(bytes && bytes<=sizeof(source));
    uint32_t state=3;
    int_inputs(&state,QX_Q5_HEAD_K,input);
    for (unsigned zero=0;zero<2;++zero) {
        for (size_t i=0;i<bytes;++i) source[i]=zero?0:lcg(&state)>>24;
        if (!zero) for (size_t b=0;b<bytes;b+=block) for (unsigned c=0;c<64;++c) source[b+2*c+1]=0x20;
        qx_dsp_context ctx={0};
        assert(!qx_dsp_q5_head_matmul(&ctx,&window,1,input,source,bytes,logits,512,NULL,NULL));
        qx_q5_head_pick pick={0,0},expected={-INFINITY,0};
        for (unsigned r=0;r<512;++r) if (logits[r]>expected.logit) expected=(qx_q5_head_pick){logits[r],window.first_row+r};
        assert(!qx_dsp_q5_head_matmul(&ctx,&window,1,input,source,bytes,NULL,0,NULL,&pick));
        assert(pick.token==expected.token && pick.logit==expected.logit);
        /* A session buffer for the window logits gives the same pick. */
        static float session_logits[QX_Q5_HEAD_WINDOW] __attribute__((aligned(128)));
        ctx.head_logits=session_logits;
        pick=(qx_q5_head_pick){0,0};
        assert(!qx_dsp_q5_head_matmul(&ctx,&window,1,input,source,bytes,NULL,0,NULL,&pick));
        assert(!qx_dsp_release(&ctx));
        assert(pick.token==expected.token && pick.logit==expected.logit);
        /* Zero weights give equal logits, so the first row wins. */
        assert(!zero || pick.token==window.first_row);
    }
}

/* Two contiguous, fully validated windows keep their original tile
   layout. Compare every logit with the two independent dispatches. */
static void check_head_run(void) {
    enum { W=QX_Q5_HEAD_WINDOW, M=INT_INPUTS, BYTES=W*QX_Q5_HEAD_ROW_BYTES };
    static uint8_t data[2*BYTES] __attribute__((aligned(128)));
    static float ref[M*W],both[M*2*W+1];
    uint32_t state=13;
    int_inputs(&state,QX_Q5_HEAD_K,input);
    for (size_t i=0;i<sizeof(data);++i) data[i]=lcg(&state)>>24;
    for (size_t b=0;b<sizeof(data);b+=32*QX_Q5_HEAD_BLOCK_BYTES)
        for (unsigned i=0;i<64;++i) data[b+2*i+1]=0x20;
    qx_dsp_context ctx={0};
    qx_q5_head_window run={QX_DSP_Q5_RUN,3*W,2*W};
    assert(!qx_q5_head_bytes(&run)); /* Never a serialized pack descriptor. */
    assert(qx_dsp_q5_head_matmul(&ctx,&run,1,input,data,sizeof(data)-1,both,2*W,NULL,NULL));
    assert(qx_dsp_q5_head_matmul(&ctx,&run,1,input,data,sizeof(data),both,2*W-1,NULL,NULL));
    qx_q5_head_pick pick;
    assert(qx_dsp_q5_head_matmul(&ctx,&run,1,input,data,sizeof(data),NULL,0,NULL,&pick));
    for (unsigned m=1;m<=M;m+=M-1) {
        both[2*W*m]=-7.0f;
        assert(!qx_dsp_q5_head_matmul(&ctx,&run,m,input,data,sizeof(data),both,2*W*m,NULL,NULL));
        assert(both[2*W*m]==-7.0f);
        for (unsigned i=0;i<2;++i) {
            qx_q5_head_window single={QX_Q5_HEAD_V1,(3+i)*W,W};
            assert(!qx_dsp_q5_head_matmul(&ctx,&single,m,input,data+i*BYTES,BYTES,ref,W*m,NULL,NULL));
            for (unsigned j=0;j<m;++j) assert(!memcmp(both+(2*j+i)*W,ref+j*W,W*sizeof(float)));
        }
    }
    assert(!qx_dsp_release(&ctx));
    puts("PASS grouped Q5 jobs match both 1024-row windows at widths one and six");
}

/* A verification batch takes the integer head and dense routes. Each row equals the same row alone, bit for bit. */
static void check_batch(unsigned m) {
    enum { N=64, K=512 };
    static float batch[24*512+1] __attribute__((aligned(128))),one[512] __attribute__((aligned(128)));
    const qx_q5_head_window window={QX_Q5_HEAD_V1,QX_Q5_HEAD_ROWS-512,512};
    const size_t head_bytes=qx_q5_head_bytes(&window),head_block=32*QX_Q5_HEAD_BLOCK_BYTES;
    const size_t dense_bytes=qx_dense_bytes(QX_DENSE_V1,8,N,K),dense_block=32*qx_dense_block_bytes(8);
    uint32_t state=17;
    int_inputs(&state,QX_Q5_HEAD_K,input);
    for (unsigned i=INT_INPUTS;i<m;i+=INT_INPUTS) int_inputs(&state,QX_Q5_HEAD_K,input+i*QX_Q5_HEAD_K);
    for (unsigned dense=0;dense<2;++dense) {
        size_t bytes=dense?dense_bytes:head_bytes,block=dense?dense_block:head_block;
        unsigned rows=dense?N:512,k=dense?K:QX_Q5_HEAD_K;
        for (size_t i=0;i<bytes;++i) source[i]=lcg(&state)>>24;
        for (size_t b=0;b<bytes;b+=block)
            for (unsigned c=0;c<(dense?32:64);++c) source[b+(dense?32+c:2*c+1)]=0x20;
        qx_dsp_context ctx={.verifying=m>INT_INPUTS};
        memset(&kernels,0,sizeof(kernels));
        ctx.counters=&kernels;
        batch[m*rows]=9148;
        if (dense) assert(!qx_dsp_dense_matmul(&ctx,QX_DENSE_V1,8,m,N,K,input,source,bytes,batch));
        else assert(!qx_dsp_q5_head_matmul(&ctx,&window,m,input,source,bytes,batch,m*512,NULL,NULL));
        assert(batch[m*rows]==9148);
        for (unsigned j=0;j<m;++j) {
            if (dense) assert(!qx_dsp_dense_matmul(&ctx,QX_DENSE_V1,8,1,N,K,input+j*k,source,bytes,one));
            else assert(!qx_dsp_q5_head_matmul(&ctx,&window,1,input+j*k,source,bytes,one,512,NULL,NULL));
            assert(!memcmp(batch+j*rows,one,rows*sizeof(float)));
        }
        assert(!qx_dsp_release(&ctx));
        assert(kernels.kernel[dense?QX_KERNEL_DENSE:QX_KERNEL_HEAD].calls==m+1);
    }
}

/* The link wraps memalign. A set flag fails the next call, as a full heap would. */
void *__real_memalign(size_t alignment,size_t bytes);
static int fail_next_memalign;
void *__wrap_memalign(size_t alignment,size_t bytes) {
    if (fail_next_memalign) { fail_next_memalign=0; return NULL; }
    return __real_memalign(alignment,bytes);
}

/* A failed row allocation declines a verification batch of 12 rows, so the caller takes HMX.
   Each failure counts once. This simulator has no HMX, so the test stops at the decline. */
static void check_alloc_fallback(void) {
    enum { M=12, N=512, K=2048 };
    qx_dsp_context ctx={.verifying=1};
    memset(&kernels,0,sizeof(kernels));
    ctx.counters=&kernels;
    uint32_t state=23;
    int_inputs(&state,K,input);
    for (unsigned i=INT_INPUTS;i<M;i+=INT_INPUTS) int_inputs(&state,K,input+i*K);
    fill_rows(10,K,source,N,&state);
    int rc=0;
    fail_next_memalign=1;
    assert(!qx_dsp_int_matmul(&ctx,10,M,N,K,input,source,qx_dsp_row_bytes(10,K),reference,&rc,NULL));
    assert(kernels.int_alloc_fallbacks==1 && !rc && !fail_next_memalign);
    /* With memory, the same batch takes the integer path and counts nothing. */
    assert(qx_dsp_int_matmul(&ctx,10,M,N,K,input,source,qx_dsp_row_bytes(10,K),reference,&rc,NULL) && !rc);
    assert(kernels.int_alloc_fallbacks==1);
    assert(!qx_dsp_release(&ctx));
}

/* Through the real cache and tiled kernel. An uncached call converts
   many independent 1024-value blocks. A cache hit runs only the dots. */
static void check_activation(unsigned m,unsigned k,unsigned workers) {
    enum { N=32 };
    static uint16_t raw[INT_INPUTS*QX_INT_ROW_K+1];
    static qx_int_row temp[INT_INPUTS] __attribute__((aligned(128)));
    uint16_t *a=raw+1;
    uint32_t state=m*k;
    unsigned base=k==6144?12:11,type=qx_k_tile_type(base),stride=qx_dsp_row_bytes(type,k);
    int_inputs(&state,k,a);
    fill_rows(base,k,source,N,&state);
    qx_k_tile_rows(base,N,k,tiled,source,1);
    for (unsigned i=0;i<m;++i) assert(!qx_int_quantize_scalar(a+i*k,k,rows+i));
    int_panels_matmul(type,N,k,tiled,rows,m,expected,N);
    qx_row_cache cache={0};
    qx_dsp_context ctx={.row_cache=&cache};
    int rc=-1;
    test_workers=workers;
    for (unsigned pass=0;pass<3;++pass) {
        dispatches=0;job_cycles=longest=0;
        void *scratch=pass==2?temp:NULL;
        assert(qx_dsp_int_matmul(&ctx,type,m,N,k,a,tiled,stride,actual,&rc,scratch) && !rc);
        assert(!memcmp(actual,expected,4*m*N));
        if (!pass) {
            printf("input m=%u k=%u workers=%u jobs=%u first=%llu longest=%llu\n",
                   m,k,workers,dispatches,job_cycles,longest);
            fflush(stdout);
        }
        assert(dispatches==1+(pass!=1 && m*k>=4096));
        if (pass==2) for (unsigned i=0;i<m;++i) {
            assert(!memcmp(rows[i].q,temp[i].q,k) && !memcmp(rows[i].qp,temp[i].qp,k));
            assert(!memcmp(rows[i].scale,temp[i].scale,(k/256)*sizeof(float)));
            assert(!memcmp(rows[i].usum,temp[i].usum,(k/32)*8));
            assert(!memcmp(rows[i].uhalf,temp[i].uhalf,(k/32)*8));
            assert(!memcmp(rows[i].bias,temp[i].bias,(k/32)*8));
        }
    }
    assert(cache.misses==1 && cache.hits==1);
    for (unsigned i=0;i<3;++i) {
        unsigned offset=i==0?0:i==1?m*k/2:m*k-1;
        uint16_t saved=a[offset];
        a[offset]=i==1?0x7e00:0xfc00;
        memset(actual,0x5a,sizeof(actual));
        assert(!qx_dsp_int_matmul(&ctx,type,m,N,k,a,tiled,stride,actual,&rc,NULL));
        for (unsigned j=0;j<sizeof(actual);++j) assert(((unsigned char *)actual)[j]==0x5a);
        a[offset]=saved;
    }
    assert(qx_dsp_int_matmul(&ctx,type,m,N,k,a,tiled,stride,actual,&rc,NULL) && !rc);
    assert(!memcmp(actual,expected,4*m*N));
    test_workers=0;
    qx_row_cache_free(&cache);
    assert(!qx_dsp_release(&ctx));
}

static void check_tail(unsigned k,unsigned n,unsigned m,unsigned skew) {
    static uint16_t x[24*8192] __attribute__((aligned(128)));
    static uint8_t w[260*8192/32*34+128] __attribute__((aligned(128)));
    static float ref[24*260+32] __attribute__((aligned(128))),got[24*260+32] __attribute__((aligned(128)));
    uint32_t state=18;
    int_inputs(&state,k,x);
    for (unsigned i=INT_INPUTS;i<m;i+=INT_INPUTS) int_inputs(&state,k,x+i*k);
    size_t bytes=qx_dense_bytes(QX_DENSE_V1,8,n,k);
    assert(bytes && bytes+skew<=sizeof(w));
    for (size_t i=0;i<bytes;++i) w[skew+i]=lcg(&state)>>24;
    size_t at=skew;
    for (unsigned r=0;r<n;r+=32) {
        unsigned width=n-r<32?n-r:32;
        for (unsigned i=0;i<k/32;++i,at+=34*width)
            for (unsigned c=0;c<width;++c) w[at+width+c]=0x28;
    }
    assert(at==skew+bytes);
    qx_row_cache cache={0};
    qx_dsp_context ctx={.row_cache=&cache,.verifying=m>INT_INPUTS};
    for (size_t i=0;i<sizeof(ref)/sizeof(float);++i) ref[i]=got[i]=1234567.0f;
    assert(!qx_dsp_dense_matmul(&ctx,QX_DENSE_V1,8,m,n,k,x,w+skew,bytes,ref));
    delay.active=1; delay.expected=ref; delay.tail=n%32; delay.visits=0;
    assert(!qx_dsp_dense_matmul(&ctx,QX_DENSE_V1,8,m,n,k,x,w+skew,bytes,got));
    assert(!delay.launch && delay.visits==(delay.tail!=0));
    assert(!memcmp(ref,got,sizeof(ref)) && cache.hits==1 && cache.misses==1);
    for (unsigned i=m*n;i<sizeof(got)/sizeof(float);++i) assert(got[i]==1234567.0f);
    delay.active=0;
    assert(!qx_dsp_release(&ctx));
    qx_row_cache_free(&cache);
    printf("PASS parallel tail k=%u n=%u m=%u offset=%u\n",k,n,m,skew);
}
static void check_segments(void) {
    enum { N=64,K=512,M=24,S=67 };
    static uint8_t w[N*K*2+128] __attribute__((aligned(128)));
    static float y[M*S],ref[M*S],x[M*K] __attribute__((aligned(128)));
    static qx_int_row rows[M] __attribute__((aligned(128)));
    uint32_t state=29;
    int_inputs(&state,K,input);
    for (unsigned i=INT_INPUTS;i<M;i+=INT_INPUTS) int_inputs(&state,K,input+i*K);
    for (unsigned j=0;j<M;++j) {
        assert(!qx_int_quantize(input+j*K,K,rows+j));
        qx_float_rows(input+j*K,K,x+j*K);
    }
    for (unsigned i=0;i<sizeof(w);++i) w[i]=lcg(&state)>>24;
    for (unsigned t=0;t<5;++t) for (unsigned skew=0;skew<2;++skew) {
        for (unsigned m=7;m<=M;++m) {
            memset(y,0xa5,sizeof(y));
            memset(ref,0xa5,sizeof(ref));
            /* First the single-row oracle, then one dispatch with a padded output stride. */
            for (unsigned j=0;j<=m;++j) {
                unsigned r=j==m?m:1,first=j==m?0:j;
                float *out=j==m?y:ref+j*S;
                if (t==4) float_dot_matmul(30,N,K,w+skew,x+first*K,r,out,S);
                else if (t==3) dense_int_matmul(8,N,K,w+skew,rows+first,r,out,S);
                else k_tile_matmul(10+t,N,K,w+skew,rows+first,r,out,S);
            }
            assert(!memcmp(ref,y,sizeof(y)));
        }
    }
    puts("PASS 7..24 K/Q8/BF16 batches match single rows and preserve guards");
}

int main(void) {
    check_segments();
    for (unsigned m=1;m<=24;++m) check_tail(512,68,m,m%2?0:3);
    check_tail(512,64,2,0);
    check_tail(256,65,3,0);
    check_tail(8192,260,6,0);
    check_tail(8192,260,12,0);
    check_tail(8192,260,24,0);
    check_activation(1,2048,8);
    check_activation(1,8192,8);
    check_activation(2,2304,3);
    check_activation(3,4096,2);
    check_activation(4,2048,1);
    check_activation(5,512,8);
    check_activation(6,6144,8);
    puts("PASS parallel quantization, cache hits, refit and nonfinite rejection");
    check_v5();
    check_pick();
    check_head_run();
    for (unsigned m=6;m<=24;++m) check_batch(m);
    check_alloc_fallback();
    puts("PASS failed row allocations count as integer fallbacks");
    puts("PASS 6..24 head and dense rows take the integer routes and equal one row each");
    puts("PASS head window pick equals a scalar scan, with ties");
    check(13,QX_Q5_HEAD_K,2,13);
    check(8,MAX_K,3,0);
    check(23,MAX_K,1,63);
    check(13,QX_Q5_HEAD_K,5,7);
    check(8,MAX_K,6,0);
    check(23,MAX_K,4,63);
    static const unsigned types[]={10,12,13,14,16,22,0,30};
    for (unsigned t=0;t<sizeof(types)/sizeof(*types);++t)
        for (unsigned m=1;m<=INT_INPUTS;m+=m<3?2:3) check_rows(types[t],m,t*29%128);
    puts("PASS integer row and panel streaming equals DDR reads, with unaligned sources, start and wait failures, and a short last chunk");
    check_expert(1,0);
    check_expert(3,77);
    check_expert(6,5);
    puts("PASS routed Q2_K and Q4_K expert streamed through VTCM equals DDR reads, with start and wait failures");
    check_extended(1);
    check_extended(3);
    check_extended(6);
    puts("PASS extended expert by 40-bit DMA equals the pointer path, fails on a DMA failure, copies a declined record");
    return 0;
}
