/* Compare the integer kernels with weights streamed through a VTCM ring against direct DDR reads, bit for bit.
   The DMA stub copies memory on wait and can fail one start, one wait, or every wait from one on.
   The row-major kernel and the routed expert run the production code of compact.o and kernel.o. */
#include <assert.h>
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

static unsigned starts,waits,start_failure,wait_failure,persistent;
static const uint8_t *source_begin,*source_end;
static const uint8_t *ring_begin,*ring_end;

int qx_dma_open(qx_dma *d) { return d->active ? AEE_EBADPARM : 0; }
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
    if (++waits==wait_failure || (persistent && wait_failure && waits>wait_failure)) return AEE_EEXPIRED;
    memcpy((void *)(uintptr_t)d->destination,(const void *)(uintptr_t)d->source,d->control);
    d->active=0;
    return 0;
}

/* Weights end where a guard region starts, so a DMA past the last row fails the stub check. */
enum { PANELS=11, WORKERS=2, MAX_K=512, GUARD=256, ROWS=37, EXPERT_BYTES=1277952 };
static uint8_t source[EXPERT_BYTES+128+GUARD] __attribute__((aligned(128)));
static uint8_t ring[(4*32*QX_Q5_HEAD_ROW_BYTES+256)*WORKERS] __attribute__((aligned(128)));
static uint16_t input[3*QX_Q5_HEAD_K];
static qx_int_row rows[3] __attribute__((aligned(128)));
static qx_k_int_row k_rows[3];
static qx_iq2_int_row iq2_rows[3];
static float float_rows[3*MAX_K] __attribute__((aligned(128)));
static float expected[3*PANELS*32],actual[3*PANELS*32];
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
    /* Each half-slot holds two panels and 128 spare bytes. Five or six panels per worker leave a short last chunk. */
    int_panels job={type,PANELS*32,k,weights,panel_bytes,rows,m,NULL,PANELS*32,NULL,NULL,WORKERS*(4*panel_bytes+256),0,0,
                    QX_INT_PANEL_ROWS,int_panels_matmul};
    ring_begin=ring; ring_end=ring+job.ring_bytes;
    assert(job.ring_bytes<=sizeof(ring));
    run(&job,0,0xff);
    assert(job.direct==PANELS && !job.streamed);

    run(&job,1,0xff);
    assert(!memcmp(expected,actual,m*PANELS*32*sizeof(float)));
    assert(job.streamed==PANELS && !job.direct && starts==6 && waits==6);

    start_failure=2;
    run(&job,1,0xff);
    assert(!memcmp(expected,actual,m*PANELS*32*sizeof(float)));
    assert(job.streamed==2+PANELS-PANELS/2 && job.direct==PANELS/2-2);
    start_failure=0;

    /* The second wait drains the late transfer. Its slot stays unread. */
    wait_failure=2;
    run(&job,1,0xff);
    assert(!memcmp(expected,actual,m*PANELS*32*sizeof(float)));
    assert(job.streamed==2+PANELS-PANELS/2 && job.direct==PANELS/2-2 && !dma[0].active && !dma[1].active);

    persistent=1;
    run(&job,1,0xff);
    assert(!memcmp(expected,actual,m*PANELS*32*sizeof(float)));
    assert(job.streamed==2 && job.direct==PANELS-2 && dma[0].active && dma[1].active);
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
    unsigned block=stride/(k/256),at=type==10?80:type==14?208:0,count_d=type==14||type==16||type==22?1:2;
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

void qx_workers_run(qx_dsp_context *ctx,qx_worker_job job,void *arg) {
    (void)ctx;
    for (unsigned i=0;i<WORKERS;++i) job(arg,i,WORKERS);
}
qx_compact_workers *qx_workers_for_matrix(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k) {
    (void)ctx; (void)type; (void)m; (void)n; (void)k; return NULL;
}
qx_compact_workers *qx_workers_for_dense(qx_dsp_context *ctx) { (void)ctx; return NULL; }
uint16_t *qx_workers_submit(qx_compact_workers *p,qx_decode_rows d,unsigned type,const uint8_t *raw,
                            unsigned count,unsigned k,unsigned stride,unsigned buffer,uint16_t *bank) { abort(); }
void qx_workers_submit_dense(qx_compact_workers *p,unsigned type,const uint8_t *raw,unsigned k,uint16_t *bank) { abort(); }
void qx_workers_finish(qx_compact_workers *p) { abort(); }

static float reference[3*2048],streamed[3*2048],fused[3*1024],split[3*1024];
static uint64_t counters[4];

static int expert(unsigned m,const uint8_t *record,float *y,int stream) {
    static const uint32_t types[3]={10,10,12};
    qx_dsp_context ctx={0};
    ctx.stream_dma=stream ? dma : NULL;
    ctx.stream_rows=counters;
    memset(counters,0,sizeof(counters));
    starts=waits=0;
    memset(vtcm,0xff,sizeof(vtcm));
    assert(!qx_dsp_compact_expert(&ctx,m,input,record,types,y));
    return qx_dsp_release(&ctx);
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
    memset(counters,0,sizeof(counters));
    assert(!qx_dsp_compact_matmul(&ctx,10,m,1024,2048,input,record,fused));
    assert(!qx_dsp_compact_matmul(&ctx,10,m,512,2048,input,record,split));
    assert(!qx_dsp_compact_matmul(&ctx,10,m,512,2048,input,record+gate,split+m*512));
    assert(!qx_dsp_release(&ctx));
    assert(counters[0]==2048 && !counters[1] && !counters[2] && !counters[3]);
    for (unsigned j=0;j<m;++j)
        for (unsigned h=0;h<2;++h) assert(!memcmp(fused+j*1024+h*512,split+h*m*512+j*512,512*sizeof(float)));

    assert(!expert(m,record,reference,0));
    assert(!counters[0] && !counters[1] && !counters[2] && counters[3]==3072);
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

    /* An undrained descriptor keeps the resource held, and later uses of it read DDR. */
    persistent=1;
    assert(expert(m,record,streamed,1)==AEE_EBADSTATE);
    assert(!memcmp(reference,streamed,m*2048*sizeof(float)) && dma[0].active && dma[1].active);
    wait_failure=persistent=0;
    held=0;
    dma[0].active=dma[1].active=0;
}

int main(void) {
    check(13,QX_Q5_HEAD_K,2,13);
    check(8,MAX_K,3,0);
    check(23,MAX_K,1,63);
    static const unsigned types[]={10,12,13,14,16,22,0,30};
    for (unsigned t=0;t<sizeof(types)/sizeof(*types);++t)
        for (unsigned m=1;m<=3;m+=2) check_rows(types[t],m,t*29%128);
    puts("PASS integer row and panel streaming equals DDR reads, with unaligned sources, start and wait failures, and a short last chunk");
    check_expert(1,0);
    check_expert(3,77);
    puts("PASS routed Q2_K and Q4_K expert streamed through VTCM equals DDR reads, with start and wait failures");
    return 0;
}
