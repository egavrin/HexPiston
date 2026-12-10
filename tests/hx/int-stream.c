/* Compare the integer kernels with weights streamed through a VTCM ring against direct DDR reads, bit for bit.
   The DMA stub copies memory on wait and can fail one start, one wait, or every wait from one on. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <AEEStdErr.h>
#include "int_panels.h"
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

enum { PANELS=11, WORKERS=2, MAX_K=512 };
static uint8_t source[PANELS*32*QX_Q5_HEAD_ROW_BYTES+128] __attribute__((aligned(128)));
static uint8_t ring[(4*32*QX_Q5_HEAD_ROW_BYTES+256)*WORKERS] __attribute__((aligned(128)));
static uint16_t input[3*QX_Q5_HEAD_K];
static qx_int_row rows[3] __attribute__((aligned(128)));
static float expected[3*PANELS*32],actual[3*PANELS*32];
static qx_dma dma[WORKERS];

static void run(int_panels *job,int stream) {
    job->out=stream ? actual : expected;
    job->dma=stream ? dma : NULL;
    job->ring=stream ? ring : NULL;
    job->streamed=job->direct=0;
    starts=waits=0;
    /* A stale slot would give a different result. */
    memset(ring,0xff,sizeof(ring));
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
    int_panels job={type,PANELS*32,k,weights,panel_bytes,rows,m,NULL,PANELS*32,NULL,NULL,WORKERS*(4*panel_bytes+256),0,0};
    ring_begin=ring; ring_end=ring+job.ring_bytes;
    assert(job.ring_bytes<=sizeof(ring));
    run(&job,0);
    assert(job.direct==PANELS && !job.streamed);

    run(&job,1);
    assert(!memcmp(expected,actual,m*PANELS*32*sizeof(float)));
    assert(job.streamed==PANELS && !job.direct && starts==6 && waits==6);

    start_failure=2;
    run(&job,1);
    assert(!memcmp(expected,actual,m*PANELS*32*sizeof(float)));
    assert(job.streamed==2+PANELS-PANELS/2 && job.direct==PANELS/2-2);
    start_failure=0;

    /* The second wait drains the late transfer. Its slot stays unread. */
    wait_failure=2;
    run(&job,1);
    assert(!memcmp(expected,actual,m*PANELS*32*sizeof(float)));
    assert(job.streamed==2+PANELS-PANELS/2 && job.direct==PANELS/2-2 && !dma[0].active && !dma[1].active);

    persistent=1;
    run(&job,1);
    assert(!memcmp(expected,actual,m*PANELS*32*sizeof(float)));
    assert(job.streamed==2 && job.direct==PANELS-2 && dma[0].active && dma[1].active);
    wait_failure=persistent=0;

    /* A descriptor that is still active keeps its worker on DDR. */
    run(&job,1);
    assert(!memcmp(expected,actual,m*PANELS*32*sizeof(float)));
    assert(job.direct==PANELS && !job.streamed && !starts);
    dma[0].active=dma[1].active=0;
}

int main(void) {
    check(13,QX_Q5_HEAD_K,2,13);
    check(8,MAX_K,3,0);
    check(23,MAX_K,1,63);
    puts("PASS integer panel streaming equals DDR reads, with unaligned sources, start and wait failures, and a short last chunk");
    return 0;
}
