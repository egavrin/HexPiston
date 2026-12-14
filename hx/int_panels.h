#ifndef QX_INT_PANELS_H
#define QX_INT_PANELS_H
#include "dma.h"
#include <HAP_perf.h>
#include "q5_head_int.h"
#include "dense_int.h"
#include "k_tile_int.h"

#if defined(__HVX__)
enum { QX_INT_PANEL_ROWS=32, QX_INT_DMA_TIMEOUT_US=100000 };

/* Project m prepared rows through n weight rows at raw. Row j writes out[j*stride] to out[j*stride+n-1]. */
typedef void (*int_panels_kernel)(unsigned type,unsigned n,unsigned k,const uint8_t *raw,const void *rows,
                                  unsigned m,float *out,size_t stride);

/* A null ring reads all weights from DDR. Otherwise worker i owns dma[i] and slot i of ring_bytes/count bytes.
   A unit is one 32-row plane-major panel or one row-major GGUF row. streamed and direct count units. */
typedef struct {
    unsigned type,n,k;
    const uint8_t *encoded;
    size_t unit_bytes;
    const void *rows;
    unsigned m;
    float *out;
    size_t stride;
    qx_dma *dma;
    uint8_t *ring;
    size_t ring_bytes;
    unsigned streamed,direct;
    unsigned unit_rows;
    int_panels_kernel kernel;
    /* A QX_KERNEL_* class. Worker i writes busy[i]. All workers add their DMA wait. Both in qtimer ticks. */
    unsigned kind;
    uint64_t busy[8],dma_wait;
    /* Nonzero: encoded is an offset from QX_EXTENDED_BASE at this DSP address. Only DMA reads it, and any unit
       that DMA cannot move sets failed instead of a DDR read. */
    uint64_t extended;
    int failed;
    int in_vtcm;
} int_panels;

/* The plane-major kernel. Type 13 is the vocabulary head. */
static inline void int_panels_matmul(unsigned type,unsigned n,unsigned k,const uint8_t *at,const void *rows,
                                     unsigned m,float *out,size_t stride) {
    if (type==13) q5_int_window(at,n,rows,m,out,stride);
    else if (type==QX_TYPE_Q8_0_TILED) dense_int_matmul(8,n,k,at,rows,m,out,stride);
    else if (qx_k_tile_base(type)) k_tile_matmul(qx_k_tile_base(type),n,k,at,rows,m,out,stride);
    else dense_int_matmul(type,n,k,at,rows,m,out,stride);
}

static inline void int_panels_run(const int_panels *j,const uint8_t *at,unsigned first,unsigned units) {
    j->kernel(j->type,units*j->unit_rows,j->k,at,j->rows,j->m,j->out+(size_t)first*j->unit_rows,j->stride);
}

/* Copy the unaligned fringes and move the aligned interior by DMA, as in qx_compact_expert_dma.
   Each half-slot has 128 spare bytes. Returns the address of the first unit in VTCM, or NULL. */
static inline const uint8_t *int_panels_start(const int_panels *j,qx_dma *dma,unsigned first,unsigned units,size_t half) {
    size_t ub=j->unit_bytes,bytes=units*ub,extent=(size_t)(j->n/j->unit_rows)*ub;
    const uint8_t *src=j->encoded+first*ub;
    size_t prefix=(-(uintptr_t)src)&127;
    /* A chunk without one aligned 128-byte block stays in DDR. */
    if (bytes<prefix+128) return NULL;
    if (j->extended) {
        if (prefix || (bytes&127)) return NULL;
        uint64_t at=j->extended+(uint64_t)(src-QX_EXTENDED_BASE);
        return qx_dma_start64(dma,at,j->ring,j->ring_bytes,half+128,bytes) ? NULL : j->ring+half+128;
    }
    size_t length=(bytes-prefix)&~(size_t)127;
    uint8_t *dst=j->ring+half+128-prefix;
    memcpy(dst,src,prefix);
    memcpy(dst+prefix+length,src+prefix+length,bytes-prefix-length);
    return qx_dma_start(dma,j->encoded,extent,first*ub+prefix,j->ring,j->ring_bytes,half+128,length) ? NULL : dst;
}

/* A second wait drains a late transfer so that the session can continue. The slot of a failed wait stays unread. */
static inline int int_panels_wait(uint64_t *elapsed,qx_dma *dma) {
    uint64_t start=HAP_perf_get_qtimer_count();
    int rc=qx_dma_wait(dma,QX_INT_DMA_TIMEOUT_US);
    if (rc && dma->active) qx_dma_wait(dma,QX_INT_DMA_TIMEOUT_US);
    __atomic_fetch_add(elapsed,HAP_perf_get_qtimer_count()-start,__ATOMIC_RELAXED);
    return rc;
}

/* Each worker takes a range of units.
   The worker moves the next chunk of its units to VTCM while it reads the previous chunk there.
   After a failed start or wait, it reads its remaining units from DDR and never reads that slot. */
static void int_panels_work(int_panels *j,unsigned index,unsigned count);
static void int_panels_job(void *arg,unsigned index,unsigned count) {
    int_panels *j=arg;
    uint64_t start=HAP_perf_get_qtimer_count();
    int_panels_work(j,index,count);
    if (index<8) j->busy[index]=HAP_perf_get_qtimer_count()-start;
}
static void int_panels_work(int_panels *j,unsigned index,unsigned count) {
    unsigned units=j->n/j->unit_rows,begin=units*index/count,end=units*(index+1)/count,at=begin;
    if (begin==end) return;
    if (j->in_vtcm) {
        /* A full packed expert is already here. Single-panel calls also
           keep L2 prefetch out of the next, still in-flight record. */
        for (;at<end;++at) int_panels_run(j,j->encoded+at*j->unit_bytes,at,1);
        __atomic_fetch_add(&j->streamed,end-begin,__ATOMIC_RELAXED);
        return;
    }
    size_t ub=j->unit_bytes,slot=j->ring_bytes/count&~(size_t)127,half_bytes=slot/2&~(size_t)127;
    /* Two halves of the slot alternate. At least four chunks give each worker some overlap.
       qx_int_fetch rounds a row-major prefetch of more than 16384 bytes up to 16384-byte lines past the chunk. */
    size_t spare=128+(j->unit_rows==1 && 8*ub>16384 ? 16384 : 0);
    unsigned chunk=half_bytes>spare ? (half_bytes-spare)/ub : 0,quarter=(end-begin+3)/4;
    if (chunk>quarter) chunk=quarter;
    /* Bound the fill and drain cost of the first and final bursts. */
    if (j->unit_rows>1 && ub && chunk>1 && chunk*ub>32768) {
        unsigned cap=32768/ub;
        chunk=cap?cap:1;
    }
    qx_dma *dma=j->ring && j->dma ? j->dma+index : NULL;
    if (chunk && dma && !qx_dma_open(dma)) {
        size_t half[2]={index*slot,index*slot+half_bytes};
        unsigned size=chunk<end-at?chunk:end-at,which=0;
        const uint8_t *ready=int_panels_start(j,dma,at,size,half[0]);
        while (ready && !int_panels_wait(&j->dma_wait,dma)) {
            unsigned next=at+size,next_size=chunk<end-next?chunk:end-next;
            const uint8_t *current=ready;
            ready=next_size ? int_panels_start(j,dma,next,next_size,half[which^1]) : NULL;
            /* One call for each panel keeps the kernel prefetch inside the slot.
               A row-major call takes the chunk, so the Q2_K last-block copy applies at the end of the chunk. */
            unsigned step=j->unit_rows>1?1:size;
            for (unsigned p=0;p<size;p+=step) int_panels_run(j,current+p*ub,at+p,step);
            __atomic_fetch_add(&j->streamed,size,__ATOMIC_RELAXED);
            at=next; size=next_size; which^=1;
        }
    }
    if (at==end) return;
    if (j->extended) { j->failed=1; return; }
    int_panels_run(j,j->encoded+at*ub,at,end-at);
    __atomic_fetch_add(&j->direct,end-at,__ATOMIC_RELAXED);
}
#endif
#endif
