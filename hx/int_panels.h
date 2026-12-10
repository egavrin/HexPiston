#ifndef QX_INT_PANELS_H
#define QX_INT_PANELS_H
#include "dma.h"
#include "q5_head_int.h"
#include "dense_int.h"

#if defined(__HVX__)
enum { QX_INT_PANEL_ROWS=32, QX_INT_DMA_TIMEOUT_US=100000 };

/* A null ring reads all weights from DDR. Otherwise worker i owns dma[i] and slot i of ring_bytes/count bytes. */
typedef struct {
    unsigned type,n,k;
    const uint8_t *encoded;
    size_t panel_bytes;
    const qx_int_row *rows;
    unsigned m;
    float *out;
    size_t stride;
    qx_dma *dma;
    uint8_t *ring;
    size_t ring_bytes;
    unsigned streamed,direct;
} int_panels;

static inline void int_panels_matmul(const int_panels *j,const uint8_t *at,unsigned first,unsigned panels) {
    float *out=j->out+first*QX_INT_PANEL_ROWS;
    if (j->type==13) q5_int_window(at,panels*QX_INT_PANEL_ROWS,j->rows,j->m,out,j->stride);
    else dense_int_matmul(j->type,panels*QX_INT_PANEL_ROWS,j->k,at,j->rows,j->m,out,j->stride);
}

/* Copy the unaligned fringes and move the aligned interior by DMA, as in qx_compact_expert_dma.
   Each half-slot has 128 spare bytes. Returns the address of the first panel in VTCM, or NULL. */
static inline const uint8_t *int_panels_start(const int_panels *j,qx_dma *dma,unsigned first,unsigned panels,size_t half) {
    size_t pb=j->panel_bytes,bytes=panels*pb,extent=(size_t)(j->n/QX_INT_PANEL_ROWS)*pb;
    const uint8_t *src=j->encoded+first*pb;
    size_t prefix=(-(uintptr_t)src)&127,length=(bytes-prefix)&~(size_t)127;
    uint8_t *dst=j->ring+half+128-prefix;
    memcpy(dst,src,prefix);
    memcpy(dst+prefix+length,src+prefix+length,bytes-prefix-length);
    return qx_dma_start(dma,j->encoded,extent,first*pb+prefix,j->ring,j->ring_bytes,half+128,length) ? NULL : dst;
}

/* A second wait drains a late transfer so that the session can continue. The slot of a failed wait stays unread. */
static inline int int_panels_wait(qx_dma *dma) {
    int rc=qx_dma_wait(dma,QX_INT_DMA_TIMEOUT_US);
    if (rc && dma->active) qx_dma_wait(dma,QX_INT_DMA_TIMEOUT_US);
    return rc;
}

/* Each worker takes a range of 32-row panels. Type 13 is the vocabulary head.
   The worker moves the next chunk of its panels to VTCM while it reads the previous chunk there.
   After a failed start or wait, it reads its remaining panels from DDR and never reads that slot. */
static void int_panels_job(void *arg,unsigned index,unsigned count) {
    int_panels *j=arg;
    unsigned panels=j->n/QX_INT_PANEL_ROWS,begin=panels*index/count,end=panels*(index+1)/count,at=begin;
    if (begin==end) return;
    size_t pb=j->panel_bytes,slot=j->ring_bytes/count&~(size_t)127,half_bytes=slot/2&~(size_t)127;
    /* Two halves of the slot alternate. At least four chunks give each worker some overlap. */
    unsigned chunk=half_bytes>128 ? (half_bytes-128)/pb : 0,quarter=(end-begin+3)/4;
    if (chunk>quarter) chunk=quarter;
    qx_dma *dma=j->ring && j->dma ? j->dma+index : NULL;
    if (chunk && dma && !qx_dma_open(dma)) {
        size_t half[2]={index*slot,index*slot+half_bytes};
        unsigned size=chunk<end-at?chunk:end-at,which=0;
        const uint8_t *ready=int_panels_start(j,dma,at,size,half[0]);
        while (ready && !int_panels_wait(dma)) {
            unsigned next=at+size,next_size=chunk<end-next?chunk:end-next;
            const uint8_t *current=ready;
            ready=next_size ? int_panels_start(j,dma,next,next_size,half[which^1]) : NULL;
            /* One call for each panel keeps the kernel prefetch inside the slot. */
            for (unsigned p=0;p<size;++p) int_panels_matmul(j,current+p*pb,at+p,1);
            __atomic_fetch_add(&j->streamed,size,__ATOMIC_RELAXED);
            at=next; size=next_size; which^=1;
        }
    }
    if (at==end) return;
    int_panels_matmul(j,j->encoded+at*pb,at,end-at);
    __atomic_fetch_add(&j->direct,end-at,__ATOMIC_RELAXED);
}
#endif
#endif
