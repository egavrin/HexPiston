#include "compact_workers.h"
#include "kernel.h"
#include <AEEStdErr.h>
#if defined(__HVX__)
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif
#include <stdlib.h>
#include <string.h>
#include "k_int.h"
#include "float_dot.h"
#include "qx_k_panel.h"

namespace {
#include "compact_decode.hpp"
#include "dense_tile.hpp"
}
// After decode.inc, which defines the IQ2 grid tables that iq2_int.h uses.
#include "iq2_int.h"

extern "C" void qx_compact_decode_rows(unsigned type,const uint8_t *raw,unsigned rows,unsigned k,uint16_t *out) {
    Format f=format(type);
    unsigned stride=k/256*f.block;
    for (unsigned i=0;i<rows;++i) decode_row(f,raw+i*stride,k,out+i*k);
}

static void finish_workers(qx_dsp_context *ctx,qx_compact_workers *workers) {
    QX_PROFILE_START(ctx,start);
    qx_workers_finish(workers);
    QX_PROFILE_END(ctx,start,QX_DSP_WORKER_WAIT);
}

extern "C" void qx_compact_expert_pair(qx_dsp_context *ctx,const qx_activation_panel *panel,
                                       qx_compact_workers *workers,const void *gate,const void *up,uint16_t *middle) {
    const unsigned k=panel->k, n=512, type=16;
    const unsigned stride=qx_dsp_row_bytes(type,k);
    auto *gate_raw=(const uint8_t *)gate;
    auto *up_raw=(const uint8_t *)up;
    auto *gate_bank=qx_expert_bank(ctx,k,0);
    auto *up_bank=qx_expert_bank(ctx,k,1);
    auto *gate_panel=(__fp16 *)(middle+panel->rows*n);

    // Workers fill one bank while HMX reads the other bank.
    qx_workers_submit(workers,qx_compact_decode_rows,type,gate_raw,QX_WORKER_PANEL,k,stride,0,gate_bank);
    finish_workers(ctx,workers);
    for (unsigned j=0;j<n;j+=QX_WORKER_PANEL) {
        qx_workers_submit(workers,qx_compact_decode_rows,type,up_raw+j*stride,QX_WORKER_PANEL,k,stride,1,up_bank);
        qx_consume_expert_pair(ctx,panel,gate_bank,gate_panel,nullptr,n);
        finish_workers(ctx,workers);
        unsigned next=j+QX_WORKER_PANEL;
        if (next<n) qx_workers_submit(workers,qx_compact_decode_rows,type,gate_raw+next*stride,QX_WORKER_PANEL,k,stride,0,gate_bank);
        qx_consume_expert_pair(ctx,panel,up_bank,gate_panel,middle+j,n);
        if (next<n) finish_workers(ctx,workers);
    }
}

namespace {

struct Projection {
    const uint8_t *weights;
    unsigned type,stride;
};

int wait_expert_dma(qx_dsp_context *ctx) {
    qx_dma *dma=ctx->expert_dma;
    QX_PROFILE_START(ctx,start);
    int rc=qx_dma_wait(dma,100000);
    if (rc && dma->active) qx_dma_wait(dma,100000);
    QX_PROFILE_END(ctx,start,QX_DSP_DMA_WAIT);
    return rc;
}

int expert_dma_panels(qx_dsp_context *ctx,const qx_activation_panel *panel,qx_compact_workers *workers,
                      const Projection *projections,unsigned panels,size_t raw_offset,size_t raw_size,
                      __fp16 *gate,uint16_t *middle,float *output,qx_expert_dma_counts &counts) {
    const unsigned k=panel->k;
    const unsigned stride=gate?512:2048;
    const uint8_t *raw[2];
    auto start=[&](unsigned i) {
        const Projection &p=projections[gate?i%2:0];
        unsigned row=(gate?i/2:i)*QX_WORKER_PANEL;
        const uint8_t *src=p.weights+row*p.stride;
        unsigned bytes=QX_WORKER_PANEL*p.stride;
        unsigned prefix=(-reinterpret_cast<uintptr_t>(src))&127;
        unsigned length=(bytes-prefix)&~127u;
        size_t dest=raw_offset+(i%2)*raw_size+128;
        uint8_t *dst=ctx->vtcm+dest-prefix;
        raw[i%2]=dst;
        // Transfer the aligned interior. Keep both fringes inside the mapped record.
        memcpy(dst,src,prefix);
        memcpy(dst+prefix+length,src+prefix+length,bytes-prefix-length);
        return qx_dma_start(ctx->expert_dma,src,bytes,prefix,ctx->vtcm,ctx->vtcm_bytes,dest,length);
    };
    auto consume=[&](unsigned i) {
        const uint16_t *bank=qx_expert_bank(ctx,k,i%2);
        if (gate) {
            unsigned row=i/2*QX_WORKER_PANEL;
            qx_consume_expert_pair(ctx,panel,bank,gate,i%2?middle+row:nullptr,stride);
        } else qx_consume_expert_tiles(ctx,panel,QX_WORKER_PANEL,bank,output+i*QX_WORKER_PANEL,stride);
    };

    if (start(0)) return AEE_EUNSUPPORTED;
    int rc=wait_expert_dma(ctx);
    if (rc) return rc;
    for (unsigned i=0;i<panels;++i) {
        bool next=i+1<panels;
        if (next && start(i+1)) return AEE_EUNSUPPORTED;
        const Projection &p=projections[gate?i%2:0];
        qx_workers_submit(workers,qx_compact_decode_rows,p.type,raw[i%2],QX_WORKER_PANEL,k,p.stride,
                          i%2,qx_expert_bank(ctx,k,i%2));
        if (i) {
            consume(i-1);
            ++counts.panels;
            // Another DMA submission preceded this HMX consume.
            counts.handoffs+=next;
        }
        finish_workers(ctx,workers);
        if (next && (rc=wait_expert_dma(ctx))) return rc;
    }
    consume(panels-1);
    ++counts.panels;
    return 0;
}
}

extern "C" int qx_compact_expert_dma(qx_dsp_context *ctx,const qx_activation_panel *panel,
                                     qx_compact_workers *workers,const uint8_t *const weights[3],
                                     const uint32_t types[3],uint16_t *middle,float *y,qx_expert_dma_counts *counts) {
    *counts={};
    const unsigned h=2048, f=512;
    Projection p[]={
        {weights[0],types[0],qx_dsp_row_bytes(types[0],h)},
        {weights[1],types[1],qx_dsp_row_bytes(types[1],h)},
        {weights[2],types[2],qx_dsp_row_bytes(types[2],f)}
    };
    unsigned max_stride=p[0].stride;
    for (unsigned i=1;i<3;++i) if (p[i].stride>max_stride) max_stride=p[i].stride;
    size_t raw_size=QX_WORKER_PANEL*max_stride+128;
    auto *end=(uint8_t *)(qx_expert_bank(ctx,h,0)+2*QX_WORKER_PANEL*h);
    size_t raw_offset=end-ctx->vtcm;
    if (raw_offset+2*raw_size>ctx->vtcm_bytes || qx_dma_open(ctx->expert_dma))
        return AEE_EUNSUPPORTED;

    auto *gate=(__fp16 *)(middle+panel->rows*f);
    qx_expert_dma_counts completed={};
    int rc=expert_dma_panels(ctx,panel,workers,p,2*f/QX_WORKER_PANEL,raw_offset,raw_size,
                             gate,middle,nullptr,completed);
    qx_activation_panel down;
    if (!rc) rc=qx_dsp_prepare_panel(ctx,panel->rows,f,middle,&down);
    if (!rc) rc=expert_dma_panels(ctx,&down,workers,p+2,h/QX_WORKER_PANEL,raw_offset,raw_size,
                                 nullptr,nullptr,y,completed);
    if (!rc) *counts=completed;
    return rc;
}

#if defined(__HVX__)
extern "C" void qx_int_rows_matmul(unsigned type,unsigned n,unsigned k,const uint8_t *raw,const void *rows,unsigned m,
                                   float *out,size_t stride) {
    if (type==0 || type==30) float_dot_matmul(type,n,k,raw,(const float *)rows,m,out,stride);
    else if (type==16 || type==22) iq2_int_matmul(type,n,k,raw,(const qx_iq2_int_row *)rows,m,out,stride);
    else k_int_matmul(type,n,k,raw,(const qx_k_int_row *)rows,m,out,stride);
}
#endif

/* Groups of up to QX_INT_MAX_ROWS rows of Q2_K, Q4_K, Q5_K, Q6_K, IQ2_XXS or IQ2_S, or of tiled Q2_K, Q3_K or Q4_K, take the integer
   HVX path, and F32 or BF16 rows take float32 HVX dot products. The output is not bit-equal to the HMX path.
   A non-finite row (integer path only) or a failed allocation leaves all rows to the HMX path.
   Returns nonzero when it wrote y or set *rc. */
extern "C" int qx_dsp_int_matmul(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,const uint16_t *input,
                                 const uint8_t *raw,unsigned stride,float *y,int *rc,void *temporary) {
    bool real=type==0 || type==30, iq2=type==16 || type==22, tiled=qx_k_tile_base(type)!=0;
    if (!m || m>qx_int_limit(ctx) || !(real || iq2 || tiled || type==10 || type==12 || type==13 || type==14)) return 0;
    if (tiled && (n%QX_K_TILE_ROWS || k>QX_INT_ROW_K)) return 0;
    uint64_t start=qx_dsp_ticks();
    unsigned format=real?QX_ROWS_FLOAT:iq2?QX_ROWS_IQ2:tiled?QX_ROWS_TILED:type==14?QX_ROWS_K6:type==10?QX_ROWS_K2:QX_ROWS_K45;
    int ready=0;
    size_t row_bytes=real?k*sizeof(float):iq2?sizeof(qx_iq2_int_row):tiled?sizeof(qx_int_row):sizeof(qx_k_int_row);
    if (!tiled) temporary=nullptr;
    void *rows=temporary?temporary:qx_rows_acquire(ctx->row_cache,format,m,k,input,m*row_bytes,&ready);
    unsigned done=ready?m:0;
    qx_int_row *row=nullptr;
    if (real && rows && !ready) {
        qx_float_rows(input,m*k,(float *)rows);
        done=m;
    }
    if (tiled && rows && !ready && !qx_dsp_prepare_int_rows(ctx,input,m,k,rows)) done=m;
    if (done<m && !tiled) row=(qx_int_row *)memalign(128,sizeof(qx_int_row));
    if ((!rows || (done<m && !tiled && !row)) && ctx->counters) ++ctx->counters->int_alloc_fallbacks;
    for (;row && rows && done<m && !qx_int_quantize(input+done*k,k,row);++done) {
        if (iq2) qx_iq2_int_prepare(row,k,(qx_iq2_int_row *)rows+done);
        else qx_k_int_prepare(type,row,k,(qx_k_int_row *)rows+done);
    }
    if (done==m) *rc=tiled?qx_dsp_int_tiles(ctx,type,n,k,raw,stride,rows,m,y):qx_dsp_int_rows(ctx,type,n,k,raw,stride,rows,m,y);
    free(row);
    if (rows && !temporary) qx_rows_release(ctx->row_cache,rows,done==m);
    if (done==m) qx_dsp_count_total(ctx,ctx->stream_expert?QX_KERNEL_EXPERT:QX_KERNEL_DENSE,start);
    return done==m;
}

static int hmx_matmul(qx_dsp_context *ctx,const qx_activation_panel *activations,unsigned type,unsigned n,
                      const uint8_t *raw,unsigned stride,float *y) {
    unsigned k=activations->k;
    auto *workers=qx_workers_for_matrix(ctx,type,activations->rows,n,k);
    if (workers) {
        bool packed=activations->prepacked && n%QX_WORKER_PANEL==0 && qx_expert_bank(ctx,k,0);
        auto consume=packed?qx_consume_expert_tiles:qx_dsp_panel_matmul;
        uint16_t *previous=nullptr;
        unsigned previous_start=0,previous_rows=0;
        for (unsigned j=0;j<n;j+=QX_WORKER_PANEL) {
            unsigned rows=n-j<QX_WORKER_PANEL?n-j:QX_WORKER_PANEL;
            unsigned buffer=(j/QX_WORKER_PANEL)%2;
            uint16_t *bank=packed?qx_expert_bank(ctx,k,buffer):nullptr;
            auto *next=qx_workers_submit(workers,qx_compact_decode_rows,type,raw+(size_t)j*stride,
                                         rows,k,stride,buffer,bank);
            if (previous) consume(ctx,activations,previous_rows,previous,y+previous_start,n);
            finish_workers(ctx,workers);
            previous=packed?bank:next; previous_start=j; previous_rows=rows;
        }
        consume(ctx,activations,previous_rows,previous,y+previous_start,n);
        return 0;
    }
    const unsigned panel=32;
    size_t bytes=panel*k*sizeof(uint16_t);
    auto *scratch=(uint16_t *)memalign(128,bytes);
#ifdef __hexagon__
    if (!scratch && qx_dsp_release_optional_heap(ctx)) scratch=(uint16_t *)memalign(128,bytes);
#endif
    if (!scratch) return AEE_ENOMEMORY;
    if (bytes>ctx->expert_heap_peak) ctx->expert_heap_peak=bytes;
    for (unsigned j=0;j<n;j+=panel) {
        unsigned rows=n-j<panel?n-j:panel;
        qx_compact_decode_rows(type,raw+(size_t)j*stride,rows,k,scratch);
        qx_dsp_panel_matmul(ctx,activations,rows,scratch,y+j,n);
    }
    free(scratch);
    return 0;
}

/* Fallback for a small workspace or an unsupported panel shape. */
static int untiled_matmul(qx_dsp_context *ctx,const qx_activation_panel *activations,unsigned type,unsigned n,
                          const uint8_t *raw,unsigned stride,float *y) {
    unsigned base=qx_k_tile_base(type);
    auto *gguf=(uint8_t *)malloc((size_t)n*stride);
    if (!gguf) return AEE_ENOMEMORY;
    qx_k_tile_rows(base,n,activations->k,(uint8_t *)raw,gguf,0);
    int rc=hmx_matmul(ctx,activations,base,n,gguf,stride,y);
    free(gguf);
    return rc;
}

extern "C" int qx_dsp_compact_panel_matmul(qx_dsp_context *ctx,const qx_activation_panel *activations,
                                            unsigned type,unsigned n,const void *weights,float *y) {
    if (!ctx || !activations || !activations->input || !activations->rows || activations->rows>32 || activations->k%256)
        return AEE_EBADPARM;
    unsigned k=activations->k;
    unsigned stride=qx_dsp_row_bytes(type,k);
    if (!stride || !n || n>248320 || !weights || !y) return AEE_EBADPARM;
    auto *raw=(const uint8_t *)weights;
    int rc=0;
    if (qx_dsp_int_matmul(ctx,type,activations->rows,n,k,activations->input,raw,stride,y,&rc,nullptr)) return rc;
    /* A prepared panel may be reused by the caller. Only a standalone
       projection may reuse its activation space for the two weight banks. */
    if (qx_k_tile_base(type)) return untiled_matmul(ctx,activations,type,n,raw,stride,y);
    return hmx_matmul(ctx,activations,type,n,raw,stride,y);
}

extern "C" int qx_dsp_compact_matmul(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                                      const uint16_t *a,const void *weights,float *y) {
    unsigned stride=qx_dsp_row_bytes(type,k);
    if (!weights || !y || !n || n>248320 || k%256 || !stride) return AEE_EBADPARM;
    auto *raw=(const uint8_t *)weights;
    /* The integer path reads the FP16 rows directly, so it runs before the HMX activation packing. */
    int rc=0;
    if (ctx && a && qx_dsp_int_matmul(ctx,type,m,n,k,a,raw,stride,y,&rc,nullptr)) return rc;
    if (m<=32 && (type==30 || qx_k_tile_base(type))) {
        int handled=qx_dsp_tiled_prefill(ctx,type,m,n,k,a,raw,y);
        if (handled) return handled<0?handled:0;
    }
    qx_activation_panel activations;
    rc=qx_dsp_prepare_panel(ctx,m,k,a,&activations);
    if (!rc && qx_k_tile_base(type)) return untiled_matmul(ctx,&activations,type,n,raw,stride,y);
    return rc ? rc : hmx_matmul(ctx,&activations,type,n,raw,stride,y);
}

extern "C" unsigned qx_dsp_row_bytes(unsigned type,unsigned cols) {
    /* A tiled type has the bytes of its GGUF type, but only in whole 32-row tiles. */
    if (qx_k_tile_base(type)) type=qx_k_tile_base(type);
    Format f=format(type);
    if (!f.block || cols>8192 || !cols) return 0;
    unsigned width=(type==0 || type==30) ? 1 : type==8 || type==20 ? 32 : 256;
    return cols%width ? 0 : (cols*f.block)/256;
}

extern "C" int qx_dsp_decode_f32(unsigned type,const void *src,unsigned count,float *out) {
    if (!src || !out || qx_k_tile_base(type) || !qx_dsp_row_bytes(type,count)) return AEE_EBADPARM;
    format(type).decode(src,out,count);
    return 0;
}


extern "C" void qx_dsp_dense_tile(unsigned type,const uint8_t *block,unsigned lanes,unsigned group,uint16_t *out) {
    dense_tile(type,block,lanes,group,out);
}

#if defined(__HVX__)
extern "C" void qx_dsp_q8_narrow_tile(const uint8_t *block,uint16_t *out) {
    dense_q8_half_tile<true>(block,out);
}

extern "C" void qx_dsp_dense_iq4_block(const uint8_t *block,uint16_t *out) {
    dense_iq4_block(block,out);
}

extern "C" int qx_dsp_dense_hvx(unsigned version,unsigned type,unsigned n,unsigned k,const uint16_t *a,
                                const uint8_t *block,size_t bytes,float *out) {
    if (!a || !block || !out || !bytes || bytes!=qx_dense_bytes(version,type,n,k)) return AEE_EBADPARM;
    unsigned width=qx_dense_block_width(type),block_bytes=qx_dense_block_bytes(type);
    for (unsigned row=0;row<n;row+=32) {
        unsigned lanes=n-row<32?n-row:32;
        HVX_Vector sum=Q6_V_vzero();
        for (unsigned depth=0;depth<k;depth+=width,block+=lanes*block_bytes) {
            for (unsigned group=0;group<width/32;++group) {
                dense_pairs(type,block,lanes,group,[&](unsigned d,WordLanes pair) {
                    unsigned input;
                    memcpy(&input,a+depth+32*group+d,4);
                    sum=Q6_Vsf_vdmpyacc_VsfVhfVhf(sum,Q6_V_vsplat_R(input),(HVX_Vector)pair);
                });
            }
        }
        alignas(128) float values[32];
        memcpy(values,&sum,sizeof(sum));
        for (unsigned i=0;i<lanes;++i) out[row+i]=(float)(__fp16)values[i];
    }
    return 0;
}
#endif
