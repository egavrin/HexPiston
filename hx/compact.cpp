#include "compact_workers.h"
#include "kernel.h"
#include <AEEStdErr.h>
#if defined(__HVX__)
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif
#include <stdlib.h>
#include <string.h>

namespace {
#include "compact_decode.hpp"
#include "dense_tile.hpp"

void decode_rows(unsigned type,const uint8_t *raw,unsigned rows,unsigned k,uint16_t *out) {
    Format f=format(type);
    unsigned stride=k/256*f.block;
    for (unsigned i=0;i<rows;++i) decode_row(f,raw+i*stride,k,out+i*k);
}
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
    qx_workers_submit(workers,decode_rows,type,gate_raw,QX_WORKER_PANEL,k,stride,0,gate_bank);
    qx_workers_finish(workers);
    for (unsigned j=0;j<n;j+=QX_WORKER_PANEL) {
        qx_workers_submit(workers,decode_rows,type,up_raw+j*stride,QX_WORKER_PANEL,k,stride,1,up_bank);
        qx_consume_expert_pair(ctx,panel,gate_bank,gate_panel,nullptr,n);
        qx_workers_finish(workers);
        unsigned next=j+QX_WORKER_PANEL;
        if (next<n) qx_workers_submit(workers,decode_rows,type,gate_raw+next*stride,QX_WORKER_PANEL,k,stride,0,gate_bank);
        qx_consume_expert_pair(ctx,panel,up_bank,gate_panel,middle+j,n);
        if (next<n) qx_workers_finish(workers);
    }
}

extern "C" int qx_dsp_compact_panel_matmul(qx_dsp_context *ctx,const qx_activation_panel *activations,
                                            unsigned type,unsigned n,const void *weights,float *y) {
    if (!ctx || !activations || !activations->input || !activations->rows || activations->rows>32 || activations->k%256)
        return AEE_EBADPARM;
    unsigned k=activations->k;
    unsigned stride=qx_dsp_row_bytes(type,k);
    if (!stride || !n || n>248320 || !weights || !y) return AEE_EBADPARM;
    auto *raw=(const uint8_t *)weights;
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
            auto *next=qx_workers_submit(workers,decode_rows,type,raw+(size_t)j*stride,
                                         rows,k,stride,buffer,bank);
            if (previous) consume(ctx,activations,previous_rows,previous,y+previous_start,n);
            qx_workers_finish(workers);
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
        decode_rows(type,raw+(size_t)j*stride,rows,k,scratch);
        qx_dsp_panel_matmul(ctx,activations,rows,scratch,y+j,n);
    }
    free(scratch);
    return 0;
}

extern "C" int qx_dsp_compact_matmul(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                                      const uint16_t *a,const void *weights,float *y) {
    if (!weights || !y || !n || n>248320 || k%256 || !qx_dsp_row_bytes(type,k)) return AEE_EBADPARM;
    qx_activation_panel activations;
    int rc=qx_dsp_prepare_panel(ctx,m,k,a,&activations);
    return rc ? rc : qx_dsp_compact_panel_matmul(ctx,&activations,type,n,weights,y);
}

extern "C" unsigned qx_dsp_row_bytes(unsigned type,unsigned cols) {
    Format f=format(type);
    if (!f.block || cols>8192 || !cols) return 0;
    unsigned width=(type==0 || type==30) ? 1 : type==8 ? 32 : 256;
    return cols%width ? 0 : (cols*f.block)/256;
}

extern "C" int qx_dsp_decode_f32(unsigned type,const void *src,unsigned count,float *out) {
    if (!src || !out || !qx_dsp_row_bytes(type,count)) return AEE_EBADPARM;
    format(type).decode(src,out,count);
    return 0;
}


extern "C" void qx_dsp_dense_tile(unsigned type,const uint8_t *block,unsigned lanes,unsigned group,uint16_t *out) {
    dense_tile(type,block,lanes,group,out);
}

#if defined(__HVX__)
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
