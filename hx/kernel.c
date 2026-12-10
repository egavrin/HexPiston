#include "qx_dsp.h"
#include "qx_hmx.h"
#include <AEEStdErr.h>
#include <HAP_compute_res.h>
#include <HAP_power.h>
#include <hmx_hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "kernel.h"
#include "compact_workers.h"
#include "activation.h"
#include "q5_head_tile.h"

enum { WIDTH = 32, TILE = 2048 };
enum { MIN_WORKSPACE=4*TILE, MAX_WORKSPACE=1u<<20 };

static int request_workspace(qx_dsp_context *ctx,unsigned bytes) {
    int rc=HAP_compute_res_attr_init(&ctx->res);
    if (!rc) rc=HAP_compute_res_attr_set_vtcm_param(&ctx->res,bytes,bytes==MIN_WORKSPACE);
    if (!rc) rc=HAP_compute_res_attr_set_hmx_param(&ctx->res,1);
    if (rc) return rc;
    ctx->resource=HAP_compute_res_acquire(&ctx->res,100000);
    if (!ctx->resource) return AEE_ENOMEMORY;
    ctx->vtcm_bytes=bytes;
    ctx->vtcm=HAP_compute_res_attr_get_vtcm_ptr(&ctx->res);
    if (!ctx->vtcm || (uintptr_t)ctx->vtcm%TILE) return AEE_EBADSTATE;
    return 0;
}

static int acquire(qx_dsp_context *ctx,unsigned tiles,unsigned preferred) {
    if (ctx->locked) return 0;
    /* Use the original four-tile workspace when the panel exceeds 1 MiB or the larger request fails. */
    unsigned bytes=MIN_WORKSPACE;
    if (tiles<=MAX_WORKSPACE/TILE-3) bytes=((tiles+3)*TILE+4095u)&~4095u;
    int rc=request_workspace(ctx,preferred>bytes?preferred:bytes);
    if (rc && !ctx->resource && preferred>bytes) rc=request_workspace(ctx,bytes);
    if (rc && !ctx->resource && bytes>MIN_WORKSPACE) rc=request_workspace(ctx,MIN_WORKSPACE);
    if (rc) return rc;
    HAP_power_request_t power = {0};
    power.type = HAP_power_set_HMX;
    power.hmx.power_up = 1;
    rc = HAP_power_set(&ctx->res, &power);
    if (rc) return rc;
    ctx->powered = 1;
    rc = HAP_compute_res_hmx_lock2(ctx->resource,HAP_COMPUTE_RES_HMX_NON_SHARED);
    if (rc) return rc;
    ctx->locked = 1;
    uint32_t *bias = (void *)(ctx->vtcm+2*TILE);
    for (unsigned i=0; i<WIDTH; ++i) { bias[i]=0x3c00; bias[WIDTH+i]=0; }
    return 0;
}

size_t qx_dsp_expert_heap_bytes(const qx_dsp_context *ctx) { return ctx->expert_heap_peak; }

unsigned qx_dsp_workspace_bytes(const qx_dsp_context *ctx) { return ctx->vtcm_bytes; }

int qx_dsp_release(qx_dsp_context *ctx) {
    /* The engine can still access VTCM after a failed drain. The PD owns the resource until teardown. */
    if (ctx->expert_dma && ctx->expert_dma->active) return AEE_EBADSTATE;
    int rc = 0;
    if (ctx->locked) rc=HAP_compute_res_hmx_unlock2(ctx->resource,HAP_COMPUTE_RES_HMX_NON_SHARED);
    if (ctx->powered) {
        HAP_power_request_t power={0};
        power.type=HAP_power_set_HMX;
        int r=HAP_power_set(&ctx->res,&power);
        if (!rc) rc=r;
    }
    if (ctx->resource) {
        int r=HAP_compute_res_release(ctx->resource);
        if (!rc) rc=r;
    }
    return rc;
}

static inline unsigned packed(unsigned row, unsigned col) {
    return (row & ~1u)*WIDTH + 2*col + (row&1);
}
static inline uint32_t span(uint32_t remain) { return remain<WIDTH ? remain : WIDTH; }

__attribute__((noinline)) static void hmx_mac(const uint16_t *act,const uint16_t *weight) {
    __asm__ volatile("" ::: "memory");
    Q6_activation_hf_mxmem_RR((uintptr_t)act, (14u<<7)|(31u<<2));
    Q6_weight_hf_mxmem_RR((uintptr_t)weight,TILE-1);
    __asm__ volatile("" ::: "memory");
}

static void gdn_hmx_clear(void) { Q6_mxclracc_hf(); }

static void gdn_hmx_store(qx_dsp_context *ctx,unsigned out_tile,unsigned bias_tile,int retain) {
    Q6_bias_mxmem2_A(ctx->vtcm+bias_tile*TILE);
    if (retain) Q6_mxmem_AR_after_retain_hf(ctx->vtcm+out_tile*TILE,0);
    else Q6_mxmem_AR_after_hf(ctx->vtcm+out_tile*TILE,0);
    __asm__ volatile("" ::: "memory");
}

#include "gdn_hmx.inc"

int qx_dsp_gdn_workspace(qx_dsp_context *ctx,int *enabled) {
    int rc=acquire(ctx,QX_GDN_HMX_WORKSPACE/TILE-3,0);
    *enabled=!rc && ctx->vtcm_bytes>=QX_GDN_HMX_WORKSPACE;
    if (*enabled) gdn_hmx_init(ctx);
    return ctx->resource?rc:0;
}

/* A 32x64 binary16 block contains a 32x32 matrix of adjacent K pairs.
   Each HVX shuffle exchanges one row-index bit with one word-index bit. */
static void pack_two_weights(const uint16_t *src,unsigned k,HVX_Vector *first,HVX_Vector *second) {
    HVX_Vector lanes[WIDTH];
#pragma clang loop unroll(full)
    for (unsigned r=0;r<WIDTH;++r)
        memcpy(&lanes[r],src+r*k,sizeof(lanes[r]));
#pragma clang loop unroll(full)
    for (unsigned step=1;step<WIDTH;step*=2) {
#pragma clang loop unroll(full)
        for (unsigned pair=0;pair<WIDTH/2;++pair) {
            unsigned lo=2*(pair & ~(step-1))+(pair & (step-1)),hi=lo+step;
            HVX_VectorPair exchange=Q6_W_vshuff_VVR(lanes[hi],lanes[lo],4*step);
            lanes[lo]=Q6_V_lo_W(exchange);
            lanes[hi]=Q6_V_hi_W(exchange);
        }
    }
#pragma clang loop unroll(full)
    for (unsigned d=0;d<WIDTH/2;++d) {
        first[d]=lanes[d];
        second[d]=lanes[d+WIDTH/2];
    }
}

/* Each worker owns complete 32-row panels in its destination bank. */
void qx_pack_expert_tiles(const uint16_t *src,unsigned rows,unsigned k,uint16_t *dst) {
    for (unsigned j=0;j<rows;j+=WIDTH) {
        for (unsigned t=0;t<k;t+=2*WIDTH) {
            HVX_Vector *first=(HVX_Vector *)(dst+j*k+t*WIDTH);
            pack_two_weights(src+j*k+t,k,first,first+TILE/sizeof(*first));
        }
    }
}

static void pack_activation(uint16_t *tile,const qx_activation_panel *panel,unsigned t) {
    unsigned depth=span(panel->k-t);
    if (panel->rows<WIDTH || depth<WIDTH) memset(tile,0,TILE);
    for (unsigned r=0;r<panel->rows;++r)
        for (unsigned d=0;d<depth;++d)
            tile[packed(r,d)]=panel->input[r*panel->k+t+d];
}

int qx_dsp_prepare_panel(qx_dsp_context *ctx,unsigned rows,unsigned k,const uint16_t *a,qx_activation_panel *panel) {
    if (!ctx || !rows || rows>WIDTH || !k || !a || !panel || (uint64_t)rows*k>SIZE_MAX/2) return AEE_EBADPARM;
    unsigned tiles=1+(k-1)/WIDTH;
    int rc=acquire(ctx,tiles,0);
    if (rc) return rc;
    *panel=(qx_activation_panel){a,rows,k,tiles<=ctx->vtcm_bytes/TILE-3};
    if (panel->prepacked) {
        for (unsigned tile=0;tile<tiles;++tile)
            pack_activation((uint16_t *)(ctx->vtcm+(3+tile)*TILE),panel,tile*WIDTH);
    }
    return 0;
}

void qx_dsp_panel_matmul(qx_dsp_context *ctx,const qx_activation_panel *panel,unsigned n,
                         const uint16_t *b,float *c,unsigned stride) {
    unsigned k=panel->k;
    uint16_t *weight=(void *)(ctx->vtcm+TILE);
    __fp16 *out=(void *)ctx->vtcm;
    for (uint32_t j=0;j<n;j+=WIDTH) {
        unsigned cols=span(n-j);
        Q6_mxclracc_hf();
        unsigned t=0;
        if (cols==WIDTH && panel->prepacked) {
            for (;k-t>=2*WIDTH;t+=2*WIDTH) {
                /* The result tile is free until the final accumulator store. */
                pack_two_weights(b+j*k+t,k,(HVX_Vector *)weight,(HVX_Vector *)out);
                const uint16_t *act=(const uint16_t *)(ctx->vtcm+(3+t/WIDTH)*TILE);
                hmx_mac(act,weight);
                hmx_mac(act+TILE/2,(const uint16_t *)out);
                ctx->tiles+=2;
            }
        }
        for (;t<k;t+=WIDTH) {
            unsigned depth=span(k-t);
            uint16_t *act=(void *)(ctx->vtcm+(3+(panel->prepacked ? t/WIDTH : 0))*TILE);
            if (!panel->prepacked) pack_activation(act,panel,t);
            if (cols<WIDTH || depth<WIDTH) memset(weight,0,TILE);
            if (cols==WIDTH && depth==WIDTH && !(k&1) && !((uintptr_t)b&3)) {
                /* Each HMX weight lane holds adjacent K values for one output column. */
                const uint16_t *src=__builtin_assume_aligned(b+j*k+t,4);
                uint32_t *dst=(uint32_t *)weight;
                for (unsigned col=0; col<WIDTH; col+=4)
                    for (unsigned d=0; d<WIDTH; d+=2)
                        for (unsigned lane=0; lane<4; ++lane)
                            memcpy(dst+(d/2)*WIDTH+col+lane,src+(col+lane)*k+d,4);
            } else {
                for (unsigned col=0; col<cols; ++col)
                    for (unsigned d=0; d<depth; ++d)
                        weight[packed(d,col)]=b[(j+col)*k+t+d];
            }
            hmx_mac(act,weight);
            ctx->tiles++;
        }
        Q6_bias_mxmem2_A(ctx->vtcm+2*TILE);
        Q6_mxmem_AR_after_hf(ctx->vtcm,0);
        __asm__ volatile("" ::: "memory");
        for (unsigned r=0;r<panel->rows;++r) for (unsigned col=0;col<cols;++col)
            c[r*stride+j+col]=(float)out[packed(r,col)];
    }
}

static void direct_mac(qx_dsp_context *ctx,const qx_activation_panel *panel,unsigned t) {
    unsigned act_tile=3+(panel->prepacked ? t/WIDTH : 0);
    uint16_t *act=(uint16_t *)(ctx->vtcm+act_tile*TILE);
    if (!panel->prepacked) pack_activation(act,panel,t);
    hmx_mac(act,(const uint16_t *)(ctx->vtcm+TILE));
    ++ctx->tiles;
}

static const __fp16 *store_hmx_result(qx_dsp_context *ctx) {
    Q6_bias_mxmem2_A(ctx->vtcm+2*TILE);
    Q6_mxmem_AR_after_hf(ctx->vtcm,0);
    __asm__ volatile("" ::: "memory");
    return (const __fp16 *)ctx->vtcm;
}

static void direct_store(qx_dsp_context *ctx,unsigned m,unsigned cols,float *dst,unsigned stride) {
    const __fp16 *out=store_hmx_result(ctx);
    for (unsigned r=0;r<m;++r) for (unsigned c=0;c<cols;++c)
        dst[r*stride+c]=(float)out[packed(r,c)];
}

static void accumulate_expert_tile(qx_dsp_context *ctx,const qx_activation_panel *panel,const uint16_t *bank) {
    Q6_mxclracc_hf();
    for (unsigned t=0;t<panel->k;t+=WIDTH) {
        const uint16_t *act=(const uint16_t *)(ctx->vtcm+(3+t/WIDTH)*TILE);
        hmx_mac(act,bank+t*WIDTH);
        ++ctx->tiles;
    }
}

void qx_consume_expert_tiles(qx_dsp_context *ctx,const qx_activation_panel *panel,unsigned n,
                             const uint16_t *bank,float *dst,unsigned stride) {
    for (unsigned j=0;j<n;j+=WIDTH) {
        accumulate_expert_tile(ctx,panel,bank+j*panel->k);
        direct_store(ctx,panel->rows,WIDTH,dst+j,stride);
        ++ctx->expert_packed_panels;
    }
}

static uint16_t expert_swiglu(float gate,float up) {
    __fp16 value=(__fp16)(qx_expert_silu(gate)*up);
    uint16_t bits;
    memcpy(&bits,&value,sizeof(bits));
    return bits;
}

void qx_consume_expert_pair(qx_dsp_context *ctx,const qx_activation_panel *panel,const uint16_t *bank,
                            __fp16 *gate,uint16_t *middle,unsigned stride) {
    for (unsigned j=0;j<QX_WORKER_PANEL;j+=WIDTH) {
        accumulate_expert_tile(ctx,panel,bank+j*panel->k);
        const __fp16 *out=store_hmx_result(ctx);
        if (middle) {
            for (unsigned r=0;r<panel->rows;++r) for (unsigned c=0;c<WIDTH;++c)
                middle[r*stride+j+c]=expert_swiglu((float)gate[r*QX_WORKER_PANEL+j+c],(float)out[packed(r,c)]);
        } else {
            for (unsigned r=0;r<panel->rows;++r) for (unsigned c=0;c<WIDTH;++c)
                gate[r*QX_WORKER_PANEL+j+c]=out[packed(r,c)];
        }
        ++ctx->expert_packed_panels;
    }
}

uint16_t *qx_expert_bank(qx_dsp_context *ctx,unsigned k,unsigned buffer) {
    return ctx->expert_banks ? ctx->expert_banks+buffer*QX_WORKER_PANEL*k : NULL;
}

int qx_dsp_dense_matmul(qx_dsp_context *ctx,unsigned version,unsigned type,unsigned m,unsigned n,unsigned k,
                        const uint16_t *input,const void *encoded,size_t bytes,float *out) {
    if (!ctx || !input || !encoded || !out || !m || m>WIDTH || !bytes ||
        bytes!=qx_dense_bytes(version,type,n,k)) return AEE_EBADPARM;
    qx_activation_panel panel;
    int rc=qx_dsp_prepare_panel(ctx,m,k,input,&panel);
    if (rc) return rc;
    uint16_t *weight=(uint16_t *)(ctx->vtcm+TILE);
    const uint8_t *block=encoded;
    unsigned width=qx_dense_block_width(type),block_bytes=qx_dense_block_bytes(type);
    for (unsigned row=0;row<n;row+=WIDTH) {
        unsigned lanes=span(n-row);
        Q6_mxclracc_hf();
        for (unsigned depth=0;depth<k;depth+=width,block+=lanes*block_bytes) {
            for (unsigned g=0;g<width/WIDTH;++g) {
                qx_dsp_dense_tile(type,block,lanes,g,weight);
                direct_mac(ctx,&panel,depth+g*WIDTH);
            }
        }
        direct_store(ctx,m,lanes,out+row,n);
    }
    return 0;
}

int qx_dsp_q5_head_matmul(qx_dsp_context *ctx, const qx_q5_head_window *window,
                          unsigned m, const uint16_t *input, const void *encoded,
                          size_t encoded_bytes, float *logits, size_t logit_count) {
    size_t bytes = qx_q5_head_bytes(window);
    if (!ctx || !input || !encoded || !logits || !m || m > WIDTH || !bytes ||
        encoded_bytes != bytes || logit_count < (size_t)m * window->rows) return AEE_EBADPARM;

    qx_activation_panel panel;
    int rc = qx_dsp_prepare_panel(ctx, m, QX_Q5_HEAD_K, input, &panel);
    if (rc) return rc;
    HVX_Vector *weight = (HVX_Vector *)(ctx->vtcm+TILE);
    const uint8_t *tile = encoded;
    for (unsigned row = 0; row < window->rows; row += WIDTH) {
        Q6_mxclracc_hf();
        for (unsigned block = 0; block < QX_Q5_HEAD_K / 256; ++block) {
            q5_tile_params params;
            q5_load_params(tile, &params);
            for (unsigned group = 0; group < 8; ++group) {
                q5_direct_group(tile, &params, group, weight);
                direct_mac(ctx,&panel,block*256+group*WIDTH);
            }
            tile += WIDTH * QX_Q5_HEAD_BLOCK_BYTES;
        }
        direct_store(ctx,m,WIDTH,logits+row,window->rows);
    }
    return 0;
}

int qx_dsp_matmul(qx_dsp_context *ctx,uint32_t m,uint32_t n,uint32_t k,const uint16_t *a,
                  const uint16_t *b,float *c) {
    if (!ctx || !a || !b || !c || !m || !n || !k ||
        (uint64_t)m*k>SIZE_MAX/2 || (uint64_t)n*k>SIZE_MAX/2 || (uint64_t)m*n>SIZE_MAX/4)
        return AEE_EBADPARM;
    for (unsigned i=0;i<m;i+=WIDTH) {
        qx_activation_panel panel;
        int rc=qx_dsp_prepare_panel(ctx,span(m-i),k,a+(size_t)i*k,&panel);
        if (rc) return rc;
        qx_dsp_panel_matmul(ctx,&panel,n,b,c+(size_t)i*n,n);
    }
    return 0;
}

static int expert_impl(qx_dsp_context *ctx, uint32_t m, uint32_t h, uint32_t f,
                  const uint16_t *x, const uint16_t *gate, const uint16_t *up,
                  const uint16_t *down, float *y,const uint32_t *types) {
    /* Gate, up and binary16 SwiGLU buffers share one slot-sized scratch budget. */
    const size_t bytes_per_value=2*sizeof(float)+sizeof(uint16_t);
    if (!ctx || !x || !gate || !up || !down || !y || !m || !h || !f ||
        (uint64_t)m*f > QX_HMX_SLOT_BYTES/bytes_per_value) return AEE_EBADPARM;
    size_t count=(size_t)m*f;
    size_t scratch_bytes=count*bytes_per_value;
    void *scratch=NULL,*heap=NULL;
    int rc=0;
    int compact_shape=types && h==2048 && f==512 && m<=WIDTH;
    int pair_shape=compact_shape && (m==1 || m==3) && types[0]==16 && types[1]==16 && types[2]==21;
    int use_pipeline=ctx->expert_pipeline_mode==QX_EXPERT_FORCE ||
                     (ctx->expert_pipeline_mode==QX_EXPERT_AUTO && (m==1 || pair_shape));
    if (use_pipeline && compact_shape) {
        unsigned panel_bytes=(3+h/WIDTH)*TILE;
        rc=acquire(ctx,h/WIDTH,2u<<20);
        if (rc) return rc;
        if (panel_bytes+scratch_bytes<=ctx->vtcm_bytes) {
            scratch=ctx->vtcm+panel_bytes;
            unsigned offset=(panel_bytes+scratch_bytes+TILE-1)&~(TILE-1);
            if (offset+2*QX_WORKER_PANEL*h*sizeof(uint16_t)<=ctx->vtcm_bytes)
                ctx->expert_banks=(uint16_t *)(ctx->vtcm+offset);
        }
    }
    qx_compact_workers *pair_workers=pair_shape && ctx->expert_banks ? qx_workers_for_matrix(ctx,types[0],m,f,h) : NULL;
    if (!scratch) {
        scratch=heap=malloc(scratch_bytes);
        if (!scratch && qx_dsp_release_optional_heap(ctx)) scratch=heap=malloc(scratch_bytes);
        if (!scratch) return AEE_ENOMEMORY;
    }
    ctx->expert_heap_peak=0;
    float *g=scratch,*u=g+count;
    uint16_t *middle=(uint16_t *)(u+count);
    if (!rc && types) {
        qx_activation_panel activations;
        if (!qx_dsp_row_bytes(types[0],h)) rc=AEE_EBADPARM;
        else rc=qx_dsp_prepare_panel(ctx,m,h,x,&activations);
        if (!rc && pair_workers) {
            middle=scratch;
            qx_compact_expert_pair(ctx,&activations,pair_workers,gate,up,middle);
        } else {
            if (!rc) rc=qx_dsp_compact_panel_matmul(ctx,&activations,types[0],f,gate,g);
            if (!rc) rc=qx_dsp_compact_panel_matmul(ctx,&activations,types[1],f,up,u);
        }
    } else if (!rc) {
        rc=qx_dsp_matmul(ctx,m,f,h,x,gate,g);
        if (!rc) rc=qx_dsp_matmul(ctx,m,f,h,x,up,u);
    }
    if (!rc) {
        if (!pair_workers)
            for (size_t i=0; i<count; ++i) middle[i]=expert_swiglu(g[i],u[i]);
        rc=types ? qx_dsp_compact_matmul(ctx,types[2],m,h,f,middle,down,y) : qx_dsp_matmul(ctx,m,h,f,middle,down,y);
    }
    if (heap) ctx->expert_heap_peak+=scratch_bytes;
    ctx->expert_banks=NULL;
    free(heap);
    return rc;
}

int qx_dsp_expert(qx_dsp_context *ctx, uint32_t m, uint32_t h, uint32_t f,
                  const uint16_t *x, const uint16_t *gate, const uint16_t *up,
                  const uint16_t *down, float *y) {
    return expert_impl(ctx,m,h,f,x,gate,up,down,y,0);
}

int qx_dsp_compact_expert(qx_dsp_context *ctx,unsigned m,const uint16_t *x,
                          const uint8_t *weights,const uint32_t types[3],float *y) {
    size_t gate_bytes=512*qx_dsp_row_bytes(types[0],2048);
    size_t up_bytes=512*qx_dsp_row_bytes(types[1],2048);
    return expert_impl(ctx,m,2048,512,x,(const uint16_t *)weights,
                       (const uint16_t *)(weights+gate_bytes),
                       (const uint16_t *)(weights+gate_bytes+up_bytes),y,types);
}

int qx_dsp_staged_expert(qx_dsp_context *ctx,unsigned m,const uint16_t *x,
                         const uint8_t *weights,const uint32_t types[3],float *y,qx_expert_dma_counts *counts) {
    enum { H=2048, F=512 };
    if (!ctx || !m || m>WIDTH || !x || !weights || !types || !y) return AEE_EBADPARM;
    unsigned gate=qx_dsp_row_bytes(types[0],H),up=qx_dsp_row_bytes(types[1],H);
    if (!gate || !up || !qx_dsp_row_bytes(types[2],F)) return AEE_EBADPARM;

    int rc=acquire(ctx,H/WIDTH,2u<<20);
    if (rc) return rc;
    unsigned middle_offset=(3+H/WIDTH)*TILE;
    unsigned scratch_bytes=m*(F+QX_WORKER_PANEL)*sizeof(uint16_t);
    unsigned bank_offset=(middle_offset+scratch_bytes+TILE-1)&~(TILE-1);
    if (ctx->expert_dma && bank_offset+2*QX_WORKER_PANEL*H*sizeof(uint16_t)<=ctx->vtcm_bytes) {
        ctx->expert_banks=(uint16_t *)(ctx->vtcm+bank_offset);
        qx_compact_workers *workers=qx_workers_for_matrix(ctx,types[0],m,F,H);
        if (workers) {
            qx_activation_panel panel;
            const uint8_t *parts[]={weights,weights+F*gate,weights+F*(gate+up)};
            uint16_t *middle=(uint16_t *)(ctx->vtcm+middle_offset);
            ctx->expert_heap_peak=0;
            rc=qx_dsp_prepare_panel(ctx,m,H,x,&panel);
            if (!rc) rc=qx_compact_expert_dma(ctx,&panel,workers,parts,types,middle,y,counts);
        } else rc=AEE_EUNSUPPORTED;
        ctx->expert_banks=NULL;
        if (rc!=(int)AEE_EUNSUPPORTED || ctx->expert_dma->active) return rc;
    }
    *counts=(qx_expert_dma_counts){0};
    return qx_dsp_compact_expert(ctx,m,x,weights,types,y);
}
