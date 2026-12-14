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
#include "activation_table.h"
#include "q5_head_tile.h"
#include "q5_head_argmax.h"
#include "int_panels.h"

/* An internal result: the integer path declined a tiled expert. */
enum { QX_TILE_FALLBACK=0x7174696c };

enum { WIDTH = 32, TILE = QX_HMX_TILE_BYTES };
enum { MIN_WORKSPACE=4*TILE, MAX_WORKSPACE=1u<<20 };
/* Integer kernels keep HMX_WORKSPACE below their DMA ring. Independent
   prefill projections can use the whole grant once the ring is idle. */
enum { HMX_WORKSPACE=2u<<20, STREAM_WORKSPACE=8u<<20 };

enum { IQ4_NARROW_ROWS=3, IQ4_GROUPS=256/WIDTH };
enum { DEEP_GROUP=8, DEEP_BYTES=DEEP_GROUP*TILE, DEEP_MAX=32 };

static int request_workspace(qx_dsp_context *ctx,unsigned bytes,unsigned page) {
    int rc=HAP_compute_res_attr_init(&ctx->res);
    if (!rc) rc=page ? HAP_compute_res_attr_set_vtcm_param_v2(&ctx->res,bytes,page,0) :
                         HAP_compute_res_attr_set_vtcm_param(&ctx->res,bytes,bytes==MIN_WORKSPACE);
    if (!rc) rc=HAP_compute_res_attr_set_hmx_param(&ctx->res,1);
    if (rc) return rc;
    /* A fragmented optional grant must not delay the ordinary request. */
    ctx->resource=HAP_compute_res_acquire(&ctx->res,page && page<bytes?1000:100000);
    if (!ctx->resource) return AEE_ENOMEMORY;
    void *base=NULL;
    unsigned grant=bytes;
    if (page) rc=HAP_compute_res_attr_get_vtcm_ptr_v2(&ctx->res,&base,&grant);
    else base=HAP_compute_res_attr_get_vtcm_ptr(&ctx->res);
    if (!rc && (!base || (uintptr_t)base%TILE || grant<MIN_WORKSPACE)) rc=AEE_EBADSTATE;
    if (rc) {
        if (page) {
            int release=HAP_compute_res_release(ctx->resource);
            if (release) return release;
            ctx->resource=0;
        }
        return rc;
    }
    ctx->vtcm=base;
    ctx->vtcm_bytes=grant;
    if (ctx->counters) ++ctx->counters->workspace_acquires;
    if (ctx->counters && grant>ctx->counters->vtcm_max_bytes) ctx->counters->vtcm_max_bytes=grant;
    ctx->vtcm_verified=page==bytes;
    ctx->vtcm_page=page;
    return 0;
}

static int lock_workspace(qx_dsp_context *ctx) {
    HAP_power_request_t power = {0};
    power.type = HAP_power_set_HMX;
    power.hmx.power_up = 1;
    int rc = HAP_power_set(&ctx->res, &power);
    if (rc) return rc;
    ctx->powered = 1;
    rc = HAP_compute_res_hmx_lock2(ctx->resource,HAP_COMPUTE_RES_HMX_NON_SHARED);
    if (rc) return rc;
    ctx->locked = 1;
    uint32_t *bias = (void *)(ctx->vtcm+2*TILE);
    for (unsigned i=0; i<WIDTH; ++i) { bias[i]=0x3c00; bias[WIDTH+i]=0; }
    return 0;
}

/* The largest free VTCM block up to 8 MiB. A request for more than the free block can wait for the full timeout. */
static unsigned stream_bytes(unsigned *page) {
    unsigned total=0,avail=0;
    compute_res_vtcm_page_t total_layout={0},avail_layout={0};
    if (HAP_compute_res_query_VTCM(0,&total,&total_layout,&avail,&avail_layout)) return 0;
    /* The layout is a hint. Only an acquired v2 grant with an explicit
       minimum page can authorize a vector gather across the lookup table. */
    if (avail>=STREAM_WORKSPACE && avail_layout.page_list_len<=8 &&
        compute_resource_attr_set_vtcm_param_v2 && compute_resource_attr_get_vtcm_ptr_v2) {
        uint64_t large=0;
        for (unsigned i=0;i<avail_layout.page_list_len;++i) {
            compute_res_vtcm_page_def_t def=avail_layout.page_list[i];
            if (def.page_size>=QX_GATE_TABLE_BYTES) large+=(uint64_t)def.page_size*def.num_pages;
        }
        if (large>=STREAM_WORKSPACE) *page=QX_GATE_TABLE_BYTES;
    }
    return (avail<STREAM_WORKSPACE?avail:STREAM_WORKSPACE)&~4095u;
}

static int acquire(qx_dsp_context *ctx,unsigned tiles,unsigned preferred) {
    if (ctx->locked) return 0;
    QX_PROFILE_START(ctx,start);
    /* Use the original four-tile workspace when the panel exceeds 1 MiB or the larger request fails. */
    unsigned bytes=MIN_WORKSPACE;
    if (tiles<=MAX_WORKSPACE/TILE-3) bytes=((tiles+3)*TILE+4095u)&~4095u;
    unsigned page=0,stream=stream_bytes(&page);
    int rc=AEE_ENOMEMORY;
    if (stream>HMX_WORKSPACE && stream>preferred && stream>bytes) {
        if (page) rc=request_workspace(ctx,stream,page);
        if (rc && !ctx->resource) rc=request_workspace(ctx,stream,0);
    }
    if (rc && !ctx->resource) rc=request_workspace(ctx,preferred>bytes?preferred:bytes,0);
    if (rc && !ctx->resource && preferred>bytes) rc=request_workspace(ctx,bytes,0);
    if (rc && !ctx->resource && bytes>MIN_WORKSPACE) rc=request_workspace(ctx,MIN_WORKSPACE,0);
    if (!rc) rc=lock_workspace(ctx);
    QX_PROFILE_END(ctx,start,QX_DSP_ACQUIRE);
    return rc;
}

size_t qx_dsp_expert_heap_bytes(const qx_dsp_context *ctx) { return ctx->expert_heap_peak; }

unsigned qx_dsp_workspace_bytes(const qx_dsp_context *ctx) { return ctx->vtcm_bytes; }

/* After a failed drain the engine can still read the source and write VTCM. */
static int dma_busy(const qx_dsp_context *ctx) {
    return (ctx->expert_dma && ctx->expert_dma->active) ||
           (ctx->stream_dma && qx_dma_any_active(ctx->stream_dma,QX_WORKER_MAX));
}

int qx_dsp_release(qx_dsp_context *ctx) {
    /* The PD owns the resource until teardown. */
    if (dma_busy(ctx)) return AEE_EBADSTATE;
    if (!ctx->resource) return 0;
    QX_PROFILE_START(ctx,start);
    int rc = 0;
    if (ctx->locked) rc=HAP_compute_res_hmx_unlock2(ctx->resource,HAP_COMPUTE_RES_HMX_NON_SHARED);
    if (ctx->powered) {
        HAP_power_request_t power={0};
        power.type=HAP_power_set_HMX;
        int r=HAP_power_set(&ctx->res,&power);
        if (!rc) rc=r;
    }
    int r=HAP_compute_res_release(ctx->resource);
    if (!rc) rc=r;
    if (ctx->counters) ++ctx->counters->workspace_releases;
    QX_PROFILE_END(ctx,start,QX_DSP_RELEASE);
    /* A failed release is not retried. The PD owns the resource until teardown. */
    ctx->resource=ctx->vtcm_bytes=ctx->vtcm_page=0;
    ctx->vtcm=NULL;
    ctx->powered=ctx->locked=ctx->vtcm_verified=0;
    return rc;
}

void qx_dsp_begin(qx_dsp_context *ctx) {
    qx_dsp_context held=*ctx;
    memset(ctx,0,sizeof(*ctx));
    ctx->res=held.res;
    ctx->resource=held.resource;
    ctx->vtcm_bytes=held.vtcm_bytes;
    ctx->vtcm_page=held.vtcm_page;
    ctx->vtcm=held.vtcm;
    ctx->powered=held.powered;
    ctx->locked=held.locked;
    ctx->vtcm_verified=held.vtcm_verified;
}

int qx_dsp_finish(qx_dsp_context *ctx,int rc) {
    return !rc && ctx->keep_workspace ? 0 : qx_dsp_release(ctx);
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

__attribute__((noinline)) static void hmx_mac_deep(const uint16_t *act,const uint16_t *weight) {
    hmx_mac_span(act,weight,DEEP_GROUP);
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

static void pack_fallback_activation(qx_dsp_context *ctx,uint16_t *tile,const qx_activation_panel *panel,unsigned t) {
    QX_PROFILE_START(ctx,start);
    pack_activation(tile,panel,t);
    QX_PROFILE_END(ctx,start,QX_DSP_ACTIVATION_PACK);
}

static void pack_activation_tiles(qx_dsp_context *ctx,uint16_t *tiles,const qx_activation_panel *panel,unsigned count) {
    QX_PROFILE_START(ctx,start);
    for (unsigned tile=0;tile<count;++tile)
        pack_activation(tiles+tile*(TILE/2),panel,tile*WIDTH);
    QX_PROFILE_END(ctx,start,QX_DSP_ACTIVATION_PACK);
}

static int prepare_panel(qx_dsp_context *ctx,unsigned rows,unsigned k,const uint16_t *a,
                         qx_activation_panel *panel,unsigned weight_tiles) {
    if (!ctx || !rows || rows>WIDTH || !k || !a || !panel || (uint64_t)rows*k>SIZE_MAX/2) return AEE_EBADPARM;
    unsigned tiles=1+(k-1)/WIDTH;
    unsigned preferred=0;
    if (weight_tiles && tiles<=MAX_WORKSPACE/TILE-3-weight_tiles)
        preferred=((tiles+3+weight_tiles)*TILE+4095u)&~4095u;
    int rc=acquire(ctx,tiles,preferred);
    if (rc) return rc;
    *panel=(qx_activation_panel){a,rows,k,tiles<=ctx->vtcm_bytes/TILE-3};
    if (panel->prepacked) pack_activation_tiles(ctx,(uint16_t *)(ctx->vtcm+3*TILE),panel,tiles);
    return 0;
}

int qx_dsp_prepare_panel(qx_dsp_context *ctx,unsigned rows,unsigned k,const uint16_t *a,qx_activation_panel *panel) {
    return prepare_panel(ctx,rows,k,a,panel,0);
}

int qx_dsp_prepare_dense_panel(qx_dsp_context *ctx,unsigned rows,unsigned k,const uint16_t *a,qx_activation_panel *panel) {
    return prepare_panel(ctx,rows,k,a,panel,rows<=IQ4_NARROW_ROWS?IQ4_GROUPS:0);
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
            if (!panel->prepacked) pack_fallback_activation(ctx,act,panel,t);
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
        QX_PROFILE_START(ctx,output_start);
        for (unsigned r=0;r<panel->rows;++r) for (unsigned col=0;col<cols;++col)
            c[r*stride+j+col]=(float)out[packed(r,col)];
        QX_PROFILE_END(ctx,output_start,QX_DSP_PROJECTION_IO);
    }
}

static void direct_mac(qx_dsp_context *ctx,const qx_activation_panel *panel,unsigned t,const uint16_t *weight) {
    unsigned act_tile=3+(panel->prepacked ? t/WIDTH : 0);
    uint16_t *act=(uint16_t *)(ctx->vtcm+act_tile*TILE);
    if (!panel->prepacked) pack_fallback_activation(ctx,act,panel,t);
    hmx_mac(act,weight);
    ++ctx->tiles;
}

static const __fp16 *store_hmx_result(qx_dsp_context *ctx) {
    Q6_bias_mxmem2_A(ctx->vtcm+2*TILE);
    Q6_mxmem_AR_after_hf(ctx->vtcm,0);
    __asm__ volatile("" ::: "memory");
    return (const __fp16 *)ctx->vtcm;
}

#include "prefill_io.h"

static void direct_store(qx_dsp_context *ctx,unsigned m,unsigned cols,float *dst,unsigned stride) {
    const __fp16 *out=store_hmx_result(ctx);
    QX_PROFILE_START(ctx,output_start);
    if (cols==WIDTH) qx_store_prefill_output((const uint16_t *)out,m,dst,stride);
    else for (unsigned r=0;r<m;++r) for (unsigned c=0;c<cols;++c)
        dst[r*stride+c]=(float)out[packed(r,c)];
    QX_PROFILE_END(ctx,output_start,QX_DSP_PROJECTION_IO);
}

#include "tiled_prefill.inc"
#include "qsa_prefill.inc"

static void accumulate_expert_tile(qx_dsp_context *ctx,unsigned k,const uint16_t *act,const uint16_t *bank) {
    Q6_mxclracc_hf();
    for (unsigned t=0;t<k;t+=WIDTH) {
        hmx_mac(act+t*WIDTH,bank+t*WIDTH);
        ++ctx->tiles;
    }
}

static void consume_expert_tiles(qx_dsp_context *ctx,const qx_activation_panel *panel,const uint16_t *act,
                                 unsigned n,const uint16_t *bank,float *dst,unsigned stride) {
    for (unsigned j=0;j<n;j+=WIDTH) {
        accumulate_expert_tile(ctx,panel->k,act,bank+j*panel->k);
        direct_store(ctx,panel->rows,WIDTH,dst+j,stride);
        ++ctx->expert_packed_panels;
    }
}

void qx_consume_expert_tiles(qx_dsp_context *ctx,const qx_activation_panel *panel,unsigned n,
                             const uint16_t *bank,float *dst,unsigned stride) {
    consume_expert_tiles(ctx,panel,(const uint16_t *)(ctx->vtcm+3*TILE),n,bank,dst,stride);
}

static void consume_expert_pair(qx_dsp_context *ctx,const qx_activation_panel *panel,const uint16_t *act,
                                const uint16_t *bank,__fp16 *gate,uint16_t *middle,unsigned stride) {
    for (unsigned j=0;j<QX_WORKER_PANEL;j+=WIDTH) {
        accumulate_expert_tile(ctx,panel->k,act,bank+j*panel->k);
        const __fp16 *out=store_hmx_result(ctx);
        if (middle) {
            for (unsigned r=0;r<panel->rows;++r) for (unsigned c=0;c<WIDTH;++c)
                middle[r*stride+j+c]=qx_half_bits(qx_expert_silu((float)gate[r*QX_WORKER_PANEL+j+c])*(float)out[packed(r,c)]);
        } else {
            for (unsigned r=0;r<panel->rows;++r) for (unsigned c=0;c<WIDTH;++c)
                gate[r*QX_WORKER_PANEL+j+c]=out[packed(r,c)];
        }
        ++ctx->expert_packed_panels;
    }
}

void qx_consume_expert_pair(qx_dsp_context *ctx,const qx_activation_panel *panel,const uint16_t *bank,
                            __fp16 *gate,uint16_t *middle,unsigned stride) {
    consume_expert_pair(ctx,panel,(const uint16_t *)(ctx->vtcm+3*TILE),bank,gate,middle,stride);
}

uint16_t *qx_expert_bank(qx_dsp_context *ctx,unsigned k,unsigned buffer) {
    return ctx->expert_banks ? ctx->expert_banks+buffer*QX_WORKER_PANEL*k : NULL;
}

static int iq4_narrow(unsigned type,unsigned rows,unsigned n) {
    return type==23 && rows<=IQ4_NARROW_ROWS && n%WIDTH==0;
}

static unsigned dense_panel_matmul(qx_dsp_context *ctx,const qx_activation_panel *panel,unsigned type,unsigned n,
                               const void *encoded,size_t bytes,float *out) {
    uint16_t *weight=(uint16_t *)(ctx->vtcm+TILE);
    unsigned activation_end=3+panel->k/WIDTH;
    uint16_t *iq4_weights=NULL;
    if (iq4_narrow(type,panel->rows,n) && panel->prepacked && ctx->vtcm_bytes/TILE>=activation_end+IQ4_GROUPS)
        iq4_weights=(uint16_t *)(ctx->vtcm+activation_end*TILE);
    const uint8_t *block=encoded,*end=block+bytes;
    unsigned width=qx_dense_block_width(type),block_bytes=qx_dense_block_bytes(type);
    for (unsigned row=0;row<n;row+=WIDTH) {
        unsigned lanes=span(n-row);
        int q8_narrow=type==8 && panel->rows==1 && lanes==WIDTH;
        Q6_mxclracc_hf();
        for (unsigned depth=0;depth<panel->k;depth+=width,block+=lanes*block_bytes) {
            const uint8_t *next=block+lanes*block_bytes;
            if (next<end) __builtin_prefetch(next,0,3);
            if (iq4_weights) {
                qx_dsp_dense_iq4_block(block,iq4_weights);
                const uint16_t *act=(const uint16_t *)(ctx->vtcm+(3+depth/WIDTH)*TILE);
                for (unsigned g=0;g<IQ4_GROUPS;++g) hmx_mac(act+g*TILE/2,iq4_weights+g*TILE/2);
                ctx->tiles+=IQ4_GROUPS;
                continue;
            }
            for (unsigned g=0;g<width/WIDTH;++g) {
                if (q8_narrow) qx_dsp_q8_narrow_tile(block,weight);
                else qx_dsp_dense_tile(type,block,lanes,g,weight);
                direct_mac(ctx,panel,depth+g*WIDTH,weight);
            }
        }
        direct_store(ctx,panel->rows,lanes,out+row,n);
    }
    return (1+(n-1)/WIDTH)*(panel->k/WIDTH);
}

/* Without VTCM or the session DMA descriptors, the workers read all weights from DDR.
   A VTCM resource that failed its HMX lock fails the command, as in the HMX paths. */
_Static_assert(QX_WORKER_MAX<=sizeof(((int_panels *)0)->busy)/sizeof(uint64_t),"one busy time per worker");
static int run_int_panels(qx_dsp_context *ctx,int_panels *job,const uint16_t *tail) {
    if (!ctx->resource) {
        uint64_t start=qx_dsp_ticks();
        /* The same request as prepare_panel, so that a later HMX path in this command gets its workspace. */
        int rc=acquire(ctx,(job->k+WIDTH-1)/WIDTH,0);
        if (ctx->counters) ctx->counters->kernel[job->kind].acquire_us+=qx_dsp_ticks()-start;
        if (rc && ctx->resource) return rc;
    }
    job->extended=ctx->extended;
    if (ctx->staged_expert && ctx->stream_expert && job->unit_rows==QX_K_TILE_ROWS) {
        job->in_vtcm=1;
    } else if (ctx->locked && ctx->stream_dma && ctx->vtcm_bytes>HMX_WORKSPACE) {
        job->dma=ctx->stream_dma;
        job->ring=ctx->vtcm+HMX_WORKSPACE;
        job->ring_bytes=ctx->vtcm_bytes-HMX_WORKSPACE;
    } else if (job->extended) return AEE_EUNSUPPORTED;
    uint64_t start=qx_dsp_ticks();
    /* A partial Q8 panel uses the original FP16 input. The owner
       writes its final columns while the workers project whole panels. */
    qx_compact_workers *pool=tail?qx_workers_for_dense(ctx):NULL;
    if (pool) qx_workers_start_job(pool,int_panels_job,job);
    else qx_workers_run(ctx,int_panels_job,job);
    if (tail) {
        const uint8_t *panel=job->encoded+(job->n/WIDTH)*job->unit_bytes;
        dense_int_tail(job->stride-job->n,job->k,panel,tail,job->m,job->out+job->n,job->stride);
    }
    if (pool) qx_workers_join_job(pool);
    if (ctx->counters) {
        qx_kernel_counters *c=&ctx->counters->kernel[job->kind];
        uint64_t slowest=0;
        for (unsigned i=0;i<8;++i) if (job->busy[i]>slowest) slowest=job->busy[i];
        c->run_us+=qx_dsp_ticks()-start;
        c->kernel_us+=slowest;
        c->dma_wait_us+=job->dma_wait;
        c->calls++;
        c->bytes+=(uint64_t)(job->n/job->unit_rows)*job->unit_bytes;
    }
    if (ctx->stream_rows) {
        uint64_t *rows=ctx->stream_rows+(ctx->stream_expert?2:0);
        rows[0]+=(uint64_t)job->streamed*job->unit_rows;
        rows[1]+=(uint64_t)job->direct*job->unit_rows;
    }
    /* An undrained transfer fails the call, so that the caller keeps its weight source and its VTCM slot. */
    if (job->dma && qx_dma_any_active(job->dma,QX_WORKER_MAX)) return AEE_EBADSTATE;
    return job->failed ? AEE_EFAILED : 0;
}

int qx_dsp_int_rows(qx_dsp_context *ctx,unsigned type,unsigned n,unsigned k,const uint8_t *raw,size_t row_bytes,
                    const void *rows,unsigned m,float *y) {
    int_panels job={type,n,k,raw,row_bytes,rows,m,y,n,.dma=NULL,.unit_rows=1,.kernel=qx_int_rows_matmul,
                    .kind=ctx->stream_expert?QX_KERNEL_EXPERT:QX_KERNEL_DENSE};
    return run_int_panels(ctx,&job,NULL);
}

int qx_dsp_int_tiles(qx_dsp_context *ctx,unsigned type,unsigned n,unsigned k,const uint8_t *tiles,size_t row_bytes,
                     const void *rows,unsigned m,float *y) {
    int_panels job={type,n,k,tiles,QX_K_TILE_ROWS*row_bytes,rows,m,y,n,.dma=NULL,.unit_rows=QX_K_TILE_ROWS,
                    .kernel=int_panels_matmul,.kind=ctx->stream_expert?QX_KERNEL_EXPERT:QX_KERNEL_DENSE};
    return run_int_panels(ctx,&job,NULL);
}

typedef struct {
    const uint16_t *input;
    qx_int_row *rows;
    unsigned m,k;
    int failed[QX_WORKER_MAX];
} int_prepare;

/* Each transpose produces 32 complete groups with independent scales.
   Give a long single row the same parallelism as several short ones.
   Workers share only the result row, never the transpose scratch. */
static void prepare_int_blocks(void *arg,unsigned index,unsigned workers) {
    int_prepare *j=arg;
    float scratch[sizeof(j->rows->work)/sizeof(float)] __attribute__((aligned(128)));
    unsigned blocks=(j->k+1023)/1024;
    for (unsigned i=index;i<j->m*blocks;i+=workers) {
        unsigned r=i/blocks,first=(i%blocks)*32;
        if (qx_int_quantize_range(j->input+r*j->k,j->k,j->rows+r,first,first+32,scratch)) {
            j->failed[index]=1;
            return;
        }
    }
}

int qx_dsp_prepare_int_rows(qx_dsp_context *ctx,const uint16_t *input,unsigned m,unsigned k,void *rows) {
    if (m*k<4096) {
        for (unsigned i=0;i<m;++i)
            if (qx_int_quantize(input+i*k,k,(qx_int_row *)rows+i)) return 1;
        return 0;
    }
    int_prepare job={input,rows,m,k,{0}};
    qx_workers_run(ctx,prepare_int_blocks,&job);
    for (unsigned i=0;i<QX_WORKER_MAX;++i) if (job.failed[i]) return 1;
    return 0;
}

/* Groups of up to QX_INT_MAX_ROWS rows take the integer HVX path. Its output is not bit-equal to the HMX path.
   Returns nonzero when it wrote the output or set *rc. A non-finite row leaves all rows to the HMX path.
   Cache hits skip both conversion and worker dispatch. */
static int dense_int_route(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                           const uint16_t *input,const void *encoded,float *out,int *rc) {
    /* A Q8_0 matrix with a partial final panel (the 260-row hyperconnection projections) runs its whole panels
       here and the final rows in float. */
    unsigned tail=type==8 ? n%WIDTH : 0;
    if (m>qx_int_limit(ctx) || (n-tail)%WIDTH || n==tail || k>QX_INT_ROW_K) return 0;
    uint64_t start=qx_dsp_ticks();
    int ready;
    qx_int_row *rows=qx_rows_acquire(ctx->row_cache,QX_ROWS_INT,m,k,input,m*sizeof(*rows),&ready);
    if (!rows && ctx->counters) ++ctx->counters->int_alloc_fallbacks;
    int prepared=rows && (ready || !qx_dsp_prepare_int_rows(ctx,input,m,k,rows));
    if (prepared) {
        int_panels job={type,n-tail,k,encoded,qx_dense_bytes(QX_DENSE_V1,type,WIDTH,k),rows,m,out,n,.dma=NULL,
                        .unit_rows=WIDTH,.kernel=int_panels_matmul,.kind=QX_KERNEL_DENSE};
        *rc=run_int_panels(ctx,&job,tail?input:NULL);
    }
    qx_rows_release(ctx->row_cache,rows,prepared);
    if (prepared) qx_dsp_count_total(ctx,QX_KERNEL_DENSE,start);
    return prepared;
}

int qx_dsp_dense_panel_matmul(qx_dsp_context *ctx,const qx_activation_panel *panel,
                              unsigned version,unsigned type,unsigned n,const void *encoded,size_t bytes,float *out) {
    if (!ctx || !ctx->locked || !panel || !panel->input || !encoded || !out || !panel->rows || panel->rows>WIDTH ||
        !bytes || bytes!=qx_dense_bytes(version,type,n,panel->k)) return AEE_EBADPARM;
    int rc=0;
    if (dense_int_route(ctx,type,panel->rows,n,panel->k,panel->input,encoded,out,&rc)) return rc;
    dense_panel_matmul(ctx,panel,type,n,encoded,bytes,out);
    return 0;
}

static int dense_matmul_panel(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                              const uint16_t *input,const void *block,size_t bytes,float *out,uint32_t *prepared) {
    qx_activation_panel panel;
    int rc=prepare_panel(ctx,m,k,input,&panel,iq4_narrow(type,m,n)?IQ4_GROUPS:0);
    if (rc) return rc;
    *prepared+=dense_panel_matmul(ctx,&panel,type,n,block,bytes,out);
    return 0;
}

static unsigned deep_page_bytes(unsigned required) {
    return required<=256u*1024?256u*1024:MAX_WORKSPACE;
}

static void dense_chain_matmul(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                               const uint16_t *input,const uint8_t *block,float *out,qx_compact_workers *workers) {
    unsigned tiles=k/WIDTH,bank_words=tiles*(TILE/2);
    uint16_t *act=(uint16_t *)(((uintptr_t)ctx->vtcm+3*TILE+DEEP_BYTES-1)&~(uintptr_t)(DEEP_BYTES-1));
    uint16_t *weight=act+bank_words;
    qx_activation_panel panel={input,m,k,1};
    pack_activation_tiles(ctx,act,&panel,tiles);

    unsigned groups=qx_dense_block_width(type)/WIDTH;
    unsigned block_bytes=qx_dense_block_bytes(type);
    unsigned panel_bytes=tiles/groups*WIDTH*block_bytes;
    if (workers) {
        ctx->workers_used=QX_WORKER_COUNT;
        qx_workers_submit_dense(workers,type,block,k,weight);
    }
    for (unsigned row=0;row<n;row+=WIDTH) {
        unsigned lanes=span(n-row);
        Q6_mxclracc_hf();
        if (workers && lanes==WIDTH) {
            unsigned bank=(row/WIDTH)&1u;
            qx_workers_finish(workers);
            block+=panel_bytes;
            /* Store and copy the previous result before reusing its weight bank. */
            if (n-row>=2*WIDTH)
                qx_workers_submit_dense(workers,type,block,k,weight+(bank^1u)*bank_words);
            const uint16_t *ready=weight+bank*bank_words;
            for (unsigned tile=0;tile<tiles;tile+=DEEP_GROUP)
                hmx_mac_deep(act+tile*(TILE/2),ready+tile*(TILE/2));
        } else {
            unsigned batch=lanes==WIDTH?DEEP_GROUP:1;
            unsigned group=0;
            for (unsigned tile=0;tile<tiles;tile+=batch) {
                for (unsigned i=0;i<batch;++i) {
                    qx_dsp_dense_tile(type,block,lanes,group,weight+i*(TILE/2));
                    if (++group==groups) {
                        group=0;
                        block+=lanes*block_bytes;
                    }
                }
                if (batch==DEEP_GROUP) hmx_mac_deep(act+tile*(TILE/2),weight);
                else hmx_mac(act+tile*(TILE/2),weight);
            }
        }
        ctx->tiles+=tiles;
        direct_store(ctx,m,lanes,out+row,n);
    }
}

int qx_dsp_dense_matmul(qx_dsp_context *ctx,unsigned version,unsigned type,unsigned m,unsigned n,unsigned k,
                        const uint16_t *input,const void *encoded,size_t bytes,float *out) {
    if (!ctx || !input || !encoded || !out || !m || m>WIDTH || !bytes ||
        bytes!=qx_dense_bytes(version,type,n,k)) return AEE_EBADPARM;
    int rc=0;
    if (dense_int_route(ctx,type,m,n,k,input,encoded,out,&rc)) return rc;
    if (type==8 && m>qx_int_limit(ctx)) {
        int handled=qx_dsp_tiled_prefill(ctx,QX_TYPE_Q8_0_TILED,m,n,k,input,encoded,out);
        if (handled) return handled<0?handled:0;
    }
    if (n>=WIDTH) {
        unsigned tiles=k/WIDTH;
        /* Reserve three fixed tiles, alignment space, and one bank or two full banks. */
        unsigned serial_bytes=(2+tiles)*TILE+2*DEEP_BYTES;
        unsigned parallel_bytes=(2+3*tiles)*TILE+DEEP_BYTES;
        qx_compact_workers *workers=NULL;
        if (n>=2*WIDTH && parallel_bytes<=MAX_WORKSPACE &&
            (!ctx->locked || (ctx->vtcm_verified && ctx->vtcm_bytes>=parallel_bytes)))
            workers=qx_workers_for_dense(ctx);
        if (!ctx->locked) {
            unsigned serial_page=deep_page_bytes(serial_bytes);
            unsigned page=workers?deep_page_bytes(parallel_bytes):serial_page;
            rc=request_workspace(ctx,page,page);
            if (rc && !ctx->resource && page>serial_page) rc=request_workspace(ctx,serial_page,serial_page);
            if (!rc) {
                rc=lock_workspace(ctx);
                if (rc) return rc;
            } else if (ctx->resource) {
                return rc;
            }
        }
        if (ctx->vtcm_verified && ctx->vtcm_bytes>=serial_bytes) {
            if (ctx->vtcm_bytes<parallel_bytes) workers=NULL;
            dense_chain_matmul(ctx,type,m,n,k,input,encoded,out,workers);
            return 0;
        }
    }
    uint32_t prepared=0;
    return dense_matmul_panel(ctx,type,m,n,k,input,encoded,bytes,out,&prepared);
}

static unsigned dense_matmul_staged(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,unsigned panels,
                                    const uint16_t *input,const uint8_t *block,float *out) {
    const unsigned depth_tiles=k/WIDTH;
    const unsigned stripe_words=depth_tiles*(TILE/2);
    uint16_t *activations=(void *)(ctx->vtcm+3*TILE);
    uint16_t *weights=activations+panels*stripe_words;
    for (unsigned p=0;p<panels;++p) {
        unsigned first=p*WIDTH;
        qx_activation_panel panel={input+first*k,span(m-first),k,1};
        pack_activation_tiles(ctx,activations+p*stripe_words,&panel,depth_tiles);
    }

    unsigned width=qx_dense_block_width(type),block_bytes=qx_dense_block_bytes(type);
    unsigned tiles=0;
    for (unsigned row=0;row<n;row+=WIDTH) {
        unsigned lanes=span(n-row);
        uint16_t *weight=weights;
        for (unsigned depth=0;depth<k;depth+=width,block+=lanes*block_bytes) {
            for (unsigned g=0;g<width/WIDTH;++g,weight+=TILE/2) {
                qx_dsp_dense_tile(type,block,lanes,g,weight);
                ++tiles;
            }
        }
        /* HMX has one accumulator. Complete each panel before clearing it for the next. */
        for (unsigned p=0;p<panels;++p) {
            Q6_mxclracc_hf();
            const uint16_t *act=activations+p*stripe_words;
            for (unsigned t=0;t<depth_tiles;++t)
                hmx_mac(act+t*(TILE/2),weights+t*(TILE/2));
            ctx->tiles+=depth_tiles;
            direct_store(ctx,span(m-p*WIDTH),lanes,out+p*WIDTH*n+row,n);
        }
    }
    return tiles;
}

static int dense_workspace(qx_dsp_context *ctx,unsigned k,unsigned panels,int *enabled) {
    unsigned depth_tiles=k/WIDTH,staged_bytes=(3+(1+panels)*depth_tiles)*TILE;
    int rc=acquire(ctx,depth_tiles,(staged_bytes+4095u)&~4095u);
    *enabled=!rc && ctx->vtcm_bytes>=staged_bytes;
    return rc;
}

int qx_dsp_dense64_workspace(qx_dsp_context *ctx,unsigned k,int *enabled) {
    return dense_workspace(ctx,k,2,enabled);
}

static int dense_matmul_batch(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                              const uint16_t *input,const void *encoded,size_t bytes,float *out,int stage_weights,uint32_t *prepared) {
    *prepared=0;
    unsigned panels=1+(m-1)/WIDTH;
    if (stage_weights && panels>1) {
        int enabled;
        int rc=dense_workspace(ctx,k,panels,&enabled);
        if (rc) return rc;
        if (enabled) {
            *prepared=dense_matmul_staged(ctx,type,m,n,k,panels,input,encoded,out);
            return 0;
        }
    }
    for (unsigned first=0;first<m;first+=WIDTH) {
        int rc=dense_matmul_panel(ctx,type,span(m-first),n,k,input+first*k,encoded,bytes,out+first*n,prepared);
        if (rc) return rc;
    }
    return 0;
}

int qx_dsp_dense_matmul64(qx_dsp_context *ctx,unsigned version,unsigned type,unsigned m,unsigned n,unsigned k,
                          const uint16_t *input,const void *encoded,size_t bytes,float *out,
                          int stage_weights,uint32_t *prepared) {
    if (!ctx || !input || !encoded || !out || !prepared || !m || m>2*WIDTH || !bytes ||
        bytes!=qx_dense_bytes(version,type,n,k)) return AEE_EBADPARM;
    if (stage_weights && type==8 && m>qx_int_limit(ctx)) {
        int handled=qx_dsp_tiled_prefill(ctx,QX_TYPE_Q8_0_TILED,m,n,k,input,encoded,out);
        if (handled) {
            *prepared=handled>0 ? ((n+WIDTH-1)/WIDTH)*(k/WIDTH) : 0;
            return handled<0?handled:0;
        }
    }
    return dense_matmul_batch(ctx,type,m,n,k,input,encoded,bytes,out,stage_weights,prepared);
}

#ifdef QX_BUILD_BENCH
int qx_dsp_dense_matmul128(qx_dsp_context *ctx,unsigned version,unsigned type,unsigned m,unsigned n,unsigned k,
                           const uint16_t *input,const void *encoded,size_t bytes,float *out,
                           int stage_weights,uint32_t *prepared) {
    if (!ctx || !input || !encoded || !out || !prepared || m<=2*WIDTH || m>4*WIDTH || !bytes ||
        bytes!=qx_dense_bytes(version,type,n,k)) return AEE_EBADPARM;
    return dense_matmul_batch(ctx,type,m,n,k,input,encoded,bytes,out,stage_weights,prepared);
}
#endif

/* The first row with the largest logit, as a scalar scan with a strict greater test gives.
   Returns -1 for a non-finite logit. rows is a multiple of 32 and logits is 128-byte aligned. */
static int pick_window(const float *logits,unsigned rows,unsigned first,qx_q5_head_pick *pick) {
    const HVX_Vector exponent=Q6_V_vsplat_R(0x7f800000);
    HVX_Vector top=Q6_V_vsplat_R(0xff800000),bad=Q6_V_vzero();
    for (unsigned r=0;r<rows;r+=WIDTH) {
        HVX_Vector v=*(const HVX_Vector *)(logits+r);
        bad=Q6_V_vor_VV(bad,Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v,exponent),exponent),-1));
        top=Q6_Vsf_vmax_VsfVsf(top,v);
    }
    for (unsigned step=64;step>=4;step/=2) {
        bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,step));
        top=Q6_Vsf_vmax_VsfVsf(top,Q6_V_vror_VR(top,step));
    }
    if (Q6_R_vextract_VR(bad,0)) return -1;
    int32_t bits=Q6_R_vextract_VR(top,0);
    float best;
    memcpy(&best,&bits,sizeof(best));
    unsigned r=0;
    while (r+1<rows && logits[r]!=best) ++r;
    *pick=(qx_q5_head_pick){logits[r],first+r};
    return 0;
}

int qx_dsp_q5_head_matmul(qx_dsp_context *ctx, const qx_q5_head_window *window,
                          unsigned m, const uint16_t *input, const void *encoded,
                          size_t encoded_bytes, float *logits, size_t logit_count,
                          qx_activation_panel *panel,qx_q5_head_pick *pick) {
    size_t bytes = qx_dsp_q5_bytes(window);
    if (!ctx || !input || !encoded || !m || m>WIDTH || !bytes || encoded_bytes!=bytes ||
        (window->version==QX_DSP_Q5_RUN && (pick || m>qx_int_limit(ctx))) ||
        (pick ? m!=1 || logits || logit_count : !logits || logit_count<(size_t)m*window->rows)) return AEE_EBADPARM;

    /* Groups of up to QX_INT_MAX_ROWS rows take the integer HVX path. Its logits are not bit-equal to the HMX path.
       The row cache shares quantized inputs across consecutive windows of the same head. */
    uint64_t start=qx_dsp_ticks();
    int ready=0;
    int integer=m<=qx_int_limit(ctx) && !(window->rows%WIDTH);
    float *scratch=integer && pick && !ctx->head_logits?memalign(128,QX_Q5_HEAD_WINDOW*sizeof(float)):NULL;
    float *window_logits=integer && pick?(ctx->head_logits?ctx->head_logits:scratch):logits;
    qx_int_row *rows=integer && window_logits?qx_rows_acquire(ctx->row_cache,QX_ROWS_INT,m,QX_Q5_HEAD_K,input,
                                                              m*sizeof(qx_int_row),&ready):NULL;
    if (integer && !rows && ctx->counters) ++ctx->counters->int_alloc_fallbacks;
    int prepared=rows && (ready || !qx_dsp_prepare_int_rows(ctx,input,m,QX_Q5_HEAD_K,rows));
    int rc=0;
    if (prepared) {
        int_panels job={13,window->rows,QX_Q5_HEAD_K,encoded,WIDTH*QX_Q5_HEAD_ROW_BYTES,rows,m,
                        window_logits,window->rows,.dma=NULL,.unit_rows=WIDTH,.kernel=int_panels_matmul,
                        .kind=QX_KERNEL_HEAD};
        rc=run_int_panels(ctx,&job,NULL);
    }
    if (prepared && pick && !rc) rc=pick_window(window_logits,window->rows,window->first_row,pick);
    if (rows) qx_rows_release(ctx->row_cache,rows,prepared);
    free(scratch);
    /* A non-finite input row or a failed allocation uses the HMX path for all rows. */
    if (prepared) {
        qx_dsp_count_total(ctx,QX_KERNEL_HEAD,start);
        return rc;
    }
    qx_activation_panel local={0};
    if (!panel) panel=&local;
    if (!panel->input) {
        int rc=qx_dsp_prepare_panel(ctx,m,QX_Q5_HEAD_K,input,panel);
        if (rc) return rc;
    }
    HVX_Vector *weight = (HVX_Vector *)(ctx->vtcm+TILE);
    const uint8_t *tile = encoded;
    qx_q5_head_pick winner={-INFINITY,0};
    for (unsigned row = 0; row < window->rows; row += WIDTH) {
        Q6_mxclracc_hf();
        for (unsigned block = 0; block < QX_Q5_HEAD_K / 256; ++block) {
            q5_tile_params params;
            q5_load_params(tile, &params);
            /* The result tile is free until the final accumulator store. */
            HVX_Vector *next=(HVX_Vector *)ctx->vtcm;
            for (unsigned group=0;group<8;group+=2) {
                q5_direct_pair(tile,&params,group,weight,next);
                direct_mac(ctx,panel,block*256+group*WIDTH,(const uint16_t *)weight);
                direct_mac(ctx,panel,block*256+(group+1)*WIDTH,(const uint16_t *)next);
            }
            tile += WIDTH * QX_Q5_HEAD_BLOCK_BYTES;
        }
        if (pick) {
            int rc=q5_head_reduce_tile(store_hmx_result(ctx),window->first_row+row,&winner);
            if (rc) return rc;
        } else direct_store(ctx,m,WIDTH,logits+row,window->rows);
    }
    if (pick) *pick=winner;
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

/* The integer dots load scalar activation words repeatedly. Keep these
   in cacheable memory, leaving the vector weight reads in VTCM. Single
   experts and the verification pipeline never run at the same time. */
typedef struct expert_activations {
    qx_int_row gather[QX_EXPERT_INPUTS];
    qx_int_row middle[2][QX_EXPERT_INPUTS];
} expert_activations;
static expert_activations *expert_rows(qx_dsp_context *ctx) {
    qx_row_cache *cache=ctx->row_cache;
    if (!cache) return NULL;
    if (!cache->expert) cache->expert=memalign(128,sizeof(*cache->expert));
    return cache->expert;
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
    void *scratch=NULL,*heap=NULL,*down_rows=NULL;
    int rc=0;
    int compact_shape=types && h==2048 && f==512 && m<=WIDTH;
    /* Gate and up of this shape no longer use the FP16 pair path: qx_dsp_compact_panel_matmul takes
       one to three IQ2_XXS or IQ2_S rows on the integer path. The VTCM banks still serve the down projection. */
    int pair_shape=compact_shape && (m==1 || m==3) && types[0]==16 && types[1]==16 && types[2]==21;
    int tiled_int=compact_shape && m<=qx_int_limit(ctx) && qx_k_tile_base(types[0]) && qx_k_tile_base(types[2]);
    int use_pipeline=ctx->expert_pipeline_mode==QX_EXPERT_FORCE ||
                     (ctx->expert_pipeline_mode==QX_EXPERT_AUTO && (m==1 || pair_shape || tiled_int));
    if (use_pipeline && compact_shape) {
        unsigned panel_bytes=(3+h/WIDTH)*TILE;
        rc=acquire(ctx,h/WIDTH,HMX_WORKSPACE);
        if (rc) return rc;
        if (panel_bytes+scratch_bytes<=ctx->vtcm_bytes) {
            scratch=ctx->vtcm+panel_bytes;
            unsigned offset=(panel_bytes+scratch_bytes+TILE-1)&~(TILE-1);
            /* An uncached session can still use the gap below the weight ring. */
            unsigned below=ctx->vtcm_bytes<HMX_WORKSPACE?ctx->vtcm_bytes:HMX_WORKSPACE;
            if (tiled_int && offset+m*sizeof(qx_int_row)<=below) {
                expert_activations *rows=expert_rows(ctx);
                down_rows=rows?(void *)rows->middle[0]:ctx->vtcm+offset;
            } else if (offset+2*QX_WORKER_PANEL*h*sizeof(uint16_t)<=ctx->vtcm_bytes)
                ctx->expert_banks=(uint16_t *)(ctx->vtcm+offset);
        }
    }
    if (!scratch) {
        scratch=heap=malloc(scratch_bytes);
        if (!scratch && qx_dsp_release_optional_heap(ctx)) scratch=heap=malloc(scratch_bytes);
        if (!scratch) return AEE_ENOMEMORY;
    }
    ctx->expert_heap_peak=0;
    float *g=scratch,*u=g+count;
    uint16_t *middle=(uint16_t *)(u+count);
    /* On the integer path, gate and up of one type take one call over their contiguous rows, which quantizes
       the input once. Row j of its output holds the gate values, then the up values, in g and u. */
    unsigned stride=types?qx_dsp_row_bytes(types[0],h):0;
    int fused=0;
    ctx->stream_expert=1;
    if (!rc && types && types[0]==types[1] && stride && (const uint8_t *)up==(const uint8_t *)gate+(size_t)f*stride) {
        if (ctx->expert_gate_rows && tiled_int && types[0]==QX_TYPE_Q2_K_TILED) {
            uint64_t start=qx_dsp_ticks();
            rc=qx_dsp_int_tiles(ctx,types[0],2*f,h,(const uint8_t *)gate,stride,ctx->expert_gate_rows,m,g);
            qx_dsp_count_total(ctx,QX_KERNEL_EXPERT,start);
            fused=1;
        } else fused=qx_dsp_int_matmul(ctx,types[0],m,2*f,h,x,(const uint8_t *)gate,stride,g,&rc,NULL);
    }
    /* Only the integer path reads tiled weights. The caller converts them back to GGUF rows for the other paths. */
    int tiled=types && qx_k_tile_base(types[0]);
    if (!rc && !fused && tiled) rc=QX_TILE_FALLBACK;
    if (!rc && !fused && types) {
        qx_activation_panel activations;
        if (!qx_dsp_row_bytes(types[0],h)) rc=AEE_EBADPARM;
        else rc=qx_dsp_prepare_panel(ctx,m,h,x,&activations);
        if (!rc) rc=qx_dsp_compact_panel_matmul(ctx,&activations,types[0],f,gate,g);
        if (!rc) rc=qx_dsp_compact_panel_matmul(ctx,&activations,types[1],f,up,u);
    } else if (!rc && !types) {
        rc=qx_dsp_matmul(ctx,m,f,h,x,gate,g);
        if (!rc) rc=qx_dsp_matmul(ctx,m,f,h,x,up,u);
    }
    if (!rc) {
        /* A fused row holds its gate values, then its up values. */
        for (unsigned r=0; r<m; ++r) {
            const float *gate_row=fused ? g+(size_t)r*2*f : g+(size_t)r*f;
            qx_swiglu_half(gate_row,fused ? gate_row+f : u+(size_t)r*f,f,middle+(size_t)r*f);
        }
        if (tiled) {
            if (!qx_dsp_int_matmul(ctx,types[2],m,h,f,middle,(const uint8_t *)down,qx_dsp_row_bytes(types[2],f),y,&rc,down_rows))
                rc=QX_TILE_FALLBACK;
        } else rc=types ? qx_dsp_compact_matmul(ctx,types[2],m,h,f,middle,down,y) : qx_dsp_matmul(ctx,m,h,f,middle,down,y);
    }
    if (heap) ctx->expert_heap_peak+=scratch_bytes;
    ctx->stream_expert=0;
    ctx->expert_banks=NULL;
    free(heap);
    return rc;
}

int qx_dsp_expert(qx_dsp_context *ctx, uint32_t m, uint32_t h, uint32_t f,
                  const uint16_t *x, const uint16_t *gate, const uint16_t *up,
                  const uint16_t *down, float *y) {
    return expert_impl(ctx,m,h,f,x,gate,up,down,y,0);
}

/* Pack v3 stores routed Q2_K and Q4_K as tiles. Returns 1 for a tiled expert and writes the GGUF types to base. */
static int tiled_expert_types(const uint32_t types[3],uint32_t base[3]) {
    for (unsigned i=0;i<3;++i) base[i]=qx_k_tile_base(types[i]) ? qx_k_tile_base(types[i]) : types[i];
    return qx_k_tile_base(types[0]) || qx_k_tile_base(types[1]) || qx_k_tile_base(types[2]);
}

/* The GGUF rows of a tiled expert in a new heap buffer. The staged paths read it by DMA, so it is published.
   shortcut: a call that the integer path declines converts the whole expert again, cache it if prefill shows it. */
static int untiled_expert(const uint8_t *weights,const uint32_t types[3],uint8_t **out) {
    static const unsigned rows[3]={512,512,2048},cols[3]={2048,2048,512};
    size_t bytes[3],total=0;
    for (unsigned i=0;i<3;++i) total+=bytes[i]=(size_t)rows[i]*qx_dsp_row_bytes(types[i],cols[i]);
    uint8_t *gguf=malloc(total);
    if (!gguf) return AEE_ENOMEMORY;
    for (size_t i=0,at=0;i<3;at+=bytes[i++]) {
        if (qx_k_tile_base(types[i]))
            qx_k_tile_rows(qx_k_tile_base(types[i]),rows[i],cols[i],(uint8_t *)weights+at,gguf+at,0);
        else memcpy(gguf+at,weights+at,bytes[i]);
    }
    int rc=qx_dma_publish(gguf,total);
    if (rc) free(gguf);
    else *out=gguf;
    return rc;
}
/* shortcut: an undrained transfer can still read the buffer, so it leaks; the session refuses later commands until teardown. */
static void free_untiled(const qx_dsp_context *ctx,uint8_t *gguf) {
    if (!dma_busy(ctx)) free(gguf);
}

int qx_dsp_compact_expert(qx_dsp_context *ctx,unsigned m,const uint16_t *x,
                          const uint8_t *weights,const uint32_t types[3],float *y) {
    uint32_t base[3];
    if (types && tiled_expert_types(types,base)) {
        int handled=tiled_prefill_expert(ctx,m,x,weights,types,y);
        if (handled) return handled<0?handled:0;
        int rc=m<=qx_int_limit(ctx) ? expert_impl(ctx,m,2048,512,x,(const uint16_t *)weights,
                   (const uint16_t *)(weights+512*qx_dsp_row_bytes(types[0],2048)),
                   (const uint16_t *)(weights+512*(qx_dsp_row_bytes(types[0],2048)+qx_dsp_row_bytes(types[1],2048))),
                   y,types) : QX_TILE_FALLBACK;
        if (rc!=QX_TILE_FALLBACK) return rc;
        uint8_t *gguf=NULL;
        rc=untiled_expert(weights,types,&gguf);
        if (!rc) rc=qx_dsp_compact_expert(ctx,m,x,gguf,base,y);
        free_untiled(ctx,gguf);
        return rc;
    }
    size_t gate_bytes=512*qx_dsp_row_bytes(types[0],2048);
    size_t up_bytes=512*qx_dsp_row_bytes(types[1],2048);
    return expert_impl(ctx,m,2048,512,x,(const uint16_t *)weights,
                       (const uint16_t *)(weights+gate_bytes),
                       (const uint16_t *)(weights+gate_bytes+up_bytes),y,types);
}

static int wait_record(qx_dsp_context *ctx,qx_dma *dma) {
    uint64_t start=qx_dsp_ticks();
    QX_PROFILE_START(ctx,wait);
    int rc=qx_dma_wait(dma,QX_INT_DMA_TIMEOUT_US);
    if (rc && dma->active) qx_dma_wait(dma,QX_INT_DMA_TIMEOUT_US);
    QX_PROFILE_END(ctx,wait,QX_DSP_DMA_WAIT);
    if (ctx->counters)
        ctx->counters->kernel[QX_KERNEL_EXPERT].dma_wait_us+=qx_dsp_ticks()-start;
    return rc;
}

#include "expert_union.inc"

/* One descriptor serves the group. While the workers read one record
   the owner thread has already submitted the next into the other slot.
   Keep both slots out of all scratch and panel DMA allocations, including
   any fallback if a row cannot be quantized. No transfer crosses a yield. */
int qx_dsp_record_stream(qx_dsp_context *ctx,const uint64_t *sources,unsigned n,unsigned bytes,unsigned prefill_rows,
                         qx_record_consumer consume,void *owner,int *handled) {
    *handled=0;
    unsigned grant=ctx->vtcm_bytes;
    qx_dma *dma=ctx->expert_dma,*stream=ctx->stream_dma;
    /* A lone prefill record still spans several panels and a possible
       integer tail. Keep it resident until the consumer finishes them. */
    unsigned slots=n==1?1:2;
    if (!n || (n==1 && !prefill_rows) || !bytes || (bytes&127) || !ctx->locked || !dma || !ctx->stream_dma ||
        grant<=MAX_WORKSPACE || bytes>(grant-MAX_WORKSPACE)/slots || dma_busy(ctx) || qx_dma_open(dma)) return 0;
    /* Two complete 128-row experts already amortize the 65,536-entry
       table. Compute it once while the first compressed record is in flight. */
    HVX_Vector *table=prefill_rows>=256?
        activation_region(ctx,ctx->vtcm+MAX_WORKSPACE+slots*bytes,PREFILL_STRIPES):NULL;
    unsigned top=table?(unsigned)((uint8_t *)(table-GATE_SCRATCH_VECTORS*QX_WORKER_MAX)-ctx->vtcm):grant;
    unsigned off=(top-slots*bytes)&~127u;
    *handled=1;
    int rc=qx_dma_start64(dma,sources[0],ctx->vtcm,grant,off,bytes);
    if (rc) return rc;
    if (table) qx_workers_run(ctx,build_expert_silu,table);
    ctx->expert_silu=table;
    ctx->vtcm_bytes=off;
    ctx->expert_dma=ctx->stream_dma=NULL;
    ctx->staged_expert=1;
    for (unsigned i=0;i<n;++i) {
        if ((rc=wait_record(ctx,dma))) break;
        if (i+1<n) {
            rc=qx_dma_start64(dma,sources[i+1],ctx->vtcm,grant,off+((i+1)&1)*bytes,bytes);
            if (rc) break;
        }
        rc=consume(owner,i,ctx->vtcm+off+(i&1)*bytes);
        if (rc) {
            if (dma->active) wait_record(ctx,dma);
            break;
        }
    }
    ctx->staged_expert=0;
    ctx->expert_silu=NULL;
    ctx->expert_dma=dma;
    ctx->stream_dma=stream;
    ctx->vtcm_bytes=grant;
    return rc;
}

/* Move an extended record to the heap through the VTCM ring, one DMA transfer at a time. */
static int extended_copy(qx_dsp_context *ctx,uint64_t source,uint8_t *dst,uint32_t bytes) {
    int rc=acquire(ctx,4,0);
    if (rc) return rc;
    if (!ctx->locked || !ctx->expert_dma || qx_dma_open(ctx->expert_dma)) return AEE_EUNSUPPORTED;
    /* A yield can reacquire a smaller grant. The panel is no longer
       live here. Keep its identity bias intact even on a four-tile grant. */
    unsigned start=ctx->vtcm_bytes>HMX_WORKSPACE?HMX_WORKSPACE:3*TILE;
    if (ctx->vtcm_bytes<=start) return AEE_EUNSUPPORTED;
    uint8_t *ring=ctx->vtcm+start;
    size_t ring_bytes=ctx->vtcm_bytes-start,chunk=ring_bytes<(1u<<20)?ring_bytes&~(size_t)127:1u<<20;
    for (uint32_t at=0,n;at<bytes;at+=n) {
        n=bytes-at<chunk?bytes-at:(uint32_t)chunk;
        rc=qx_dma_start64(ctx->expert_dma,source+at,ring,ring_bytes,0,n);
        if (!rc) rc=qx_dma_wait(ctx->expert_dma,100000);
        if (rc) return rc;
        memcpy(dst+at,ring,n);
    }
    return 0;
}

int qx_dsp_extended_expert(qx_dsp_context *ctx,unsigned m,const uint16_t *x,uint64_t source,uint32_t bytes,
                           const uint32_t types[3],float *y) {
    uint32_t base[3];
    if (!ctx || !m || !x || !source || (source&127) || !bytes || (bytes&127) || !types || !y) return AEE_EBADPARM;
    if (m>QX_PREFILL_MAX_ROWS) return AEE_EBADPARM;
    size_t expected=512*(qx_dsp_row_bytes(types[0],2048)+qx_dsp_row_bytes(types[1],2048))+
                    2048*qx_dsp_row_bytes(types[2],512);
    if (bytes!=expected) return AEE_EBADPARM;
    if (m>qx_int_limit(ctx) && types[0]==types[1] && qx_k_tile_base(types[0]) && qx_k_tile_base(types[2])) {
        /* The compressed record occupies the end of this grant. The FP16
           banks below it remain disjoint across worker and matrix jobs. */
        int rc=acquire(ctx,64,HMX_WORKSPACE);
        if (rc) return rc;
        unsigned grant=ctx->vtcm_bytes;
        unsigned need=DEEP_BYTES+((m+WIDTH-1)/WIDTH+2)*WIDTH*2048*2;
        if (grant>=need+bytes && ctx->expert_dma && !qx_dma_open(ctx->expert_dma)) {
            unsigned off=(grant-bytes)&~127u;
            rc=qx_dma_start64(ctx->expert_dma,source,ctx->vtcm,grant,off,bytes);
            if (!rc) rc=qx_dma_wait(ctx->expert_dma,100000);
            if (rc) return rc;
            ctx->vtcm_bytes=off;
            int handled=tiled_prefill_expert(ctx,m,x,ctx->vtcm+off,types,y);
            ctx->vtcm_bytes=grant;
            if (handled) return handled<0?handled:0;
        }
    }
    if (m<=qx_int_limit(ctx) && tiled_expert_types(types,base)) {
        size_t gate=512*qx_dsp_row_bytes(types[0],2048),up=512*qx_dsp_row_bytes(types[1],2048);
        const uint8_t *w=QX_EXTENDED_BASE;
        ctx->extended=source;
        int rc=expert_impl(ctx,m,2048,512,x,(const uint16_t *)w,(const uint16_t *)(w+gate),
                           (const uint16_t *)(w+gate+up),y,types);
        ctx->extended=0;
        if (rc!=QX_TILE_FALLBACK) return rc;
    }
    /* The pointer path makes the same decisions as for a record in DDR, so the output is the same. */
    uint8_t *heap=memalign(128,bytes);
    if (!heap && qx_dsp_release_optional_heap(ctx)) heap=memalign(128,bytes);
    if (!heap) return AEE_ENOMEMORY;
    int rc=extended_copy(ctx,source,heap,bytes);
    if (!rc && m>WIDTH) {
        uint32_t tiles;
        rc=qx_dsp_slab_expert(ctx,m,0,x,heap,types,y,NULL,&tiles);
    } else if (!rc) rc=qx_dsp_compact_expert(ctx,m,x,heap,types,y);
    free(heap);
    return rc;
}

int qx_dsp_staged_expert(qx_dsp_context *ctx,unsigned m,const uint16_t *x,
                         const uint8_t *weights,const uint32_t types[3],float *y,qx_expert_dma_counts *counts) {
    enum { H=2048, F=512 };
    if (!ctx || !m || m>WIDTH || !x || !weights || !types || !y) return AEE_EBADPARM;
    unsigned gate=qx_dsp_row_bytes(types[0],H),up=qx_dsp_row_bytes(types[1],H);
    if (!gate || !up || !qx_dsp_row_bytes(types[2],F)) return AEE_EBADPARM;

    int rc=acquire(ctx,H/WIDTH,HMX_WORKSPACE);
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

static int slab_expert_panel(qx_dsp_context *ctx,unsigned m,int shared,const uint16_t *x,
                             const uint8_t *weights,const uint32_t types[3],float *y,qx_expert_dma_counts *counts) {
    if (!ctx || !m || m>WIDTH || !x || !weights || !types || !y) return AEE_EBADPARM;
    int packed=shared ? m==WIDTH && types[0]==8 && types[1]==8 && types[2]==8 :
                        m>=4 && m<WIDTH && qx_dsp_routed_tile_types(types);
    int previous=ctx->expert_pipeline_mode;
    if (packed) ctx->expert_pipeline_mode=QX_EXPERT_FORCE;
    int rc=counts ? qx_dsp_staged_expert(ctx,m,x,weights,types,y,counts) :
                    qx_dsp_compact_expert(ctx,m,x,weights,types,y);
    ctx->expert_pipeline_mode=previous;
    return rc;
}

enum { WIDE_H=2048, WIDE_F=512 };

typedef struct {
    const uint8_t *weights;
    unsigned type,stride;
} wide_projection;

typedef struct {
    qx_activation_panel panels[2];
    uint16_t *activations[2],*middle;
    __fp16 *gate;
    float *output;
} wide_expert_scratch;

static void pack_wide_activations(qx_dsp_context *ctx,wide_expert_scratch *scratch,
                                  unsigned m,unsigned k,const uint16_t *input) {
    for (unsigned p=0;p<2;++p) {
        unsigned first=p*WIDTH;
        scratch->panels[p]=(qx_activation_panel){input+first*k,span(m-first),k,1};
        pack_activation_tiles(ctx,scratch->activations[p],&scratch->panels[p],k/WIDTH);
    }
}

static void consume_wide_expert_bank(qx_dsp_context *ctx,const wide_expert_scratch *scratch,
                                     unsigned index,int gate_up) {
    const uint16_t *bank=qx_expert_bank(ctx,scratch->panels[0].k,index%2);
    unsigned col=(gate_up?index/2:index)*QX_WORKER_PANEL;
    for (unsigned p=0;p<2;++p) {
        unsigned first=p*WIDTH;
        const qx_activation_panel *panel=&scratch->panels[p];
        if (gate_up) {
            uint16_t *middle=index%2?scratch->middle+first*WIDE_F+col:NULL;
            consume_expert_pair(ctx,panel,scratch->activations[p],bank,
                                scratch->gate+first*QX_WORKER_PANEL,middle,WIDE_F);
        } else {
            consume_expert_tiles(ctx,panel,scratch->activations[p],QX_WORKER_PANEL,bank,
                                 scratch->output+first*WIDE_H+col,WIDE_H);
        }
    }
}

static void wide_expert_phase(qx_dsp_context *ctx,qx_compact_workers *workers,const wide_expert_scratch *scratch,
                              const wide_projection *projections,int gate_up,uint32_t *prepared) {
    unsigned k=scratch->panels[0].k;
    unsigned stripes=(gate_up?2*WIDE_F:WIDE_H)/QX_WORKER_PANEL;
    for (unsigned i=0;i<stripes;++i) {
        const wide_projection *p=&projections[gate_up?i%2:0];
        unsigned col=(gate_up?i/2:i)*QX_WORKER_PANEL;
        qx_workers_submit(workers,qx_compact_decode_rows,p->type,p->weights+col*p->stride,
                          QX_WORKER_PANEL,k,p->stride,i%2,qx_expert_bank(ctx,k,i%2));
        /* Workers write the next bank while both activation panels use the previous bank. */
        if (i) consume_wide_expert_bank(ctx,scratch,i-1,gate_up);
        QX_PROFILE_START(ctx,wait);
        qx_workers_finish(workers);
        QX_PROFILE_END(ctx,wait,QX_DSP_WORKER_WAIT);
        *prepared+=(QX_WORKER_PANEL/WIDTH)*(k/WIDTH);
    }
    consume_wide_expert_bank(ctx,scratch,stripes-1,gate_up);
}

static int wide_expert(qx_dsp_context *ctx,unsigned m,int shared,const uint16_t *x,const uint8_t *weights,
                       const uint32_t types[3],float *y,int stage_weights,uint32_t *prepared,qx_expert_dma_counts *counts) {
    if (!ctx || m<=WIDTH || m>2*WIDTH || !x || !weights || !types || !y || !prepared) return AEE_EBADPARM;
    *prepared=0;
    if (counts) *counts=(qx_expert_dma_counts){0};
    unsigned gate=qx_dsp_row_bytes(types[0],WIDE_H),up=qx_dsp_row_bytes(types[1],WIDE_H);
    unsigned down=qx_dsp_row_bytes(types[2],WIDE_F);
    if (!gate || !up || !down) return AEE_EBADPARM;

    if (stage_weights) {
        const unsigned page_words=WIDE_H*WIDTH,bank_words=QX_WORKER_PANEL*WIDE_H;
        const unsigned bytes=3*TILE+sizeof(uint16_t)*(2*page_words+2*bank_words+m*(WIDE_F+QX_WORKER_PANEL));
        int rc=acquire(ctx,WIDE_H/WIDTH,(bytes+4095u)&~4095u);
        if (rc) return rc;
        if (ctx->vtcm_bytes>=bytes) {
            uint16_t *first=(void *)(ctx->vtcm+3*TILE);
            ctx->expert_banks=first+2*page_words;
            qx_compact_workers *workers=qx_workers_for_matrix(ctx,types[0],WIDTH,WIDE_F,WIDE_H);
            if (workers) {
                ctx->expert_heap_peak=0;
                uint16_t *middle=ctx->expert_banks+2*bank_words;
                wide_expert_scratch scratch={.activations={first,first+page_words},.middle=middle,
                                             .gate=(__fp16 *)(middle+m*WIDE_F),.output=y};
                wide_projection projections[]={
                    {weights,types[0],gate},
                    {weights+WIDE_F*gate,types[1],up},
                    {weights+WIDE_F*(gate+up),types[2],down}
                };
                pack_wide_activations(ctx,&scratch,m,WIDE_H,x);
                wide_expert_phase(ctx,workers,&scratch,projections,1,prepared);
                pack_wide_activations(ctx,&scratch,m,WIDE_F,middle);
                wide_expert_phase(ctx,workers,&scratch,projections+2,0,prepared);
                ctx->expert_banks=NULL;
                return 0;
            }
            ctx->expert_banks=NULL;
        }
    }
    size_t peak_heap=0;
    for (unsigned first=0;first<m;first+=WIDTH) {
        qx_expert_dma_counts panel={0};
        int rc=slab_expert_panel(ctx,span(m-first),shared,x+first*WIDE_H,weights,types,y+first*WIDE_H,counts?&panel:NULL);
        if (rc) return rc;
        if (counts) {
            counts->panels+=panel.panels;
            counts->handoffs+=panel.handoffs;
        }
        if (ctx->expert_heap_peak>peak_heap) peak_heap=ctx->expert_heap_peak;
    }
    ctx->expert_heap_peak=peak_heap;
    return 0;
}

int qx_dsp_slab_expert(qx_dsp_context *ctx,unsigned m,int shared,const uint16_t *x,
                       const uint8_t *weights,const uint32_t types[3],float *y,qx_expert_dma_counts *counts,
                       uint32_t *wide_tiles) {
    uint32_t base[3];
    if (types && tiled_expert_types(types,base)) {
        if (!wide_tiles) return AEE_EBADPARM;
        int handled=tiled_prefill_expert(ctx,m,x,weights,types,y);
        if (handled) {
            *wide_tiles=handled>0 && m>WIDTH ? (3*2048*512)/(WIDTH*WIDTH) : 0;
            if (counts) *counts=(qx_expert_dma_counts){0};
            return handled<0?handled:0;
        }
        /* A smaller VTCM grant or a failed middle allocation may have
           declined the wide batch. Retain the two-panel fallback and keep
           any active DMA source alive on errors. */
        if (m>2*WIDTH) {
            if (m>QX_PREFILL_MAX_ROWS || !ctx || !x || !weights || !y) return AEE_EBADPARM;
            *wide_tiles=0;
            if (counts) *counts=(qx_expert_dma_counts){0};
            for (unsigned first=0;first<m;first+=2*WIDTH) {
                unsigned n=m-first<2*WIDTH ? m-first : 2*WIDTH;
                qx_expert_dma_counts part={0};
                uint32_t tiles;
                int rc=qx_dsp_slab_expert(ctx,n,shared,x+first*WIDE_H,weights,types,y+first*WIDE_H,
                                          counts?&part:NULL,&tiles);
                if (rc) return rc;
                *wide_tiles+=tiles;
                if (counts) { counts->panels+=part.panels; counts->handoffs+=part.handoffs; }
            }
            return 0;
        }
        if (m<=qx_int_limit(ctx)) {
            *wide_tiles=0;
            if (counts) *counts=(qx_expert_dma_counts){0};
            return qx_dsp_compact_expert(ctx,m,x,weights,types,y);
        }
        uint8_t *gguf=NULL;
        int rc=untiled_expert(weights,types,&gguf);
        if (!rc) rc=qx_dsp_slab_expert(ctx,m,shared,x,gguf,base,y,counts,wide_tiles);
        free_untiled(ctx,gguf);
        return rc;
    }
    if (m>WIDTH) return wide_expert(ctx,m,shared,x,weights,types,y,1,wide_tiles,counts);
    if (!wide_tiles) return AEE_EBADPARM;
    *wide_tiles=0;
    return slab_expert_panel(ctx,m,shared,x,weights,types,y,counts);
}

#ifdef QX_BUILD_BENCH
int qx_dsp_wide_expert(qx_dsp_context *ctx,unsigned m,int shared,const uint16_t *x,const uint8_t *weights,
                       const uint32_t types[3],float *y,int stage_weights,uint32_t *prepared) {
    return wide_expert(ctx,m,shared,x,weights,types,y,stage_weights,prepared,NULL);
}
#endif
