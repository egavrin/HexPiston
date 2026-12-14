/* The input and the two weight banks occupy disjoint, deep-MAC-aligned
   regions of VTCM. The queue thread consumes one bank while the HVX workers
   prepare the other one. No worker can outlive this command. */
#include "prefill_tiles.h"

typedef struct {
    const uint8_t *src;
    uint16_t *dst;
    unsigned base,k,panels,last_lanes;
    size_t panel_bytes;
    int mix;
    HVX_Vector *build;
    unsigned block_bytes; /* DDR bytes per 256 depths. Staged experts use VTCM. */
} prefill_job;

/* Pad just one 34-byte Q8 block per channel. For the four injection
   channels GCC/Clang can implement each copy with one unaligned word. */
static void expand_short_q8(const uint8_t *src,unsigned lanes,unsigned k,uint16_t *dst) {
    uint8_t padded[34*WIDTH] __attribute__((aligned(128)))={0};
    for (unsigned t=0;t<k/WIDTH;++t) {
        if (lanes==4) {
            for (unsigned j=0;j<34;++j) memcpy(padded+j*WIDTH,src+j*4,4);
        } else {
            for (unsigned j=0;j<34;++j) memcpy(padded+j*WIDTH,src+j*lanes,lanes);
        }
        qx_prefill_q8(padded,(HVX_Vector *)(dst+t*(TILE/2)));
        src+=34*lanes;
    }
}

static void expand_prefill_bank(void *arg,unsigned index,unsigned workers) {
    const prefill_job *job=arg;
    if (job->build) qx_gate_table(job->build,index,workers,QX_GATE_MIX);
    /* Long projections fit only one to three output panels per bank.
       Split their depth as well, so a single 8192-wide panel can occupy
       all eight HVX contexts. A partial panel never shares an output tile. */
    unsigned blocks=job->k/256,tasks=job->panels*blocks;
    unsigned begin=tasks*index/workers,stop=tasks*(index+1)/workers;
    for (unsigned p=begin/blocks;begin<stop;++p) {
        unsigned first=begin-p*blocks,end=stop-p*blocks;
        if (end>blocks) end=blocks;
        begin+=end-first;
        /* Emit matching channel blocks of all four residual streams
           together, without changing the on-disk matrix. */
        unsigned block=job->mix?p/4+(p%4)*64:p;
        const uint8_t *src=job->src+block*job->panel_bytes;
        uint16_t *dst=job->dst+p*WIDTH*job->k;
        unsigned lanes=p+1==job->panels?job->last_lanes:WIDTH;
        /* Fetch just this worker's depth range. BF16 spans one slice
           of each row. Q3_K has a separate array of per-block scales. */
        if (job->base==30) {
            Q6_l2fetch_AP((void *)(src+first*512),
                          Q6_P_combine_RR(2*job->k,Q6_R_combine_RlRl((end-first)*512,lanes)));
        } else if (job->block_bytes) {
            unsigned bytes=job->base==8?34*8*lanes:job->block_bytes;
            unsigned header=job->base==11?64*blocks:0;
            Q6_l2fetch_AP((void *)(src+header+first*bytes),
                          Q6_P_combine_RR(bytes,Q6_R_combine_RlRl(bytes,end-first)));
        }
        if (lanes<WIDTH) {
            /* Both injection matrices end in four unpadded channels.
               Never read a plane or row beyond the mapped weights. */
            if (job->base==30) qx_prefill_bf16(src,job->last_lanes,job->k,(HVX_Vector *)dst,first,end);
            else expand_short_q8(src+first*8*34*job->last_lanes,job->last_lanes,
                                 (end-first)*256,dst+first*256*WIDTH);
        } else qx_prefill_blocks(job->base,src,job->k,dst,first,end);
    }
}

enum prefill_stage { PREFILL_LINEAR, PREFILL_GATE_UP, PREFILL_DOWN };
enum { EXPERT_H=2048, EXPERT_F=512, PREFILL_STRIPES=16,
       GATE_SCRATCH_VECTORS=2*PREFILL_STRIPES };
/* A naturally aligned 256 KiB subrange cannot span two pages of
   that size or larger. Separate every worker's gather destination from
   both the table and the live HMX banks or expert DMA records below. */
static HVX_Vector *activation_region(const qx_dsp_context *ctx,const uint8_t *low,unsigned stripes) {
    if (ctx->vtcm_page<QX_GATE_TABLE_BYTES || ctx->vtcm_bytes<QX_GATE_TABLE_BYTES) return NULL;
    uintptr_t end=(uintptr_t)ctx->vtcm+ctx->vtcm_bytes;
    uintptr_t at=(end-QX_GATE_TABLE_BYTES)&~(uintptr_t)(QX_GATE_TABLE_BYTES-1);
    size_t scratch=2*stripes*QX_WORKER_MAX*sizeof(HVX_Vector);
    return at>=(uintptr_t)low+scratch?(HVX_Vector *)at:NULL;
}

static void build_expert_silu(void *table,unsigned index,unsigned workers) {
    qx_gate_table(table,index,workers,QX_GATE_SILU);
}

typedef struct {
    const HVX_Vector *pairs;
    HVX_Vector *out;
    unsigned rows;
    HVX_Vector *table;
} swiglu_tiles;

/* A pair of FP16 HMX output tiles already interleaves adjacent token
   rows in the order required by the next HMX activation. Convert both
   halves to FP32 for SwiGLU, then round once back into that same order. */
static void pack_expert_middle(void *arg,unsigned index,unsigned workers) {
    const swiglu_tiles *job=arg;
    enum { COLUMNS=EXPERT_F/WIDTH, VECTORS=WIDTH/2 };
    unsigned panels=(job->rows+WIDTH-1)/WIDTH;
    for (unsigned tile=index;tile<panels*COLUMNS;tile+=workers) {
        unsigned p=tile/COLUMNS;
        const HVX_Vector *gate=job->pairs+(tile+p*COLUMNS)*VECTORS;
        HVX_Vector *out=job->out+tile*VECTORS;
        /* Skip padded row pairs at the end of the last activation tile. */
        unsigned pairs=(span(job->rows-p*WIDTH)+1)/2,i=0;
        HVX_Vector *values=NULL;
        if (job->table) {
            _Static_assert(2*VECTORS<=GATE_SCRATCH_VECTORS,"paired expert scratch");
            values=job->table-(index+1)*GATE_SCRATCH_VECTORS;
            for (unsigned j=0;j<pairs;++j) qx_gate_pair(job->table,gate[j],values+2*j);
            __asm__ volatile("" ::: "memory");
        }
        for (;i<pairs;++i) {
            HVX_Vector even,odd;
            if (values) {
                even=values[2*i];
                odd=values[2*i+1];
            } else {
                HVX_VectorPair g=Q6_Wsf_vcvt_Vhf(gate[i]);
                even=qx_silu_hvx(Q6_V_lo_W(g));
                odd=qx_silu_hvx(Q6_V_hi_W(g));
            }
            HVX_VectorPair u=Q6_Wsf_vcvt_Vhf(gate[i+COLUMNS*VECTORS]);
            HVX_Vector a=Q6_Vsf_vmpy_VsfVsf(even,Q6_V_lo_W(u));
            HVX_Vector b=Q6_Vsf_vmpy_VsfVsf(odd,Q6_V_hi_W(u));
            out[i]=Q6_Vhf_vcvt_VsfVsf(a,b);
        }
        for (;i<VECTORS;++i) out[i]=Q6_V_vzero();
    }
}

typedef struct {
    const float *const *input;
    float *const *output;
    const qx_expert_row *expert;
    const qx_hyper_row *mix;
    const float *gain;
    prefill_job *down;
    int packed;
} prefill_rows;

typedef struct {
    const float *const *input;
    HVX_Vector *tiles;
    unsigned m,k;
} prefill_gather;

/* FP16 conversion interleaves the two rows in exactly the order HMX
   consumes. Give a worker consecutive pairs so both DDR streams advance
   linearly, even for a projection split across graph panels. */
static void gather_prefill_rows(void *arg,unsigned index,unsigned workers) {
    const prefill_gather *job=arg;
    unsigned pairs=((job->m+WIDTH-1)/WIDTH)*(WIDTH/2);
    unsigned first=pairs*index/workers,end=pairs*(index+1)/workers;
    for (unsigned i=first;i<end;++i) {
        unsigned r=2*i,offset=(r/WIDTH)*(job->k/2)+i%(WIDTH/2);
        HVX_Vector *dst=job->tiles+offset;
        const float *even=r<job->m?job->input[r]:NULL;
        const float *odd=r+1<job->m?job->input[r+1]:NULL;
        if (odd && !(((uintptr_t)even|(uintptr_t)odd)&127)) {
            for (unsigned d=0;d<job->k;d+=WIDTH)
                dst[d/2]=Q6_Vhf_vcvt_VsfVsf(*(const HVX_Vector *)(even+d),*(const HVX_Vector *)(odd+d));
            continue;
        }
        for (unsigned d=0;d<job->k;d+=WIDTH) {
            HVX_Vector a=even?qx_hvx_load(even+d):Q6_V_vzero();
            HVX_Vector b=odd?qx_hvx_load(odd+d):Q6_V_vzero();
            dst[d/2]=Q6_Vhf_vcvt_VsfVsf(a,b);
        }
    }
}

typedef struct {
    const qx_expert_row *rows;
    HVX_Vector *tiles;
    unsigned m;
} expert_gather;

/* Read the routed FP16 rows once, directly into paired HMX activations.
   Keep the last row pair and every unused pair in its panel zero-padded. */
static void gather_expert_pairs(void *arg,unsigned index,unsigned workers) {
    const expert_gather *job=arg;
    unsigned pairs=((job->m+WIDTH-1)/WIDTH)*(WIDTH/2);
    unsigned first=pairs*index/workers,end=pairs*(index+1)/workers;
    for (unsigned i=first;i<end;++i) {
        unsigned r=2*i;
        HVX_Vector *dst=job->tiles+(r/WIDTH)*(EXPERT_H/2)+i%(WIDTH/2);
        const uint16_t *even=r<job->m?job->rows[r].input:NULL;
        const uint16_t *odd=r+1<job->m?job->rows[r+1].input:NULL;
        if (odd && !(((uintptr_t)even|(uintptr_t)odd)&127)) {
            for (unsigned d=0;d<EXPERT_H;d+=64) {
                HVX_VectorPair paired=Q6_W_vshuff_VVR(*(const HVX_Vector *)(odd+d),
                                                       *(const HVX_Vector *)(even+d),-2);
                dst[d/2]=Q6_V_lo_W(paired);
                dst[d/2+WIDTH/2]=Q6_V_hi_W(paired);
            }
            continue;
        }
        for (unsigned d=0;d<EXPERT_H;d+=64) {
            HVX_Vector a=even?qx_hvx_load(even+d):Q6_V_vzero();
            HVX_Vector b=odd?qx_hvx_load(odd+d):Q6_V_vzero();
            HVX_VectorPair paired=Q6_W_vshuff_VVR(b,a,-2);
            dst[d/2]=Q6_V_lo_W(paired);
            dst[d/2+WIDTH/2]=Q6_V_hi_W(paired);
        }
    }
}

static void scatter_prefill_rows(qx_dsp_context *ctx,unsigned m,unsigned n,float *const *output,unsigned col) {
    const __fp16 *tile=store_hmx_result(ctx);
    QX_PROFILE_START(ctx,output_start);
    if (n==WIDTH) {
        const HVX_Vector *v=(const HVX_Vector *)tile;
        for (unsigned i=0;i<m;i+=2) {
            HVX_VectorPair pair=Q6_Wsf_vcvt_Vhf(v[i/2]);
            qx_hvx_store(output[i]+col,Q6_V_lo_W(pair));
            if (i+1<m) qx_hvx_store(output[i+1]+col,Q6_V_hi_W(pair));
        }
    } else {
        for (unsigned i=0;i<m;++i)
            for (unsigned j=0;j<n;++j) output[i][col+j]=(float)tile[packed(i,j)];
    }
    QX_PROFILE_END(ctx,output_start,QX_DSP_PROJECTION_IO);
}

/* Each output bank is indexed by 32-column tile, then by row pair.
   A worker owns contiguous row pairs and advances linearly through the
   destination, including when the graph supplies separate FP32 rows. */
typedef struct {
    const HVX_Vector *tiles;
    float *out;
    float *const *rows;
    unsigned m,n,col,columns,pitch;
    const qx_expert_row *expert;
    const qx_hyper_row *mix;
    const float *gain;
    HVX_Vector *table;
} prefill_output;
typedef struct {
    prefill_job *expand;
    expert_gather *gather;
    prefill_gather *input;
    prefill_output previous;
} prefill_work;

/* Preserve the two separately rounded FP32 operations of hyper_inject.
   A worker finishes the previous expert before the next ID can contribute. */
static inline void add_expert_tile(float *dst,HVX_Vector scale,HVX_Vector value) {
    qx_hvx_store(dst,Q6_Vsf_vadd_VsfVsf(qx_hvx_load(dst),Q6_Vsf_vmpy_VsfVsf(scale,value)));
}

/* The normalized value of a residual channel. pack_hyper rounds the same
   two products. A NULL gain marks rows that already hold the norm. */
static inline HVX_Vector mix_norm(const prefill_output *o,const float *row,HVX_Vector scale,unsigned at) {
    HVX_Vector x=qx_hvx_load(row+at);
    if (!o->gain) return x;
    return Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x,scale),qx_hvx_load(o->gain+at));
}

/* HMX has already rounded the expansion to half. Apply the same
   sigmoid, quarter scaling and ordered FP32 additions as hyper_mix
   before the paired tiles leave VTCM. */
static void finish_mix_pair(const prefill_output *o,unsigned pair,unsigned index) {
    unsigned r=2*pair;
    const float *x=o->mix[r].hyper,*y=o->mix[r+1].hyper;
    HVX_Vector quarter=qx_hvx_float(0.25f),sx[4],sy[4];
    for (unsigned h=0;h<4;++h) {
        sx[h]=qx_hvx_float(o->mix[r].scale[h]);
        sy[h]=qx_hvx_float(o->mix[r+1].scale[h]);
    }
    /* The four inputs are 2048 floats apart. Fetch one row during the
       gate gathers, then the other while reducing the ordered products. */
    unsigned first=o->col/4;
    long long fetch=Q6_P_combine_RR(2048*sizeof(float),Q6_R_combine_RlRl(o->columns*WIDTH,4));
    Q6_l2fetch_AP((void *)(x+first),fetch);
    HVX_Vector *gates=NULL;
    if (o->table) {
        gates=o->table-2*o->columns*(index+1);
        for (unsigned k=0;k<o->columns;++k)
            qx_gate_pair(o->table,o->tiles[k*o->pitch+pair],gates+2*k);
        __asm__ volatile("" ::: "memory");
    }
    Q6_l2fetch_AP((void *)(y+first),fetch);
    for (unsigned j=0;j<o->columns;j+=4) {
        unsigned i=(o->col+j*WIDTH)/4;
        HVX_Vector a=Q6_V_vzero(),b=Q6_V_vzero();
        for (unsigned h=0;h<4;++h) {
            HVX_Vector ga,gb;
            if (gates) {
                ga=gates[2*(j+h)];
                gb=gates[2*(j+h)+1];
            } else {
                HVX_VectorPair y=Q6_Wsf_vcvt_Vhf(o->tiles[(j+h)*o->pitch+pair]);
                ga=Q6_Vsf_vmpy_VsfVsf(quarter,qx_sigmoid_hvx(Q6_V_lo_W(y)));
                gb=Q6_Vsf_vmpy_VsfVsf(quarter,qx_sigmoid_hvx(Q6_V_hi_W(y)));
            }
            unsigned at=h*2048+i;
            a=Q6_Vsf_vadd_VsfVsf(a,Q6_Vsf_vmpy_VsfVsf(ga,mix_norm(o,x,sx[h],at)));
            b=Q6_Vsf_vadd_VsfVsf(b,Q6_Vsf_vmpy_VsfVsf(gb,mix_norm(o,y,sy[h],at)));
        }
        qx_hvx_store(o->rows[r]+i,a);
        qx_hvx_store(o->rows[r+1]+i,b);
    }
}

static void finish_prefill_rows(void *arg,unsigned index,unsigned workers) {
    const prefill_output *o=arg;
    unsigned pairs=(o->m+1)/2;
    unsigned first=pairs*index/workers,end=pairs*(index+1)/workers;
    for (unsigned i=first;i<end;++i) {
        unsigned r=2*i;
        if (o->mix) {
            finish_mix_pair(o,i,index);
            continue;
        }
        if (o->expert) {
            const qx_expert_row *a=o->expert+r;
            int odd=r+1<o->m;
            if (a->partial) {
                for (unsigned j=0;j<o->columns;j+=2) {
                    HVX_VectorPair v=Q6_W_vdeal_VVR(o->tiles[(j+1)*o->pitch+i],o->tiles[j*o->pitch+i],-2);
                    ((HVX_Vector *)(a[0].partial+o->col))[j/2]=Q6_V_lo_W(v);
                    if (odd) ((HVX_Vector *)(a[1].partial+o->col))[j/2]=Q6_V_hi_W(v);
                }
                continue;
            }
            HVX_Vector sa=qx_hvx_float(a[0].scale);
            HVX_Vector sb=odd?qx_hvx_float(a[1].scale):Q6_V_vzero();
            if (odd && !(((uintptr_t)a[0].result|(uintptr_t)a[1].result)&127)) {
                HVX_Vector *left=(HVX_Vector *)(a[0].result+o->col);
                HVX_Vector *right=(HVX_Vector *)(a[1].result+o->col);
                for (unsigned j=0;j<o->columns;++j) {
                    HVX_VectorPair y=Q6_Wsf_vcvt_Vhf(o->tiles[j*o->pitch+i]);
                    left[j]=Q6_Vsf_vadd_VsfVsf(left[j],Q6_Vsf_vmpy_VsfVsf(sa,Q6_V_lo_W(y)));
                    right[j]=Q6_Vsf_vadd_VsfVsf(right[j],Q6_Vsf_vmpy_VsfVsf(sb,Q6_V_hi_W(y)));
                }
                continue;
            }
            for (unsigned j=0;j<o->columns;++j) {
                HVX_VectorPair y=Q6_Wsf_vcvt_Vhf(o->tiles[j*o->pitch+i]);
                unsigned col=o->col+j*WIDTH;
                add_expert_tile(a[0].result+col,sa,Q6_V_lo_W(y));
                if (odd) add_expert_tile(a[1].result+col,sb,Q6_V_hi_W(y));
            }
            continue;
        }
        float *even=(o->rows?o->rows[r]:o->out+r*o->n)+o->col;
        float *odd=r+1<o->m?(o->rows?o->rows[r+1]+o->col:even+o->n):NULL;
        if (odd && !(((uintptr_t)even|(uintptr_t)odd)&127)) {
            for (unsigned j=0;j<o->columns;++j) {
                HVX_VectorPair y=Q6_Wsf_vcvt_Vhf(o->tiles[j*o->pitch+i]);
                ((HVX_Vector *)even)[j]=Q6_V_lo_W(y);
                ((HVX_Vector *)odd)[j]=Q6_V_hi_W(y);
            }
            continue;
        }
        for (unsigned j=0;j<o->columns;++j) {
            HVX_VectorPair y=Q6_Wsf_vcvt_Vhf(o->tiles[j*o->pitch+i]);
            qx_hvx_store(even+j*WIDTH,Q6_V_lo_W(y));
            if (odd) qx_hvx_store(odd+j*WIDTH,Q6_V_hi_W(y));
        }
    }
}

static void prefill_worker(void *arg,unsigned index,unsigned workers) {
    prefill_work *job=arg;
    if (job->input) gather_prefill_rows(job->input,index,workers);
    if (job->gather) gather_expert_pairs(job->gather,index,workers);
    if (job->expand) expand_prefill_bank(job->expand,index,workers);
    if (job->previous.columns) finish_prefill_rows(&job->previous,index,workers);
}

/* A 512 x 8192 activation alone fills VTCM. Keep all nine weight
   stripes instead and alternate two banks of up to three input panels. */
typedef struct {
    qx_hyper_row *rows;
    const float *gain;
    HVX_Vector *tiles;
    unsigned m;
    prefill_job *expand;
} hyper_block;

static void pack_hyper(void *arg,unsigned index,unsigned workers) {
    const hyper_block *job=arg;
    unsigned pairs=job->m/2;
    for (unsigned i=pairs*index/workers;i<pairs*(index+1)/workers;++i) {
        qx_hyper_row *r=job->rows+2*i;
        HVX_Vector *x=(HVX_Vector *)r[0].hyper,*y=(HVX_Vector *)r[1].hyper;
        const HVX_Vector *rx=(const HVX_Vector *)r[0].result,*ry=(const HVX_Vector *)r[1].result;
        HVX_Vector *dst=job->tiles+(2*i/WIDTH)*(8192/2)+i%(WIDTH/2);
        /* Convert each pair to HMX order before it leaves the registers.
           Keep only the RMS factors. The mix computes the same products again. */
        for (unsigned h=0;h<256;h+=64) {
            HVX_Vector sx=Q6_V_vzero(),sy=Q6_V_vzero();
            HVX_Vector gx=qx_hvx_float(rx?r[0].down[256+h/64]:0),gy=qx_hvx_float(ry?r[1].down[256+h/64]:0);
            for (unsigned j=h;j<h+64;++j) {
                /* The same two operations as hyper_inject, before the sum of squares. */
                if (rx) {
                    x[j]=Q6_Vsf_vadd_VsfVsf(x[j],Q6_Vsf_vmpy_VsfVsf(gx,rx[j-h]));
                    y[j]=Q6_Vsf_vadd_VsfVsf(y[j],Q6_Vsf_vmpy_VsfVsf(gy,ry[j-h]));
                }
                sx=Q6_Vsf_vadd_VsfVsf(sx,Q6_Vsf_vmpy_VsfVsf(x[j],x[j]));
                sy=Q6_Vsf_vadd_VsfVsf(sy,Q6_Vsf_vmpy_VsfVsf(y[j],y[j]));
            }
            r[0].scale[h/64]=1.0f/sqrtf(qx_int_total(sx)/2048+1e-6f);
            r[1].scale[h/64]=1.0f/sqrtf(qx_int_total(sy)/2048+1e-6f);
            HVX_Vector ax=qx_hvx_float(r[0].scale[h/64]),ay=qx_hvx_float(r[1].scale[h/64]);
            for (unsigned j=h;j<h+64;++j) {
                HVX_Vector w=qx_hvx_load(job->gain+32*j);
                HVX_Vector u=Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x[j],ax),w);
                HVX_Vector v=Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y[j],ay),w);
                dst[16*j]=Q6_Vhf_vcvt_VsfVsf(u,v);
            }
        }
    }
    if (job->expand) expand_prefill_bank(job->expand,index,workers);
}

static void finish_hyper(void *arg,unsigned index,unsigned workers) {
    const hyper_block *job=arg;
    unsigned pairs=job->m/2;
    HVX_Vector quarter=qx_hvx_float(0.25f);
    for (unsigned i=pairs*index/workers;i<pairs*(index+1)/workers;++i) {
        float *a=job->rows[2*i].down,*b=job->rows[2*i+1].down;
        for (unsigned j=0;j<8;++j) {
            HVX_VectorPair v=Q6_Wsf_vcvt_Vhf(job->tiles[j*pairs+i]);
            ((HVX_Vector *)a)[j]=qx_silu_hvx(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(v),quarter));
            ((HVX_Vector *)b)[j]=qx_silu_hvx(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(v),quarter));
        }
        HVX_VectorPair pair=Q6_Wsf_vcvt_Vhf(job->tiles[8*pairs+i]);
        HVX_Vector x=Q6_V_lo_W(pair),y=Q6_V_hi_W(pair);
        memcpy(a+256,&x,4*sizeof(float));
        memcpy(b+256,&y,4*sizeof(float));
        for (unsigned j=256;j<260;++j) {
            a[j]=2*qx_sigmoid(a[j]*0.25f);
            b[j]=2*qx_sigmoid(b[j]*0.25f);
        }
    }
}

int qx_dsp_hyper_down(qx_dsp_context *ctx,unsigned type,unsigned m,qx_hyper_row *rows,
                      const float *gain,const uint8_t *weights) {
    enum { K=8192,D=K/WIDTH,C=9,CAP=3,S=WIDTH*K,ALIGN=DEEP_MAX*TILE };
    if (!ctx || !rows || !gain || !weights || !m || m>QX_GRAPH_MAX_ROWS || m%WIDTH ||
        (type!=30 && type!=QX_TYPE_Q8_0_TILED)) return 0;
    if (acquire(ctx,D,HMX_WORKSPACE)) return -1;
    if (ctx->vtcm_bytes<STREAM_WORKSPACE || ctx->vtcm_page<ALIGN) return 0;
    _Static_assert(3*TILE+ALIGN+2*(C+2*CAP)*S+2*C*WIDTH*QX_GRAPH_MAX_ROWS<=STREAM_WORKSPACE,
                   "hyper projection fits in the wide grant");
    uint16_t *w=(uint16_t *)(((uintptr_t)ctx->vtcm+3*TILE+ALIGN-1)&~(uintptr_t)(ALIGN-1));
    uint16_t *a=w+C*S,*out=a+2*CAP*S;
    unsigned panels=m/WIDTH,bytes=WIDTH*qx_dsp_row_bytes(type,K);
    prefill_job expand={.src=weights,.dst=w,.base=type==30?30:8,.k=K,.panels=C,
                        .last_lanes=4,.panel_bytes=bytes,.block_bytes=bytes/(K/256)};
    qx_compact_workers *workers=qx_workers_for_dense(ctx);
    hyper_block job={rows,gain,(HVX_Vector *)a,(panels<CAP?panels:CAP)*WIDTH,&expand};
    QX_PROFILE_START(ctx,first);
    qx_workers_run(ctx,pack_hyper,&job);
    QX_PROFILE_END(ctx,first,QX_DSP_WORKER_WAIT);
    Q6_bias_mxmem2_A(ctx->vtcm+2*TILE);
    for (unsigned p=0,bank=0;p<panels;p+=CAP,bank^=1) {
        unsigned end=p+CAP<panels?p+CAP:panels;
        if (end<panels) {
            unsigned n=panels-end>CAP?CAP:panels-end;
            job=(hyper_block){rows+end*WIDTH,gain,(HVX_Vector *)(a+(bank^1)*CAP*S),n*WIDTH,NULL};
            if (workers) qx_workers_start_job(workers,pack_hyper,&job);
            else pack_hyper(&job,0,1);
        }
        for (unsigned j=0;j<C;++j) for (unsigned i=p;i<end;++i) {
            const uint16_t *act=a+(bank*CAP+i-p)*S;
            Q6_mxclracc_hf();
            for (unsigned t=0;t<D;t+=DEEP_MAX)
                hmx_mac_span(act+t*(TILE/2),w+j*S+t*(TILE/2),DEEP_MAX);
            Q6_mxmem_AR_after_hf(out+(j*panels+i)*(TILE/2),0);
            __asm__ volatile("" ::: "memory");
        }
        if (end<panels && workers) {
            QX_PROFILE_START(ctx,wait);
            qx_workers_join_job(workers);
            QX_PROFILE_END(ctx,wait,QX_DSP_WORKER_WAIT);
        }
    }
    ctx->tiles+=panels*C*D;
    job=(hyper_block){rows,NULL,(HVX_Vector *)out,m,NULL};
    QX_PROFILE_START(ctx,drain);
    qx_workers_run(ctx,finish_hyper,&job);
    QX_PROFILE_END(ctx,drain,QX_DSP_PROJECTION_IO);
    return 1;
}

static int project_tiled(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                         const uint16_t *input,const uint8_t *weights,float *out,enum prefill_stage stage,const prefill_rows *rows) {
    unsigned base=type==30?30:qx_k_tile_base(type);
    unsigned limit=rows?QX_GRAPH_MAX_ROWS:QX_PREFILL_MAX_ROWS;
    if (!base || !m || m>limit || n<WIDTH || n>248320 ||
        (m<=qx_int_limit(ctx) && !(rows && rows->expert)) ||
        (base!=8 && base!=30 && n%WIDTH) || !k || k%256 || k>8192 ||
        !ctx || !weights || (!rows && ((!input && stage!=PREFILL_DOWN) || !out))) return 0;
    const qx_expert_row *expert=rows?rows->expert:NULL;
    const qx_hyper_row *norm=rows?rows->mix:NULL;
    if (rows && !expert) {
        if (!rows->input || !rows->output || stage!=PREFILL_LINEAR) return 0;
        for (unsigned i=0;i<m;++i) if (!rows->input[i] || !rows->output[i] || (norm && !norm[i].hyper)) return 0;
    }
    unsigned panels=(m+WIDTH-1)/WIDTH,columns=(n+WIDTH-1)/WIDTH,depth=k/WIDTH;
    unsigned stripe_words=WIDTH*k,stripe_bytes=stripe_words*2;
    /* The original non-streaming path still works with a smaller grant. */
    int rc=acquire(ctx,depth,HMX_WORKSPACE);
    if (rc) return -1;
    /* Every deep activation/weight pair must fit on its respective
       VTCM page. Round the bank start to the burst size and require that
       size to divide the depth. Both expert stages share the pair bank. */
    unsigned alignment=DEEP_BYTES;
    if (ctx->vtcm_page>=DEEP_MAX*TILE && ctx->vtcm_bytes>=HMX_WORKSPACE)
        alignment=DEEP_MAX*TILE;
    uintptr_t offset=(((uintptr_t)ctx->vtcm+3*TILE+alignment-1)&~(uintptr_t)(alignment-1))-(uintptr_t)ctx->vtcm;
    unsigned burst=alignment/TILE;
    while (depth%burst) burst/=2;
    /* Gate/up tiles live after the first projection's activations. The
       next projection packs its smaller input below them before reusing
       that storage for weights. Both calls share a locked VTCM grant. */
    unsigned reserve=stage==PREFILL_GATE_UP?panels*WIDTH*2*EXPERT_F*sizeof(uint16_t):0;
    if (ctx->vtcm_bytes<offset+(panels+2)*stripe_bytes+reserve) return 0;
    unsigned extra=(norm || (expert && stage==PREFILL_DOWN))?panels*TILE:0;
    unsigned batch=(ctx->vtcm_bytes-offset-panels*stripe_bytes-reserve)/(2*(stripe_bytes+extra));
    if (norm) batch&=~3u;
    if (expert && expert->partial && stage==PREFILL_DOWN) batch&=~1u;
    if (!batch) return 0;
    prefill_job *down=expert?rows->down:NULL;
    /* A prewarmed down stripe has already been sized to the two banks
       left by gate/up. Preserve that exact stride when consuming it. */
    unsigned cap=stage==PREFILL_DOWN && down && down->dst?down->panels:PREFILL_STRIPES;
    /* Four stripes produce one mixed stripe. Use the wide grant to
       visit each input row four times instead of sixteen. */
    if (norm && ctx->vtcm_bytes>=STREAM_WORKSPACE) cap=4*PREFILL_STRIPES;
    if (batch>cap) batch=cap;
    if (batch>columns) batch=columns;
    uint16_t *a=(uint16_t *)(ctx->vtcm+offset);
    uint16_t *banks=a+panels*stripe_words+reserve/sizeof(uint16_t);
    uint16_t *pairs=stage==PREFILL_LINEAR?NULL:a+panels*WIDTH*EXPERT_H;
    expert_gather gather={expert,(HVX_Vector *)a,m};
    prefill_gather source={rows?rows->input:NULL,(HVX_Vector *)a,m,k};
    QX_PROFILE_START(ctx,pack);
    if (stage==PREFILL_DOWN) {
        swiglu_tiles job={(const HVX_Vector *)pairs,(HVX_Vector *)a,m,ctx->expert_silu};
        qx_workers_run(ctx,pack_expert_middle,&job);
    } else if (!rows) for (unsigned p=0;p<panels;++p)
        qx_pack_prefill_input(a+p*stripe_words,input+p*stripe_words,span(m-p*WIDTH),k);
    QX_PROFILE_END(ctx,pack,QX_DSP_ACTIVATION_PACK);

    size_t panel_bytes=(size_t)WIDTH*qx_dsp_row_bytes(type,k);
    unsigned block_bytes=stage!=PREFILL_LINEAR?0:base==11?QX_Q3_K_TILE_BYTES:panel_bytes/(k/256);
    qx_compact_workers *workers=qx_workers_for_dense(ctx);
    /* On a wide grant, both down banks (including their output tiles)
       fit in the gate banks. End gate/up in bank 1 so workers can fill
       down bank 0 during that final HMX pass. Nothing below banks is
       overwritten until SwiGLU has consumed all the pairs. */
    unsigned first=0,bank=0;
    prefill_job jobs[2];
    if (stage==PREFILL_GATE_UP && down && workers &&
        batch*stripe_bytes>=PREFILL_STRIPES*(WIDTH*EXPERT_F*2+panels*TILE)) {
        /* With room for two half-projections each worker can finish
           1024 contiguous values per row per visit. Include both the
           expanded weights and the unconsumed HMX results in each bank. */
        unsigned half=EXPERT_H/(2*WIDTH);
        if (batch*stripe_bytes>=half*(WIDTH*EXPERT_F*2+panels*TILE)) down->panels=half;
        down->dst=banks;
        bank=((columns+batch-1)/batch)&1;
    } else if (stage==PREFILL_DOWN && down && down->dst) {
        banks=down->dst;
        jobs[0]=*down;
        first=batch;
        bank=1;
    }
    /* Direct expert reduction reserves its output space above. Ordinary
       projections use spare VTCM only. HMX writes bank B while the
       workers drain A and expand weights A. */
    unsigned output_words=batch*panels*(TILE/2);
    uint16_t *outputs=banks+2*batch*stripe_words;
    if (stage==PREFILL_GATE_UP || (!expert && !norm && (!workers || m<WIDTH || columns<8 ||
        (size_t)((uint8_t *)outputs-ctx->vtcm)+4*output_words>ctx->vtcm_bytes))) outputs=NULL;
    HVX_Vector *table=norm?activation_region(ctx,(const uint8_t *)(outputs+2*output_words),batch):NULL;
    prefill_output previous={0};
    /* The bias and conversion remain constant across every output tile.
       Workers only use HVX and cannot change the HMX register set. */
    Q6_bias_mxmem2_A(ctx->vtcm+2*TILE);
    for (;;first+=batch,bank^=1) {
        prefill_work work={.previous=previous};
        if (first<columns) {
            unsigned count=columns-first;
            if (count>batch) count=batch;
            unsigned lanes=span(n-(first+count-1)*WIDTH);
            jobs[bank]=(prefill_job){weights+(norm?first/4:first)*panel_bytes,banks+bank*batch*stripe_words,
                                     base,k,count,lanes,panel_bytes,norm!=NULL,first?NULL:table,block_bytes};
            work.expand=jobs+bank;
            /* Pack into the independent activation bank during the first
               expansion. No HMX store can run before this job joins. */
            if (!first && stage==PREFILL_GATE_UP && expert) work.gather=&gather;
            if (!first && source.input && !rows->packed) work.input=&source;
        } else if (stage==PREFILL_GATE_UP && down && down->dst) work.expand=down;
        int submit=workers && (work.expand || work.previous.columns);
        if (submit) qx_workers_start_job(workers,prefill_worker,&work);
        else if (!workers) prefill_worker(&work,0,1);
        if (first) {
            const prefill_job *ready=jobs+(bank^1);
            uint16_t *dst=outputs?outputs+(bank^1)*output_words:NULL;
            if (dst) {
                unsigned full=ready->panels-(ready->last_lanes<WIDTH);
                previous=(prefill_output){(const HVX_Vector *)dst,out,rows?rows->output:NULL,
                                          m,n,(first-batch)*WIDTH,full,panels*(WIDTH/2),expert,norm,rows?rows->gain:NULL,table};
            }
            for (unsigned j=0;j<ready->panels;++j) {
                const uint16_t *weight=ready->dst+j*stripe_words;
                for (unsigned p=0;p<panels;++p) {
                    /* Whole depth stripes are contiguous in both banks.
                       Keep the channel order and clear only between outputs. */
                    const uint16_t *activation=a+p*stripe_words;
                    Q6_mxclracc_hf();
                    for (unsigned t=0;t<depth;t+=burst)
                        hmx_mac_span(activation+t*(TILE/2),weight+t*(TILE/2),burst);
                    ctx->tiles+=depth;
                    unsigned col=(first-batch+j)*WIDTH;
                    if (stage==PREFILL_GATE_UP) {
                        Q6_mxmem_AR_after_hf(pairs+(p*n+col)*WIDTH,0);
                        __asm__ volatile("" ::: "memory");
                    } else if (dst && n-col>=WIDTH) {
                        Q6_mxmem_AR_after_hf(dst+(j*panels+p)*(TILE/2),0);
                        __asm__ volatile("" ::: "memory");
                    } else if (rows) {
                        scatter_prefill_rows(ctx,span(m-p*WIDTH),span(n-col),rows->output+p*WIDTH,col);
                    } else direct_store(ctx,span(m-p*WIDTH),span(n-col),out+p*WIDTH*n+col,n);
                }
            }
        }
        if (submit) {
            QX_PROFILE_START(ctx,wait);
            qx_workers_join_job(workers);
            QX_PROFILE_END(ctx,wait,QX_DSP_WORKER_WAIT);
        }
        if (first>=columns) break;
    }
    if (previous.columns) {
        QX_PROFILE_START(ctx,drain);
        qx_workers_run(ctx,finish_prefill_rows,&previous);
        QX_PROFILE_END(ctx,drain,QX_DSP_PROJECTION_IO);
    }
    return 1;
}

int qx_dsp_tiled_prefill(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                         const uint16_t *input,const uint8_t *weights,float *out) {
    return project_tiled(ctx,type,m,n,k,input,weights,out,PREFILL_LINEAR,NULL);
}

int qx_dsp_tiled_rows(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                      const float *const *input,const uint8_t *weights,float *const *output,int packed) {
    const prefill_rows rows={.input=input,.output=output,.packed=packed};
    return project_tiled(ctx,type,m,n,k,NULL,weights,NULL,PREFILL_LINEAR,&rows);
}

int qx_dsp_tiled_mix(qx_dsp_context *ctx,unsigned type,unsigned m,const float *const *down,
                     const uint8_t *weights,const qx_hyper_row *norm,const float *gain,float *const *mixed) {
    if (!norm || m%WIDTH || (type!=30 && type!=QX_TYPE_Q4_K_TILED)) return 0;
    const prefill_rows rows={.input=down,.output=mixed,.mix=norm,.gain=gain};
    return project_tiled(ctx,type,m,8192,256,NULL,weights,NULL,PREFILL_LINEAR,&rows);
}

int qx_dsp_accumulate_expert(qx_dsp_context *ctx,unsigned m,const qx_expert_row *rows,
                             const uint8_t *weights,const uint32_t types[3]) {
    if (!ctx || !rows || !weights || !types || !m || m>QX_GRAPH_MAX_ROWS ||
        types[0]!=types[1] || !qx_k_tile_base(types[0]) || !qx_k_tile_base(types[2])) return 0;
    for (unsigned i=0;i<m;++i)
        if (!rows[i].input || !rows[i].result || !!rows[i].partial!=!!rows[0].partial ||
            ((uintptr_t)rows[i].partial&127)) return 0;
    const uint8_t *down=weights+2*EXPERT_F*qx_dsp_row_bytes(types[0],EXPERT_H);
    prefill_job lead={.src=down,.base=qx_k_tile_base(types[2]),.k=EXPERT_F,.panels=PREFILL_STRIPES,
                      .last_lanes=WIDTH,.panel_bytes=WIDTH*qx_dsp_row_bytes(types[2],EXPERT_F)};
    const prefill_rows routed={.expert=rows,.down=&lead};
    int rc=project_tiled(ctx,types[0],m,2*EXPERT_F,EXPERT_H,NULL,weights,NULL,PREFILL_GATE_UP,&routed);
    if (rc<=0) return rc;
    return project_tiled(ctx,types[2],m,EXPERT_H,EXPERT_F,NULL,down,NULL,PREFILL_DOWN,&routed);
}

/* Gate and up occupy adjacent panels of the same format in a v5 record. */
static int tiled_prefill_expert(qx_dsp_context *ctx,unsigned m,const uint16_t *x,const uint8_t *weights,
                                const uint32_t types[3],float *y) {
    enum { H=EXPERT_H,F=EXPERT_F };
    if (m<=qx_int_limit(ctx) || m>QX_PREFILL_MAX_ROWS || types[0]!=types[1] ||
        !qx_k_tile_base(types[0]) || !qx_k_tile_base(types[2])) return 0;
    int handled=project_tiled(ctx,types[0],m,2*F,H,x,weights,y,PREFILL_GATE_UP,NULL);
    if (handled<0) return handled;
    if (handled) return project_tiled(ctx,types[2],m,H,F,NULL,
                                     weights+2*F*qx_dsp_row_bytes(types[0],H),y,PREFILL_DOWN,NULL);
    /* A small grant can still fit the original two separate projections. */
    handled=qx_dsp_tiled_prefill(ctx,types[0],m,2*F,H,x,weights,y);
    if (handled<=0) return handled;
    uint16_t *middle=memalign(128,m*F*sizeof(*middle));
    if (!middle) return 0;
    if (ctx->expert_heap_peak<m*F*sizeof(*middle)) ctx->expert_heap_peak=m*F*sizeof(*middle);
    for (unsigned r=0;r<m;++r)
        qx_swiglu_half(y+r*2*F,y+r*2*F+F,F,middle+r*F);
    handled=qx_dsp_tiled_prefill(ctx,types[2],m,H,F,middle,weights+2*F*qx_dsp_row_bytes(types[0],H),y);
    free(middle);
    return handled;
}
