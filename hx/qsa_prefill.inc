/* Four queries times eight heads sharing a KV head fill the 32 rows of
   an HMX activation. Keep score tiles in VTCM, mask/softmax them in place,
   then multiply by the values using the same tiles as activations. */
#include "qsa_hvx.h"
#include "qx_dflash.h"

typedef struct {
    const uint16_t *kv;
    const qx_qsa_row *rows;
    unsigned count,total,blocks,stride,head,dim;
    uint16_t *weights,*tail;
    HVX_Vector *scores,*result;
    uint32_t *masks;
    float denom[32*8];
    unsigned bad[QX_WORKER_MAX];
} qsa_batch;

/* Each 32-token block is eight whole groups, except for a possible live
   partial group at the right edge. A query can never see its future. */
static uint32_t qsa_mask(const qx_qsa_row *r,unsigned block) {
    unsigned total=r->pos+1,first=block*8,full=total/4;
    if (first>full) return 0;
    unsigned n=full-first;
    uint32_t mask=n<8 ? ((1u<<(total%4))-1u)<<(4*n) : 0;
    if (n>8) n=8;
    for (unsigned i=0;i<n;++i) if (r->keep[first+i]) mask|=15u<<(4*i);
    return mask;
}

/* Tokens are relative to the first visible key of the first draft row.
   Each successive query can discard a further key at the left edge. */
static uint32_t draft_mask(unsigned end,unsigned block) {
    unsigned first=end>QX_DF_WINDOW?end-QX_DF_WINDOW:0,base=32*block;
    if (end<=base || first>=base+32) return 0;
    unsigned lo=first>base?first-base:0,hi=end-base<32?end-base:32;
    return (UINT32_MAX<<lo)&(UINT32_MAX>>(32-hi));
}

static void qsa_pack_keys(void *arg,unsigned index,unsigned workers) {
    qsa_batch *b=arg;
    unsigned dim=b->dim;
    for (unsigned t=index;t<b->blocks;t+=workers) {
        const uint16_t *keys=b->kv+t*32*4*dim+b->head*dim;
        unsigned stride=4*dim;
        if (t*32+32>b->total) {
            unsigned n=b->total-t*32;
            for (unsigned i=0;i<n;++i) memcpy(b->tail+i*dim,keys+i*4*dim,2*dim);
            memset(b->tail+n*dim,0,(32-n)*2*dim);
            keys=b->tail;
            stride=dim;
        }
        HVX_Vector *dst=(HVX_Vector *)(b->weights+t*32*dim);
        for (unsigned d=0;d<dim;d+=64)
            pack_two_weights(keys+d,stride,dst+d/2,dst+d/2+16);
    }
}

/* V is [token][dim]. HMX wants pairs of consecutive tokens for each
   32-channel output tile. The depth is padded to eight-tile deep groups. */
static void qsa_pack_values(void *arg,unsigned index,unsigned workers) {
    qsa_batch *b=arg;
    unsigned dim=b->dim;
    for (unsigned t=index;t<b->stride;t+=workers) {
        for (unsigned j=0;j<32;j+=2) {
            unsigned pos=t*32+j;
            for (unsigned d=0;d<dim;d+=64) {
                unsigned offset=pos*4*dim+(2+b->head)*dim+d;
                HVX_Vector a=pos<b->total ? qx_hvx_load(b->kv+offset) : Q6_V_vzero();
                HVX_Vector c=pos+1<b->total ? qx_hvx_load(b->kv+offset+4*dim) : Q6_V_vzero();
                HVX_VectorPair v=Q6_W_vshuff_VVR(c,a,-2);
                HVX_Vector *dst=(HVX_Vector *)b->weights+((d/32)*b->stride+t)*16+j/2;
                dst[0]=Q6_V_lo_W(v);
                dst[b->stride*16]=Q6_V_hi_W(v);
            }
        }
    }
}

static inline HVX_VectorPred qsa_hidden(uint32_t mask) {
    static const uint32_t bits[32] __attribute__((aligned(128)))={
        1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384,32768,
        65536,131072,262144,524288,1048576,2097152,4194304,8388608,
        0x1000000,0x2000000,0x4000000,0x8000000,0x10000000,0x20000000,0x40000000,0x80000000
    };
    return Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(qx_hvx_load(bits),Q6_V_vsplat_R(mask)),Q6_V_vzero());
}

static inline HVX_Vector qsa_invalid(HVX_Vector v) {
    HVX_Vector exponent=Q6_V_vsplat_R(0x7f800000);
    return Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v,exponent),exponent),-1);
}

static int qsa_any(HVX_Vector flags) {
    for (unsigned step=64;step>=4;step/=2)
        flags=Q6_V_vor_VV(flags,Q6_V_vror_VR(flags,step));
    return Q6_R_vextract_VR(flags,0)!=0;
}

static void qsa_softmax(void *arg,unsigned index,unsigned workers) {
    qsa_batch *b=arg;
    HVX_Vector bad=Q6_V_vzero();
    const HVX_Vector hidden=qx_hvx_float(-INFINITY);
    for (unsigned i=index;i<b->count*4;i+=workers) {
        unsigned row=i/4;
        HVX_Vector *p=b->scores+(i/16)*b->stride*16+i%16;
        const uint32_t *mask=b->masks+row*b->blocks;
        HVX_Vector x=hidden,y=hidden;
        for (unsigned t=0;t<b->blocks;++t) {
            if (!mask[t]) continue;
            HVX_VectorPair pair=Q6_Wsf_vcvt_Vhf(p[t*16]);
            HVX_VectorPred skip=qsa_hidden(mask[t]);
            HVX_Vector a=Q6_V_lo_W(pair),c=Q6_V_hi_W(pair);
            HVX_Vector invalid=Q6_V_vor_VV(qsa_invalid(a),qsa_invalid(c));
            bad=Q6_V_vor_VV(bad,Q6_V_vmux_QVV(skip,Q6_V_vzero(),invalid));
            x=Q6_Vsf_vmax_VsfVsf(x,Q6_V_vmux_QVV(skip,hidden,a));
            y=Q6_Vsf_vmax_VsfVsf(y,Q6_V_vmux_QVV(skip,hidden,c));
        }
        for (unsigned step=64;step>=4;step/=2) {
            x=Q6_Vsf_vmax_VsfVsf(x,Q6_V_vror_VR(x,step));
            y=Q6_Vsf_vmax_VsfVsf(y,Q6_V_vror_VR(y,step));
        }
        HVX_Vector sx=Q6_V_vzero(),sy=Q6_V_vzero();
        for (unsigned t=0;t<b->blocks;++t) {
            if (!mask[t]) { p[t*16]=Q6_V_vzero(); continue; }
            HVX_VectorPair pair=Q6_Wsf_vcvt_Vhf(p[t*16]);
            HVX_VectorPred skip=qsa_hidden(mask[t]);
            HVX_Vector a=qx_exp_neg_hvx(Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(pair),x));
            HVX_Vector c=qx_exp_neg_hvx(Q6_Vsf_vsub_VsfVsf(Q6_V_hi_W(pair),y));
            a=Q6_V_vmux_QVV(skip,Q6_V_vzero(),a);
            c=Q6_V_vmux_QVV(skip,Q6_V_vzero(),c);
            sx=Q6_Vsf_vadd_VsfVsf(sx,a);
            sy=Q6_Vsf_vadd_VsfVsf(sy,c);
            p[t*16]=Q6_Vhf_vcvt_VsfVsf(a,c);
        }
        float a=qx_int_total(sx),c=qx_int_total(sy);
        if (!(a>0 && c>0)) b->bad[index]=1;
        b->denom[2*i]=a;
        b->denom[2*i+1]=c;
    }
    if (qsa_any(bad)) b->bad[index]=1;
}

static void qsa_pack_queries(const qsa_batch *b,unsigned first,HVX_Vector *dst) {
    unsigned dim=b->dim,pitch=dim==256?512:dim;
    const HVX_Vector scale=qx_hvx_float(dim==256?1.0f/16:0.08838834764831845f);
    for (unsigned r=0;r<32;r+=2) {
        unsigned i=first+r/8;
        if (i>=b->count) {
            for (unsigned d=0;d<dim/32;++d) dst[d*16+r/2]=Q6_V_vzero();
            continue;
        }
        const float *q=b->rows[i].q+(b->head*8+r%8)*pitch;
        for (unsigned d=0;d<dim;d+=32) {
            HVX_Vector a=Q6_Vsf_vmpy_VsfVsf(scale,qx_hvx_load(q+d));
            HVX_Vector c=Q6_Vsf_vmpy_VsfVsf(scale,qx_hvx_load(q+pitch+d));
            dst[d/2+r/2]=Q6_Vhf_vcvt_VsfVsf(a,c);
        }
    }
}

static void qsa_finish_heads(void *arg,unsigned index,unsigned workers) {
    qsa_batch *b=arg;
    HVX_Vector bad=Q6_V_vzero();
    for (unsigned i=index;i<b->count*8;i+=workers) {
        unsigned head=b->head*8+i%8;
        const qx_qsa_row *row=b->rows+i/8;
        unsigned dim=b->dim;
        float *out=row->out+head*dim;
        for (unsigned d=0;d<dim;d+=32)
            bad=Q6_V_vor_VV(bad,qsa_invalid(qx_hvx_load(out+d)));
        if (dim==256) qx_qsa_gate(out,row->q+head*512+256,b->denom[i]);
        else {
            HVX_Vector inv=qx_hvx_float(1.0f/b->denom[i]);
            for (unsigned d=0;d<dim;d+=32)
                qx_hvx_store(out+d,Q6_Vsf_vmpy_VsfVsf(qx_hvx_load(out+d),inv));
        }
    }
    if (qsa_any(bad)) b->bad[index]=1;
}

static inline __attribute__((always_inline)) void qsa_scores_hmx(qx_dsp_context *ctx,qsa_batch *b,
                                                uint16_t *q,unsigned dim) {
    unsigned depth=dim/32,live=(b->blocks+7)&~7u,panels=(b->count+3)/4;
    for (unsigned p=0;p<panels;++p) {
        qsa_pack_queries(b,p*4,(HVX_Vector *)q);
        HVX_Vector *scores=b->scores+p*b->stride*16;
        for (unsigned t=0;t<b->blocks;++t) {
            Q6_mxclracc_hf();
            const uint16_t *keys=b->weights+t*32*dim;
            if (depth==DEEP_GROUP) hmx_mac_deep(q,keys);
            else for (unsigned d=0;d<depth;++d) hmx_mac(q+d*(TILE/2),keys+d*(TILE/2));
            Q6_bias_mxmem2_A(ctx->vtcm+2*TILE);
            Q6_mxmem_AR_after_hf(scores+t*16,0);
            __asm__ volatile("" ::: "memory");
            ctx->tiles+=depth;
        }
        memset(scores+b->blocks*16,0,(live-b->blocks)*TILE);
    }
}

static inline __attribute__((always_inline)) void qsa_values_hmx(qx_dsp_context *ctx,qsa_batch *b,
                                                const uint16_t *values,unsigned dim) {
    unsigned depth=dim/32,live=(b->blocks+7)&~7u,panels=(b->count+3)/4;
    for (unsigned p=0;p<panels;++p) {
        for (unsigned d=0;d<depth;++d) {
            Q6_mxclracc_hf();
            for (unsigned t=0;t<live;t+=8)
                hmx_mac_deep((const uint16_t *)(b->scores+(p*b->stride+t)*16),values+(d*b->stride+t)*(TILE/2));
            ctx->tiles+=live;
            if (b->result) {
                Q6_bias_mxmem2_A(ctx->vtcm+2*TILE);
                Q6_mxmem_AR_after_hf(b->result+(p*depth+d)*16,0);
                __asm__ volatile("" ::: "memory");
                continue;
            }
            const uint16_t *result=(const uint16_t *)store_hmx_result(ctx);
            for (unsigned r=0;r<4 && p*4+r<b->count;++r)
                qx_store_prefill_output(result+r*8*32,8,b->rows[p*4+r].out+b->head*8*dim+d*32,dim);
        }
    }
}

/* Keep the score bank sized for one 32-token panel. With more panels,
   keys and values get separate banks. Each panel uses its own causal
   depth, with a fixed pitch between output stripes in the value bank. */
static inline __attribute__((always_inline)) int qsa_panel_hmx(qx_dsp_context *ctx,qsa_batch *b,
                                               uint16_t *q,const uint16_t *values,unsigned dim) {
    qsa_scores_hmx(ctx,b,q,dim);
    qx_workers_run(ctx,qsa_softmax,b);
    for (unsigned i=0;i<QX_WORKER_MAX;++i) if (b->bad[i]) return 0;
    if (values==b->weights) qx_workers_run(ctx,qsa_pack_values,b);
    qsa_values_hmx(ctx,b,values,dim);
    qx_workers_run(ctx,qsa_finish_heads,b);
    for (unsigned i=0;i<QX_WORKER_MAX;++i) if (b->bad[i]) return 0;
    return 1;
}

/* HMX stores adjacent heads interleaved. Normalize and gate both while
   they are in registers, with no intermediate FP32 store to the graph. */
static void qsa_finish_pairs(qsa_batch *b,unsigned index,unsigned workers) {
    HVX_Vector bad=Q6_V_vzero();
    for (unsigned i=index;i<b->count*4;i+=workers) {
        unsigned head=b->head*8+2*(i%4);
        const qx_qsa_row *r=b->rows+i/4;
        HVX_Vector even=qx_hvx_float(1.0f/b->denom[2*i]);
        HVX_Vector odd=qx_hvx_float(1.0f/b->denom[2*i+1]);
        const HVX_Vector *result=b->result+(i/16)*8*16+i%16;
        for (unsigned d=0;d<256;d+=32) {
            HVX_VectorPair pair=Q6_Wsf_vcvt_Vhf(result[(d/32)*16]);
            HVX_Vector x=Q6_V_lo_W(pair),y=Q6_V_hi_W(pair);
            bad=Q6_V_vor_VV(bad,Q6_V_vor_VV(qsa_invalid(x),qsa_invalid(y)));
            const float *gate=r->q+head*512+256+d;
            float *out=r->out+head*256+d;
            qx_hvx_store(out,qx_qsa_gate_vec(x,even,gate));
            qx_hvx_store(out+256,qx_qsa_gate_vec(y,odd,gate+512));
        }
    }
    if (qsa_any(bad)) b->bad[index]=1;
}

typedef struct { qsa_batch *soft,*finish; } qsa_work;
static void qsa_worker(void *arg,unsigned index,unsigned workers) {
    qsa_work *job=arg;
    if (job->soft) qsa_softmax(job->soft,index,workers);
    if (job->finish) qsa_finish_pairs(job->finish,index,workers);
}

/* Four live descriptions, three score banks and two result banks.
   HVX handles softmax i-1 and the final gate i-3 while HMX computes
   scores i and weighted values i-2. Join before reusing any storage. */
static int qsa_pipeline(qx_dsp_context *ctx,qx_compact_workers *workers,const qsa_batch *base,
                        const qx_qsa_row *rows,unsigned count,unsigned width,unsigned blocks,
                        uint16_t *q,const uint16_t *values,uint32_t *masks) {
    unsigned stripes=count/width,score_vectors=(width/4)*base->stride*16;
    unsigned result_vectors=(width/4)*8*16;
    HVX_Vector *results=base->scores+3*score_vectors;
    qsa_batch ring[4];
    for (unsigned i=0;i<stripes+3;++i) {
        qsa_work job={.soft=i && i<=stripes?ring+((i-1)&3):NULL,
                      .finish=i>=3?ring+((i-3)&3):NULL};
        if (job.soft || job.finish) qx_workers_start_job(workers,qsa_worker,&job);
        if (i<stripes) {
            unsigned first=i*width,panel=first&~31u;
            qsa_batch *b=ring+(i&3);
            *b=*base;
            b->count=width;
            b->rows=rows+first;
            /* Both halves use the complete reference panel's causal
               depth, including the padded suffix of the value product. */
            b->blocks=(rows[panel+31].pos+32)/32;
            b->masks=masks+panel*blocks+(first-panel)*b->blocks;
            b->scores=base->scores+(i%3)*score_vectors;
            b->result=results+(i&1)*result_vectors;
            qsa_scores_hmx(ctx,b,q,256);
        }
        if (i>=2 && i<stripes+2) qsa_values_hmx(ctx,ring+((i-2)&3),values,256);
        if (job.soft || job.finish) {
            qx_workers_join_job(workers);
            for (unsigned k=0;k<QX_WORKER_MAX;++k)
                if ((job.soft && job.soft->bad[k]) || (job.finish && job.finish->bad[k])) return 0;
        }
    }
    return 1;
}

/* The target and draft use the same grouped queries and KV layout.
   Only the head width, query gate and visibility rule differ. */
static inline __attribute__((always_inline)) int qsa_hmx(qx_dsp_context *ctx,const uint16_t *kv,
                                const qx_qsa_row *rows,unsigned count,unsigned dim) {
    unsigned total=rows[count-1].pos+1,depth=dim/32;
    unsigned blocks=(total+31)/32,stride=(blocks+7)&~7u;
    unsigned batch=count>32?32:count,panels=(batch+3)/4,banks=count>32?2:1;
    if (acquire(ctx,8,HMX_WORKSPACE)) return -1;
    uintptr_t offset=(((uintptr_t)ctx->vtcm+3*TILE+DEEP_BYTES-1)&~(uintptr_t)(DEEP_BYTES-1))-(uintptr_t)ctx->vtcm;
    unsigned bytes=2*DEEP_BYTES+(banks*depth+panels)*stride*TILE+count*blocks*sizeof(uint32_t);
    if (ctx->vtcm_bytes<offset+bytes) {
        if (ctx->counters) ++ctx->counters->qsa_vtcm_fallbacks;
        return 0;
    }
    uint16_t *q=(uint16_t *)(ctx->vtcm+offset);
    uint16_t *keys=q+DEEP_BYTES,*values=keys+(banks-1)*depth*stride*(TILE/2);
    qsa_batch b={.kv=kv,.count=batch,.total=total,.stride=stride,.dim=dim};
    b.tail=q+DEEP_BYTES/2;
    b.scores=(HVX_Vector *)(values+depth*stride*(TILE/2));
    qx_compact_workers *workers=banks==2 && dim==256?qx_workers_for_dense(ctx):NULL;
    unsigned width=0,tiles=panels*stride;
    if (workers) {
        size_t room=ctx->vtcm_bytes-((uint8_t *)b.scores-ctx->vtcm)-count*blocks*sizeof(uint32_t);
        for (unsigned n=32;n>=16;n/=2) {
            unsigned needed=(n/4)*(3*stride+2*depth);
            if (needed*TILE<=room) { width=n; tiles=needed; break; }
        }
    }
    uint32_t *masks=(uint32_t *)(b.scores+tiles*16);
    /* Give each panel a compact, independent mask. A group contains
       whole panels only. The one-panel path may have a partial tail. */
    for (unsigned first=0;first<count;first+=batch) {
        unsigned n=(rows[first+batch-1].pos+32)/32;
        for (unsigned i=0;i<batch;++i)
            for (unsigned t=0;t<n;++t)
                masks[first*blocks+i*n+t]=dim==256?qsa_mask(rows+first+i,t):draft_mask(rows[first+i].pos+1,t);
    }
    for (b.head=0;b.head<2;++b.head) {
        b.blocks=blocks;
        b.weights=keys;
        qx_workers_run(ctx,qsa_pack_keys,&b);
        if (banks==2) {
            b.weights=values;
            qx_workers_run(ctx,qsa_pack_values,&b);
            b.weights=keys;
        }
        if (width) {
            if (!qsa_pipeline(ctx,workers,&b,rows,count,width,blocks,q,values,masks)) return 0;
            continue;
        }
        for (unsigned first=0;first<count;first+=batch) {
            b.rows=rows+first;
            b.blocks=(b.rows[batch-1].pos+32)/32;
            b.masks=masks+first*blocks;
            if (!qsa_panel_hmx(ctx,&b,q,values,dim)) return 0;
        }
    }
    return 1;
}

int qx_dsp_qsa_prefill(qx_dsp_context *ctx,const uint16_t *kv,const qx_qsa_row *rows,unsigned count) {
    if (!ctx || !kv || !rows || !count || count>QX_GRAPH_MAX_ROWS || (count>32 && count%64) || rows[count-1].pos>=4096) return 0;
    unsigned total=rows[count-1].pos+1;
    for (unsigned i=0;i<count;++i)
        if (!rows[i].q || !rows[i].out || !rows[i].keep || rows[i].pos>=total ||
            (count>32 && rows[i].pos+count!=total+i)) return 0;
    return qsa_hmx(ctx,kv,rows,count,256);
}

int qx_dsp_draft_attention(qx_dsp_context *ctx,const uint16_t *kv,const float *q,float *out,
                           unsigned pos,unsigned count) {
    if (!ctx || !kv || !q || !out || count<2 || count>QX_DF_BLOCK || pos>4096-count) return 0;
    unsigned first=pos+1>QX_DF_WINDOW?pos+1-QX_DF_WINDOW:0;
    qx_qsa_row rows[QX_DF_BLOCK];
    for (unsigned i=0;i<count;++i)
        rows[i]=(qx_qsa_row){q+i*QX_DF_H,out+i*QX_DF_H,NULL,pos+i-first};
    return qsa_hmx(ctx,kv+first*2*QX_DF_KV,rows,count,QX_DF_HEAD);
}
