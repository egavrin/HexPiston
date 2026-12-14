#ifndef QX_DFLASH_CORE_H
#define QX_DFLASH_CORE_H
#include "qx_dflash.h"
#include "qx_dsp.h"
#include "qx_dense_layout.h"
#include "qx_k_panel.h"
#include "compact_workers.h"
#include "activation.h"
#include "hyper_rows.h"
#include <math.h>
#include <string.h>
#if defined(__HVX__)
#include "int_row.h"
#endif

/* Qwen4-35B-A3B-Dflash2. Keep this graph separate from target state: a
   proposed row never advances the committed context. Append overwrites the
   scratch K/V slots with projections of the target's verified features. */
enum { DF_H=QX_DF_H, DF_F=QX_DF_F, DF_K=QX_DF_KV, DF_D=QX_DF_HEAD,
       DF_B=QX_DF_BLOCK, DF_N=32, DF_L=QX_DF_LAYERS, DF_HEADS=DF_H/DF_D };
typedef struct {
    uint16_t input[DF_N*DF_H];
    float x[DF_N*DF_H],tmp[DF_N*DF_H];
    float q[DF_B*DF_H],attn[DF_B*DF_H],proj[DF_B*DF_H],coeff[DF_B*512];
    float gate_up[DF_B*2*DF_F];
    float cosine[DF_N][64],sine[DF_N][64];
    float scores[QX_WORKER_MAX][QX_DF_WINDOW];
} qx_df_work;
typedef struct {
    const uint8_t *section[QX_DF_SECTIONS];
    uint16_t *kv[DF_L]; /* [position, key/value, KV head, 128] */
    qx_df_work *work;
    unsigned limit,projected,q4;
} qx_df_state;
typedef struct {
    const float *rn,*fn,*qn,*kn,*att_base,*ff_base;
    const uint8_t *att_conv,*q,*k,*v,*o,*ff_conv,*gate,*up,*down;
} qx_df_layer;
static inline unsigned df_bytes(unsigned n,unsigned k,unsigned q4) {
    return q4?n*(k/256)*144:n*(k/32)*34;
}
static inline qx_df_layer df_layer(const uint8_t *bytes,unsigned q4) {
    qx_df_layer b;
    b.rn=(const float *)bytes; b.fn=b.rn+DF_H;
    b.qn=b.fn+DF_H; b.kn=b.qn+DF_D;
    b.att_base=b.kn+DF_D; b.ff_base=b.att_base+4*DF_H;
    b.att_conv=(const uint8_t *)(b.ff_base+4*DF_H);
    b.q=b.att_conv+df_bytes(512,DF_H,q4);
    b.k=b.q+df_bytes(DF_H,DF_H,q4); b.v=b.k+df_bytes(DF_K,DF_H,q4);
    b.o=b.v+df_bytes(DF_K,DF_H,q4); b.ff_conv=b.o+df_bytes(DF_H,DF_H,q4);
    b.gate=b.ff_conv+df_bytes(512,DF_H,q4);
    b.up=b.gate+df_bytes(DF_F,DF_H,q4); b.down=b.up+df_bytes(DF_F,DF_H,q4);
    return b;
}
static inline int df_mat(qx_dsp_context *ctx,unsigned q4,const uint8_t *weight,unsigned m,unsigned n,unsigned k,
                         const uint16_t *a,float *out) {
    if (q4) return qx_dsp_compact_matmul(ctx,QX_TYPE_Q4_K_TILED,m,n,k,a,weight,out);
    return qx_dsp_dense_matmul(ctx,QX_DENSE_V1,8,m,n,k,a,weight,df_bytes(n,k,0),out);
}
static inline void df_norm(float *out,const float *x,const float *gain,unsigned n) {
    hyper_rms_finish(x,out,gain,n,hyper_squares(x,n));
}
static void df_angles(qx_df_work *w,unsigned pos,unsigned m) {
    for (unsigned i=0;i<64;++i) {
        float freq=powf(1.0e7f,-(float)i/64);
        for (unsigned j=0;j<m;++j) {
            float theta=(pos+j)*freq;
            w->cosine[j][i]=cosf(theta);w->sine[j][i]=sinf(theta);
        }
    }
}
static inline void df_norm_rotate(qx_df_work *w,float *row,const float *gain,unsigned j) {
    df_norm(row,row,gain,DF_D);
    row_rotate(row,w->cosine[j],w->sine[j],64);
}
/* The Q8 planes are contiguous and every projection ends at a complete
   32-channel tile. Append needs K/V, proposal generation needs Q/K/V.
   The normalized input is already packed, leaving tmp free for both
   DF_N*(2*DF_K) and DF_B*(DF_H+2*DF_K) outputs. */
static int df_project_kv(qx_dsp_context *ctx,qx_df_state *state,const qx_df_layer *b,
                         unsigned l,unsigned pos,unsigned m,int queries) {
    qx_df_work *w=state->work;
    unsigned width=(queries?DF_H:0)+2*DF_K;
    int rc=df_mat(ctx,state->q4,queries?b->q:b->k,m,width,DF_H,w->input,w->tmp);
    if (rc) return rc;
    for (unsigned j=0;j<m;++j) {
        float *row=w->tmp+j*width;
        if (queries) {
            memcpy(w->q+j*DF_H,row,DF_H*sizeof(float));
            row+=DF_H;
        }
        for (unsigned h=0;h<2;++h) df_norm_rotate(w,row+h*DF_D,b->kn,j);
        qx_half_rows(row,2*DF_K,state->kv[l]+(pos+j)*2*DF_K);
    }
    return 0;
}

/* Each tap is a contiguous FP16 panel of m independently mixed target rows.
   Split the learned 10240-wide FC across taps to fit the existing v81 kernels. */
static int qx_df_append(qx_dsp_context *ctx,qx_df_state *state,unsigned pos,unsigned m,
                        const uint16_t *taps[DF_L]) {
    if (!m || m>DF_N || pos!=state->projected || pos>state->limit || m>state->limit-pos) return -1;
    qx_df_work *w=state->work;
    const float *norm=(const float *)state->section[0];
    const uint8_t *fc=(const uint8_t *)(norm+2*DF_H);
    for (unsigned i=0;i<DF_L;++i) {
        int rc=df_mat(ctx,0,fc+i*df_bytes(DF_H,DF_H,0),m,DF_H,DF_H,taps[i],i?w->tmp:w->x);
        if (rc) return rc;
        if (i) (void)hyper_inject(w->x,1.0f,w->tmp,m*DF_H);
    }
    for (unsigned j=0;j<m;++j) df_norm(w->x+j*DF_H,w->x+j*DF_H,norm,DF_H);
    qx_half_rows(w->x,m*DF_H,w->input);
    df_angles(w,pos,m);
    for (unsigned l=0;l<DF_L;++l) {
        qx_df_layer b=df_layer(state->section[l+1],state->q4);
        int rc=df_project_kv(ctx,state,&b,l,pos,m,0);
        if (rc) return rc;
    }
    state->projected+=m;
    return 0;
}

static inline float df_dot(const float *q,const uint16_t *k) {
#if defined(__HVX__)
    HVX_Vector a=Q6_V_vzero(),b=a;
    for (unsigned d=0;d<DF_D;d+=64) {
        HVX_VectorPair x=Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(qx_hvx_load(k+d)));
        a=Q6_Vsf_vadd_VsfVsf(a,Q6_Vsf_vmpy_VsfVsf(qx_hvx_load(q+d),Q6_V_lo_W(x)));
        b=Q6_Vsf_vadd_VsfVsf(b,Q6_Vsf_vmpy_VsfVsf(qx_hvx_load(q+d+32),Q6_V_hi_W(x)));
    }
    return qx_int_total(Q6_Vsf_vadd_VsfVsf(a,b));
#else
    float sum=0;
    for (unsigned d=0;d<DF_D;++d) { __fp16 v; memcpy(&v,k+d,2);sum+=q[d]*v; }
    return sum;
#endif
}
static inline void df_add(float *dst,const uint16_t *v,float scale) {
#if defined(__HVX__)
    HVX_Vector p=qx_hvx_float(scale);
    for (unsigned d=0;d<DF_D;d+=64) {
        HVX_VectorPair x=Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(qx_hvx_load(v+d)));
        qx_hvx_store(dst+d,Q6_Vsf_vadd_VsfVsf(qx_hvx_load(dst+d),Q6_Vsf_vmpy_VsfVsf(p,Q6_V_lo_W(x))));
        qx_hvx_store(dst+d+32,Q6_Vsf_vadd_VsfVsf(qx_hvx_load(dst+d+32),Q6_Vsf_vmpy_VsfVsf(p,Q6_V_hi_W(x))));
    }
#else
    for (unsigned d=0;d<DF_D;++d) { __fp16 y; memcpy(&y,v+d,2);dst[d]+=(float)y*scale; }
#endif
}
typedef struct {
    qx_df_work *w;
    const uint16_t *kv;
    const float *gain;
    unsigned pos,rows;
} df_attention_job;
static void df_attention(void *arg,unsigned worker,unsigned workers) {
    const df_attention_job *job=arg;
    qx_df_work *w=job->w;
    float *scores=w->scores[worker];
    for (unsigned i=worker;i<job->rows*DF_HEADS;i+=workers) {
        unsigned j=i/DF_HEADS,h=i%DF_HEADS,end=job->pos+j+1;
        unsigned first=end>QX_DF_WINDOW?end-QX_DF_WINDOW:0;
        float *q=w->q+i*DF_D,*out=w->attn+i*DF_D;
        const uint16_t *cache=job->kv+(h/8)*DF_D;
        if (job->gain) df_norm_rotate(w,q,job->gain,j);
        float top=-INFINITY,den=0;
        for (unsigned t=first;t<end;++t) {
            float z=df_dot(q,cache+t*2*DF_K)*0.08838834764831845f;
            scores[t-first]=z;top=fmaxf(top,z);
        }
        memset(out,0,DF_D*sizeof(*out));
        for (unsigned t=first;t<end;++t) {
            float p=expf(scores[t-first]-top);
            df_add(out,cache+t*2*DF_K+DF_K,p);
            den+=p;
        }
        float inv=1.0f/den;
        for (unsigned d=0;d<DF_D;++d) out[d]*=inv;
    }
}

#if defined(__hexagon__)
static void df_prepare_queries(void *arg,unsigned worker,unsigned workers) {
    const df_attention_job *job=arg;
    for (unsigned i=worker;i<job->rows*DF_HEADS;i+=workers)
        df_norm_rotate(job->w,job->w->q+i*DF_D,job->gain,i/DF_HEADS);
}
#endif

/* Dynamic kernels are [row,side,tap,group]. Each scalar delta covers
   16 adjacent channels. No sample from the previous block enters row 0. */
#if defined(__HVX__)
static inline HVX_Vector df_tap(const float *x,const float *base,const float *delta) {
    HVX_Vector v=Q6_V_vmux_QVV(Q6_Q_vsetq_R(64),qx_hvx_float(delta[0]),qx_hvx_float(delta[1]));
    return Q6_Vsf_vmpy_VsfVsf(qx_hvx_load(x),Q6_Vsf_vadd_VsfVsf(qx_hvx_load(base),v));
}
#endif
static inline void df_convolve(qx_df_work *w,unsigned m,const float *base,const float *x,
                               unsigned side,float *out) {
    base+=side*2*DF_H;
    for (unsigned j=0;j<m;++j) {
        const float *delta=w->coeff+j*512+side*256;
#if defined(__HVX__)
        for (unsigned d=0;d<DF_H;d+=32) {
            unsigned i=j*DF_H+d;
            HVX_Vector y=df_tap(x+i,base+d,delta+d/16);
            if (j) y=Q6_Vsf_vadd_VsfVsf(y,df_tap(x+i-DF_H,base+DF_H+d,delta+128+d/16));
            if (side) y=Q6_Vsf_vadd_VsfVsf(qx_hvx_load(out+i),y);
            qx_hvx_store(out+i,y);
        }
#else
        for (unsigned d=0;d<DF_H;++d) {
            unsigned i=j*DF_H+d;
            float y=x[i]*(base[d]+delta[d/16]);
            if (j) y+=x[i-DF_H]*(base[DF_H+d]+delta[128+d/16]);
            out[i]=side ? out[i]+y : y;
        }
#endif
    }
}
static int df_prepare(qx_dsp_context *ctx,qx_df_work *w,unsigned q4,unsigned m,const float *norm,
                      const float *base,const uint8_t *projection) {
    for (unsigned j=0;j<m;++j) df_norm(w->tmp+j*DF_H,w->x+j*DF_H,norm,DF_H);
    qx_half_rows(w->tmp,m*DF_H,w->input);
    int rc=df_mat(ctx,q4,projection,m,512,DF_H,w->input,w->coeff);
    if (rc) return rc;
    df_convolve(w,m,base,w->tmp,0,w->proj);
    qx_half_rows(w->proj,m*DF_H,w->input);
    return 0;
}
static int qx_df_forward(qx_dsp_context *ctx,qx_df_state *state,unsigned pos,unsigned m,
                         const float *embeddings,float *hidden,float *features) {
    if (m<2 || m>DF_B || pos!=state->projected || pos>state->limit || m>state->limit-pos) return -1;
    qx_df_work *w=state->work;
    for (unsigned j=0;j<m;++j)
        memcpy(w->x+j*DF_H,embeddings+(j!=0)*DF_H,DF_H*sizeof(float));
    df_angles(w,pos,m);
    for (unsigned l=0;l<DF_L;++l) {
        qx_df_layer b=df_layer(state->section[l+1],state->q4);
        int rc=df_prepare(ctx,w,state->q4,m,b.rn,b.att_base,b.att_conv);
        if (!rc) rc=df_project_kv(ctx,state,&b,l,pos,m,1);
        if (rc) return rc;
        df_attention_job job={w,state->kv[l],b.qn,pos,m};
#if defined(__hexagon__)
        int handled=0;
        if (pos>=32) {
            qx_workers_run(ctx,df_prepare_queries,&job);
            job.gain=NULL; /* The float fallback consumes the same rotated queries. */
            handled=qx_dsp_draft_attention(ctx,job.kv,w->q,w->attn,pos,m);
            if (handled<0) return handled;
        }
        if (!handled) qx_workers_run(ctx,df_attention,&job);
#elif defined(QX_DF_TEST_WORKERS)
        qx_workers_run(ctx,df_attention,&job);
#else
        df_attention(&job,0,1);
#endif
        qx_half_rows(w->attn,m*DF_H,w->input);
        rc=df_mat(ctx,state->q4,b.o,m,DF_H,DF_H,w->input,w->proj);
        if (rc) return rc;
        df_convolve(w,m,b.att_base,w->proj,1,w->x);
        rc=df_prepare(ctx,w,state->q4,m,b.fn,b.ff_base,b.ff_conv);
        if (!rc) rc=df_mat(ctx,state->q4,b.gate,m,2*DF_F,DF_H,w->input,w->gate_up);
        if (rc) return rc;
        for (unsigned j=0;j<m;++j) {
            const float *gate=w->gate_up+j*2*DF_F;
            qx_swiglu_half(gate,gate+DF_F,DF_F,w->input+j*DF_F);
        }
        rc=df_mat(ctx,state->q4,b.down,m,DF_H,DF_F,w->input,w->proj);
        if (rc) return rc;
        df_convolve(w,m,b.ff_base,w->proj,1,w->x);
    }
    const float *final=(const float *)state->section[0]+DF_H;
    const uint8_t *selector=(const uint8_t *)(final+DF_H)+DF_L*df_bytes(DF_H,DF_H,0);
    /* Only masked positions produce draft candidates. */
    for (unsigned j=1;j<m;++j) df_norm(hidden+(j-1)*DF_H,w->x+j*DF_H,final,DF_H);
    qx_half_rows(hidden,(m-1)*DF_H,w->input);
    return df_mat(ctx,0,selector,m-1,QX_DF_RANK,DF_H,w->input,features);
}
#endif
