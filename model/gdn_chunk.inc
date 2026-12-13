enum { GDN_TOKENS=QX_GDN_TOKENS, GDN_WIDTH=QX_GDN_WIDTH };
_Static_assert(GDN_TOKENS==2*QG_CHUNK,"GDN chunk must contain two graph panels");
typedef struct {
    /* Heads g and g+16 read the same q, k and two Gram matrices.
       Keep these immutable until both value heads finish. */
    float q[GDN_TOKENS][GDN_WIDTH],k[GDN_TOKENS][GDN_WIDTH],kt[GDN_WIDTH][GDN_TOKENS];
    float kk[GDN_TOKENS][GDN_TOKENS],qk[GDN_TOKENS][GDN_TOKENS];
    float beta[32][GDN_TOKENS],decay[32][GDN_TOKENS];
    float delta[GDN_TOKENS][GDN_WIDTH];
    union { float out[GDN_TOKENS][GDN_WIDTH],scaled[GDN_WIDTH][GDN_TOKENS]; };
    union {
        struct { float causal[GDN_TOKENS][GDN_TOKENS],readout[GDN_TOKENS][GDN_WIDTH]; };
        float update[GDN_WIDTH][GDN_WIDTH];
    };
} gdn_chunk_scratch;

typedef struct {
    delta_cache *cache;
    const float *w;
    unsigned pos;
    token_row **rows;
    gdn_chunk_scratch *s;
} gdn_chunk_job;

static void gdn_prepare_chunk(void *arg,unsigned index,unsigned workers) {
    const gdn_chunk_job *job=arg;
    const float *a=job->w+8192*4,*dt=a+32;
    for (unsigned g=index;g<16;g+=workers) {
        /* A single worker owns all four convolution rings of this group.
           The two panels need to advance those rings in causal order. */
        for (unsigned j=0;j<GDN_TOKENS;j+=QG_CHUNK)
            gdn_prepare_group(job->cache,job->w,job->pos+j,QG_CHUNK,job->rows[j],g);
    }
    /* Head groups write Q/K/V and do not modify the projected gate rows.
       Distribute the 32-lane gate evaluation by time across the same job. */
    for (unsigned j=index;j<GDN_TOKENS;j+=workers) {
        token_row *r=job->rows[j];
#if defined(__HVX__)
        float alpha[32],decay[32],beta[32];
        qx_hvx_store(alpha,Q6_Vsf_vadd_VsfVsf(qx_hvx_load(r->ba+32),qx_hvx_load(dt)));
        gdn_factors(a,alpha,r->ba,decay,beta);
        for (unsigned h=0;h<32;++h) {
            job->s->decay[h][j]=decay[h];
            job->s->beta[h][j]=beta[h];
        }
#else
        for (unsigned h=0;h<32;++h) {
            job->s->beta[h][j]=qx_sigmoid(r->ba[h]);
            job->s->decay[h][j]=gdn_decay(a[h],r->ba[32+h]+dt[h]);
        }
#endif
    }
}

/* All rows are independent once every query has its unnormalized readout. */
static void gdn_gate_chunk(void *arg,unsigned index,unsigned workers) {
    const gdn_chunk_job *job=arg;
    const float *norm=job->w+8192*4+64;
    for (unsigned j=index;j<GDN_TOKENS;j+=workers)
        for (unsigned h=0;h<32;++h)
            gdn_gate(job->rows[j]->core+h*GDN_WIDTH,norm,job->rows[j]->qkv+8192+h*GDN_WIDTH);
}

static void gdn_transpose_keys(gdn_chunk_scratch *s) {
#if defined(__HVX__)
    for (unsigned j=0;j<GDN_TOKENS;j+=32) for (unsigned d=0;d<GDN_WIDTH;d+=32) {
        HVX_Vector block[32];
        for (unsigned i=0;i<32;++i) block[i]=qx_hvx_load(&s->k[j+i][d]);
        qx_int_transpose(block,5);
        for (unsigned i=0;i<32;++i) qx_hvx_store(&s->kt[d+i][j],block[i]);
    }
#else
    for (unsigned d=0;d<GDN_WIDTH;++d)
        for (unsigned j=0;j<GDN_TOKENS;++j) s->kt[d][j]=s->k[j][d];
#endif
}

#if defined(__HVX__)
/* Each lane i accumulates the product of decays after row i. Seed the
   diagonal with one, leaving all future entries zero. Division by an
   underflowed cumulative product is unsafe. The readout is dead here. */
static void gdn_triangle(gdn_chunk_scratch *s,unsigned h) {
    static const float diagonal[64]={[31]=1};
    HVX_Vector lo=Q6_V_vzero(),hi=lo;
    for (unsigned j=0;j<GDN_TOKENS;++j) {
        HVX_Vector d=qx_hvx_float(s->decay[h][j]);
        HVX_Vector one=qx_hvx_load(diagonal+31-(j&31));
        lo=Q6_Vsf_vmpy_VsfVsf(lo,d);
        hi=Q6_Vsf_vmpy_VsfVsf(hi,d);
        if (j<32) lo=Q6_V_vor_VV(lo,one);
        else hi=Q6_V_vor_VV(hi,one);
        qx_hvx_store(s->causal[j],Q6_Vsf_vmpy_VsfVsf(lo,qx_hvx_load(s->qk[j])));
        qx_hvx_store(s->causal[j]+32,Q6_Vsf_vmpy_VsfVsf(hi,qx_hvx_load(s->qk[j]+32)));
        qx_hvx_store(s->readout[j],Q6_Vsf_vmpy_VsfVsf(lo,qx_hvx_load(s->kk[j])));
        qx_hvx_store(s->readout[j]+32,Q6_Vsf_vmpy_VsfVsf(hi,qx_hvx_load(s->kk[j]+32)));
    }
}
#endif

/* The triangular solve is serial in time, independent in each of 128
   channels. Preserve the reverse order of the earlier-delta corrections. */
static void gdn_solve_row(gdn_chunk_scratch *s,unsigned h,unsigned j,const float *v,float prefix) {
    float *delta=s->delta[j];
#if defined(__HVX__)
    HVX_Vector y[4],scale=qx_hvx_float(prefix);
    for (unsigned d=0;d<4;++d) y[d]=Q6_Vsf_vsub_VsfVsf(qx_hvx_load(v+32*d),
        Q6_Vsf_vmpy_VsfVsf(scale,qx_hvx_load(delta+32*d)));
#pragma clang loop unroll_count(4)
    for (unsigned i=j;i>0;--i) {
        HVX_Vector c=qx_hvx_float(s->readout[j][i-1]);
#pragma clang loop unroll(full)
        for (unsigned d=0;d<4;++d)
            y[d]=Q6_Vsf_vsub_VsfVsf(y[d],Q6_Vsf_vmpy_VsfVsf(c,qx_hvx_load(s->delta[i-1]+32*d)));
    }
    HVX_Vector beta=qx_hvx_float(s->beta[h][j]);
    for (unsigned d=0;d<4;++d) qx_hvx_store(delta+32*d,Q6_Vsf_vmpy_VsfVsf(y[d],beta));
#else
    float *causal=s->causal[j];
    for (unsigned d=0;d<GDN_WIDTH;++d) delta[d]=v[d]-prefix*delta[d];
    float between=1;
    for (unsigned i=j;i>0;--i) {
        between*=s->decay[h][i];
        float coefficient=between*s->kk[j][i-1];
        for (unsigned d=0;d<GDN_WIDTH;++d) delta[d]-=coefficient*s->delta[i-1][d];
        causal[i-1]=s->qk[j][i-1]*between;
    }
    causal[j]=s->qk[j][j];
    memset(causal+j+1,0,(GDN_TOKENS-j-1)*sizeof(float));
    for (unsigned d=0;d<GDN_WIDTH;++d) delta[d]*=s->beta[h][j];
#endif
}

static void gdn_scaled_sum(float *dst,const float *x,float scale,const float *y,unsigned n) {
#if defined(__HVX__)
    HVX_Vector mul=qx_hvx_float(scale);
    for (unsigned i=0;i<n;i+=32) qx_hvx_store(dst+i,
        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(mul,qx_hvx_load(x+i)),qx_hvx_load(y+i)));
#else
    for (unsigned i=0;i<n;++i) dst[i]=scale*x[i]+y[i];
#endif
}

/* Keep the recurrent state in FP32. The chunk formulation follows
   MobiInfer e5ecac58707e3ba709070632a5fe7495dff0f381. */
static void gdn_update_chunk(delta_cache *cache,const float *w,unsigned pos,token_row *first,
                             token_row *second,gdn_chunk_scratch *s,qx_dsp_context *ctx) {
    token_row *rows[GDN_TOKENS];
    for (unsigned j=0;j<QG_CHUNK;++j) { rows[j]=first+j;rows[QG_CHUNK+j]=second+j; }
    gdn_chunk_job job={cache,w,pos,rows,s};
    if (ctx) qx_workers_run(ctx,gdn_prepare_chunk,&job);
    else gdn_prepare_chunk(&job,0,1);
    for (unsigned g=0;g<16;++g) {
        for (unsigned j=0;j<GDN_TOKENS;++j) {
            const float *q=rows[j]->qkv+g*GDN_WIDTH;
            memcpy(s->q[j],q,sizeof(s->q[j]));
            memcpy(s->k[j],q+2048,sizeof(s->k[j]));
        }
        gdn_transpose_keys(s);
        qx_dsp_gdn_matmul_pair(ctx,GDN_TOKENS,GDN_TOKENS,GDN_WIDTH,s->k[0],s->q[0],s->kt[0],s->kk[0],s->qk[0]);
        for (unsigned h=g;h<32;h+=16) {
            float prefix[GDN_TOKENS],suffix[GDN_TOKENS],carry=1;
            float *state=cache->memory[h][0];
            qx_dsp_gdn_matmul_pair(ctx,GDN_TOKENS,GDN_WIDTH,GDN_WIDTH,s->k[0],s->q[0],state,s->delta[0],s->out[0]);
#if defined(__HVX__)
            gdn_triangle(s,h);
#endif
            for (unsigned j=0;j<GDN_TOKENS;++j) {
                prefix[j]=(carry*=s->decay[h][j]);
                gdn_solve_row(s,h,j,rows[j]->qkv+4096+h*GDN_WIDTH,prefix[j]);
            }
            qx_dsp_gdn_matmul(ctx,GDN_TOKENS,GDN_WIDTH,GDN_TOKENS,s->causal[0],s->delta[0],s->readout[0]);
            for (unsigned j=0;j<GDN_TOKENS;++j) {
                float *out=rows[j]->core+h*GDN_WIDTH;
                gdn_scaled_sum(out,s->out[j],prefix[j],s->readout[j],GDN_WIDTH);
            }
            carry=1;
            for (unsigned j=GDN_TOKENS;j>0;--j) { suffix[j-1]=carry;carry*=s->decay[h][j-1]; }
            for (unsigned d=0;d<GDN_WIDTH;++d) {
#if defined(__HVX__)
                for (unsigned j=0;j<GDN_TOKENS;j+=32) qx_hvx_store(s->scaled[d]+j,
                    Q6_Vsf_vmpy_VsfVsf(qx_hvx_load(s->kt[d]+j),qx_hvx_load(suffix+j)));
#else
                for (unsigned j=0;j<GDN_TOKENS;++j) s->scaled[d][j]=s->kt[d][j]*suffix[j];
#endif
            }
            qx_dsp_gdn_matmul(ctx,GDN_WIDTH,GDN_WIDTH,GDN_TOKENS,s->scaled[0],s->delta[0],s->update[0]);
            gdn_scaled_sum(state,state,prefix[GDN_TOKENS-1],s->update[0],GDN_WIDTH*GDN_WIDTH);
        }
    }
    if (ctx) qx_workers_run(ctx,gdn_gate_chunk,&job);
    else gdn_gate_chunk(&job,0,1);
}

#ifdef QG_GDN_HVX
/* A worker owns two complete heads per Q/K group. Only the first row
   reads the old FP32 state, and only the last one writes it back. */
typedef struct {
    delta_cache *cache;
    const float *w;
    unsigned pos;
    token_row *panel[2];
    float (*local)[128][128];
} gdn_vtcm_job;
static void gdn_vtcm_heads(void *arg,unsigned index,unsigned workers) {
    const gdn_vtcm_job *job=arg;
    const float *a=job->w+8192*4,*dt=a+32,*norm=dt+32;
    float (*local)[128]=job->local[index];
    for (unsigned g=index;g<16;g+=workers) {
        for (unsigned i=0;i<2;++i)
            gdn_prepare_group(job->cache,job->w,job->pos+i*QG_CHUNK,QG_CHUNK,job->panel[i],g);
        for (unsigned h=g;h<32;h+=16) {
            HVX_Vector carry[4];
            float (*memory)[128]=job->cache->memory[h];
            for (unsigned j=0;j<GDN_TOKENS;++j) {
                token_row *r=job->panel[j/QG_CHUNK]+j%QG_CHUNK;
                const float *q=r->qkv+128*g,*k=q+2048,*v=r->qkv+4096+128*h;
                float *out=r->core+128*h;
                float beta=qx_sigmoid(r->ba[h]),decay=gdn_decay(a[h],r->ba[h+32]+dt[h]);
                const float *next=j+1<GDN_TOKENS?
                    job->panel[(j+1)/QG_CHUNK][(j+1)%QG_CHUNK].qkv+2048+128*g:NULL;
                gdn_recurrence_from_hvx(next?local:memory,j?local:memory,q,k,v,beta,decay,
                                        out,NULL,next,carry,j!=0,1);
                gdn_gate(out,norm,v+4096);
            }
        }
    }
}
static int gdn_vtcm_chunk(qx_dsp_context *ctx,delta_cache *cache,const float *w,unsigned pos,
                          token_row *first,token_row *second) {
    if (!ctx || !ctx->locked || !ctx->vtcm ||
        ctx->vtcm_bytes<QX_GDN_HMX_WORKSPACE+QX_WORKER_MAX*sizeof(cache->memory[0])) return 0;
    gdn_vtcm_job job={cache,w,pos,{first,second},(void *)(ctx->vtcm+QX_GDN_HMX_WORKSPACE)};
    qx_workers_run(ctx,gdn_vtcm_heads,&job);
    return 1;
}
#endif
