#include <hmx_hexagon_protos.h>

_Static_assert(QG_CHUNK==32,"one HMX row tile per prefill panel");

/* One 32-token recurrence for all 32 heads. K and Q are shared between
   the two sets of 16 value heads. Each HMX tile holds adjacent row pairs. */
typedef HVX_Vector gdn_panel_tile[16];
typedef struct { gdn_panel_tile hi,lo; } gdn_panel_pair;
typedef struct { gdn_panel_tile hi[4],lo[4]; } gdn_panel_strip;
typedef struct {
    gdn_panel_strip k[16],q[16],kt[16],state[32][4];
    gdn_panel_pair kk[16],qk[16],ks[32][4],qs[32][4];
    gdn_panel_pair causal[32],delta[32][4],decayed[32][4];
    gdn_panel_pair add[32][4][4],read[32][4];
    HVX_Vector tmp[QX_WORKER_MAX][32][4];
    float decay[32][32],beta[32][32],prefix[32][32];
} gdn_panel_scratch;
_Static_assert(sizeof(gdn_panel_tile)==QX_HMX_TILE_BYTES,"packed GDN tile");

typedef struct {
    const gdn_job *job;
    gdn_panel_scratch *s;
    token_row *r;
    unsigned base,first;
} gdn_panel_args;

/* Store Q, K and causal coefficients at 1024x. The corresponding
   right operand (state, deltas or transposed K) stays in model units. */
static inline void gdn_panel_pack_rhs(HVX_Vector x,HVX_Vector y,HVX_Vector *hi,HVX_Vector *lo) {
    HVX_Vector h=Q6_Vhf_vcvt_VsfVsf(x,y);
    HVX_VectorPair rounded=Q6_Wsf_vcvt_Vhf(h);
    *hi=h;
    *lo=Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vsub_VsfVsf(x,Q6_V_lo_W(rounded)),Q6_Vsf_vsub_VsfVsf(y,Q6_V_hi_W(rounded)));
}

static inline void gdn_panel_pack_lhs(HVX_Vector x,HVX_Vector y,HVX_Vector *hi,HVX_Vector *lo) {
    HVX_Vector scale=qx_hvx_float(1024.0f);
    gdn_panel_pack_rhs(Q6_Vsf_vmpy_VsfVsf(scale,x),Q6_Vsf_vmpy_VsfVsf(scale,y),hi,lo);
}

static inline HVX_Vector gdn_panel_rhs_row(const gdn_panel_strip *band,unsigned d,unsigned j) {
    HVX_VectorPair hi=Q6_Wsf_vcvt_Vhf(band->hi[d][j/2]);
    HVX_VectorPair lo=Q6_Wsf_vcvt_Vhf(band->lo[d][j/2]);
    return Q6_Vsf_vadd_VsfVsf(j&1?Q6_V_hi_W(hi):Q6_V_lo_W(hi),j&1?Q6_V_hi_W(lo):Q6_V_lo_W(lo));
}

static void gdn_panel_prepare(void *arg,unsigned index,unsigned workers) {
    gdn_panel_args *a=arg;
    gdn_panel_scratch *s=a->s;
    const gdn_job *job=a->job;
    const float *rate=job->w+8192*4,*dt=rate+32;
    for (unsigned j=index;j<32;j+=workers) {
        token_row *r=a->r+j;
        float alpha[32];
        qx_hvx_store(alpha,Q6_Vsf_vadd_VsfVsf(qx_hvx_load(dt),qx_hvx_load(r->ba+32)));
        gdn_factors(rate,alpha,r->ba,s->decay[j],s->beta[j]);
    }
    for (unsigned g=index;g<16;g+=workers) {
        for (unsigned i=0;i<32;i+=GDN_BLOCK) {
            for (unsigned j=i;j<i+GDN_BLOCK;++j)
                Q6_l2fetch_AP(a->r[j].qkv+128*g,Q6_P_combine_RR(8192,Q6_R_combine_RlRl(512,4)));
            gdn_prepare_group(job->cache,job->w,job->pos+a->base+i,GDN_BLOCK,a->r+i,g);
        }
        for (unsigned d=0;d<4;++d) {
            HVX_Vector lane[32];
            for (unsigned j=0;j<32;j+=2) {
                const float *p=a->r[j].qkv+g*128+d*32,*q=a->r[j+1].qkv+g*128+d*32;
                lane[j]=qx_hvx_load(p+2048); lane[j+1]=qx_hvx_load(q+2048);
                gdn_panel_pack_lhs(qx_hvx_load(p),qx_hvx_load(q),s->q[g].hi[d]+j/2,s->q[g].lo[d]+j/2);
                gdn_panel_pack_lhs(lane[j],lane[j+1],s->k[g].hi[d]+j/2,s->k[g].lo[d]+j/2);
            }
            qx_int_transpose(lane,5);
            for (unsigned j=0;j<32;j+=2) gdn_panel_pack_rhs(lane[j],lane[j+1],s->kt[g].hi[d]+j/2,s->kt[g].lo[d]+j/2);
        }
    }
    if (!a->base) for (unsigned h=index;h<32;h+=workers) {
        const HVX_Vector (*state)[4]=(const void *)job->cache->memory[h];
        for (unsigned i=0;i<128;i+=2) for (unsigned d=0;d<4;++d) {
            HVX_Vector p=state[i][d],q=state[i+1][d];
            gdn_panel_pack_rhs(p,q,s->state[h][d].hi[i/32]+i%32/2,s->state[h][d].lo[i/32]+i%32/2);
        }
    }
}

static inline HVX_Vector gdn_panel_result(const gdn_panel_pair *t,unsigned j) {
    HVX_VectorPair hi=Q6_Wsf_vcvt_Vhf(t->hi[j/2]),lo=Q6_Wsf_vcvt_Vhf(t->lo[j/2]);
    return Q6_Vsf_vadd_VsfVsf(j&1?Q6_V_hi_W(hi):Q6_V_lo_W(hi),
           Q6_Vsf_vmpy_VsfVsf(qx_hvx_float(0x1p-10f),j&1?Q6_V_hi_W(lo):Q6_V_lo_W(lo)));
}

/* For row j, weights[i] is the product of decays from i+1 through j.
   Advancing all 32 lanes avoids division when a product underflows.
   Subtract the initial state's contribution and the previously solved
   deltas, then apply beta. The same weights mask QK for the readout. */
static void gdn_panel_solve(void *arg,unsigned index,unsigned workers) {
    gdn_panel_args *a=arg;
    gdn_panel_scratch *s=a->s;
    static const float basis[64]={[31]=1};
    HVX_Vector (*delta)[4]=s->tmp[index];
    for (unsigned h=a->first+index;h<a->first+16;h+=workers) {
        unsigned g=h%16;
        HVX_Vector weights=Q6_V_vzero(),prior=weights;
        float step=1;
        for (unsigned j=0;j<32;++j) {
            float decay=s->decay[j][h];
            s->prefix[h][j]=(step*=decay);
            HVX_Vector p=qx_hvx_float(step);
            weights=Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(weights,qx_hvx_float(decay)),
                                       qx_hvx_load(basis+31-j));
            HVX_Vector causal=Q6_Vsf_vmpy_VsfVsf(weights,gdn_panel_result(&s->qk[g],j));
            if (j&1) gdn_panel_pack_lhs(prior,causal,s->causal[h].hi+j/2,s->causal[h].lo+j/2);
            prior=causal;
            float factor[32] __attribute__((aligned(128)));
            qx_hvx_store(factor,Q6_Vsf_vmpy_VsfVsf(weights,gdn_panel_result(&s->kk[g],j)));
            HVX_Vector y[4];
#pragma clang loop unroll(full)
            for (unsigned d=0;d<4;++d)
                y[d]=Q6_Vsf_vsub_VsfVsf(qx_hvx_load(a->r[j].qkv+4096+h*128+d*32),
                                     Q6_Vsf_vmpy_VsfVsf(p,gdn_panel_result(&s->ks[h][d],j)));
            for (unsigned i=j;i>0;--i) {
                HVX_Vector b=qx_hvx_float(factor[i-1]);
#pragma clang loop unroll(full)
                for (unsigned d=0;d<4;++d)
                    y[d]=Q6_Vsf_vsub_VsfVsf(y[d],Q6_Vsf_vmpy_VsfVsf(b,delta[i-1][d]));
            }
            HVX_Vector beta=qx_hvx_float(s->beta[j][h]);
#pragma clang loop unroll(full)
            for (unsigned d=0;d<4;++d) delta[j][d]=Q6_Vsf_vmpy_VsfVsf(y[d],beta);
        }
        for (unsigned d=0;d<4;++d) for (unsigned i=0;i<16;++i) {
            gdn_panel_pack_rhs(delta[2*i][d],delta[2*i+1][d],s->delta[h][d].hi+i,s->delta[h][d].lo+i);
            HVX_Vector x=Q6_Vsf_vmpy_VsfVsf(weights,gdn_panel_rhs_row(&s->kt[g],d,2*i));
            HVX_Vector y=Q6_Vsf_vmpy_VsfVsf(weights,gdn_panel_rhs_row(&s->kt[g],d,2*i+1));
            gdn_panel_pack_lhs(x,y,s->decayed[h][d].hi+i,s->decayed[h][d].lo+i);
        }
    }
}

/* Advance the state by K^T diag(weights) delta. Only the last panel
   publishes FP32 state to the cache. Every panel emits its gated rows. */
static void gdn_panel_finish(void *arg,unsigned index,unsigned workers) {
    gdn_panel_args *a=arg;
    gdn_panel_scratch *s=a->s;
    int last=a->base+32==a->job->count;
    const float *norm=a->job->w+8192*4+64;
    for (unsigned h=a->first+index;h<a->first+16;h+=workers) {
        HVX_Vector keep=qx_hvx_float(s->prefix[h][31]);
        HVX_Vector (*dst)[4]=(void *)a->job->cache->memory[h];
        for (unsigned i=0;i<128;i+=2) for (unsigned d=0;d<4;++d) {
            gdn_panel_strip *b=&s->state[h][d];
            gdn_panel_pair *add=&s->add[h][i/32][d];
            HVX_Vector p=Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gdn_panel_rhs_row(b,i/32,i%32),keep),gdn_panel_result(add,i%32));
            HVX_Vector q=Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gdn_panel_rhs_row(b,i/32,i%32+1),keep),gdn_panel_result(add,i%32+1));
            if (last) { dst[i][d]=p; dst[i+1][d]=q; }
            else gdn_panel_pack_rhs(p,q,b->hi[i/32]+i%32/2,b->lo[i/32]+i%32/2);
        }
        for (unsigned j=0;j<32;++j) {
            token_row *r=a->r+j;
            float *out=r->core+h*128;
            HVX_Vector p=qx_hvx_float(s->prefix[h][j]);
            Q6_l2fetch_AP(r->qkv+8192+h*128,Q6_P_combine_RR(512,Q6_R_combine_RlRl(512,1)));
#pragma clang loop unroll(full)
            for (unsigned d=0;d<4;++d) {
                HVX_Vector z=Q6_Vsf_vmpy_VsfVsf(gdn_panel_result(&s->qs[h][d],j),p);
                qx_hvx_store(out+32*d,Q6_Vsf_vadd_VsfVsf(z,gdn_panel_result(&s->read[h][d],j)));
            }
            gdn_gate(out,norm,r->qkv+8192+h*128);
        }
    }
}

/* The first store keeps the FP32 accumulator. Subtract the rounded high
   part with -1024 I and add the high/low cross terms. The two stores give
   H + 2^-10 L. The remaining error is second order in the FP16 residuals. */
static inline void gdn_panel_mm(qx_dsp_context *ctx,const void *lhs,const void *rhs,gdn_panel_pair *out,unsigned tiles) {
    const uint8_t *x=lhs,*y=rhs;
    Q6_mxclracc_hf();
    hmx_mac_span(x,y,tiles);
    Q6_bias_mxmem2_A(ctx->vtcm+5*QX_HMX_TILE_BYTES);
    Q6_mxmem_AR_after_retain_hf(out->hi,0);
    __asm__ volatile("" ::: "memory");
    hmx_mac_span(out->hi,ctx->vtcm+6*QX_HMX_TILE_BYTES,1);
    hmx_mac_span(x+tiles*QX_HMX_TILE_BYTES,y,tiles);
    hmx_mac_span(x,y+tiles*QX_HMX_TILE_BYTES,tiles);
    Q6_bias_mxmem2_A(ctx->vtcm+2*QX_HMX_TILE_BYTES);
    Q6_mxmem_AR_after_hf(out->lo,0);
    __asm__ volatile("" ::: "memory");
    ctx->tiles+=3*tiles+1;
}

static void gdn_panel_project(qx_dsp_context *ctx,gdn_panel_scratch *s,unsigned first) {
    for (unsigned h=first;h<first+16;++h) for (unsigned d=0;d<4;++d) {
        gdn_panel_mm(ctx,&s->k[h%16],&s->state[h][d],&s->ks[h][d],4);
        gdn_panel_mm(ctx,&s->q[h%16],&s->state[h][d],&s->qs[h][d],4);
    }
}

static void gdn_panel_advance(qx_dsp_context *ctx,gdn_panel_scratch *s,unsigned first) {
    for (unsigned h=first;h<first+16;++h) for (unsigned d=0;d<4;++d) {
        gdn_panel_mm(ctx,&s->causal[h],&s->delta[h][d],&s->read[h][d],1);
        for (unsigned j=0;j<4;++j) gdn_panel_mm(ctx,&s->decayed[h][j],&s->delta[h][d],&s->add[h][j][d],1);
    }
}

static int gdn_try_panels(qx_dsp_context *ctx,const gdn_job *job) {
    enum { offset=8*QX_HMX_TILE_BYTES, alignment=4*QX_HMX_TILE_BYTES };
    _Static_assert(sizeof(gdn_panel_scratch)+offset<8u<<20,"GDN panel workspace");
    if (!job->extra || job->count%QG_CHUNK || ctx->vtcm_bytes<offset+sizeof(gdn_panel_scratch) ||
        ((uintptr_t)ctx->vtcm&(alignment-1))) return 0;
    qx_compact_workers *pool=qx_workers_for_dense(ctx);
    if (!pool) return 0;
    gdn_panel_scratch *s=(void *)(ctx->vtcm+offset);
    gdn_panel_args a={.s=s,.job=job};
    uint32_t *scale=(void *)(ctx->vtcm+5*QX_HMX_TILE_BYTES);
    uint16_t *neg=(void *)(ctx->vtcm+6*QX_HMX_TILE_BYTES);
    memset(neg,0,QX_HMX_TILE_BYTES);
    for (unsigned j=0;j<32;++j) {
        scale[j]=0x1400; scale[j+32]=0; /* FP16 2^-10 */
        neg[(j/2)*64+2*j+(j&1)]=0xe400; /* FP16 -1024 */
    }
    for (unsigned base=0;base<job->count;base+=32) {
        a.base=base; a.r=gdn_row(job,base);
        qx_workers_run(ctx,gdn_panel_prepare,&a);
        for (unsigned g=0;g<16;++g) {
            gdn_panel_mm(ctx,&s->k[g],&s->kt[g],&s->kk[g],4);
            gdn_panel_mm(ctx,&s->q[g],&s->kt[g],&s->qk[g],4);
        }
        /* Each half has independent value heads. The vector workers solve
           or finish one half while the matrix unit works on the other. */
        gdn_panel_project(ctx,s,0);
        a.first=0;
        qx_workers_start_job(pool,gdn_panel_solve,&a);
        gdn_panel_project(ctx,s,16);
        qx_workers_join_job(pool);
        a.first=16;
        qx_workers_start_job(pool,gdn_panel_solve,&a);
        gdn_panel_advance(ctx,s,0);
        qx_workers_join_job(pool);
        a.first=0;
        qx_workers_start_job(pool,gdn_panel_finish,&a);
        gdn_panel_advance(ctx,s,16);
        qx_workers_join_job(pool);
        a.first=16;
        qx_workers_run(ctx,gdn_panel_finish,&a);
    }
    return 1;
}
