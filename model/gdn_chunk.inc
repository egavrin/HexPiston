enum { GDN_TOKENS=QX_GDN_TOKENS, GDN_WIDTH=QX_GDN_WIDTH };
_Static_assert(GDN_TOKENS==2*QG_CHUNK,"GDN chunk must contain two graph panels");
typedef struct {
    /* The state update runs after the final use of q and k. */
    union {
        struct { float q[GDN_TOKENS][GDN_WIDTH],k[GDN_TOKENS][GDN_WIDTH]; };
        float update[GDN_WIDTH][GDN_WIDTH];
    };
    float kt[GDN_WIDTH][GDN_TOKENS];
    float kk[GDN_TOKENS][GDN_TOKENS],qk[GDN_TOKENS][GDN_TOKENS];
    float shared_qk[GDN_TOKENS][GDN_TOKENS];
    float delta[GDN_TOKENS][GDN_WIDTH],out[GDN_TOKENS][GDN_WIDTH];
} gdn_chunk_scratch;

static void gdn_prepare(delta_cache *cache,const float *w,unsigned pos,unsigned count,token_row *rows) {
    for (unsigned g=0; g<16; ++g) gdn_prepare_group(cache,w,pos,count,rows,g);
}

/* The chunk form follows MobiInfer e5ecac58707e3ba709070632a5fe7495dff0f381.
   Use a forward solve for the causal delta system and keep the state in FP32. */
static void gdn_update_chunk(delta_cache *cache,const float *w,unsigned pos,token_row *first,
                             token_row *second,gdn_chunk_scratch *s,qx_dsp_context *ctx) {
    const float *a=w+8192*4,*dt=a+32,*norm=dt+32;
    token_row *rows[GDN_TOKENS];
    for (unsigned j=0;j<QG_CHUNK;++j) { rows[j]=first+j; rows[QG_CHUNK+j]=second+j; }
    gdn_prepare(cache,w,pos,QG_CHUNK,first);
    gdn_prepare(cache,w,pos+QG_CHUNK,QG_CHUNK,second);
    /* Tiny grants cannot keep all heads resident. Reuse the Gram matrices
       for both value heads and apply their different decay masks separately. */
    for (unsigned g=0;g<16;++g) for (unsigned h=g;h<32;h+=16) {
        float beta[GDN_TOKENS],decay[GDN_TOKENS],prefix[GDN_TOKENS];
        float carry=1;
        for (unsigned j=0;j<GDN_TOKENS;++j) {
            token_row *r=rows[j];
            const float *q=r->qkv+g*GDN_WIDTH,*k=q+2048;
            beta[j]=qx_sigmoid(r->ba[h]);
            decay[j]=gdn_decay(a[h],r->ba[32+h]+dt[h]);
            prefix[j]=(carry*=decay[j]);
            memcpy(s->q[j],q,sizeof(s->q[j]));
            memcpy(s->k[j],k,sizeof(s->k[j]));
            for (unsigned d=0;d<GDN_WIDTH;++d) s->kt[d][j]=k[d];
        }
        float *state=cache->memory[h][0];
        if (h==g)
            qx_dsp_gdn_matmul_pair(ctx,GDN_TOKENS,GDN_TOKENS,GDN_WIDTH,s->k[0],s->q[0],s->kt[0],s->kk[0],s->shared_qk[0]);
        memcpy(s->qk,s->shared_qk,sizeof(s->qk));
        qx_dsp_gdn_matmul_pair(ctx,GDN_TOKENS,GDN_WIDTH,GDN_WIDTH,s->k[0],s->q[0],state,s->delta[0],s->out[0]);
        for (unsigned j=0;j<GDN_TOKENS;++j) {
            const float *v=rows[j]->qkv+4096+h*GDN_WIDTH;
            float *delta=s->delta[j];
            for (unsigned d=0;d<GDN_WIDTH;++d) delta[d]=v[d]-prefix[j]*delta[d];
            float between=1;
            for (unsigned i=j;i>0;--i) {
                between*=decay[i];
                float coefficient=between*s->kk[j][i-1];
                for (unsigned d=0;d<GDN_WIDTH;++d) delta[d]-=coefficient*s->delta[i-1][d];
                s->qk[j][i-1]*=between;
            }
            for (unsigned i=j+1;i<GDN_TOKENS;++i) s->qk[j][i]=0;
            for (unsigned d=0;d<GDN_WIDTH;++d) delta[d]*=beta[j];
        }
        qx_dsp_gdn_matmul(ctx,GDN_TOKENS,GDN_WIDTH,GDN_TOKENS,s->qk[0],s->delta[0],s->q[0]);
        for (unsigned j=0;j<GDN_TOKENS;++j) {
            float *out=rows[j]->core+h*GDN_WIDTH;
            const float *z=rows[j]->qkv+8192+h*GDN_WIDTH;
            for (unsigned d=0;d<GDN_WIDTH;++d) out[d]=prefix[j]*s->out[j][d]+s->q[j][d];
            gdn_gate(out,norm,z);
        }
        float suffix=1;
        for (unsigned j=GDN_TOKENS;j>0;--j) {
            for (unsigned d=0;d<GDN_WIDTH;++d) s->kt[d][j-1]*=suffix;
            suffix*=decay[j-1];
        }
        qx_dsp_gdn_matmul(ctx,GDN_WIDTH,GDN_WIDTH,GDN_TOKENS,s->kt[0],s->delta[0],s->update[0]);
        for (unsigned i=0;i<GDN_WIDTH;++i) for (unsigned d=0;d<GDN_WIDTH;++d)
            cache->memory[h][i][d]=prefix[GDN_TOKENS-1]*cache->memory[h][i][d]+s->update[i][d];
    }
}
