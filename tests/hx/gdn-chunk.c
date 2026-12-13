/* Full 64-token GDN transition with nonzero recurrent and convolution
   state, all 16 Q/K groups, 32 distinct gates and the production HMX
   operators. The reference advances the same state one token at a time. */
#define QX_SIM_HMX
#define QX_SIM_EXTENDED
#include "standalone.inc"
#include "../../model/graph_dsp.c"

static token_row serial[64],chunk[64],resident_rows[64];
static _Alignas(128) delta_cache seed_state,final_state,resident_state;
static gdn_chunk_scratch scratch;
static float w[8192*4+32+32+128];
static uint32_t seed=0x9e3779b9u;
static float sample(float scale) {
    seed=1664525u*seed+1013904223u;
    return scale*((float)(seed>>8)*0x1p-23f-1);
}

static double error(const float *actual,const float *expected,unsigned n) {
    double diff=0,norm=0;
    for (unsigned i=0;i<n;++i) {
        double d=actual[i]-expected[i];
        diff+=d*d;norm+=(double)expected[i]*expected[i];
    }
    assert(isfinite(diff) && norm>0);
    return sqrt(diff/norm);
}
/* All 32 gate lanes matter. Stress softplus at either tail, slow decay,
   abrupt resets, nonuniform time steps and a mix of large and tiny logits.
   The scalar recurrence below remains the independent end-to-end oracle. */
static void check_factors(void) {
    float alpha[32],rates[32],beta[32],zs[32],decay[32];
    double worst=0;
    static const float edge[]={-120,-90,-60,-30,-16,-5,-1,-1e-5f,0,1e-5f,1,5,16,30,60,90,120};
    for (unsigned j=0;j<256;++j) {
        for (unsigned h=0;h<32;++h) {
            rates[h]=-ldexpf(1,(int)((h+3*j)%23)-16);
            alpha[h]=j<32?edge[(h+j)%17]:sample(26);
            zs[h]=j<32?edge[(31-h+j)%17]:sample(18);
        }
        gdn_factors(rates,alpha,zs,decay,beta);
        for (unsigned h=0;h<32;++h) {
            assert(isfinite(decay[h]) && decay[h]>=0 && decay[h]<=1.000001f);
            assert(isfinite(beta[h]) && beta[h]>=0 && beta[h]<=1.000001f);
            worst=fmax(worst,fabs(decay[h]-gdn_decay(rates[h],alpha[h])));
            worst=fmax(worst,fabs(beta[h]-qx_sigmoid(zs[h])));
        }
    }
    printf("gates=8192 max_abs=%.9g\n",worst);
    assert(worst<2e-6);
}
/* Feed two nonadjacent row allocations into the production scheduler.
   Save the serial result before reusing each input for the next panel. */
static void check_group(qx_dsp_context *ctx,unsigned grant) {
    enum { PANELS=8, COUNT=PANELS*QG_CHUNK };
    static token_row extra[COUNT-QG_CHUNK];
    static float expected[COUNT][4096];
    static prefill_slab slab;
    static graph g;
    const unsigned base=267;
    int matrix=grant==VTCM_BYTES;
    ctx->vtcm_bytes=grant;
    uint64_t tiles=ctx->tiles;
    resident_state=seed_state;
    g.rows=resident_rows; g.pos=base; g.delta[0]=&resident_state;
    g.count=QG_CHUNK; g.slab=&slab; g.running=QG_SLAB_START;
    slab.phase=SLAB_PREFIX; slab.extra_rows=extra; slab.group_panels=PANELS;
    slab.gdn_scratch=&scratch;
    slab.gdn_hmx_chunks=0;
    for (unsigned p=0;p<PANELS;++p) {
        token_row *panel=slab_group_rows(&g,p);
        for (unsigned j=0;j<QG_CHUNK;++j) {
            for (unsigned i=0;i<12288;++i) panel[j].qkv[i]=sample(1.7f);
            for (unsigned h=0;h<64;++h) panel[j].ba[h]=sample(13);
            if (matrix && p) for (unsigned h=0;h<32;h+=4) {
                panel[j].ba[32+h]=-120;
                panel[j].ba[33+h]=120;
            }
        }
        memcpy(serial,panel,QG_CHUNK*sizeof(*panel));
        /* A single step always takes a fresh dot product. This oracle
           never uses the fused next-key reduction or its carry. */
        for (unsigned j=0;j<QG_CHUNK;++j) {
            gdn_update(NULL,&seed_state,w,base+p*QG_CHUNK+j,1,serial+j);
            memcpy(expected[p*QG_CHUNK+j],serial[j].core,sizeof(serial[j].core));
        }
    }
    unsigned at=QX_GDN_HMX_WORKSPACE,stop=at+2*QX_WORKER_MAX*sizeof(seed_state.memory[0]);
    if (matrix) { at=16384; stop=grant-1; }
    ctx->vtcm[at-1]=ctx->vtcm[stop]=0xab;
    sim_worker_runs=0;
    unsigned long long start=hexagon_sim_read_pcycles();
    assert(!gdn_group(ctx,&g,0,w));
    printf("GDN panels=%u launches=%u pcycles=%llu\n",PANELS,sim_worker_runs,hexagon_sim_read_pcycles()-start);
    assert(ctx->vtcm[at-1]==0xab && ctx->vtcm[stop]==0xab && !pending);
    if (matrix) {
        assert(slab.gdn_hmx_chunks==PANELS/2 && ctx->tiles-tiles==PANELS*6304);
        assert(!memcmp(resident_state.conv,seed_state.conv,sizeof(seed_state.conv)));
        double max_row=0,max_head=0;
        for (unsigned j=0;j<COUNT;++j) {
            token_row *r=slab_group_rows(&g,j/QG_CHUNK)+j%QG_CHUNK;
            max_row=fmax(max_row,error(r->core,expected[j],4096));
        }
        for (unsigned h=0;h<32;++h)
            max_head=fmax(max_head,error(resident_state.memory[h][0],seed_state.memory[h][0],128*128));
        printf("HMX group max_output_rel_l2=%.9g max_state_rel_l2=%.9g\n",max_row,max_head);
        assert(max_row<1e-4 && max_head<1e-4);
        return;
    }
    assert(ctx->tiles==tiles);
    assert(!slab.gdn_hmx_chunks && !memcmp(&resident_state,&seed_state,sizeof(seed_state)));
    for (unsigned j=0;j<COUNT;++j)
        assert(!memcmp(slab_group_rows(&g,j/QG_CHUNK)[j%QG_CHUNK].core,expected[j],sizeof(expected[j])));
    assert(sim_worker_runs==1);
}

int main(void) {
    sim_enable_hmx();
    qx_dsp_context ctx={0};
    int enabled=0;
    assert(!qx_dsp_gdn_workspace(&ctx,&enabled) && enabled);
    worker_count=8;
    for (unsigned j=0;j<64;++j) {
        for (unsigned i=0;i<12288;++i) serial[j].qkv[i]=sample(2);
        for (unsigned h=0;h<64;++h) serial[j].ba[h]=sample(8);
    }
    for (unsigned i=0;i<8192*4;++i) w[i]=sample(0.7f);
    for (unsigned h=0;h<32;++h) {
        w[8192*4+h]=-ldexpf(1.0f,(int)(h%10)-8);
        w[8192*4+32+h]=sample(0.7f);
        for (unsigned i=0;i<128;++i) for (unsigned d=0;d<128;++d)
            seed_state.memory[h][i][d]=sample(0.08f);
    }
    for (unsigned d=0;d<128;++d) w[8192*4+64+d]=0.5f+sample(0.25f);
    for (unsigned j=0;j<4;++j) for (unsigned c=0;c<8192;++c)
        seed_state.conv[j][c]=sample(2);
    memcpy(chunk,serial,sizeof(chunk));
    final_state=seed_state;
    resident_state=seed_state;
    memcpy(resident_rows,serial,sizeof(serial));
    unsigned actual=ctx.vtcm_bytes;
    ctx.vtcm_bytes=QX_GDN_HMX_WORKSPACE;
    assert(!gdn_try_vtcm(&ctx,(gdn_job){&resident_state,w,123,64,resident_rows,.extra=resident_rows+32}));
    assert(!memcmp(&seed_state,&resident_state,sizeof(seed_state)));
    assert(!memcmp(resident_rows,serial,sizeof(serial)));
    /* Leave the last vector of the second set of head states outside the grant.
       A refusal must not consume convolution history or advance any head. */
    ctx.vtcm_bytes+=2*QX_WORKER_MAX*sizeof(seed_state.memory[0])-128;
    assert(!gdn_try_vtcm(&ctx,(gdn_job){&resident_state,w,123,64,resident_rows,.extra=resident_rows+32}));
    assert(!memcmp(&seed_state,&resident_state,sizeof(seed_state)));
    assert(!memcmp(resident_rows,serial,sizeof(serial)));
    ctx.vtcm_bytes=actual;
    unsigned long long v0=hexagon_sim_read_pcycles();
    assert(gdn_try_vtcm(&ctx,(gdn_job){&resident_state,w,123,64,resident_rows,.extra=resident_rows+32}));
    printf("vtcm rows=64 heads=32 pcycles=%llu\n",hexagon_sim_read_pcycles()-v0);
    unsigned long long t0=hexagon_sim_read_pcycles();
    gdn_update_chunk(&final_state,w,123,chunk,chunk+32,&scratch,&ctx);
    unsigned long long t1=hexagon_sim_read_pcycles();
    printf("chunk rows=64 heads=32 tiles=%llu pcycles=%llu\n",(unsigned long long)ctx.tiles,t1-t0);
    fflush(stdout);
    gdn_update(NULL,&seed_state,w,123,32,serial);
    gdn_update(NULL,&seed_state,w,155,32,serial+32);
    assert(!memcmp(seed_state.conv,final_state.conv,sizeof(seed_state.conv)));
    assert(!memcmp(&resident_state,&seed_state,sizeof(seed_state)));
    for (unsigned j=0;j<64;++j)
        assert(!memcmp(resident_rows[j].core,serial[j].core,sizeof(serial[j].core)));
    for (unsigned j=0;j<64;++j)
        assert(!memcmp(resident_rows[j].qkv,serial[j].qkv,sizeof(serial[j].qkv)));
    double max_row=0,max_head=0;
    for (unsigned j=0;j<64;++j) max_row=fmax(max_row,error(chunk[j].core,serial[j].core,4096));
    for (unsigned h=0;h<32;++h)
        max_head=fmax(max_head,error(final_state.memory[h][0],seed_state.memory[h][0],128*128));
    printf("max_output_rel_l2=%.8g max_state_rel_l2=%.8g\n",max_row,max_head);
    assert(max_row<1e-4 && max_head<1e-4 && !pending);
    check_factors();
    // Continue the same nonzero state with a second, very different chunk.
    // Alternating exact underflow and unity must not need reciprocal decays.
    for (unsigned j=0;j<64;++j) {
        for (unsigned i=0;i<12288;++i) serial[j].qkv[i]=sample(1.7f);
        for (unsigned h=0;h<32;++h) {
            serial[j].ba[h]=(h%3?sample(10):100);
            serial[j].ba[32+h]=h%4==0?-120:h%4==1?120:sample(30);
        }
    }
    memcpy(chunk,serial,sizeof(chunk));
    memcpy(resident_rows,serial,sizeof(serial));
    worker_count=4;
    assert(gdn_try_vtcm(&ctx,(gdn_job){&resident_state,w,187,64,resident_rows,.extra=resident_rows+32}));
    worker_count=8;
    gdn_update_chunk(&final_state,w,187,chunk,chunk+32,&scratch,&ctx);
    gdn_update(NULL,&seed_state,w,187,32,serial);
    gdn_update(NULL,&seed_state,w,219,32,serial+32);
    assert(!memcmp(seed_state.conv,final_state.conv,sizeof(seed_state.conv)));
    assert(!memcmp(&resident_state,&seed_state,sizeof(seed_state)));
    for (unsigned j=0;j<64;++j)
        assert(!memcmp(resident_rows[j].core,serial[j].core,sizeof(serial[j].core)));
    for (unsigned j=0;j<64;++j)
        assert(!memcmp(resident_rows[j].qkv,serial[j].qkv,sizeof(serial[j].qkv)));
    for (unsigned j=0;j<64;++j) max_row=fmax(max_row,error(chunk[j].core,serial[j].core,4096));
    for (unsigned h=0;h<32;++h)
        max_head=fmax(max_head,error(final_state.memory[h][0],seed_state.memory[h][0],128*128));
    printf("two_chunks max_output_rel_l2=%.8g max_state_rel_l2=%.8g\n",max_row,max_head);
    assert(max_row<1e-4 && max_head<1e-4 && !pending);
    check_group(&ctx,4u<<20);
    assert(actual==VTCM_BYTES);
    check_group(&ctx,actual);
    assert(!qx_dsp_release(&ctx));
    puts("PASS GDN recurrent state, causal convolution and all 128 rows");
    return 0;
}
