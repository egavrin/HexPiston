/* A verifier uses the same QSA operation as ordinary decode. The future
   rows, rounding at a padded tile, a new complete index group and rejected
   suffixes must not change any earlier output or compression tail. */
#define QX_SIM_HMX
#include "standalone.inc"
#include "../../model/graph_dsp.c"

enum { LAYER=3, N=QX_DF_VERIFY };
static graph g;
static token_row input[N],rows[N];
static mtp_state mark;
static mtp_prefix prefix;
static float gain[768],initial_tail[128],expected[N][4096],slow[N][4096];
static uint32_t seed=81;
static float sample(void) {
    seed=1664525u*seed+1013904223u;
    return (int32_t)seed*(1.0f/2147483648.0f);
}

static void restore(unsigned pos,unsigned count,unsigned op) {
    g.running=op;
    g.pos=pos;
    g.count=count;
    g.rows=rows;
    memcpy(rows,input,sizeof(rows));
    memcpy(g.attn[LAYER].tail,initial_tail,sizeof(initial_tail));
    memset(g.attn[LAYER].kv+pos*1024,0xff,count*2048);
}
static void check(qx_dsp_context *ctx,unsigned pos,unsigned count) {
    attention_cache *c=g.attn+LAYER;
    for (unsigned i=0;i<pos*1024;++i) c->kv[i]=qx_half_bits(sample());
    for (unsigned i=0;i<qx_qsa_index_floats(g.limit);++i) c->index[i]=sample();
    for (unsigned i=0;i<128;++i) initial_tail[i]=pos%4?sample():0;
    for (unsigned i=0;i<count;++i) {
        token_row *r=input+i;
        for (unsigned d=0;d<8192;++d) r->qkv[d]=1.75f*sample();
        for (unsigned d=0;d<512;++d) {
            r->key[d]=sample();r->value[d]=sample();r->iq[d]=sample();
        }
        for (unsigned d=0;d<128;++d) r->ik[d]=sample();
    }
    unsigned grant=ctx->vtcm_bytes;
    ctx->vtcm_bytes=8192;
    restore(pos,count,QG_VERIFY_START);
    uint64_t tiles=ctx->tiles,start=hexagon_sim_read_pcycles();
    assert(!qsa(ctx,&g,LAYER,gain));
    uint64_t prior=hexagon_sim_read_pcycles()-start;
    assert(ctx->tiles==tiles);
    for (unsigned i=0;i<count;++i) memcpy(slow[i],rows[i].core,sizeof(slow[i]));
    ctx->vtcm_bytes=grant;
    restore(pos,count,QG_VERIFY_START);
    prefix.layers=0;
    memset(prefix.qsa_tail[0],0xff,sizeof(prefix.qsa_tail[0]));
    start=hexagon_sim_read_pcycles();
    assert(!qsa(ctx,&g,LAYER,gain));
    uint64_t batch=hexagon_sim_read_pcycles()-start;
    assert(ctx->tiles>tiles && !pending);
    assert(prefix.layers==(UINT64_C(1)<<LAYER));
    float tail[128];
    memcpy(tail,c->tail,sizeof(tail));
    uint16_t verified_kv[N][1024];
    memcpy(verified_kv,c->kv+pos*1024,count*2048);
    double norm=0,error=0;
    for (unsigned i=0;i<count;++i) {
        memcpy(expected[i],rows[i].core,sizeof(expected[i]));
        for (unsigned d=0;d<4096;++d) {
            double diff=expected[i][d]-slow[i][d];
            norm+=(double)slow[i][d]*slow[i][d];
            error+=diff*diff;
        }
    }
    assert(norm>0 && sqrt(error/norm)<0.005);
    restore(pos,count,QG_DECODE_START);
    g.count=1;
    uint64_t single=0;
    for (unsigned i=0;i<count;++i) {
        g.rows=rows+i; g.pos=pos+i;
        tiles=ctx->tiles;
        start=hexagon_sim_read_pcycles();
        assert(!qsa(ctx,&g,LAYER,gain));
        single+=hexagon_sim_read_pcycles()-start;
        assert(ctx->tiles>tiles);
        assert(!memcmp(g.rows->core,expected[i],sizeof(expected[i])));
        assert(!memcmp(c->kv+g.pos*1024,verified_kv[i],2048));
        assert(!memcmp(c->tail,i+1<count?prefix.qsa_tail[0][i]:tail,sizeof(tail)));
    }
    /* A repeated position may carry different data after rejecting a draft.
       Query angles depend only on position. K/V and tails must be rewritten. */
    restore(pos,count,QG_REPLAY_START);
    rows[0].value[0]=input[0].value[0]+4.0f;
    assert(!qsa(ctx,&g,LAYER,gain));
    assert(memcmp(c->kv+pos*1024,verified_kv[0],2048));
    restore(pos,count,QG_REPLAY_START);
    start=hexagon_sim_read_pcycles();
    assert(!qsa(ctx,&g,LAYER,gain));
    uint64_t repeat=hexagon_sim_read_pcycles()-start;
    for (unsigned i=0;i<count;++i) assert(!memcmp(rows[i].core,expected[i],sizeof(expected[i])));
    assert(!memcmp(c->kv+pos*1024,verified_kv,count*2048));
    assert(!memcmp(c->tail,tail,sizeof(tail)));
    unsigned accepted=count-1;
    restore(pos,accepted,QG_REPLAY_START);
    tiles=ctx->tiles;
    assert(!qsa(ctx,&g,LAYER,gain) && ctx->tiles>tiles);
    for (unsigned i=0;i<accepted;++i) assert(!memcmp(rows[i].core,expected[i],sizeof(expected[i])));
    assert(!memcmp(c->tail,prefix.qsa_tail[0][accepted-1],sizeof(tail)));
    printf("qsa_decode pos=%u rows=%u rel_l2=%.7g hvx=%llu verify=%llu singles=%llu repeat=%llu\n",
           pos,count,sqrt(error/norm),(unsigned long long)prior,
           (unsigned long long)batch,(unsigned long long)single,(unsigned long long)repeat);
    fflush(stdout);
}
int main(void) {
    sim_enable_hmx();
    qx_dsp_context ctx={0};
    int enabled=0;
    assert(!qx_dsp_dense64_workspace(&ctx,2048,&enabled) && enabled);
    worker_count=8;
    g.first=g.last=LAYER; g.limit=QG_CONTEXT; g.mtp=&mark; mark.prefix=&prefix;
    assert(!prepare_cache(&g,LAYER));
    for (unsigned d=0;d<768;++d) gain[d]=1+sample()*0.25f;
    check(&ctx,0,2);
    check(&ctx,29,6);
    check(&ctx,254,4);
    check(&ctx,2046,6);
    check(&ctx,4093,3);
    check(&ctx,3,6);
    check(&ctx,4084,12);
    check(&ctx,4072,24);
    /* First slab visit with unaligned ends, a warm prefix and more
       bitmap words than workers. The next position remains untouched. */
    static prefill_slab slab;
    slab.base=29; slab.count=513;
    g.slab=&slab;
    restore(slab.base,6,QG_SLAB_START);
    memset(g.rotated,0,sizeof(g.rotated));
    qsa_rotation ref;
    qsa_angles(&g,&ref,30);
    assert(!qsa(&ctx,&g,LAYER,gain));
    for (unsigned i=slab.base;i<=slab.base+slab.count;++i) {
        assert(((g.rotated[i/32]>>(i%32))&1)==(i<slab.base+slab.count));
        if (i==slab.base+slab.count) break;
        qsa_rotation_at(&ref,i);
        assert(!memcmp(&ref,g.rotations+i,sizeof(ref)));
    }
    puts("PASS single, verified and replay QSA produce identical outputs, K/V and saved tails");
    return 0;
}
