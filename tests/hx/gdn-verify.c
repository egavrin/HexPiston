/* A verifier must leave exactly the state of a one-token-at-a-time run.
   Start from populated, different layer states. Cover every rejected suffix,
   ring wrap, full commit and a rewind when the optional prefix is lost.
   A stale gate or a partially overwritten shadow can corrupt only a later
   token, so compare every convolution slot and every FP32 state element. */
#ifdef __hexagon__
#define QX_SIM_HMX
#include "standalone.inc"
#include "../../model/graph_dsp.c"
#define TICKS() hexagon_sim_read_pcycles()
static qx_dsp_context device;
#define CTX (&device)
#else
#define main graph_fixture_main
#include "../model/slab-graph.c"
#undef main
#define CTX NULL
#define TICKS() 0
#endif

static graph state;
static df_session draft;
static delta_cache initial,expected;
#ifdef __hexagon__
/* The standalone simulator heap cannot hold both sets plus the prefix.
   Exercise real allocations for the first live state and every shadow. */
static delta_cache static_live[29] __attribute__((aligned(128)));
#endif
static token_row raw[QX_DF_VERIFY],rows[QX_DF_VERIFY],reference[QX_DF_VERIFY];
static float weights[8192*4+32+32+128],ple_history[9][QG_X];
static unsigned rng=81;
static float draw(void) {
    rng=rng*1664525u+1013904223u;
    return (int32_t)rng*0x1p-31f;
}
static void seed_layer(delta_cache *s,unsigned layer) {
    *s=initial;
    s->memory[layer%32][layer][0]=0.05f*(float)layer;
    s->conv[2][layer]=-(float)layer;
}
static void exercise(unsigned base,unsigned count,unsigned used) {
    graph *g=&state;
    mtp_state *tx=g->mtp;
    g->pos=base; g->count=count; g->running=0;
    tx->replay_limit=0;
    for (unsigned l=0;l<40;++l) if (l%4!=3) {
        state.bank[l].data=(uint8_t *)weights;
        seed_layer(g->delta[l],l);
        memset(tx->saved[l],0xff,sizeof(delta_cache));
    }
    qg_request mark={.rows=count};
    unsigned long long start=TICKS();
    assert(!mtp_command(CTX,g,QG_VERIFY_MARK,&mark,NULL,0,0));
    unsigned long long marked=TICKS();
    tx->prefix=calloc(1,sizeof(mtp_prefix));
    assert(tx->prefix);
    g->running=QG_VERIFY_START;
    unsigned long long verified=0;
    for (unsigned l=0;l<40;++l) {
        if (l%4==3) { tx->prefix->layers|=UINT64_C(1)<<l; continue; }
        memcpy(rows,raw,count*sizeof(*rows));
        unsigned long long t=TICKS();
        assert(!gdn(CTX,g,l,weights));
        verified+=TICKS()-t;
        seed_layer(&expected,l);
        memcpy(reference,raw,count*sizeof(*raw));
        for (unsigned j=0;j<count;++j) {
            gdn_update(CTX,&expected,weights,base+j,1,reference+j);
            assert(!memcmp(reference[j].core,rows[j].core,sizeof(rows[j].core)));
        }
        assert(!memcmp(&expected,g->delta[l],sizeof(expected)));
    }
    /* Eviction of a parameter window after its use must not force a
       second target run or leave a dangling reference in the prefix. */
    for (unsigned l=0;l<40;++l) {
        state.bank[l].data=NULL;
        ++state.bank[l].used;
    }
    assert(mtp_prefix_available(g));
    g->running=0; g->pos=base+count; tx->resident_verified=1;
    for (unsigned j=1;j<count;++j) tx->picks[j-1]=rows[j].token;
    if (!used) assert(mtp_release_prefix(g));
    unsigned op=!used?QG_VERIFY_REWIND:used==count?QG_VERIFY_COMMIT:QG_VERIFY_PREFIX_COMMIT;
    qg_request finish={.rows=used,.start=base,.layer=g->epoch};
    unsigned long long end=TICKS();
    assert(!mtp_command(CTX,g,op,&finish,NULL,0,0));
    unsigned long long committed=TICKS();
    assert(!tx->prefix && !tx->verifying && !tx->resident_verified && g->pos==base+used);
    for (unsigned l=0;l<40;++l) if (l%4!=3) {
        seed_layer(&expected,l);
        memcpy(reference,raw,count*sizeof(*raw));
        for (unsigned j=0;j<used;++j) gdn_update(CTX,&expected,weights,base+j,1,reference+j);
        assert(!memcmp(&expected,g->delta[l],sizeof(expected)));
        assert(g->delta[l]!=tx->saved[l]);
    }
    printf("PASS GDN layers=30 base=%u verify=%u commit=%u prefix_bytes=%u mark=%llu run=%llu finish=%llu\n",
           base,count,used,(unsigned)sizeof(mtp_prefix),marked-start,verified,committed-end);
    fflush(stdout);
}
int main(void) {
    state.limit=QG_CONTEXT; state.last=39; state.df=&draft;
    state.rows=rows; state.ple_history=ple_history; state.epoch=7;
    for (unsigned l=0;l<40;++l) if (l%4!=3) {
#ifdef __hexagon__
        if (l) state.delta[l]=static_live+mtp_gdn_index(l)-1;
#endif
        assert(!prepare_cache(&state,l));
        state.bank[l].used=l+1;
    }
    assert(!mtp_command(CTX,&state,QG_MTP_ENABLE,&(qg_request){0},NULL,0,0));
#ifdef __hexagon__
    /* Aligned vector loads must be safe on production heap allocations,
       both before and after mark swaps the two recurrent states. */
    for (unsigned l=0;l<40;++l) if (l%4!=3) {
        assert(!((uintptr_t)state.delta[l]->memory&127));
        assert(!((uintptr_t)state.mtp->saved[l]->memory&127));
    }
#endif
    for (unsigned i=0;i<8192*4;++i) weights[i]=draw();
    for (unsigned h=0;h<32;++h) {
        weights[8192*4+h]=-ldexpf(1,(int)(h%16)-9);
        weights[8192*4+32+h]=draw();
        for (unsigned i=0;i<128;++i) for (unsigned d=0;d<128;++d)
            initial.memory[h][i][d]=draw()*0.08f;
    }
    for (unsigned i=0;i<128;++i) weights[8192*4+64+i]=0.5f+0.3f*draw();
    for (unsigned j=0;j<4;++j) for (unsigned i=0;i<8192;++i) initial.conv[j][i]=draw();
    for (unsigned j=0;j<QX_DF_VERIFY;++j) {
        raw[j].token=70+j;
        for (unsigned i=0;i<12288;++i) raw[j].qkv[i]=draw()*2;
        for (unsigned i=0;i<64;++i) raw[j].ba[i]=draw()*9;
    }
#ifdef __hexagon__
    sim_enable_hmx();
    worker_count=8;
    exercise(4090,6,3);
#else
    for (unsigned n=2;n<=QX_DF_VERIFY;++n)
        for (unsigned used=0;used<=n;++used) exercise(509+n+used,n,used);
#endif
    for (unsigned l=0;l<40;++l) if (l%4!=3) {
        delta_cache *fixed=NULL;
#ifdef __hexagon__
        if (l) fixed=static_live+mtp_gdn_index(l)-1;
#endif
        if (state.delta[l]!=fixed) free(state.delta[l]);
        if (state.mtp->saved[l]!=fixed) free(state.mtp->saved[l]);
    }
    free(state.mtp);
    return 0;
}
