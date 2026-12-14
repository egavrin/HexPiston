/* A verifier must leave exactly the state of a one-token-at-a-time run.
   Start from populated, different layer states. Cover every rejected suffix,
   ring wrap, full commit and a rewind when the optional prefix is lost.
   A stale gate or a partially overwritten shadow can corrupt only a later
   token, so compare every convolution slot and every FP32 state element. */
#ifdef __hexagon__
/* v81 standalone crt0 defaults to a 64 MiB heap. This fixture allocates
   two sets of 30 real caches (127.5 MiB) plus the optional prefix. */
__asm__(".global HEAP_SIZE\n.set HEAP_SIZE, 0x0c000000");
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
static _Alignas(128) delta_cache initial,expected;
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
static float ple_reference[9][QG_X],ple_weights[7*QG_X];
static void ple_input(unsigned count) {
    for (unsigned j=0;j<count;++j) {
        for (unsigned i=0;i<QG_X;++i) {
            rows[j].hyper[i]=((float)(i%117)-47)*.01f;
            rows[j].up[i]=((float)((i+j)%97)-16)*.02f;
        }
        for (unsigned i=0;i<QG_H;++i)
            rows[j].value[i]=((float)((i+31*j)%137)-38)*.03f;
    }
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
    for (unsigned i=0;i<9;++i)
        for (unsigned j=0;j<QG_X;++j) ple_history[i][j]=(float)(1+i+j%11)*0.125f;
    for (unsigned i=0;i<7*QG_X;++i) ple_weights[i]=0.05f*(float)(i%19+1);
    graph golden=*g;
    memcpy(ple_reference,ple_history,sizeof(ple_history));
    golden.ple_history=ple_reference;
    golden.count=used;
    ple_input(count);
    if (used) assert(!ple(&golden,ple_weights));
    qg_request mark={.rows=count};
    unsigned long long start=TICKS();
    assert(!mtp_command(CTX,g,QG_VERIFY_MARK,&mark,NULL,0,0));
    unsigned long long marked=TICKS();
    tx->prefix=calloc(1,sizeof(mtp_prefix));
    assert(tx->prefix);
    g->running=QG_VERIFY_START;
    ple_input(count);
    assert(!ple(g,ple_weights));
    unsigned long long verified=0;
    for (unsigned l=0;l<40;++l) {
        if (l%4==3) { tx->prefix->layers|=UINT64_C(1)<<l; continue; }
        memcpy(rows,raw,count*sizeof(*rows));
        unsigned long long t=TICKS();
        assert(!gdn(CTX,g,l,weights));
#ifdef __hexagon__
        if (!l) {
            unsigned at=QX_GDN_HMX_WORKSPACE;
            /* The prefix path reads from a shadow and must keep its
               intermediate states on chip until the last verified row. */
            for (unsigned i=0;i<worker_count;++i) {
                const uint8_t *slot=CTX->vtcm+at+i*sizeof(initial.memory[0]);
                unsigned changed=0;
                for (unsigned j=0;j<128;++j) changed+=slot[j]!=0x93;
                assert(changed);
            }
            assert(CTX->vtcm[at-1]==0x93);
            assert(CTX->vtcm[at+QX_WORKER_MAX*sizeof(initial.memory[0])]==0x93);
        }
#endif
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
    assert(!memcmp(ple_reference,ple_history,sizeof(ple_history)));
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
    /* Initialize standalone stdio before the first prefix allocation.
       Its buffer would otherwise split the freed 36 MiB block between cases. */
    printf("GDN verifier max_rows=%u prefix_bytes=%u\n",QX_DF_VERIFY,(unsigned)sizeof(mtp_prefix));
    sim_enable_hmx();
    worker_count=8;
    int enabled=0;
    assert(!qx_dsp_gdn_workspace(CTX,&enabled) && enabled);
    memset(CTX->vtcm+QX_GDN_HMX_WORKSPACE-1,0x93,QX_WORKER_MAX*sizeof(initial.memory[0])+2);
    exercise(4072,24,10);
    exercise(3375,12,4);
    exercise(4090,6,3);
    exercise(4084,12,0);
    exercise(4072,24,23);
    exercise(4084,12,12);
    assert(!qx_dsp_release(CTX));
#else
    exercise(4072,24,10);
    exercise(3375,12,4);
    for (unsigned n=2;n<=QX_DF_VERIFY;++n)
        for (unsigned used=0;used<=n;++used) exercise(509+n+used,n,used);
#endif
    for (unsigned l=0;l<40;++l) if (l%4!=3) {
        free(state.delta[l]);
        free(state.mtp->saved[l]);
    }
    free(state.mtp);
    return 0;
}
