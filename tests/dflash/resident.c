/* Exercise the actual DSP dispatcher, with a fake mapping. Windows must be
   ordered and bounded. Partial pages and a paired prefill must never use an
   uninitialized tap or project a rejected suffix. Keep the target state
   independent of the draft cursor and of block 40. */
#define main slab_fixture_main
#include "../model/slab-graph.c"
#undef main

static int request(void **state,unsigned op,qg_request p,const void *payload,size_t bytes) {
    uint8_t packet[sizeof(p)+sizeof(qx_bank_span)];
    assert(bytes<=sizeof(qx_bank_span));
    memcpy(packet,&p,sizeof(p));
    if (bytes) memcpy(packet+sizeof(p),payload,bytes);
    return qx_dsp_graph_command(NULL,state,op,packet,sizeof(p)+bytes,NULL,0);
}
static void check_top(void) {
    qx_df_candidates top={0};
    float logits[1024];
    for (unsigned i=0;i<1024;++i) logits[i]=(float)(i%16);
    assert(!df_top(&top,0,logits,1024));
    for (unsigned i=0;i<16;++i) assert(top.ids[i]==16*i+15 && top.logits[i]==15);
    logits[1023]=27;
    assert(!df_top(&top,1024,logits,1024));
    assert(top.ids[0]==2047 && top.logits[0]==27 && top.ids[1]==15);
    logits[17]=-INFINITY;
    assert(df_top(&top,2048,logits,1024));
}
static void exercise(unsigned q4) {
    releases=0;
    check_top();
    // Counts must include the 512-row tail and preserve absolute token IDs
    // even when an entire 8K region is skipped.
    uint32_t mask=0x400000ffu|(1u<<20);
    unsigned kept=0;
    for (unsigned i=0;i<QG_VOCAB;i+=QG_HEAD_ROWS) {
        assert(qg_df_head_selected(0,i));
        int want=(i<65536 || (i>=20*8192 && i<21*8192) || i>=30*8192);
        assert(!!qg_df_head_selected(mask,i)==want);
        if (want) kept+=QG_VOCAB-i<QG_HEAD_ROWS?QG_VOCAB-i:QG_HEAD_ROWS;
    }
    assert(kept==9*8192+2560 && qg_df_head_rows(mask)==kept);
    assert(qg_df_head_rows(0)==QG_VOCAB && !qg_df_head_selected(mask,QG_VOCAB));
    assert(!qg_df_head_selected(mask,UINT32_MAX));
    void *state=NULL;
    assert(!request(&state,QG_INIT,(qg_request){.rows=4096,.id=39,.flag=1},NULL,0));
    graph *g=state;
    qx_bank_span span={.fd=19,.identity=72,.generation=1,.length=QX_DF_GLOBAL_BYTES};
    uint8_t *buf=calloc(1,QX_DF_LAYER_BYTES);
    assert(buf);
    acquire_data=buf;
    // A failed verifier allocation must leave no partial session, so a retry starts clean.
    slab_allocations_left=2;
    assert(request(&state,QG_DF_WINDOW,(qg_request){0},&span,sizeof(span))==-2);
    assert(!g->df && !g->mtp && !slab_allocations_left);
    assert(request(&state,QG_DF_WINDOW,(qg_request){.id=1},&span,sizeof(span)));
    unsigned layer=q4?QX_DF_Q4_LAYER_BYTES:QX_DF_LAYER_BYTES;
    unsigned other=q4?QX_DF_LAYER_BYTES:QX_DF_Q4_LAYER_BYTES;
    for (unsigned i=0;i<QX_DF_SECTIONS;++i) {
        qg_request p={.id=i};
        if (i) {
            span.length=other;
            // Failed acquisition must not lock in the wrong format. Once
            // a layer is installed the remaining four must agree with it.
            if (i==1) acquire_data=NULL;
            assert(request(&state,QG_DF_WINDOW,p,&span,sizeof(span))==(i==1?-7:-1));
            acquire_data=buf;
        }
        span.length=(i?layer:QX_DF_GLOBAL_BYTES)-1;
        assert(request(&state,QG_DF_WINDOW,p,&span,sizeof(span)));
        ++span.length;
        assert(!request(&state,QG_DF_WINDOW,p,&span,sizeof(span)));
        assert(request(&state,QG_DF_WINDOW,p,&span,sizeof(span)));
    }
    assert(g->df && g->df->state.q4==q4 && g->mtp);
    g->epoch=37; g->pos=30;g->active=1;g->count=QG_CHUNK;
    g->slab=calloc(1,sizeof(*g->slab));assert(g->slab);
    g->slab->extra_rows=calloc(7*QG_CHUNK,sizeof(token_row));assert(g->slab->extra_rows);
    g->slab->group_panels=8;
    g->slab->phase=SLAB_PREFIX;g->running=QG_SLAB_START;
    memset(g->rows,0,QG_CHUNK*sizeof(token_row));
    for (unsigned t=0;t<5;++t) {
        for (unsigned i=0;i<8;++i) {
            token_row *rows=i?g->slab->extra_rows+(i-1)*QG_CHUNK:g->rows;
            for (unsigned j=0;j<QG_CHUNK;++j)
                rows[j].norm[0]=8*(1+t*256+i*QG_CHUNK+j);
            qg_request p={.flag=t+1,.layer=20+4*t};
            g->slab->panel=i;
            assert(!slab_instruction(NULL,g,QG_HC_MIX,&p,rows));
        }
        for (unsigned j=0;j<256;++j) {
            unsigned pos=30+j;
            assert(g->df->tap[t][pos/32][pos%32*QG_H]==qx_half_bits(1+t*256+j));
        }
    }
    g->active=g->running=0;free_slab(g->slab);g->slab=NULL;g->pos=286;
    qg_request p={.layer=g->epoch,.rows=286};
    /* No tap at positions 0..29. */
    assert(request(&state,QG_DF_PROJECT,p,NULL,0)==-1);
    assert(!g->df->state.projected);
    g->df->state.projected=30;p.start=30;p.rows=256;
    /* First matrix backend rejects. Never move past the unprojected page. */
    assert(request(&state,QG_DF_PROJECT,p,NULL,0)==-7);
    assert(g->df->state.projected==30);
    assert(!request(&state,QG_VERIFY_MARK,(qg_request){.rows=6},NULL,0));
    assert(g->mtp->verifying==6);
    assert(request(&state,QG_DF_PROJECT,p,NULL,0));
    assert(!qx_dsp_graph_close(state) && releases==QX_DF_SECTIONS);
    free(buf);
}
int main(void) {
    exercise(0);
    exercise(1);
    puts("PASS Q8 and Q4_K windows, mixed-format rejection, failed leases, head ties, captured panel offsets, missing tap and failed projection");
}
