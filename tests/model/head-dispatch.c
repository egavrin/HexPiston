/* Run the resident graph interpreter across real-sized contiguous head
   windows, mapping boundaries, unaligned gaps, final tail and rejection.
   The stub replaces only the dot products and checks every source span. */
#define QX_TEST_HEAD_DISPATCH
#define main slab_main
#include "slab-graph.c"
#undef main

enum { W=QG_HEAD_ROWS, WINDOWS=8, START=QG_VOCAB-WINDOWS*W-512, BYTES=W*QX_Q5_HEAD_ROW_BYTES };
static unsigned calls,scored,fail_call;
static const uint8_t *source;
static int split;

static unsigned winner(unsigned row) { return START+(row%7+1)*W+row; }
int qx_dsp_q5_head_matmul(qx_dsp_context *ctx,const qx_q5_head_window *w,unsigned m,
                           const uint16_t *in,const void *raw,size_t bytes,float *out,size_t len,
                           qx_activation_panel *panel,qx_q5_head_pick *pick) {
    (void)ctx;(void)panel;
    unsigned first=w->first_row,n=w->rows;
    assert(first>=START && first+n<=QG_VOCAB && n<=WINDOWS*W);
    unsigned i=(first-START)/W;
    assert(raw==source+i*BYTES+(split==2 && i>=3?128:0));
    if (split && i<3) assert(first+n<=START+3*W);
    assert(bytes==n*QX_Q5_HEAD_ROW_BYTES && (pick?m==1:len>=m*n));
    if (++calls==fail_call) return -7;
    scored+=m*n;
    for (unsigned j=0;j<m;++j) {
        assert(in[j*QG_H]==qx_half_bits(j+1));
        if (pick) *pick=(qx_q5_head_pick){-INFINITY,0};
        for (unsigned x=0;x<n;++x) {
            float value=(first+x==winner(j) || first+x==QG_VOCAB-1)?5:0;
            if (!pick) out[j*n+x]=value;
            else if (value>pick->logit) *pick=(qx_q5_head_pick){value,first+x};
        }
    }
    return 0;
}
static void check(unsigned m,unsigned boundary,int reject,int fail) {
    graph *g=calloc(1,sizeof(*g));assert(g);
    g->active=1;g->running=m==1?QG_DECODE_START:QG_VERIFY_START;
    g->batch=calloc(1,sizeof(*g->batch));g->rows=calloc(m,sizeof(*g->rows));
    g->count=m;g->logit_rows=START;g->best_logit=-INFINITY;
    g->plan_count=WINDOWS+1;g->plan=calloc(g->plan_count,sizeof(*g->plan));
    g->mtp=calloc(1,sizeof(*g->mtp));g->df=calloc(1,sizeof(*g->df));
    assert(g->batch && g->rows && g->plan && g->mtp && g->df);
    /* This fixture enters part way through the head without a preceding window. */
    g->batch->head_next_pc=UINT32_MAX;
    g->mtp->verifying=m>1;
    for (unsigned j=0;j<m;++j) {
        g->rows[j].mixed[0]=j+1;
        g->mtp->best[j]=-INFINITY;
        if (j) g->rows[j].token=reject && j==1?START+2:winner(j-1);
    }
    calls=scored=0;fail_call=fail?1:0;split=boundary;
    for (unsigned i=0;i<=WINDOWS;++i) {
        unsigned n=i==WINDOWS?512:W,key=512+i;
        g->plan[i]=(qg_instruction){QG_COMPACT_MATRIX,
            {.id=i,.layer=key,.src=MIXED,.flag=2,.start=START+i*W,.rows=n,.cols=QG_H}};
        g->bank[i]=(compact_bank){.spec={.kind=QG_BANK_HEAD,.key=key,.rows=n,.cols=QG_H,.type={13}},
            .window=1+(boundary==1 && i>=3),.bytes=n*QX_Q5_HEAD_ROW_BYTES,
            .data=(uint8_t *)source+i*BYTES+(boundary==2 && i>=3?128:0),
            .head={QX_Q5_HEAD_V1,START+i*W,n}};
    }
    int rc=0;
    while (g->pc<g->plan_count) {
        qg_instruction *ins=g->plan+g->pc;
        rc=execute_instruction(NULL,g,ins->op,&ins->p,NULL,0,NULL);
        if (rc) break;
        ++g->pc;
    }
    if (fail) assert(rc==-7 && g->pc==0 && g->logit_rows==START);
    else {
        assert(!rc && g->pc==g->plan_count && g->logit_rows==QG_VOCAB);
        assert(calls<WINDOWS+1 && "each window still dispatches its own worker job");
        if (m==1) assert(g->next_token==winner(0) && scored==QG_VOCAB-START);
        else {
            assert(g->mtp->head_rows==(reject?1:m) && g->mtp->head_logits==scored);
            assert(reject?scored<m*(QG_VOCAB-START):scored==m*(QG_VOCAB-START));
            for (unsigned j=0;j<g->mtp->head_rows;++j) assert(g->mtp->picks[j]==winner(j));
        }
        if (!boundary && !reject) printf("head rows=%u windows=%u calls=%u logits=%u\n",m,WINDOWS+1,calls,scored);
    }
    free(g->df);free(g->mtp);free(g->plan);free(g->rows);free(g->batch);free(g);
}
int main(void) {
    source=malloc((WINDOWS+1)*BYTES+128);assert(source);
    for (unsigned m=1;m<=QX_DF_VERIFY;++m) {
        for (unsigned boundary=0;boundary<=2;++boundary) check(m,boundary,0,0);
        if (m>1) check(m,0,1,0);
        check(m,0,0,1);
    }
    free((void *)source);
    puts("PASS grouped Q5 head windows, lease and gap boundaries, tail, ties, failure and rejection");
    return 0;
}
