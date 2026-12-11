#include "q5_head_argmax.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

/* Force the reference to convert a loaded tile lane, as full-logit output does. */
__attribute__((noinline)) static float full_logit(const volatile __fp16 *lane) {
    return *lane;
}

static uint32_t float_bits(float value) {
    uint32_t bits;
    memcpy(&bits,&value,sizeof(bits));
    return bits;
}

static void tile_scan(void) {
    __fp16 tile[64];
    qx_q5_head_pick pick={-INFINITY,0};
    for (unsigned c=0;c<32;++c) {
        tile[2*c]=-2;
        tile[2*c+1]=NAN;
    }
    tile[62]=-1;
    assert(!q5_head_reduce_tile(tile,1024,&pick));
    assert(pick.logit==-1 && pick.token==1055);
    tile[0]=-1;
    assert(!q5_head_reduce_tile(tile,1056,&pick));
    assert(pick.logit==-1 && pick.token==1055);
    volatile uint16_t negative_zero=0x8000;
    uint16_t zero_bits=negative_zero;
    memcpy(tile,&zero_bits,sizeof(zero_bits));
    tile[2]=0.0f;
    uint32_t reference_zero=float_bits(full_logit(tile));
    assert(!q5_head_reduce_tile(tile,1088,&pick));
    assert(pick.logit==0 && pick.token==1088);
    printf("Signed-zero FP32 bits reference=0x%08lx reducer=0x%08lx\n",
           (unsigned long)reference_zero,(unsigned long)float_bits(pick.logit));
    fflush(stdout);
    assert(float_bits(pick.logit)==reference_zero);

    /* Compare all 65,536 binary16 patterns to the full-logit scan. */
    for (unsigned bits=0;bits<=UINT16_MAX;++bits) {
        uint16_t half=bits;
        memcpy(tile+62,&half,sizeof(half));
        float logit=full_logit(tile+62);
        pick=(qx_q5_head_pick){-INFINITY,0};
        for (unsigned c=0;c<31;++c) tile[2*c]=-65504;
        int rc=q5_head_reduce_tile(tile,2048,&pick);
        int finite=(bits&0x7c00)!=0x7c00;
        assert(!!isfinite(logit)==finite);
        assert(rc==(finite?0:-1));
        if (!rc) {
            assert(pick.token==(logit>-65504?2079u:2048u));
            uint32_t expected=logit>-65504?float_bits(logit):float_bits(-65504);
            assert(float_bits(pick.logit)==expected);
        }
    }
}

#ifndef __hexagon__
#include "../../model/graph_dsp.c"

static unsigned reduced, stored;
static float scores[QX_Q5_HEAD_WINDOW];
static unsigned expected_rows=1;

int qx_dsp_q5_head_matmul(qx_dsp_context *ctx,const qx_q5_head_window *w,unsigned m,
                         const uint16_t *input,const void *encoded,size_t bytes,
                         float *logits,size_t count,qx_activation_panel *panel,qx_q5_head_pick *pick) {
    assert(m==expected_rows && bytes==qx_q5_head_bytes(w));
    assert(input[0]==qx_half_bits(m==1?2:1));
    if (!pick) {
        assert(logits && count==(size_t)m*w->rows);
        ++stored;
        for (unsigned r=0;r<m;++r) memcpy(logits+r*w->rows,scores,w->rows*sizeof(*scores));
        return 0;
    }
    assert(!logits && !count && m==1);
    ++reduced;
    qx_q5_head_pick local={-INFINITY,0};
    for (unsigned row=0;row<w->rows;row+=32) {
        __fp16 tile[64];
        for (unsigned c=0;c<32;++c) tile[2*c]=scores[row+c];
        int rc=q5_head_reduce_tile(tile,w->first_row+row,&local);
        if (rc) return rc;
    }
    *pick=local;
    return 0;
}

unsigned qx_dsp_workspace_bytes(const qx_dsp_context *ctx) { return 8192; }
unsigned qx_dsp_row_bytes(unsigned type,unsigned k) {
    assert(type==13 && k==QX_Q5_HEAD_K);
    return QX_Q5_HEAD_ROW_BYTES;
}
int qx_dsp_dense_matmul(qx_dsp_context *ctx,unsigned version,unsigned type,unsigned m,
                       unsigned n,unsigned k,const uint16_t *x,const void *w,size_t bytes,float *y) { abort(); }
int qx_dsp_compact_matmul(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                         const uint16_t *x,const void *w,float *y) { abort(); }
int qx_dsp_matmul(qx_dsp_context *ctx,uint32_t m,uint32_t n,uint32_t k,const uint16_t *a,
                  const uint16_t *b,float *c) { abort(); }

int qx_dsp_prepare_dense_panel(qx_dsp_context *c,unsigned m,unsigned k,const uint16_t *a,qx_activation_panel *p) { abort(); }
int qx_dsp_dense_panel_matmul(qx_dsp_context *c,const qx_activation_panel *p,unsigned v,unsigned t,unsigned n,const void *w,size_t z,float *o) { abort(); }
int qx_dsp_compact_panel_matmul(qx_dsp_context *c,const qx_activation_panel *p,unsigned t,unsigned n,const void *w,float *o) { abort(); }
int qx_dsp_dense64_workspace(qx_dsp_context *c,unsigned k,int *enabled) { abort(); }
int qx_dsp_dense_matmul64(qx_dsp_context *c,unsigned v,unsigned t,unsigned m,unsigned n,unsigned k,const uint16_t *a,const void *w,size_t z,float *o,int stage,uint32_t *p) { abort(); }

static void graph_scan(void) {
    static graph g;
    static token_row rows[2];
    static mtp_state mtp;
    qx_q5_head_window w={QX_Q5_HEAD_V1,0,QX_Q5_HEAD_WINDOW};
    qg_request p={.src=MIXED,.rows=w.rows,.cols=QX_Q5_HEAD_K,.flag=2};
    size_t bytes=qx_q5_head_bytes(&w);
    g.rows=rows;
    g.count=2;
    g.best_logit=300;
    rows[0].mixed[0]=1;
    rows[1].mixed[0]=2;
    for (unsigned c=0;c<w.rows;++c) scores[c]=-12;
    scores[31]=scores[32]=-2;
    assert(!matrix(NULL,&g,&p,scores,bytes,13,&w,0,NULL));
    assert(g.logit_rows==w.rows && g.next_token==31 && g.best_logit==-2 && reduced==1 && !stored);
    assert(g.peak-retained(&g)==2*QX_Q5_HEAD_K);
    assert(matrix(NULL,&g,&p,scores,bytes,13,&w,0,NULL)==-1 && reduced==1);

    p.start=w.first_row=w.rows;
    scores[0]=10;
    scores[33]=INFINITY;
    assert(matrix(NULL,&g,&p,scores,bytes,13,&w,0,NULL)==-1);
    assert(g.logit_rows==w.rows && g.next_token==31 && g.best_logit==-2);
    scores[33]=-12;
    scores[0]=-2;
    for (;p.start<QG_VOCAB;p.start+=w.rows) {
        w.first_row=p.start;
        unsigned remaining=QG_VOCAB-p.start;
        if (remaining<w.rows) {
            p.rows=w.rows=remaining;
            bytes=qx_q5_head_bytes(&w);
            scores[w.rows-1]=4;
        }
        assert(!matrix(NULL,&g,&p,scores,bytes,13,&w,0,NULL));
        assert(g.next_token==(p.start+w.rows==QG_VOCAB?QG_VOCAB-1:31));
    }
    assert(g.logit_rows==QG_VOCAB && !stored);

    p.start=w.first_row=0;
    p.rows=w.rows=QX_Q5_HEAD_WINDOW;
    bytes=qx_q5_head_bytes(&w);
    scores[w.rows-1]=5;
    g.logit_rows=0;
    g.mtp=&mtp;
    mtp.verifying=expected_rows=2;
    assert(!matrix(NULL,&g,&p,scores,bytes,13,&w,0,NULL) && stored==1);
    assert(mtp.picks[0]==w.rows-1 && mtp.picks[1]==w.rows-1);
    g.logit_rows=0;
    mtp.verifying=0;
    mtp.drafting=4;
    expected_rows=1;
    assert(!matrix(NULL,&g,&p,scores,bytes,13,&w,0,NULL) && stored==2);
}
#endif

int main(void) {
    tile_scan();
    puts("PASS exact packed FP16 consumer, all binary16 patterns, ties, and signed zero");
#ifndef __hexagon__
    graph_scan();
    puts("PASS graph omitted output, window order, retry, full vocabulary, verify, and draft");
#endif
    return 0;
}
