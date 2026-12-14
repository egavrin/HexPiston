/* Verify exact greedy and DFlash2 top-k across all 243 output windows.
   Check tails, negative logits, equal winners, signed zero, unaligned
   pointers, and an invalid late score that would otherwise be skipped. */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_sim_timer.h>
#include "qx_dflash.h"
#include "vocab_scan.h"

static float weights[QX_DF_VOCAB+1] __attribute__((aligned(128)));
static const unsigned window=1024;
typedef struct { qx_df_candidates top; float logit; uint32_t pick; } result;
static __attribute__((noinline)) int scalar(const float *p,unsigned n,result *r) {
    for (unsigned j=0;j<QX_DF_TOP;++j) r->top.logits[j]=-INFINITY;
    r->logit=-INFINITY;
    for (unsigned i=0;i<n;++i) {
        float v=p[i];
        if (!isfinite(v)) return -1;
        if (v>r->logit) { r->logit=v;r->pick=i; }
        unsigned k=QX_DF_TOP-1;
        if (v<=r->top.logits[k]) continue;
        while (k && v>r->top.logits[k-1]) {
            r->top.ids[k]=r->top.ids[k-1];
            r->top.logits[k]=r->top.logits[k-1];--k;
        }
        r->top.ids[k]=i;r->top.logits[k]=v;
    }
    return 0;
}
static __attribute__((noinline)) int scan(const float *p,unsigned n,result *r) {
    for (unsigned i=0;i<n;i+=window) {
        unsigned count=n-i<window?n-i:window;
        if (df_top(&r->top,i,p+i,count) ||
            qx_vocab_argmax(&r->logit,&r->pick,i,p+i,count)) return -1;
    }
    return 0;
}
static void check(const float *p,unsigned n) {
    result want={0},got={0};
    unsigned long long start=hexagon_sim_read_pcycles();
    int rc=scalar(p,n,&want);
    unsigned long long mid=hexagon_sim_read_pcycles();
    assert(scan(p,n,&got)==rc);
    unsigned long long end=hexagon_sim_read_pcycles();
    if (!rc) {
        assert(want.pick==got.pick);
        assert(!memcmp(&want.logit,&got.logit,4));
        assert(!memcmp(want.top.ids,got.top.ids,sizeof(want.top.ids)));
        assert(!memcmp(want.top.logits,got.top.logits,sizeof(want.top.logits)));
    }
    if (n==QX_DF_VOCAB) printf("PASS vocab=%u best=%u scalar=%llu filtered=%llu pcycles\n",n,(unsigned)got.pick,mid-start,end-mid);
}
int main(void) {
    uint32_t seed=76;
    for (unsigned i=0;i<QX_DF_VOCAB;++i) {
        seed=seed*1664525u+1013904223u;
        weights[i]=(int)(seed>>8)*0x1p-19f-32;
    }
    check(weights,QX_DF_VOCAB);
    weights[0]=weights[1023]=weights[1024]=weights[QX_DF_VOCAB-1]=111;
    check(weights,QX_DF_VOCAB);
    for (unsigned i=0;i<3100;++i) weights[i]=-(float)(i%63);
    weights[0]=-0.0f;weights[62]=0;
    unsigned tails[]={16,31,32,33,63,64,127,255,256,257,1023,1024,1025,2051};
    for (unsigned i=0;i<sizeof(tails)/sizeof(*tails);++i) {
        check(weights,tails[i]);check(weights+1,tails[i]);
    }
    for (unsigned i=0;i<3100;++i) weights[i]=(float)i;
    check(weights+1,3073);
    for (unsigned i=0;i<3100;++i) weights[i]=(float)(3000-(int)i);
    for (unsigned i=0;i<32;++i) {
        weights[2048+i]=i%3==0?NAN:i%3==1?INFINITY:-INFINITY;
        result a={0},b={0};
        assert(!df_top(&a.top,0,weights,1024));
        assert(!qx_vocab_argmax(&b.logit,&b.pick,0,weights,1024));
        assert(df_top(&a.top,2048,weights+2048,1024));
        assert(qx_vocab_argmax(&b.logit,&b.pick,2048,weights+2048,1024));
        weights[2048+i]=-1;
    }
    puts("PASS exact greedy, top 16, signed zero, ties, tails and NaN/Inf in every lane");
    return 0;
}
