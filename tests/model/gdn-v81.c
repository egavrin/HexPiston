/* Compile with hexagon-clang -O2 -mv81 -mhvx -mhvx-length=128B -moslib=standalone -lm.
   Run with no argument for the error and drift checks. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../../model/gdn_recurrence.h"

enum { HEADS=32, TOKENS=5, WIDTH=128, CHAIN=500, CHAIN_HEADS=1 };
typedef float head_state[WIDTH][WIDTH];
typedef struct {
    float padding;
    head_state state[HEADS];
    float out[TOKENS][HEADS][WIDTH];
} run;
static run initial, reference, batch, split;
static float q[TOKENS][16][WIDTH], k[TOKENS][16][WIDTH], v[TOKENS][HEADS][WIDTH];
static const float betas[TOKENS]={0.769351f,0.5f,1.0f,0.0f,0.711447f};
static const float decays[TOKENS]={0.98183f,0.753f,0.0000001f,1.0f,0.914f};
static uint32_t seed=0x9e3779b9;
static float sample(int power) {
    seed=1664525u*seed+1013904223u;
    int exponent=power-(int)((seed>>27)&15);
    uint32_t bits=(seed&0x807fffffu)|((uint32_t)(exponent+127)<<23);
    float value;
    memcpy(&value,&bits,4);
    return value;
}
static float uniform(void) {
    seed=1664525u*seed+1013904223u;
    return (float)(seed>>8)*0x1p-23f-1;
}
/* The scalar step before the HVX kernel: decay, predict, correct, and read in two passes. */
__attribute__((noinline)) static void scalar(head_state s,const float *q,const float *k,
        const float *v,float beta,float decay,float *out) {
    float delta[WIDTH]={0};
    for (unsigned i=0;i<WIDTH;++i) for (unsigned d=0;d<WIDTH;++d) {
        s[i][d]*=decay;
        delta[d]+=k[i]*s[i][d];
    }
    for (unsigned d=0;d<WIDTH;++d) { delta[d]=(v[d]-delta[d])*beta; out[d]=0; }
    for (unsigned i=0;i<WIDTH;++i) for (unsigned d=0;d<WIDTH;++d) {
        s[i][d]+=k[i]*delta[d];
        out[d]+=q[i]*s[i][d];
    }
}
static void advance(run *r,unsigned start,unsigned end,int baseline) {
    for (unsigned h=0;h<HEADS;++h) for (unsigned j=start;j<end;++j) {
        (baseline?scalar:gdn_recurrence_hvx)(r->state[h],q[j][h%16],k[j][h%16],v[j][h],betas[j],decays[j],r->out[j][h]);
    }
}
static double relative(const float *got,const float *want,size_t n) {
    double error=0,norm=0;
    for (size_t i=0;i<n;++i) {
        if (!isfinite(got[i])) return INFINITY;
        double diff=(double)got[i]-want[i];
        error+=diff*diff; norm+=(double)want[i]*want[i];
    }
    return norm ? sqrt(error/norm) : sqrt(error);
}
/* Model-like rows: unit-norm k, q scaled by 1/sqrt(128), beta in (0,1), decay in [0.99,1] and exactly 1 in one row of four.
   A decay near 1 keeps old rows in the state, so the error can accumulate over the chain. */
static void random_row(float *qr,float *kr,float *vr,float *b,float *g) {
    double qn=0,kn=0;
    for (unsigned i=0;i<WIDTH;++i) { qr[i]=uniform(); kr[i]=uniform(); vr[i]=uniform(); qn+=qr[i]*qr[i]; kn+=kr[i]*kr[i]; }
    float qs=(float)(1/sqrt(qn*WIDTH)),ks=(float)(1/sqrt(kn));
    for (unsigned i=0;i<WIDTH;++i) { qr[i]*=qs; kr[i]*=ks; }
    *b=0.5f*(uniform()+1); *g=1.0f-0.005f*(uniform()+1);
    if ((seed>>9)%4==0) *g=1.0f;
}
/* Chain the two kernels on the same random rows and report the drift of state and output. */
static int drift(void) {
    static head_state want[CHAIN_HEADS],got[CHAIN_HEADS];
    float qr[WIDTH],kr[WIDTH],vr[WIDTH],ow[WIDTH],og[WIDTH],b,g;
    for (unsigned h=0;h<CHAIN_HEADS;++h) for (unsigned i=0;i<WIDTH;++i) for (unsigned d=0;d<WIDTH;++d)
        want[h][i][d]=got[h][i][d]=0.1f*uniform();
    int bad=0;
    for (unsigned step=1;step<=CHAIN;++step) {
        double state=0,out=0;
        for (unsigned h=0;h<CHAIN_HEADS;++h) {
            random_row(qr,kr,vr,&b,&g);
            scalar(want[h],qr,kr,vr,b,g,ow);
            gdn_recurrence_hvx(got[h],qr,kr,vr,b,g,og);
            double e=relative(got[h][0],want[h][0],WIDTH*WIDTH); if (e>state) state=e;
            e=relative(og,ow,WIDTH); if (e>out) out=e;
        }
        if (step==1||step==10||step==100||step==500) {
            printf("drift step=%u state_rel=%.3g output_rel=%.3g\n",step,state,out);
            if (state>(step==1?1e-5:1e-4) || out>(step==1?1e-5:1e-4)) bad=1;
        }
    }
    return bad;
}
int main(int argc,char **argv) {
    for (unsigned h=0;h<HEADS;++h) for (unsigned i=0;i<WIDTH;++i) for (unsigned d=0;d<WIDTH;++d)
        initial.state[h][i][d]=sample((int)(i%3)*20-20);
    for (unsigned j=0;j<TOKENS;++j) for (unsigned i=0;i<WIDTH;++i) {
        for (unsigned h=0;h<16;++h) { q[j][h][i]=sample(-2); k[j][h][i]=sample(-1); }
        for (unsigned h=0;h<HEADS;++h) v[j][h][i]=sample((int)(i%3)*10-10);
    }
    /* A whole column of tiny values exercises signed zero and subnormal decay. */
    for (unsigned i=0;i<WIDTH;++i) {
        initial.state[0][i][0]=(i&1)?-0x1p-148f:0x1p-149f;
        initial.state[1][i][0]=-0.0f;
    }
    reference=initial; batch=initial; split=initial;
    if (argc==2) {
        int baseline=strcmp(argv[1],"scalar")==0;
        if (!baseline && strcmp(argv[1],"hvx")!=0) return 2;
        advance(&batch,0,1,baseline);
        uint32_t hash=2166136261u;
        const unsigned char *data=(const unsigned char *)&batch;
        for (unsigned i=0;i<sizeof(batch);++i) hash=(hash^data[i])*16777619u;
        printf("M1 hash=%08x\n",(unsigned)hash);
        return 0;
    }
    /* One step on wide-range data, then all tokens in order. A split run must give the same bits as a batch run. */
    advance(&reference,0,1,1);
    advance(&batch,0,1,0);
    double state=0,out=0;
    for (unsigned h=0;h<HEADS;++h) {
        double e=relative(batch.state[h][0],reference.state[h][0],WIDTH*WIDTH); if (e>state) state=e;
        e=relative(batch.out[0][h],reference.out[0][h],WIDTH); if (e>out) out=e;
    }
    reference=initial; batch=initial;
    advance(&reference,0,TOKENS,1);
    advance(&batch,0,TOKENS,0);
    double state_all=0,out_all=0;
    for (unsigned h=0;h<HEADS;++h) {
        double e=relative(batch.state[h][0],reference.state[h][0],WIDTH*WIDTH); if (e>state_all) state_all=e;
        for (unsigned j=0;j<TOKENS;++j) { e=relative(batch.out[j][h],reference.out[j][h],WIDTH); if (e>out_all) out_all=e; }
    }
    for (unsigned j=0;j<TOKENS;++j) advance(&split,j,j+1,0);
    int split_diff=memcmp(&split,&batch,sizeof(batch));
    printf("heads=%u step1 state_rel=%.3g output_rel=%.3g tokens=%u state_rel=%.3g output_rel=%.3g split_diff=%d\n",
           HEADS,state,out,TOKENS,state_all,out_all,split_diff);
    int bad=state>1e-5||out>1e-5||state_all>1e-5||out_all>1e-5||split_diff;
    return drift()||bad;
}
