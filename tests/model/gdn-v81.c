/* Compile with hexagon-clang -O2 -mv81 -mhvx -mhvx-length=128B -moslib=standalone. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../../model/gdn_recurrence.h"

enum { HEADS=32, TOKENS=5, WIDTH=128 };
typedef float head_state[WIDTH][WIDTH];
typedef struct {
    float padding;
    head_state state[HEADS];
    float out[TOKENS][HEADS][WIDTH];
} run;
static run initial, reference, batch, split;
static float q[TOKENS][16][WIDTH], k[TOKENS][16][WIDTH], v[TOKENS][HEADS][WIDTH];
static const float beta[TOKENS]={0.769351f,0.5f,1.0f,0.0f,0.711447f};
static const float decay[TOKENS]={0.98183f,0.753f,0.0000001f,1.0f,0.914f};
static uint32_t seed=0x9e3779b9;
static float sample(int power) {
    seed=1664525u*seed+1013904223u;
    int exponent=power-(int)((seed>>27)&15);
    uint32_t bits=(seed&0x807fffffu)|((uint32_t)(exponent+127)<<23);
    float value;
    memcpy(&value,&bits,4);
    return value;
}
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
        (baseline?scalar:gdn_recurrence_hvx)(r->state[h],q[j][h%16],k[j][h%16],v[j][h],beta[j],decay[j],r->out[j][h]);
    }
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
    advance(&reference,0,TOKENS,1);
    advance(&batch,0,TOKENS,0);
    for (unsigned j=0;j<TOKENS;++j) advance(&split,j,j+1,0);
    int state=memcmp(batch.state,reference.state,sizeof(batch.state));
    int out=memcmp(batch.out,reference.out,sizeof(batch.out));
    int split_diff=memcmp(&split,&batch,sizeof(batch));
    printf("heads=%u tokens=%u state_diff=%d output_diff=%d split_diff=%d\n",
           HEADS,TOKENS,state,out,split_diff);
    return !!(state||out||split_diff);
}
