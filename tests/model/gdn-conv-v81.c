/* Compile with the cDSP C flags. Link with -moslib=standalone -lhexagon -lm. */
#include <hexagon_sim_timer.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../../model/gdn_conv.h"

enum { CHANNELS=8192, TAPS=4, QKV=12288, TOKENS=10 };
typedef float ring[TAPS][CHANNELS];
typedef void (*convolve)(float *,ring,unsigned,const float *);
static float weights[CHANNELS*TAPS];
static ring initial, history, expected_history;
static float input[TOKENS][QKV], rows[TOKENS][QKV], expected[TOKENS][QKV];
static uint32_t seed=0xe2b71a64u;

__attribute__((noinline))
static void baseline(float *qkv,ring state,unsigned p,const float *w) {
    for (unsigned c=0;c<CHANNELS;++c) {
        float current=qkv[c];
        qkv[c]=qx_silu(w[c*4]*state[(p+1)%4][c]+w[c*4+1]*state[(p+2)%4][c]+
                       w[c*4+2]*state[(p+3)%4][c]+w[c*4+3]*current);
        state[p][c]=current;
    }
}

static float sample(void) {
    seed=1664525u*seed+1013904223u;
    return (int32_t)seed * 0x1p-30f;
}

static void seeded(void) {
    for (unsigned c=0;c<CHANNELS;++c) {
        for (unsigned t=0;t<TAPS;++t) {
            weights[c*TAPS+t]=sample()*4.0f;
            initial[t][c]=sample();
        }
        for (unsigned j=0;j<TOKENS;++j) input[j][c]=sample();
    }
    const float edges[]={-120.0f,-112.0f,-104.0f,-87.0f,-0x1p-149f,
                         -0.0f,0.0f,0x1p-149f,87.0f,120.0f};
    for (unsigned c=0;c<sizeof(edges)/sizeof(edges[0]);++c) {
        for (unsigned t=0;t<TAPS;++t) weights[c*TAPS+t]=t==3 ? 1.0f : 0.0f;
        input[0][c]=edges[c];
    }
}

static int read_fixture(const char *file,void *out,size_t bytes) {
    FILE *f=fopen(file,"rb");
    if (!f) return 1;
    int bad=fread(out,1,bytes,f)!=bytes || fgetc(f)!=EOF;
    fclose(f);
    return bad;
}

static void reset(void) {
    memcpy(history,initial,sizeof(history));
    memcpy(rows,input,sizeof(rows));
}

static void block(float *qkv,ring state,unsigned p,const float *w) {
    gdn_conv_block(qkv,state,p,w,0,CHANNELS);
}

static void advance(convolve kernel,unsigned pos,unsigned count,float chunk[][QKV]) {
    for (unsigned j=0;j<count;++j) kernel(chunk[j],history,(pos+j)%TAPS,weights);
}

int main(int argc,char **argv) {
    if (argc!=4) return 2;
    int real=strcmp(argv[2],"-")!=0;
    if (real) {
        if (read_fixture(argv[2],input,sizeof(input)) ||
            read_fixture(argv[3],weights,sizeof(weights))) return 2;
    } else seeded();
    unsigned pos=real ? 0 : 3;
    if (strcmp(argv[1],"check")==0) {
        reset();
        advance(baseline,pos,TOKENS,rows);
        memcpy(expected,rows,sizeof(rows));
        memcpy(expected_history,history,sizeof(history));
        reset();
        advance(block,pos,TOKENS,rows);
        int batch=memcmp(rows,expected,sizeof(rows));
        int state=memcmp(history,expected_history,sizeof(history));
        reset();
        advance(block,pos,2,rows);
        advance(block,pos+2,TOKENS-2,rows+2);
        int split=memcmp(rows,expected,sizeof(rows));
        int split_state=memcmp(history,expected_history,sizeof(history));
        for (unsigned j=TOKENS-TAPS;j<TOKENS;++j) {
            if (memcmp(history[(pos+j)%TAPS],input[j],sizeof(history[0]))) split_state=1;
        }
        printf("tokens=%u output_diff=%d ring_diff=%d split_output_diff=%d split_ring_diff=%d\n",
               TOKENS,batch,state,split,split_state);
        return !!(batch||state||split||split_state);
    }
    convolve kernel;
    if (strcmp(argv[1],"baseline")==0) kernel=baseline;
    else if (strcmp(argv[1],"block")==0) kernel=block;
    else return 2;
    for (unsigned run=0;run<3;++run) {
        reset();
        unsigned long long start=hexagon_sim_read_pcycles();
        advance(kernel,pos,1,rows);
        unsigned long long elapsed=hexagon_sim_read_pcycles()-start;
        uint32_t hash=2166136261u;
        const unsigned char *data=(const unsigned char *)rows[0];
        for (unsigned i=0;i<sizeof(rows[0]);++i) hash=(hash^data[i])*16777619u;
        printf("run=%u hash=%08x stage_pcycles=%llu\n",run,(unsigned)hash,elapsed);
    }
    return 0;
}
