#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "float_dot.h"
#include "int_fixture.h"

#if defined(__HVX__)
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
#endif

/* The host writes raw F32 and BF16 rows, FP16 rows and a double-precision reference from the raw values.
   The v81 simulator runs the float32 kernel on all rows at once. */
#ifndef QX_FLOAT_K
#define QX_FLOAT_K 512
#endif
enum { N=49, K=QX_FLOAT_K, INPUTS=4*INT_INPUTS, STRIDE=N+3 };

typedef struct {
    float f32[N*K];
    uint16_t bf16[N*K];
    uint16_t input[INPUTS*K];
    float expected[2][INPUTS*N],ordered[2][INPUTS*N];
} fixture;

static fixture f;

#if !defined(__HVX__)
static float weights[N*K];

/* Match the production 32 independent F32 accumulators, then halve the
   distance at each step of the horizontal sum. Contracting multiply/add or
   splitting a long dot in two would change which expert wins a close tie. */
static void reference(const float *w,unsigned type) {
    for (unsigned j=0;j<INPUTS;j+=INT_INPUTS)
        int_reference(w,N,K,f.input+j*K,f.expected[type]+j*N);
    float *out=f.ordered[type];
    for (unsigned j=0;j<INPUTS;++j) for (unsigned r=0;r<N;++r) {
        float lane[32]={0};
        for (unsigned i=0;i<K;++i) lane[i%32]+=w[r*K+i]*single(f.input[j*K+i]);
        for (unsigned d=16;d;d/=2) for (unsigned i=0;i<d;++i) lane[i]+=lane[i+d];
        out[j*N+r]=lane[0];
    }
}

static void generate(void) {
    uint32_t state=31;
    int_inputs(&state,K,f.input);
    /* Keep the original six inputs and weights. A second set and both
       negations expose a skipped or repeated group in a wide verifier. */
    uint32_t more=state;
    int_inputs(&more,K,f.input+2*INT_INPUTS*K);
    for (unsigned i=0;i<INT_INPUTS*K;++i) {
        f.input[i+INT_INPUTS*K]=f.input[i]^0x8000;
        f.input[i+3*INT_INPUTS*K]=f.input[i+2*INT_INPUTS*K]^0x8000;
    }
    for (unsigned i=0;i<N*K;++i) {
        /* Values span several binary exponents. */
        float value=((int)(lcg(&state)>>16)-32768)/32768.0f*(float)(1u<<(i%7))*0.01f;
        uint32_t bits;
        f.f32[i]=value;
        memcpy(&bits,&value,sizeof(bits));
        f.bf16[i]=(uint16_t)(bits>>16);
    }
    reference(f.f32,0);
    for (unsigned i=0;i<N*K;++i) {
        uint32_t bits=(uint32_t)f.bf16[i]<<16;
        memcpy(weights+i,&bits,sizeof(bits));
    }
    reference(weights,1);
}
#endif

int main(int argc,char **argv) {
    if (argc!=2) return 2;
#if !defined(__HVX__)
    generate();
    FILE *file=fopen(argv[1],"wb");
    return !file || fwrite(&f,sizeof(f),1,file)!=1 || fclose(file);
#else
    SIM_ACQUIRE_HVX;
    FILE *file=fopen(argv[1],"rb");
    if (!file || fread(&f,sizeof(f),1,file)!=1) return 1;
    fclose(file);
    const unsigned types[2]={0,30};
    const uint8_t *raw[2]={(const uint8_t *)f.f32,(const uint8_t *)f.bf16};
    unsigned failures=0;
    float *x=memalign(128,INPUTS*K*sizeof(float));
    static float actual[INPUTS*STRIDE];
    uint8_t *buf=memalign(128,sizeof(f.f32)+128);
    if (!x || !buf) return 1;
    qx_float_rows(f.input,INPUTS*K,x);
    for (unsigned i=0;i<INPUTS*K;++i) if (x[i]!=single(f.input[i])) return 1;
    const unsigned offsets[]={0,3,64};
    for (unsigned t=0;t<2;++t) for (unsigned o=0;o<3;++o) {
        uint8_t *w=buf+offsets[o];
        memcpy(w,raw[t],t?sizeof(f.bf16):sizeof(f.f32));
        for (unsigned m=1;m<=INPUTS;++m) {
            for (unsigned i=0;i<INPUTS*STRIDE;++i) actual[i]=1234567.0f;
            float_dot_matmul(types[t],N,K,w,x,m,actual,STRIDE);
            for (unsigned j=0;j<INPUTS;++j) {
                if (j<m && memcmp(actual+j*STRIDE,f.ordered[t]+j*N,N*sizeof(float))) {
                    printf("ordered mismatch type=%u k=%u m=%u j=%u offset=%u\n",types[t],K,m,j,offsets[o]);
                    ++failures;
                }
                for (unsigned r=j<m?N:0;r<STRIDE;++r) failures+=actual[j*STRIDE+r]!=1234567.0f;
                if (j<m && m==INPUTS && !o)
                    failures+=row_failed("float_dot",types[t],j,actual+j*STRIDE,f.expected[t]+j*N,N,0.00001);
            }
        }
    }
    uint16_t edge[68];
    for (unsigned i=0;i<68;++i) edge[i]=(uint16_t)((i&1?0x8000:0)|(i%3?i:0));
    for (unsigned off=0;off<2;++off) {
        x[off+67]=1234567.0f;
        qx_float_rows(edge+off,67,x+off);
        failures+=x[off+67]!=1234567.0f;
        for (unsigned i=off;i<off+67;++i) {
            float want=single(edge[i]);
            failures+=memcmp(x+i,&want,sizeof(want))!=0;
        }
    }
    hexagon_sim_init_timer();
    hexagon_sim_clear_timer();
    hexagon_sim_start_timer();
    qx_float_rows(f.input,INPUTS*K,x);
    hexagon_sim_end_timer();
    printf("float_input k=%u rows=%u ",K,INPUTS);
    hexagon_sim_show_timer(stdout);
    for (unsigned t=0;t<2;++t) {
        memcpy(buf,raw[t],t?sizeof(f.bf16):sizeof(f.f32));
        for (unsigned m=1;m<=INPUTS;++m) {
            hexagon_sim_clear_timer();
            hexagon_sim_start_timer();
            float_dot_matmul(types[t],N,K,buf,x,m,actual,N);
            hexagon_sim_end_timer();
            printf("float_path type=%u rows=%u k=%u weights=%u ",types[t],m,K,N*K);
            hexagon_sim_show_timer(stdout);
        }
    }
    printf("float_dot failures=%u\n",failures);
    return failures!=0;
#endif
}
