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
enum { N=48, K=512, INPUTS=INT_INPUTS };

typedef struct {
    float f32[N*K];
    uint16_t bf16[N*K];
    uint16_t input[INPUTS*K];
    float expected[2][INPUTS*N];
} fixture;

static fixture f;

#if !defined(__HVX__)
static float weights[N*K];

static void generate(void) {
    uint32_t state=31;
    int_inputs(&state,K,f.input);
    for (unsigned i=0;i<N*K;++i) {
        /* Values span several binary exponents. */
        float value=((int)(lcg(&state)>>16)-32768)/32768.0f*(float)(1u<<(i%7))*0.01f;
        uint32_t bits;
        f.f32[i]=value;
        memcpy(&bits,&value,sizeof(bits));
        f.bf16[i]=(uint16_t)(bits>>16);
    }
    int_reference(f.f32,N,K,f.input,f.expected[0]);
    for (unsigned i=0;i<N*K;++i) {
        uint32_t bits=(uint32_t)f.bf16[i]<<16;
        memcpy(weights+i,&bits,sizeof(bits));
    }
    int_reference(weights,N,K,f.input,f.expected[1]);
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
    static float actual[INPUTS*N];
    if (!x) return 1;
    qx_float_rows(f.input,INPUTS*K,x);
    for (unsigned t=0;t<2;++t) {
        memset(actual,0,sizeof(actual));
        float_dot_matmul(types[t],N,K,raw[t],x,INPUTS,actual,N);
        for (unsigned n=0;n<INPUTS;++n)
            failures+=row_failed("float_dot",types[t],n,actual+n*N,f.expected[t]+n*N,N,0.00001);
    }
    hexagon_sim_init_timer();
    for (unsigned t=0;t<2;++t) for (unsigned m=1;m<=INPUTS;m+=2) {
        hexagon_sim_clear_timer();
        hexagon_sim_start_timer();
        float_dot_matmul(types[t],N,K,raw[t],x,m,actual,N);
        hexagon_sim_end_timer();
        printf("float_path type=%u rows=%u weights=%u ",types[t],m,N*K);
        hexagon_sim_show_timer(stdout);
    }
    printf("float_dot failures=%u\n",failures);
    return failures!=0;
#endif
}
