#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__HVX__)
#include "../../weights/vendor/iq_tables.inc"
#endif
#include "iq2_int.h"
#include "int_fixture.h"

#if defined(__HVX__)
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
void qx_compact_decode_rows(unsigned type,const uint8_t *raw,unsigned rows,unsigned k,uint16_t *out);
#endif

/* The host writes raw IQ2_XXS and IQ2_S rows, FP16 rows and a double-precision reference from the
   vendor decoder. The v81 simulator runs the integer kernel on all rows at once. */
enum { N=48, K=512, INPUTS=INT_INPUTS, XXS_BYTES=N*(K/256)*66, S_BYTES=N*(K/256)*82 };

typedef struct {
    uint8_t xxs[XXS_BYTES], s[S_BYTES];
    uint16_t input[INPUTS*K];
    float expected[2][INPUTS*N],quantized[2][INPUTS*N];
} fixture;

static fixture f;

#if !defined(__HVX__)
#include "../../weights/vendor/decode.inc"
static float weights[N*K];

static void generate(void) {
    uint32_t state=31;
    int_inputs(&state,K,f.input);
    for (unsigned t=0;t<2;++t) {
        unsigned bytes=t?82:66;
        uint8_t *raw=t?f.s:f.xxs;
        for (unsigned r=0;r<N;++r) for (unsigned b=0;b<K/256;++b) {
            uint8_t *block=raw+(r*(K/256)+b)*bytes;
            /* Block 1 of row 1 holds the largest value in every field. Every byte pattern is a valid block. */
            for (unsigned i=2;i<bytes;++i) block[i]=r==1 && b==1 ? 255 : lcg(&state)>>24;
            uint16_t d=half(0.0004f*(1+r+3*b)*((r+b)%3 ? 1.0f : -1.0f));
            memcpy(block,&d,2);
            if (t) qz_decode_iq2_s(block,weights+r*K+256*b,256);
            else qz_decode_iq2_xxs(block,weights+r*K+256*b,256);
        }
        int_reference(weights,N,K,f.input,f.expected[t]);
        int_quantized_reference(weights,N,K,f.input,f.quantized[t]);
    }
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
    const unsigned types[2]={16,22};
    unsigned failures=0;
    static qx_int_row row;
    qx_iq2_int_row *rows=memalign(128,INPUTS*sizeof(*rows));
    static float actual[INPUTS*N];
    static uint16_t decoded[N*K] __attribute__((aligned(128)));
    if (!rows) return 1;
    for (unsigned n=0;n<INPUTS;++n) {
        if (qx_int_quantize(f.input+n*K,K,&row)) return 1;
        qx_iq2_int_prepare(&row,K,rows+n);
    }
    for (unsigned t=0;t<2;++t) {
        memset(actual,0,sizeof(actual));
        iq2_int_matmul(types[t],N,K,t?f.s:f.xxs,rows,INPUTS,actual,N);
        for (unsigned n=0;n<INPUTS;++n) {
            failures+=int_failed("iq2_int",types[t],n,actual+n*N,f.expected[t]+n*N,N);
            failures+=int_exact_failed("iq2_int",types[t],n,actual+n*N,f.quantized[t]+n*N,N);
        }
    }
    hexagon_sim_init_timer();
    for (unsigned t=0;t<2;++t) {
        for (unsigned m=1;m<=INPUTS;++m) {
            hexagon_sim_clear_timer();
            hexagon_sim_start_timer();
            iq2_int_matmul(types[t],N,K,t?f.s:f.xxs,rows,m,actual,N);
            hexagon_sim_end_timer();
            printf("integer_path type=%u rows=%u weights=%u ",types[t],m,N*K);
            hexagon_sim_show_timer(stdout);
        }
        hexagon_sim_clear_timer();
        hexagon_sim_start_timer();
        qx_compact_decode_rows(types[t],t?f.s:f.xxs,N,K,decoded);
        hexagon_sim_end_timer();
        printf("fp16_decode type=%u weights=%u ",types[t],N*K);
        hexagon_sim_show_timer(stdout);
    }
    printf("iq2_int failures=%u\n",failures);
    return failures!=0;
#endif
}
