#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "k_int.h"
#include "int_fixture.h"

#if defined(__HVX__)
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
#endif

/* The host writes raw Q4_K, Q5_K and Q6_K rows, FP16 rows and a double-precision reference from the
   vendor decoder. The v81 simulator runs the integer kernel on all rows at once. */
enum { N=48, K=512, INPUTS=INT_INPUTS, TYPES=3, Q4_BYTES=N*(K/256)*144, Q5_BYTES=N*(K/256)*176,
       Q6_BYTES=N*(K/256)*210 };

typedef struct {
    uint8_t q4[Q4_BYTES], q5[Q5_BYTES], q6[Q6_BYTES];
    uint16_t input[INPUTS*K];
    float expected[TYPES][INPUTS*N];
} fixture;

static fixture f;
static const unsigned types[TYPES]={12,13,14};

static uint8_t *weight_rows(unsigned t) { return t==2?f.q6:t?f.q5:f.q4; }

#if !defined(__HVX__)
#include "../../weights/vendor/decode.inc"
static float weights[N*K];


static void generate(void) {
    uint32_t state=29;
    int_inputs(&state,K,f.input);
    for (unsigned t=0;t<TYPES;++t) {
        unsigned bytes=t==2?210:t?176:144;
        uint8_t *raw=weight_rows(t);
        for (unsigned r=0;r<N;++r) for (unsigned b=0;b<K/256;++b) {
            uint8_t *block=raw+(r*(K/256)+b)*bytes;
            uint16_t d=half(0.0004f*(1+r+3*b)*((r+b)%3 ? 1.0f : -1.0f)),dmin=half(0.0003f*(2+r)*(b ? -1.0f : 1.0f));
            if (t==2) {
                /* Q6_K: ql, qh, 16 signed scales, d. Block 1 of row 1 holds code 63 and the scale limits.
                   Block 0 of row 2 holds code 0 and scale -128. */
                for (unsigned i=0;i<208;++i) block[i]=lcg(&state)>>24;
                if (r==1 && b==1) {
                    memset(block,255,192);
                    for (unsigned i=0;i<16;++i) block[192+i]=i%2 ? 0x80 : 0x7f;
                }
                if (r==2 && b==0) {
                    memset(block,0,192);
                    memset(block+192,0x80,16);
                }
                memcpy(block+208,&d,2);
                qz_decode_q6_k(block,weights+r*K+256*b,256);
                continue;
            }
            /* Block 1 of row 1 holds the largest value in every field. */
            for (unsigned i=4;i<bytes;++i) block[i]=r==1 && b==1 ? 255 : lcg(&state)>>24;
            memcpy(block,&d,2);
            memcpy(block+2,&dmin,2);
            if (t) qz_decode_q5_k(block,weights+r*K+256*b,256);
            else qz_decode_q4_k(block,weights+r*K+256*b,256);
        }
        int_reference(weights,N,K,f.input,f.expected[t]);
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
    unsigned failures=0;
    static qx_int_row row;
    /* Q4_K and Q5_K share one depth order. Q6_K has its own. */
    qx_k_int_row *rows=memalign(128,2*INPUTS*sizeof(*rows));
    static float actual[INPUTS*N];
    if (!rows) return 1;
    for (unsigned n=0;n<INPUTS;++n) {
        if (qx_int_quantize(f.input+n*K,K,&row)) return 1;
        qx_k_int_prepare(12,&row,K,rows+n);
        qx_k_int_prepare(14,&row,K,rows+INPUTS+n);
    }
    for (unsigned t=0;t<TYPES;++t) {
        memset(actual,0,sizeof(actual));
        k_int_matmul(types[t],N,K,weight_rows(t),rows+(t==2)*INPUTS,INPUTS,actual,N);
        for (unsigned n=0;n<INPUTS;++n) failures+=int_failed("k_int",types[t],n,actual+n*N,f.expected[t]+n*N,N);
    }
    hexagon_sim_init_timer();
    for (unsigned t=0;t<TYPES;++t) for (unsigned m=1;m<=INPUTS;m+=2) {
        hexagon_sim_clear_timer();
        hexagon_sim_start_timer();
        k_int_matmul(types[t],N,K,weight_rows(t),rows+(t==2)*INPUTS,m,actual,N);
        hexagon_sim_end_timer();
        printf("integer_path type=%u rows=%u weights=%u ",types[t],m,N*K);
        hexagon_sim_show_timer(stdout);
    }
    printf("k_int failures=%u\n",failures);
    return failures!=0;
#endif
}
