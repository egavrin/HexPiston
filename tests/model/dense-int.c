#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "dense_int.h"
#include "int_fixture.h"

#if defined(__HVX__)
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
#endif

/* The host writes versioned Q8_0 and IQ4_XS planes, FP16 rows and a double-precision reference.
   The v81 simulator runs the integer kernel and checks each row by relative L2 error.
   Q8_0 has 4 more rows in a partial final panel (as the 260-row hyperconnection projections), which
   dense_int_tail computes. */
#ifndef QX_DENSE_INT_K
#define QX_DENSE_INT_K 512
#endif
enum { N=64, TAIL=4, Q8_N=N+TAIL, K=QX_DENSE_INT_K, INPUTS=INT_INPUTS, Q8_BYTES=Q8_N*(K/32)*34, IQ4_BYTES=N*(K/256)*136 };

typedef struct {
    uint8_t q8[Q8_BYTES], iq4[IQ4_BYTES];
    uint16_t input[INPUTS*K];
    float expected_q8[INPUTS*Q8_N], expected_iq4[INPUTS*N], quantized_q8[INPUTS*Q8_N], quantized_iq4[INPUTS*N];
} fixture;

static fixture f;

#if !defined(__HVX__)
/* The vendor decoder gives a reference that shares no formula with the kernel. */
#include "../../weights/vendor/decode.inc"
static uint8_t raw[Q8_BYTES];
static float weights[Q8_N*K];



static void generate(void) {
    uint32_t state=13;
    int_inputs(&state,K,f.input);
    /* Q8_0: one binary16 scale and 32 signed bytes for each block. */
    for (unsigned r=0;r<Q8_N;++r) for (unsigned b=0;b<K/32;++b) {
        uint8_t *block=raw+(r*(K/32)+b)*34;
        uint16_t d=half(0.001f*(1+r+3*b)*((r+b)%3 ? 1.0f : -1.0f));
        memcpy(block,&d,2);
        for (unsigned x=0;x<32;++x) {
            /* Block 1 holds the largest magnitude at every depth. */
            block[2+x]=b==1 ? 128 : lcg(&state)>>24;
        }
        qz_decode_q8_0(block,weights+r*K+32*b,32);
    }
    for (unsigned p=0;p<Q8_N;p+=32)
        qx_dense_reorder_panel(8,Q8_N-p<32?Q8_N-p:32,K,raw+p*(K/32)*34,f.q8+p*(K/32)*34,0);
    int_reference(weights,Q8_N,K,f.input,f.expected_q8);
    int_quantized_reference(weights,Q8_N,K,f.input,f.quantized_q8);
    /* IQ4_XS: scale, eight 6-bit group multipliers and 256 table codes for each block. */
    for (unsigned r=0;r<N;++r) for (unsigned b=0;b<K/256;++b) {
        uint8_t *block=raw+(r*(K/256)+b)*136;
        uint16_t d=half(0.0005f*(1+r+5*b)*((r+b)%2 ? 1.0f : -1.0f));
        memcpy(block,&d,2);
        for (unsigned i=2;i<136;++i) block[i]=lcg(&state)>>24;
        qz_decode_iq4_xs(block,weights+r*K+256*b,256);
    }
    for (unsigned p=0;p<N;p+=32)
        qx_dense_reorder_panel(23,32,K,raw+p*(K/256)*136,f.iq4+p*(K/256)*136,0);
    int_reference(weights,N,K,f.input,f.expected_iq4);
    int_quantized_reference(weights,N,K,f.input,f.quantized_iq4);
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
    const unsigned types[2]={8,23};
    unsigned failures=0;
    static qx_int_row rows[INPUTS];
    static float actual[INPUTS*Q8_N];
    for (unsigned n=0;n<INPUTS;++n)
        if (qx_int_quantize(f.input+n*K,K,rows+n)) return 1;
    for (unsigned t=0;t<2;++t) {
        unsigned n_out=t?N:Q8_N;
        dense_int_matmul(types[t],N,K,t?f.iq4:f.q8,rows,INPUTS,actual,n_out);
        if (!t) dense_int_tail(TAIL,K,f.q8+N*(K/32)*34,f.input,INPUTS,actual+N,Q8_N);
        /* The tail rows take the FP16 input, so the quantized check covers the first N rows. */
        for (unsigned n=0;n<INPUTS;++n) {
            failures+=int_failed("dense_int",types[t],n,actual+n*n_out,(t?f.expected_iq4:f.expected_q8)+n*n_out,n_out);
            failures+=int_exact_failed("dense_int",types[t],n,actual+n*n_out,(t?f.quantized_iq4:f.quantized_q8)+n*n_out,N);
        }
    }
    /* The HVX tail against dense_int_tail_scalar on the fixture rows and on edge rows: zeros, +-65504, FP16 subnormals.
       Limit: error at most 1e-5 of the largest product magnitude sum of the output. */
    {
        static uint16_t edge[INPUTS*K];
        memcpy(edge,f.input,sizeof(edge));
        static const uint16_t specials[]={0x0000,0x8000,0x7bff,0xfbff,0x0001,0x8001,0x03ff,0x3c00};
        for (unsigned i=0;i<K;++i) { edge[i]=0; edge[K+i]=specials[i%8]; edge[2*K+i]=i%2?0x7bff:0xfbff; }
        const uint8_t *panel=f.q8+N*(K/32)*34;
        double worst=0;
        for (unsigned v=0;v<2;++v) {
            const uint16_t *in=v?edge:f.input;
            float got[INPUTS*TAIL],want[INPUTS*TAIL];
            dense_int_tail(TAIL,K,panel,in,INPUTS,got,TAIL);
            dense_int_tail_scalar(TAIL,K,panel,in,INPUTS,want,TAIL);
            for (unsigned i=0;i<INPUTS*TAIL;++i) {
                /* The scale of the sum: the sum of the absolute products. */
                double scale=0;
                for (unsigned b=0;b<K/32;++b) for (unsigned x=0;x<32;++x) {
                    const uint8_t *plane=panel+(size_t)b*34*TAIL+i%TAIL;
                    uint16_t bits=(uint16_t)(plane[0]|plane[TAIL]<<8); __fp16 d,h; memcpy(&d,&bits,2);
                    memcpy(&h,in+(i/TAIL)*K+32*b+x,2);
                    scale+=fabs((double)d*(int8_t)plane[(2+x)*TAIL]*(double)h);
                }
                double e=scale?fabs((double)got[i]-want[i])/scale:fabs((double)got[i]-want[i]);
                if (e>worst) worst=e;
            }
        }
        printf("dense_int_tail hvx_vs_scalar max_error_over_abs_sum=%.3g\n",worst);
        failures+=!(worst<=1e-5);
        hexagon_sim_init_timer();
        hexagon_sim_clear_timer(); hexagon_sim_start_timer();
        float sink[TAIL];
        dense_int_tail(TAIL,K,panel,f.input,1,sink,TAIL);
        hexagon_sim_end_timer(); printf("tail_hvx rows=1 k=%u ",K); hexagon_sim_show_timer(stdout);
        hexagon_sim_clear_timer(); hexagon_sim_start_timer();
        dense_int_tail_scalar(TAIL,K,panel,f.input,1,sink,TAIL);
        hexagon_sim_end_timer(); printf("tail_scalar rows=1 k=%u ",K); hexagon_sim_show_timer(stdout);
    }
    /* Check that row count, the alternating 64-byte offset of Q8 blocks,
       and unaligned DMA fringes never change any dot product. Include the
       -128 weights and outlier rows from the independent reference above. */
    for (unsigned t=0;t<2;++t) {
        unsigned n_out=t?N:Q8_N,same=1;
        static float six[INPUTS*Q8_N],part[INPUTS*Q8_N];
        static uint8_t copy[Q8_BYTES+128] __attribute__((aligned(128)));
        dense_int_matmul(types[t],N,K,t?f.iq4:f.q8,rows,INPUTS,six,n_out);
        uint32_t hash=2166136261u;
        for (unsigned j=0;j<INPUTS;++j) for (unsigned i=0;i<N*sizeof(float);++i)
            hash=(hash^((uint8_t *)(six+j*n_out))[i])*16777619u;
        const unsigned offsets[]={0,3,64};
        for (unsigned s=0;s<3;++s) {
            uint8_t *at=copy+offsets[s];
            memcpy(at,t?f.iq4:f.q8,t?IQ4_BYTES:Q8_BYTES);
            for (unsigned m=1;m<=INPUTS;++m) {
                dense_int_matmul(types[t],N,K,at,rows,m,part,n_out);
                for (unsigned j=0;j<m;++j) same&=!memcmp(part+j*n_out,six+j*n_out,N*sizeof(float));
            }
        }
        printf("dense_int type=%u rows_1_to_6_aligned_and_skewed_equal_six=%u hash=%08x\n",types[t],same,(unsigned)hash);
        failures+=!same;
    }
    /* Compact Q8 also permits a final block of fewer than eight groups.
       Keep the activations unchanged. A missing group must contribute
       exactly as much as a zero weight group and the next panel must
       start at the shorter pitch. Poison any unintended trailing loads. */
    if (K==512) {
        static uint8_t short_panel[Q8_BYTES],padded[Q8_BYTES];
        static float reference[INPUTS*N];
        unsigned same=1;
        for (unsigned group=1;group<K/32;++group) {
            unsigned depth=group*32;
            memset(short_panel,0xff,sizeof(short_panel));
            memset(padded,0,sizeof(padded));
            for (unsigned i=0;i<N/32;++i) {
                memcpy(short_panel+i*depth*34,f.q8+i*K*34,depth*34);
                memcpy(padded+i*K*34,f.q8+i*K*34,depth*34);
            }
            dense_int_matmul(8,N,K,padded,rows,INPUTS,reference,N);
            for (unsigned m=1;m<=INPUTS;++m) {
                dense_int_matmul(8,N,depth,short_panel,rows,m,actual,N);
                same&=!memcmp(actual,reference,m*N*sizeof(float));
            }
        }
        printf("dense_int q8 partial_groups_equal_zero_padding=%u\n",same);
        failures+=!same;
    }
    /* Counts cover one weight pass for m rows. */
    hexagon_sim_init_timer();
    for (unsigned t=0;t<2;++t) for (unsigned m=1;m<=INPUTS;++m) {
        hexagon_sim_clear_timer();
        hexagon_sim_start_timer();
        dense_int_matmul(types[t],N,K,t?f.iq4:f.q8,rows,m,actual,t?N:Q8_N);
        hexagon_sim_end_timer();
        printf("integer_path type=%u rows=%u weights=%u ",types[t],m,N*K);
        hexagon_sim_show_timer(stdout);
    }
    static qx_int_row row;
    hexagon_sim_clear_timer();
    hexagon_sim_start_timer();
    qx_int_quantize(f.input,K,&row);
    hexagon_sim_end_timer();
    printf("row_conversion values=%u ",K);
    hexagon_sim_show_timer(stdout);
    printf("dense_int failures=%u\n",failures);
    return failures!=0;
#endif
}
