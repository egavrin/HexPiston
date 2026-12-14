#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "k_int.h"
#include "k_tile_int.h"
#include "int_fixture.h"

#if defined(__HVX__)
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
#endif

/* The host writes raw and tiled Q2_K, Q4_K and Q3_K rows, FP16 rows and a double-precision reference from the
   vendor decoder (qx_q3_k_decode for Q3_K). The v81 simulator runs the tiled kernel on all rows, and times it
   against the row-major kernel (Q3_K has none). */
#ifndef QX_K_TILE_K
#define QX_K_TILE_K 512
#endif
enum { N=64, K=QX_K_TILE_K, INPUTS=INT_INPUTS, TYPES=3, Q2_BYTES=N*(K/256)*84, Q4_BYTES=N*(K/256)*144, Q3_BYTES=N*(K/256)*110 };

typedef struct {
    uint8_t q2[Q2_BYTES], q4[Q4_BYTES], q3[Q3_BYTES], tiled2[Q2_BYTES], tiled4[Q4_BYTES], tiled3[Q3_BYTES];
    uint16_t input[INPUTS*K];
    float expected[TYPES][INPUTS*N],quantized[TYPES][INPUTS*N];
} fixture;

static fixture f;
static const unsigned types[TYPES]={10,12,11};
static uint8_t *raw_of(unsigned t) { return t==2?f.q3:t?f.q4:f.q2; }
static uint8_t *tiled_of(unsigned t) { return t==2?f.tiled3:t?f.tiled4:f.tiled2; }
static size_t bytes_of(unsigned t) { return t==2?Q3_BYTES:t?Q4_BYTES:Q2_BYTES; }

#if !defined(__HVX__)
#include "../../weights/vendor/decode.inc"
static float weights[N*K];

static void generate(void) {
    uint32_t state=31;
    int_inputs(&state,K,f.input);
    for (unsigned t=0;t<TYPES;++t) {
        unsigned bytes=qx_k_block_bytes(types[t]);
        uint8_t *raw=raw_of(t);
        for (unsigned r=0;r<N;++r) for (unsigned b=0;b<K/256;++b) {
            uint8_t *block=raw+(r*(K/256)+b)*bytes;
            uint16_t d=half(0.0004f*(1+r+3*b)*((r+b)%3 ? 1.0f : -1.0f)),dmin=half(0.0003f*(2+r)*(b ? -1.0f : 1.0f));
            /* Block 1 of rows 1 and 33 holds the largest value in every field, block 0 of rows 2 and 34 the smallest. */
            unsigned d_at=t==2?108:t?0:80,first=t==1?4:0,last=t==1?bytes:d_at;
            for (unsigned i=first;i<last;++i) block[i]=r%32==1 && b==1 ? 255 : t==2 && r%32==2 && !b ? 0 : lcg(&state)>>24;
            memcpy(block+d_at,&d,2);
            if (t<2) memcpy(block+d_at+2,&dmin,2);
            if (t==2) qx_q3_k_decode(block,weights+r*K+256*b,256);
            else if (t) qz_decode_q4_k(block,weights+r*K+256*b,256);
            else qz_decode_q2_k(block,weights+r*K+256*b,256);
        }
        qx_k_tile_rows(types[t],N,K,tiled_of(t),raw,1);
        /* The relayout inverts. */
        static uint8_t back[Q4_BYTES];
        qx_k_tile_rows(types[t],N,K,tiled_of(t),back,0);
        if (memcmp(back,raw,bytes_of(t))) { printf("k_tile type=%u relayout does not invert\n",types[t]); exit(1); }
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
    unsigned failures=0;
    enum { WIDE=4*INT_INPUTS+1, STRIDE=N+3 };
    qx_int_row *rows=memalign(128,WIDE*sizeof(*rows));
    qx_k_int_row *prepared=memalign(128,TYPES*INPUTS*sizeof(*prepared));
    static float actual[INPUTS*N];
    if (!rows || !prepared) return 1;
    for (unsigned n=0;n<INPUTS;++n) {
        if (qx_int_quantize(f.input+n*K,K,rows+n)) return 1;
        for (unsigned t=0;t<2;++t) qx_k_int_prepare(types[t],rows+n,K,prepared+t*INPUTS+n);
    }
    for (unsigned t=0;t<TYPES;++t) {
        memset(actual,0,sizeof(actual));
        k_tile_matmul(types[t],N,K,tiled_of(t),rows,INPUTS,actual,N);
        for (unsigned n=0;n<INPUTS;++n) {
            failures+=int_failed("k_tile",types[t],n,actual+n*N,f.expected[t]+n*N,N);
            failures+=int_exact_failed("k_tile",types[t],n,actual+n*N,f.quantized[t]+n*N,N);
        }
        /* Each row count, on a 128-byte aligned copy and on a copy one byte past alignment, gives the values
           of its rows in the six-row call. The pack aligns tiles, so the device takes the aligned path. */
        size_t bytes=bytes_of(t);
        uint8_t *copy=memalign(128,bytes+128);
        static float part[INPUTS*N];
        unsigned same=1;
        if (!copy) return 1;
        for (unsigned skew=0;skew<2;++skew) {
            memcpy(copy+skew,tiled_of(t),bytes);
            for (unsigned m=1;m<=INPUTS;++m) {
                k_tile_matmul(types[t],N,K,copy+skew,rows,m,part,N);
                same&=!memcmp(part,actual,m*N*sizeof(float));
            }
            if (types[t]==11) {
                /* Q3_K shares unpacked weights across up to 24 rows. Give each
                   six-row group a different scale and check the fallback at 25. */
                static float single[WIDE*STRIDE],wide[WIDE*STRIDE];
                memset(single,0x5a,sizeof(single));
                for (unsigned j=0;j<WIDE;++j) {
                    if (j>=INPUTS) {
                        rows[j]=rows[j%INPUTS];
                        for (unsigned b=0;b<K/256;++b) rows[j].scale[b]*=1+j/INPUTS;
                    }
                    k_tile_matmul(11,N,K,copy+skew,rows+j,1,single+j*STRIDE,STRIDE);
                    if (j<INPUTS) continue;
                    memset(wide,0x5a,sizeof(wide));
                    k_tile_matmul(11,N,K,copy+skew,rows,j+1,wide,STRIDE);
                    same&=!memcmp(single,wide,sizeof(wide));
                }
            }
        }
        free(copy);
        printf("k_tile type=%u fixture_skew=%u rows_1_to_6_aligned_and_skewed_equal_six=%u\n",types[t],
               (unsigned)((uintptr_t)tiled_of(t)&127),same);
        failures+=!same;
    }
    hexagon_sim_init_timer();
    /* Time the aligned tiles that the device reads. */
    uint8_t *aligned_tiles[TYPES];
    for (unsigned t=0;t<TYPES;++t) {
        if (!(aligned_tiles[t]=memalign(128,bytes_of(t)))) return 1;
        memcpy(aligned_tiles[t],tiled_of(t),bytes_of(t));
    }
    for (unsigned t=0;t<TYPES;++t) for (unsigned tiled=t==2;tiled<2;++tiled) for (unsigned m=1;m<=INPUTS;++m) {
        hexagon_sim_clear_timer();
        hexagon_sim_start_timer();
        if (tiled) k_tile_matmul(types[t],N,K,aligned_tiles[t],rows,m,actual,N);
        else k_int_matmul(types[t],N,K,raw_of(t),prepared+t*INPUTS,m,actual,N);
        hexagon_sim_end_timer();
        printf("integer_path type=%u layout=%s rows=%u weights=%u ",types[t],tiled?"tiled":"row_major",m,N*K);
        hexagon_sim_show_timer(stdout);
    }
    printf("k_tile failures=%u\n",failures);
    return failures!=0;
#endif
}
