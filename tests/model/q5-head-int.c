#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "q5_head_int.h"
#include "int_fixture.h"

#if defined(__HVX__)
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
#endif

/* The host writes packed Q5_K tiles, FP16 rows and a double-precision reference.
   The v81 simulator runs the integer kernel and checks each row by relative L2 error. */
enum { ROWS=64, K=QX_Q5_HEAD_K, INPUTS=INT_INPUTS, EXTRA=48 };

typedef struct {
    uint8_t encoded[ROWS*QX_Q5_HEAD_ROW_BYTES];
    uint16_t input[INPUTS*K];
    float expected[INPUTS*ROWS], quantized[INPUTS*ROWS];
    /* More random rows for the argmax agreement: even rows near normal, odd rows heavy-tailed. */
    uint16_t extra[EXTRA*K];
    float extra_expected[EXTRA*ROWS], extra_quantized[EXTRA*ROWS];
} fixture;

static fixture f;

#if !defined(__HVX__)
static uint8_t raw[ROWS*QX_Q5_HEAD_ROW_BYTES];


/* GGUF Q5_K: d, dmin, 12 scale bytes, 32 high-bit bytes, 128 nibble bytes. */
static float weight(const uint8_t *block,unsigned i) {
    const uint8_t *s=block+4;
    unsigned g=i/32,l=i%32;
    unsigned scale=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
    unsigned minimum=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
    unsigned low=block[48+32*(g/2)+l];
    unsigned q=((g&1 ? low>>4 : low)&15)|(((block[16+l]>>g)&1)<<4);
    uint16_t d,dmin;
    memcpy(&d,block,2);
    memcpy(&dmin,block+2,2);
    return single(d)*(float)scale*(float)q-single(dmin)*(float)minimum;
}

static int generate(void) {
    uint32_t state=11;
    for (unsigned r=0;r<ROWS;++r) for (unsigned b=0;b<K/256;++b) {
        uint8_t *block=raw+r*QX_Q5_HEAD_ROW_BYTES+b*QX_Q5_HEAD_BLOCK_BYTES;
        /* Each row and block has its own scale pair. */
        uint16_t d=half(0.0001f*(1+r+3*b)),dmin=half((r+b)%3 ? 0.002f*(1+r%7+b) : -0.001f*(2+b));
        memcpy(block,&d,2);
        memcpy(block+2,&dmin,2);
        for (unsigned i=4;i<QX_Q5_HEAD_BLOCK_BYTES;++i) block[i]=lcg(&state)>>24;
        /* Block 1 holds the largest code at every depth. */
        if (b==1) memset(block+16,255,160);
    }
    qx_q5_head_window window={QX_Q5_HEAD_V1,0,ROWS};
    /* The window size rule does not apply to this short fixture. */
    for (unsigned p=0;p<ROWS;p+=32) for (unsigned b=0;b<K/256;++b) for (unsigned c=0;c<32;++c) {
        const uint8_t *block=raw+(p+c)*QX_Q5_HEAD_ROW_BYTES+b*QX_Q5_HEAD_BLOCK_BYTES;
        uint8_t *tile=f.encoded+((p/32)*(K/256)+b)*32*QX_Q5_HEAD_BLOCK_BYTES;
        memcpy(tile+2*c,block,2);
        memcpy(tile+64+2*c,block+2,2);
        for (unsigned i=4;i<QX_Q5_HEAD_BLOCK_BYTES;++i) tile[32*i+c]=block[i];
    }
    (void)window;
    int_inputs(&state,K,f.input);
    static float values[INPUTS*K];
    int_quantized(K,f.input,values);
    for (unsigned n=0;n<INPUTS;++n) for (unsigned r=0;r<ROWS;++r) {
        double sum=0,quantized=0;
        for (unsigned i=0;i<K;++i) {
            double w=weight(raw+r*QX_Q5_HEAD_ROW_BYTES+(i/256)*QX_Q5_HEAD_BLOCK_BYTES,i%256);
            sum+=w*single(f.input[n*K+i]);
            quantized+=w*values[n*K+i];
        }
        f.expected[n*ROWS+r]=(float)sum;
        f.quantized[n*ROWS+r]=(float)quantized;
    }
    for (unsigned n=0;n<EXTRA;++n) {
        for (unsigned i=0;i<K;++i) {
            float a=((int)(lcg(&state)>>16)-32768)/32768.0f,b=((int)(lcg(&state)>>16)-32768)/32768.0f;
            f.extra[n*K+i]=half(n%2 ? (i%512==101 ? 30.0f : a/(0.05f+fabsf(b))) : a+b);
        }
    }
    static float extra_values[EXTRA*K];
    for (unsigned n=0;n<EXTRA;n+=INPUTS) int_quantized(K,f.extra+n*K,extra_values+n*K);
    for (unsigned n=0;n<EXTRA;++n) for (unsigned r=0;r<ROWS;++r) {
        double sum=0,quantized=0;
        for (unsigned i=0;i<K;++i) {
            double w=weight(raw+r*QX_Q5_HEAD_ROW_BYTES+(i/256)*QX_Q5_HEAD_BLOCK_BYTES,i%256);
            sum+=w*single(f.extra[n*K+i]);
            quantized+=w*extra_values[n*K+i];
        }
        f.extra_expected[n*ROWS+r]=(float)sum;
        f.extra_quantized[n*ROWS+r]=(float)quantized;
    }
    return 0;
}
#endif

int main(int argc,char **argv) {
    if (argc!=2) return 2;
#if !defined(__HVX__)
    FILE *file=fopen(argv[1],"wb");
    return generate() || !file || fwrite(&f,sizeof(f),1,file)!=1 || fclose(file);
#else
    SIM_ACQUIRE_HVX;
    FILE *file=fopen(argv[1],"rb");
    if (!file || fread(&f,sizeof(f),1,file)!=1) return 1;
    fclose(file);
    unsigned failures=0;
    static qx_int_row rows[INPUTS];
    static float actual[INPUTS*ROWS] __attribute__((aligned(128)));
    for (unsigned n=0;n<INPUTS;++n)
        if (qx_int_quantize(f.input+n*K,K,rows+n)) return 1;
    q5_int_window(f.encoded,ROWS,rows,INPUTS,actual,ROWS);
    for (unsigned n=0;n<INPUTS;++n) {
        failures+=int_failed("q5_head_int",13,n,actual+n*ROWS,f.expected+n*ROWS,ROWS);
        failures+=int_exact_failed("q5_head_int",13,n,actual+n*ROWS,f.quantized+n*ROWS,ROWS);
    }
    /* Argmax agreement with the float reference, in calls of four rows. A disagreement is reported, not failed:
       it is possible when the two largest logits are within the 8-bit noise. The six rows above gate the error. */
    unsigned agree=0;
    double worst[2]={0,0};
    for (unsigned n=0;n<EXTRA;n+=4) {
        static qx_int_row four[4];
        static float logits[4*ROWS] __attribute__((aligned(128)));
        for (unsigned j=0;j<4;++j) if (qx_int_quantize(f.extra+(n+j)*K,K,four+j)) return 1;
        q5_int_window(f.encoded,ROWS,four,4,logits,ROWS);
        for (unsigned j=0;j<4;++j) {
            const float *e=f.extra_expected+(n+j)*ROWS,*a=logits+j*ROWS;
            unsigned best=0,pick=0;
            double error=0,norm=0;
            for (unsigned r=1;r<ROWS;++r) { if (e[r]>e[best]) best=r; if (a[r]>a[pick]) pick=r; }
            for (unsigned r=0;r<ROWS;++r) { error+=((double)a[r]-e[r])*((double)a[r]-e[r]); norm+=(double)e[r]*e[r]; }
            agree+=best==pick;
            failures+=int_exact_failed("q5_head_int_extra",13,n+j,a,f.extra_quantized+(n+j)*ROWS,ROWS);
            if (sqrt(error/norm)>worst[(n+j)%2]) worst[(n+j)%2]=sqrt(error/norm);
        }
    }
    printf("q5_head_int argmax_agree=%u/%u worst_rel_l2_normal=%g worst_rel_l2_heavy=%g\n",agree,EXTRA,worst[0],worst[1]);
    /* Each row count, on a 128-byte aligned copy and on a copy one byte past alignment, gives the values of its
       rows in the six-row call. The pack aligns tiles, so the device takes the aligned path. */
    uint8_t *copy=memalign(128,sizeof(f.encoded)+128);
    static float part[INPUTS*ROWS] __attribute__((aligned(128)));
    unsigned same=1;
    if (!copy) return 1;
    for (unsigned skew=0;skew<2;++skew) {
        memcpy(copy+skew,f.encoded,sizeof(f.encoded));
        for (unsigned m=1;m<=INPUTS;++m) {
            q5_int_window(copy+skew,ROWS,rows,m,part,ROWS);
            same&=!memcmp(part,actual,m*ROWS*sizeof(float));
        }
    }
    free(copy);
    printf("q5_head_int fixture_skew=%u rows_1_to_6_aligned_and_skewed_equal_six=%u\n",(unsigned)((uintptr_t)f.encoded&127),same);
    failures+=!same;
    uint16_t bad[K];
    memcpy(bad,f.input,sizeof(bad));
    bad[9]=0x7c00;
    static qx_int_row row;
    failures+=!qx_int_quantize(bad,K,&row);

    /* Counts cover one weight pass for m rows. The FP16 count excludes its HMX work. */
    hexagon_sim_init_timer();
    for (unsigned m=1;m<=INPUTS;++m) {
        hexagon_sim_clear_timer();
        hexagon_sim_start_timer();
        q5_int_window(f.encoded,ROWS,rows,m,actual,ROWS);
        hexagon_sim_end_timer();
        printf("integer_path rows=%u weights=%u ",m,ROWS*K);
        hexagon_sim_show_timer(stdout);
    }
    static HVX_Vector even[16],odd[16];
    hexagon_sim_clear_timer();
    hexagon_sim_start_timer();
    for (unsigned t=0;t<ROWS/32*(K/256);++t) {
        q5_tile_params p;
        const uint8_t *tile=f.encoded+t*32*QX_Q5_HEAD_BLOCK_BYTES;
        q5_load_params(tile,&p);
        for (unsigned g=0;g<8;g+=2) {
            q5_direct_pair(tile,&p,g,even,odd);
            __asm__ volatile("" : : "r"(even),"r"(odd) : "memory");
        }
    }
    hexagon_sim_end_timer();
    printf("fp16_decode_only weights=%u ",ROWS*K);
    hexagon_sim_show_timer(stdout);
    printf("q5_head_int failures=%u\n",failures);
    return failures!=0;
#endif
}
