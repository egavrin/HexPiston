#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "q5_head_int.h"
#include "int_fixture.h"

#if defined(__HVX__)
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
#endif

/* The host writes packed Q5_K tiles, FP16 rows and a double-precision reference.
   The v81 simulator runs the integer kernel and checks each row by relative L2 error. */
enum { ROWS=64, K=QX_Q5_HEAD_K, INPUTS=INT_INPUTS };

typedef struct {
    uint8_t encoded[ROWS*QX_Q5_HEAD_ROW_BYTES];
    uint16_t input[INPUTS*K];
    float expected[INPUTS*ROWS];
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
    for (unsigned n=0;n<INPUTS;++n) for (unsigned r=0;r<ROWS;++r) {
        double sum=0;
        for (unsigned i=0;i<K;++i)
            sum+=(double)weight(raw+r*QX_Q5_HEAD_ROW_BYTES+(i/256)*QX_Q5_HEAD_BLOCK_BYTES,i%256)*
                 single(f.input[n*K+i]);
        f.expected[n*ROWS+r]=(float)sum;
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
    for (unsigned n=0;n<INPUTS;++n)
        failures+=int_failed("q5_head_int",13,n,actual+n*ROWS,f.expected+n*ROWS,ROWS);
    uint16_t bad[K];
    memcpy(bad,f.input,sizeof(bad));
    bad[9]=0x7c00;
    static qx_int_row row;
    failures+=!qx_int_quantize(bad,K,&row);

    /* Counts cover one weight pass for m rows. The FP16 count excludes its HMX work. */
    hexagon_sim_init_timer();
    for (unsigned m=1;m<=INPUTS;m+=2) {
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
