// Golden test for the path from a v5 pack through HVX to a 32-by-32 HMX weight tile.
// The reference goes through ordinary GGUF rows. Test both alignment cases, all
// quant fields, odd/even block counts, signed scales, subnormals and zero codes.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "qx_k_panel.h"
#if defined(__HVX__)
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "prefill_tiles.h"
#else
#include "../../weights/vendor/decode.inc"
#endif

static constexpr unsigned max_k=8192, rows=32;
alignas(128) static uint8_t packed[rows*max_k*2+128];
alignas(128) static uint16_t expected[rows*max_k];

#if !defined(__HVX__)
static void golden(unsigned type,unsigned k) {
    if (type==30) {
        // At k>=2048 this enumerates every BF16 encoding in a permuted
        // order. Include overflow, signed zero, NaNs and ties near 2^-25.
        for (unsigned r=0;r<rows;++r) for (unsigned i=0;i<k;++i) {
            uint16_t b=uint16_t((r*k+i)*40503u+17);
            memcpy(packed+2*(r*k+i),&b,2);
            expected[(i/2)*64+2*r+i%2]=qz_f2h(qz_float_of(uint32_t(b)<<16));
        }
        return;
    }
    static uint8_t gguf[sizeof(packed)];
    static float w[max_k];
    static uint32_t random=34;
    unsigned block=type==8 ? 34 : qx_k_block_bytes(type), width=type==8 ? 32 : 256;
    for (unsigned r=0;r<rows;++r) {
        uint8_t *row=gguf+r*(k/width)*block;
        for (unsigned b=0;b<k/width;++b) {
            uint8_t *p=row+b*block;
            for (unsigned i=0;i<block;++i) {
                random=random*1664525u+1013904223u;
                p[i]=r==1 ? 0xff : r==2 ? 0 : random>>24;
            }
            unsigned offset=type==10?80:type==11?108:0;
            uint16_t d=qz_f2h((r%3?-1.0f:1.0f)*(1+r+3*b)*0.00013f);
            if (r==0) d=b%2?1:0;
            if (r==3) d=0x8001;
            // Multiplying the integer codes first must preserve signed
            // zero and the normal/subnormal boundary. Give affine types
            // equal or neighboring scales to test near cancellation.
            static constexpr uint16_t edge[]={0x8000,0x03ff,0x0400,0x5355,0x3555,0xa7ff,0x7bff};
            if (type!=8 && r>=4 && r<=10) d=edge[r-4];
            memcpy(p+offset,&d,2);
            if (type==10 || type==12) {
                uint16_t dm=qz_f2h((b%2?-1.0f:1.0f)*(r+b)*0.00038f);
                if (r>=5 && r<=10) dm=d-(b%2);
                memcpy(p+offset+2,&dm,2);
            }
        }
        if (type==8) qz_decode_q8_0(row,w,k);
        else if (type==10) qz_decode_q2_k(row,w,k);
        else if (type==11) qx_q3_k_decode(row,w,k);
        else qz_decode_q4_k(row,w,k);
        for (unsigned i=0;i<k;++i) expected[(i/2)*64+2*r+i%2]=qz_f2h(w[i]);
    }
    qx_k_tile_rows(type,rows,k,packed,gguf,1);
}
#endif

int main(int argc,char **argv) {
    if (argc!=2) return 2;
#if defined(__HVX__)
    SIM_ACQUIRE_HVX;
    FILE *file=fopen(argv[1],"rb");
    alignas(128) static uint16_t actual[rows*max_k+64];
    hexagon_sim_init_timer();
#else
    FILE *file=fopen(argv[1],"wb");
#endif
    if (!file) return 2;
    unsigned failures=0;
    const unsigned types[]={8,10,11,12,30}, widths[]={256,512,2048,8192};
    for (unsigned type:types) for (unsigned k:widths) {
        size_t bytes=type==30 ? rows*k*2 : type==8 ? rows*(k/32)*34 : rows*(k/256)*qx_k_block_bytes(type);
        size_t words=rows*k;
#if defined(__HVX__)
        if (fread(packed,bytes,1,file)!=1 || fread(expected,2*words,1,file)!=1) return 2;
        for (unsigned skew=0;skew<2;++skew) {
            if (skew) memmove(packed+1,packed,bytes);
            memset(actual,0xa5,sizeof(actual));
            hexagon_sim_clear_timer();
            hexagon_sim_start_timer();
            qx_prefill_weights(type,packed+skew,k,actual);
            hexagon_sim_end_timer();
            unsigned wrong=0;
            for (unsigned i=0;i<words;++i) if (actual[i]!=expected[i]) {
                if (wrong<2) printf("index=%u expected=%04x actual=%04x\n",i,expected[i],actual[i]);
                ++wrong;
            }
            for (unsigned i=0;i<64;++i) if (actual[words+i]!=0xa5a5) ++wrong;
            failures+=wrong;
            printf("prefill_tiles type=%u k=%u skew=%u mismatches=%u ",type,k,skew,wrong);
            hexagon_sim_show_timer(stdout);
        }
#else
        golden(type,k);
        if (fwrite(packed,bytes,1,file)!=1 || fwrite(expected,2*words,1,file)!=1) return 2;
#endif
    }
    return fclose(file) || failures;
}
