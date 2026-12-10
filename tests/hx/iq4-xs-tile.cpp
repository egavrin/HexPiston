#include <cstdint>
#include <cstdio>
#include <cstring>
#include "../../include/qx_dense_layout.h"

#if defined(__HVX__)
#include <cstdlib>
#include <hexagon_standalone.h>
#include "qx_dsp.h"
#else
#include "../../weights/vendor/decode.inc"
#endif

static void fill(unsigned trial,unsigned lanes,uint8_t *raw) {
    const uint16_t scales[16]={0,1,5,0x0123,0x03ff,0x0400,0x1455,0x18a5,
                               0x3400,0x3c00,0x3c01,0x3fff,0x4800,0x5000,0x7bfe,0x7bff};
    for (unsigned c=0;c<lanes;++c) {
        uint8_t *block=raw+136*c;
        uint16_t scale=scales[c%16]|((c&16)?0x8000:0);
        block[0]=scale;
        block[1]=scale>>8;
        memset(block+2,0,6);
        for (unsigned g=0;g<8;++g) {
            unsigned multiplier=(trial+5*c+7*g)%64;
            block[2+g/4]|=(multiplier>>4)<<(2*(g%4));
            block[4+g/2]|=(multiplier&15)<<(4*(g%2));
            for (unsigned x=0;x<16;++x) {
                unsigned low=(x+c+g)%16,high=(5*x+c+2*g+1)%16;
                block[8+16*g+x]=low|(high<<4);
            }
        }
    }
}

#if defined(__HVX__)
static int measure(unsigned rounds,unsigned offset,const char *path,const char *dump) {
    uint8_t raw[32*136];
    alignas(128) uint8_t packed[32*136+1];
    alignas(128) uint16_t tile[1024];
    if (path) {
        FILE *input=fopen(path,"rb");
        if (!input) return 1;
        size_t count=fread(raw,1,sizeof(raw),input);
        bool extra=fgetc(input)!=EOF;
        if (fclose(input) || count!=sizeof(raw) || extra || !qx_dense_finite(23,raw,sizeof(raw))) {
            fprintf(stderr,"invalid IQ4_XS panel: %s\n",path);
            return 1;
        }
    } else fill(17,32,raw);
    uint8_t *panel=packed+offset;
    qx_dense_reorder_panel(23,32,256,raw,panel,0);
    FILE *output=dump?fopen(dump,"wb"):nullptr;
    if (dump && !output) return 1;
    for (unsigned g=0;g<8;++g) {
        qx_dsp_dense_tile(23,panel,32,g,tile);
        if (output && fwrite(tile,sizeof(tile),1,output)!=1) {
            fclose(output);
            return 1;
        }
    }
    if (output) return fclose(output)!=0;
    for (unsigned i=0;i<rounds;++i)
        for (unsigned g=0;g<8;++g) qx_dsp_dense_tile(23,panel,32,g,tile);
    printf("iq4_xs_tile alignment=%u measured_tiles=%u\n",offset,rounds*8);
    return 0;
}
#endif

int main(int argc,char **argv) {
#if defined(__HVX__)
    SIM_ACQUIRE_HVX;
    if (argc>=3 && argc<=5) {
        unsigned offset=std::strtoul(argv[1],nullptr,10);
        if (offset>1) return 2;
        return measure(std::strtoul(argv[2],nullptr,10),offset,argc>=4?argv[3]:nullptr,
                       argc==5?argv[4]:nullptr);
    }
#endif
    if (argc!=2) return 2;
#if defined(__HVX__)
    FILE *fixture=fopen(argv[1],"rb");
    alignas(128) uint16_t actual[1024];
#else
    FILE *fixture=fopen(argv[1],"wb");
    unsigned subnormal=0,overflow=0,negative_zero=0,tie_lower=0,tie_upper=0;
#endif
    if (!fixture) return 1;
    uint8_t raw[32*136];
    alignas(128) uint8_t panel[32*136+1];
    uint16_t expected[8][1024];
    const unsigned widths[]={32,31,1};
    unsigned words=0;
    for (unsigned lanes:widths) {
        unsigned trials=lanes==32?64:2;
        for (unsigned trial=0;trial<trials;++trial) {
            fill(trial,lanes,raw);
            uint8_t *packed=panel+(trial%2);
            qx_dense_reorder_panel(23,lanes,256,raw,packed,0);
#if !defined(__HVX__)
            memset(expected,0,sizeof(expected));
            for (unsigned c=0;c<lanes;++c) {
                float values[256];
                qz_decode_iq4_xs(raw+136*c,values,256);
                for (unsigned g=0;g<8;++g) for (unsigned x=0;x<32;++x) {
                    float value=values[32*g+x];
                    uint16_t bits=qz_f2h(value),mag=bits&0x7fff;
                    expected[g][(x/2)*64+2*c+x%2]=bits;
                    subnormal+=mag>0 && mag<0x0400;
                    overflow+=mag==0x7c00;
                    negative_zero+=bits==0x8000;
                    if (mag>0 && mag<0x7bff) {
                        float abs=qz_float_of(qz_bits_of(value)&0x7fffffff);
                        float half=qz_h2f(mag);
                        tie_lower+=abs==(half+qz_h2f(mag+1))*0.5f;
                        tie_upper+=abs==(half+qz_h2f(mag-1))*0.5f;
                    }
                }
            }
            if (fwrite(expected,sizeof(expected),1,fixture)!=1) return 1;
#else
            if (fread(expected,sizeof(expected),1,fixture)!=1) return 1;
            for (unsigned g=0;g<8;++g) {
                qx_dsp_dense_tile(23,packed,lanes,g,actual);
                for (unsigned i=0;i<1024;++i) {
                    if (expected[g][i]==actual[i]) continue;
                    fprintf(stderr,"trial=%u lanes=%u group=%u word=%u expected=%04x actual=%04x\n",
                            trial,lanes,g,i,expected[g][i],actual[i]);
                    return 1;
                }
            }
#endif
            words+=8*1024;
        }
    }
#if defined(__HVX__)
    printf("iq4_xs_tile checked_words=%u mismatches=0\n",words);
#else
    if (!subnormal || !overflow || !negative_zero || !tie_lower || !tie_upper) return 1;
    printf("iq4_xs_oracle words=%u subnormal=%u overflow=%u negative_zero=%u tie_lower=%u tie_upper=%u\n",
           words,subnormal,overflow,negative_zero,tie_lower,tie_upper);
#endif
    return fclose(fixture)!=0;
}
