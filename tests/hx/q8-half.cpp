#include <cstdint>
#include <cstdio>
#include <cstring>

#if defined(__HVX__)
#include <hexagon_standalone.h>
#include "qx_dsp.h"
#else
#include "../../weights/vendor/decode.inc"
#endif

// The host writes the GGUF reference. The v81 simulator reads it and checks the exported tile function.
int main(int argc,char **argv) {
    if (argc!=2) return 2;
#if defined(__HVX__)
    SIM_ACQUIRE_HVX;
    FILE *fixture=fopen(argv[1],"rb");
#else
    FILE *fixture=fopen(argv[1],"wb");
#endif
    if (!fixture) return 1;
    unsigned mismatches=0,words=0;
    for (unsigned base=0;base<65536;base+=32) {
        if ((base&0x7c00)==0x7c00) continue;
        for (unsigned chunk=0;chunk<8;++chunk) {
            // Include partial panels at both ends of the finite scale range.
            unsigned trials=chunk==0 && (base==0 || base==0xfbE0)?3:1;
            for (unsigned trial=0;trial<trials;++trial) {
                unsigned lanes=trial==0?32:trial==1?1:31;
                uint8_t block[34*32];
                alignas(128) uint16_t expected[1024]={};
                for (unsigned c=0;c<lanes;++c) {
                    unsigned scale=base+c;
                    block[c]=scale;
                    block[lanes+c]=scale>>8;
                    for (unsigned x=0;x<32;++x) {
                        uint8_t q=(chunk*32+x+c)&255;
                        block[(2+x)*lanes+c]=q;
#if !defined(__HVX__)
                        expected[(x/2)*64+2*c+x%2]=qz_f2h(qz_h2f(scale)*(float)(int8_t)q);
#endif
                    }
                }
#if defined(__HVX__)
                alignas(128) uint16_t actual[1024];
                if (fread(expected,sizeof(expected),1,fixture)!=1) return 1;
                qx_dsp_dense_tile(8,block,lanes,0,actual);
                if (memcmp(expected,actual,sizeof(actual))) for (unsigned i=0;i<1024;++i) {
                    if (expected[i]==actual[i]) continue;
                    if (mismatches<4) printf("scale=%04x chunk=%u lanes=%u index=%u expected=%04x actual=%04x\n",
                                            base+(i%64)/2,chunk,lanes,i,expected[i],actual[i]);
                    ++mismatches;
                }
#else
                if (fwrite(expected,sizeof(expected),1,fixture)!=1) return 1;
#endif
                words+=1024;
            }
        }
    }
    printf("q8_half combinations=16252928 checked_words=%u mismatches=%u\n",words,mismatches);
    return fclose(fixture) || mismatches;
}
