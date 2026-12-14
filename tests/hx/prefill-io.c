/* A missing row must be zero padded. Adjacent depths/rows must never be
   exchanged. Check odd panels, skewed sources, non-square strides and guards. */
#include "prefill_io.h"
#include <hexagon_standalone.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    SIM_ACQUIRE_HVX;
    enum { K=512, N=260 };
    static uint16_t x[32*K+1], tile[32*K] __attribute__((aligned(128)));
    static float out[32*N+32];
    for (unsigned i=0;i<32*K+1;++i) {
        __fp16 h=(__fp16)((int)(i%601)-300);
        memcpy(x+i,&h,2);
    }
    for (unsigned m=1;m<=32;++m) {
        memset(tile,0xab,sizeof(tile));
        qx_pack_prefill_input(tile,x+1,m,K);
        for (unsigned t=0;t<K;t+=32) {
            for (unsigned i=0;i<32*N+32;++i) out[i]=-900;
            qx_store_prefill_output(tile+t*32,m,out+1,N);
            for (unsigned r=0;r<32;++r) {
                for (unsigned c=0;c<32;++c) {
                    unsigned at=(r/2)*64+2*c+r%2;
                    uint16_t bits=r<m?x[1+r*K+t+c]:0;
                    __fp16 h;
                    memcpy(&h,&bits,2);
                    if (tile[t*32+at]!=bits || out[r*N+c+1]!=(r<m?(float)h:-900.0f)) {
                        printf("m=%u t=%u r=%u c=%u expected=%04x actual=%04x value=%f\n",
                               m,t,r,c,bits,tile[t*32+at],out[r*N+c+1]);
                        return 1;
                    }
                }
                if (out[r*N]!=-900 || out[r*N+33]!=-900) return 1;
            }
        }
    }
    puts("prefill_io rows=1..32 packed and widened, guard columns intact");
    return 0;
}
