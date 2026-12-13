/* Run all twenty dynamic convolution passes of a draft block. Check the
   two 16-channel halves of every vector, both causal taps, row-zero masking,
   a residual initially different from the input and the untouched tail. */
#define QX_SIM_HMX
#include "standalone.inc"
#include "../../model/dflash_core.h"

static qx_df_work work;
static float original[DF_B*DF_H],reference[DF_B*DF_H],base[4*DF_H];
static uint32_t seed=6713;
static float sample(void) {
    seed=1664525*seed+1013904223;
    return (int32_t)seed*(1.0f/2147483648.0f);
}
static void oracle(unsigned m,unsigned side) {
    for (unsigned j=0;j<m;++j) for (unsigned group=0;group<128;++group)
        for (unsigned lane=0;lane<16;++lane) {
            unsigned d=group*16+lane;
            float y=0;
            for (unsigned tap=0;tap<2 && tap<=j;++tap) {
                float delta=work.coeff[((j*2+side)*2+tap)*128+group];
                y+=original[(j-tap)*DF_H+d]*(base[(side*2+tap)*DF_H+d]+delta);
            }
            if (side) reference[j*DF_H+d]+=y; else reference[j*DF_H+d]=y;
        }
}
int main(void) {
    sim_enable_hmx();
    for (unsigned m=2;m<=QX_DF_PROPOSE;++m) {
        uint64_t cost=0;
        float worst=0;
        for (unsigned step=0;step<20;++step) {
            unsigned side=step%2;
            for (unsigned i=0;i<DF_B*DF_H;++i) {
                original[i]=work.tmp[i]=sample();
                reference[i]=work.proj[i]=sample();
            }
            for (unsigned i=0;i<DF_B*512;++i) work.coeff[i]=sample();
            for (unsigned i=0;i<4*DF_H;++i) base[i]=sample();
            oracle(m,side);
            uint64_t before=hexagon_sim_read_pcycles();
            df_convolve(&work,m,base,work.tmp,side,work.proj);
            cost+=hexagon_sim_read_pcycles()-before;
            for (unsigned i=0;i<DF_B*DF_H;++i) {
                float err=fabsf(work.proj[i]-reference[i]);
                assert(err<1e-6f && (i<m*DF_H || !err));
                if (err>worst) worst=err;
            }
            assert(!memcmp(original,work.tmp,sizeof(original)));
        }
        printf("draft_conv rows=%u passes=20 max_abs=%.8g pcycles=%llu\n",m,worst,(unsigned long long)cost);
    }
    puts("PASS dynamic groups, row-zero boundary, left taps, residual and tail");
    return 0;
}
