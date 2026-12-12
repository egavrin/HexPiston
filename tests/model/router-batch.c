/* The router must select the same experts from the same mixed inputs for
   a decode, a verified prefix or a prefill panel. Compare every score on
   v81, including the shared gate and the odd last worker partition. */
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "float_dot.h"

enum { H=2048, N=257, M=QX_INT_MAX_ROWS };
static float x[M][H] __attribute__((aligned(128)));
static float raw[N*H+1], serial[M][N], grouped[M][N+1];
static uint16_t bf[N*H+1];
static uint32_t state=14;
static float sample(void) {
    state=1664525u*state+1013904223u;
    return (float)(int32_t)state*0x1p-32f;
}
static void check(unsigned type,const uint8_t *weights,unsigned m,unsigned count) {
    memset(grouped,0xff,sizeof(grouped));
    unsigned long long t0=hexagon_sim_read_pcycles();
    for (unsigned i=0;i<m;++i)
        float_dot_matmul(type,N,H,weights,x[i],1,serial[i],N);
    unsigned long long t1=hexagon_sim_read_pcycles();
    qx_float_batch job={weights,&x[0][0],&grouped[0][0],type,m,N,H,N+1};
    for (unsigned i=count;i;--i) qx_float_batch_run(&job,i-1,count);
    unsigned long long t2=hexagon_sim_read_pcycles();
    for (unsigned i=0;i<M;++i) {
        if (i<m) assert(!memcmp(serial[i],grouped[i],sizeof(serial[i])));
        for (unsigned j=i<m?N:0;j<=N;++j) {
            uint32_t bits;
            memcpy(&bits,&grouped[i][j],sizeof(bits));assert(bits==UINT32_MAX);
        }
    }
    printf("PASS router type=%u rows=%u workers=%u single=%llu grouped=%llu pcycles\n",type,m,count,t1-t0,t2-t1);
}
int main(void) {
    SIM_ACQUIRE_HVX;
    for (unsigned i=0;i<M;++i) for (unsigned j=0;j<H;++j) x[i][j]=sample();
    for (unsigned i=1;i<=N*H;++i) {
        raw[i]=sample();
        uint32_t bits;memcpy(&bits,raw+i,4);bf[i]=bits>>16;
    }
    for (unsigned i=1;i<=M;++i) {
        check(30,(const uint8_t *)(bf+1),i,i==1?1:8);
        check(0,(const uint8_t *)(raw+1),i,i==2?3:4);
    }
    return 0;
}
