/* The index is private to the DSP. A transposed tail must fit the allocation,
   stale keys after a rewind must not enter the score vector, and rankings
   (including exact ties) must be the same as the old four dot products. */
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef struct { float score; unsigned group; } ranked_group;
#include "qsa_index.h"
enum { MAX=1024, D=128 };
static float keys[MAX][D], tiled[MAX*D+2], q[4*D+1];
static ranked_group reference[MAX], actual[MAX+1];
static uint32_t seed=81;
static float sample(void) {
    seed=seed*1664525u+1013904223u;
    return (int32_t)seed*(1.0f/2147483648.0f);
}
static void append(unsigned first,unsigned count,int ties) {
    for (unsigned b=first;b<first+count;++b) {
        for (unsigned d=0;d<D;++d) keys[b][d]=ties ? (float)(b%7) : sample();
        qx_qsa_index_store(tiled+1,b,keys[b]);
    }
}
__attribute__((noinline)) static void baseline(const float *query,unsigned full) {
    unsigned b=0;
    for (;b+1<full;b+=2) {
        float sums[2][4]={{0}};
        for (unsigned d=0;d<D;++d) for (unsigned h=0;h<4;++h) {
            sums[0][h]+=query[h*D+d]*keys[b][d];
            sums[1][h]+=query[h*D+d]*keys[b+1][d];
        }
        for (unsigned j=0;j<2;++j) {
            float sum=0;
            for (unsigned h=0;h<4;++h) sum+=fmaxf(0,sums[j][h]);
            reference[b+j]=(ranked_group){sum,b+j};
        }
    }
    if (b<full) {
        float sum=0;
        for (unsigned h=0;h<4;++h) {
            float dot=0;
            for (unsigned d=0;d<D;++d) dot+=query[h*D+d]*keys[b][d];
            sum+=fmaxf(0,dot);
        }
        reference[b]=(ranked_group){sum,b};
    }
}
static int check(unsigned full) {
    actual[full]=(ranked_group){-4711,~0u};
    uint64_t t0=hexagon_sim_read_pcycles();
    baseline(q+1,full);
    uint64_t t1=hexagon_sim_read_pcycles();
    qx_qsa_index_scores(q+1,tiled+1,actual,full);
    uint64_t t2=hexagon_sim_read_pcycles();
    if (tiled[0]!=-911 || tiled[MAX*D+1]!=-912 ||
        actual[full].score!=-4711 || actual[full].group!=~0u) return 1;
    for (unsigned b=0;b<full;++b) if (memcmp(actual+b,reference+b,sizeof(*actual))) {
        printf("mismatch at %u/%u expected=%.9g got=%.9g id=%u\n",b,full,
               reference[b].score,actual[b].score,actual[b].group);
        return 1;
    }
    printf("PASS index full=%u baseline=%llu tiled=%llu pcycles\n",full,
           (unsigned long long)(t1-t0),(unsigned long long)(t2-t1));
    return 0;
}
int main(void) {
    SIM_ACQUIRE_HVX;
    for (unsigned i=1;i<=4*D;++i) q[i]=sample();
    tiled[0]=-911; tiled[MAX*D+1]=-912;
    if (qx_qsa_index_floats(0)!=0 || qx_qsa_index_floats(4096)!=MAX*D ||
        qx_qsa_index_floats(2052)!=544*D || qx_qsa_index_floats(2048)!=512*D ||
        qx_qsa_index_floats(1)!=32*D) return 1;
    append(0,MAX,0);
    if (check(513) || check(543) || check(544) || check(1023) || check(MAX)) return 1;
    append(510,37,0);
    if (check(514) || check(547)) return 1;
    append(0,MAX,1);
    if (check(1021)) return 1;
    memset(q,0,sizeof(q));
    return check(MAX);
}
