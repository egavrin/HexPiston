/* Check ISA-specific QSA against scalar attention with a sparse mask, for high
   dynamic range and near-uniform scores. Use unaligned float inputs. */
#include "qsa_hvx.h"
#include <hexagon_standalone.h>
#include <stdio.h>
static uint32_t seed=42;
static float noise(void) {
    seed=seed*1664525u+1013904223u;
    return (int32_t)seed*(1.0f/2147483648.0f);
}
int main(void) {
    SIM_ACQUIRE_HVX;
    enum { N=2048 };
    static float q[257],gate[257],k[257],v[257],ref[257],actual[257],scores[2][N];
    static uint16_t cache[N][512];
    for (unsigned trial=0;trial<3;++trial) {
        float scale=trial==0?0.01f:trial==1?1:4;
        float maxima[2]={-INFINITY,-INFINITY},denom[2]={0};
        for (unsigned d=1;d<=256;++d) {
            q[d]=noise()*scale;
            gate[d]=noise()*9;
            ref[d]=actual[d]=0;
        }
        for (unsigned i=0;i<N;++i) {
            if (i/4%5==1) continue;
            float sum=0;
            for (unsigned d=1;d<=256;++d) {
                __fp16 a=(__fp16)(noise()*scale),b=(__fp16)noise();
                memcpy(cache[i]+d-1,&a,2);
                memcpy(cache[i]+255+d,&b,2);
                k[d]=a;
                sum+=q[d]*k[d];
            }
            scores[0][i]=sum/16;
            scores[1][i]=qx_qsa_dot(q+1,cache[i])/16;
            for (unsigned j=0;j<2;++j) maxima[j]=fmaxf(maxima[j],scores[j][i]);
        }
        for (unsigned i=0;i<N;++i) {
            if (i/4%5==1) continue;
            float p=expf(scores[0][i]-maxima[0]),ph=expf(scores[1][i]-maxima[1]);
            denom[0]+=p;denom[1]+=ph;
            for (unsigned d=1;d<=256;++d) {
                __fp16 h;
                memcpy(&h,cache[i]+255+d,2);
                v[d]=h;
                ref[d]+=p*v[d];
            }
            qx_qsa_add(actual+1,cache[i]+256,ph);
        }
        qx_qsa_gate(actual+1,gate+1,denom[1]);
        double err=0,norm=0;
        for (unsigned d=1;d<=256;++d) {
            float y=ref[d]/denom[0]*qx_sigmoid(gate[d]);
            err+=(actual[d]-y)*(actual[d]-y);norm+=y*y;
        }
        printf("qsa trial=%u rel_l2=%.9g\n",trial,sqrt(err/norm));
        if (!(sqrt(err/norm)<0.00005)) return 1;
    }
    return 0;
}
