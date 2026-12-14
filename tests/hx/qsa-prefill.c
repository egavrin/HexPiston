/* The host writes keys, values, per-row visibility, queries and an independent
   scalar FP32 result. On the v81 simulator exercise the complete HMX operator.
   Cover padding, causality, sparse masks, an incomplete four-token group,
   interleaved heads, an empty worker partition and workspace fallback. */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __hexagon__
#define QX_SIM_HMX
#include "standalone.inc"
#endif

enum { CONTEXT=4096, ROWS=32, HEADS=16, DIM=256, Q=HEADS*2*DIM, O=HEADS*DIM };
static const struct { unsigned count,total,workers,sparse,uniform; } cases[]={
    {1,1,8,0,0}, {2,33,4,0,0}, {3,257,8,1,0},
    {4,4,0,0,0}, {5,7,8,0,1}, {7,32,4,0,0}, {8,33,8,1,0},
    {31,255,4,1,0}, {32,256,8,0,0}, {9,257,8,1,1},
    {4,2048,4,0,0}, {13,2051,8,1,0}, {32,4096,8,1,0}
};
static uint16_t kv[CONTEXT*1024];
static float q[ROWS*Q],ref[ROWS*O];
static uint8_t keep[ROWS][CONTEXT/4];

#ifndef __hexagon__
static uint32_t seed=37;
static float sample(void) {
    seed=seed*1664525u+1013904223u;
    return ((int)(seed>>16)-32768)*(1.0f/32768);
}
static float half(uint16_t bits) {
    _Float16 h;
    memcpy(&h,&bits,sizeof(h));
    return h;
}
static void reference(unsigned i,unsigned pos) {
    float scores[CONTEXT];
    for (unsigned h=0;h<HEADS;++h) {
        float *query=q+i*Q+h*512,*out=ref+i*O+h*DIM;
        unsigned offset=h/8*DIM;
        float largest=-INFINITY;
        memset(out,0,DIM*sizeof(float));
        for (unsigned t=0;t<=pos;++t) {
            if (t/4<(pos+1)/4 && !keep[i][t/4]) { scores[t]=-INFINITY; continue; }
            float dot=0;
            for (unsigned d=0;d<DIM;++d) dot+=query[d]*half(kv[t*1024+offset+d]);
            scores[t]=dot*(1.0f/16);
            if (scores[t]>largest) largest=scores[t];
        }
        float denom=0;
        for (unsigned t=0;t<=pos;++t) {
            float weight=expf(scores[t]-largest);
            denom+=weight;
            for (unsigned d=0;d<DIM;++d) out[d]+=weight*half(kv[t*1024+512+offset+d]);
        }
        for (unsigned d=0;d<DIM;++d) out[d]=out[d]/denom/(1.0f+expf(-query[DIM+d]));
    }
}
int main(int argc,char **argv) {
    assert(argc==2);
    FILE *f=fopen(argv[1],"wb");
    assert(f);
    for (unsigned c=0;c<sizeof(cases)/sizeof(*cases);++c) {
        unsigned count=cases[c].count,total=cases[c].total;
        for (unsigned i=0;i<total*1024;++i) {
            _Float16 h=sample()*(i%1024<512 ? 2.0f : 0.875f);
            memcpy(kv+i,&h,sizeof(h));
        }
        for (unsigned i=0;i<count*Q;++i) {
            q[i]=sample()*(i%512<256 ? (cases[c].uniform ? 0.0f : 1.75f) : 5.0f);
        }
        for (unsigned i=0;i<count;++i) {
            unsigned pos=total-count+i;
            for (unsigned g=0;g<CONTEXT/4;++g)
                keep[i][g]=g<(pos+1)/4 && (!cases[c].sparse || !g || (g*17+i*3)%11<6);
            reference(i,pos);
        }
        assert(fwrite(kv,2,total*1024,f)==total*1024);
        assert(fwrite(q,4,count*Q,f)==count*Q);
        assert(fwrite(keep,CONTEXT/4,count,f)==count);
        assert(fwrite(ref,4,count*O,f)==count*O);
    }
    assert(!fclose(f));
    return 0;
}
#else
static float out[ROWS][O+32];
int main(void) {
    sim_enable_hmx();
    qx_dsp_context ctx={0};
    static qx_dsp_counters counters;
    ctx.counters=&counters;
    int enabled;
    assert(!qx_dsp_dense64_workspace(&ctx,2048,&enabled) && enabled && ctx.vtcm==vtcm);
    FILE *f=fopen("cases.dat","rb");
    assert(f);
    for (unsigned c=0;c<sizeof(cases)/sizeof(*cases);++c) {
        unsigned count=cases[c].count,total=cases[c].total;
        assert(fread(kv,2,total*1024,f)==total*1024);
        assert(fread(q,4,count*Q,f)==count*Q);
        assert(fread(keep,CONTEXT/4,count,f)==count);
        assert(fread(ref,4,count*O,f)==count*O);
        worker_count=cases[c].workers;
        memset(out,0xa5,sizeof(out));
        qx_qsa_row rows[ROWS];
        for (unsigned i=0;i<count;++i)
            rows[i]=(qx_qsa_row){q+Q*i,out[i],keep[i],total-count+i};
        unsigned grant=ctx.vtcm_bytes;
        ctx.vtcm_bytes=8192;
        /* Only the VTCM shortfall counts as a fallback, not a rejected argument. */
        assert(!qx_dsp_qsa_prefill(&ctx,kv,rows,count) && counters.qsa_vtcm_fallbacks==c+1);
        ctx.vtcm_bytes=grant;
        assert(!qx_dsp_qsa_prefill(&ctx,kv,rows,0));
        assert(!qx_dsp_qsa_prefill(&ctx,kv,rows,33) && counters.qsa_vtcm_fallbacks==c+1);
        uint64_t before=ctx.tiles;
        hexagon_sim_clear_timer();
        hexagon_sim_start_timer();
        int rc=qx_dsp_qsa_prefill(&ctx,kv,rows,count);
        hexagon_sim_end_timer();
        printf("qsa count=%u total=%u workers=%u sparse=%u uniform=%u rc=%d\n",
               count,total,worker_count,cases[c].sparse,cases[c].uniform,rc);
        hexagon_sim_show_timer(stdout);
        assert(rc==1 && ctx.tiles>before && !pending);
        float err=0,norm=0,maximum=0;
        for (unsigned i=0;i<count;++i) {
            for (unsigned d=0;d<O;++d) {
                float a=out[i][d],b=ref[i*O+d],delta=a-b;
                assert(isfinite(a) && isfinite(b));
                err+=delta*delta;
                norm+=b*b;
                maximum=fmaxf(maximum,fabsf(delta));
            }
            for (unsigned d=O;d<O+32;++d) {
                unsigned bits;
                memcpy(&bits,out[i]+d,4);
                assert(bits==0xa5a5a5a5u);
            }
        }
        printf("relative_l2=%g maximum=%g\n",sqrtf(err/norm),maximum);
        fflush(stdout);
        assert(norm>0 && err<0.0001f*norm && maximum<0.01f);
    }
    assert(fgetc(f)==EOF && !fclose(f));
    /* A score outside binary16 must select the FP32 fallback. */
    qx_qsa_row rows[4];
    for (unsigned i=0;i<4;++i) {
        rows[i]=(qx_qsa_row){q+i*Q,out[i],keep[i],i};
        keep[i][0]=1;
        for (unsigned j=0;j<Q;++j) q[i*Q+j]=8192.0f;
        for (unsigned j=0;j<512;++j) kv[i*1024+j]=0x4000;
    }
    assert(qx_dsp_qsa_prefill(&ctx,kv,rows,4)==0);
    assert(!qx_dsp_release(&ctx));
    puts("PASS causal HMX attention, fallback, guards and FP32 reference");
    return 0;
}
#endif
