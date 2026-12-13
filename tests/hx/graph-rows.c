/* Exercise the native PLE stage through a wrap of its 9-row history and
   the real READY path for all routed and shared contributions. Detect
   mismatched four-tap layout, dropped gates, wrong history or merge order.
   Save the caller's inputs and run an independent scalar reference. */
#define QX_SIM_HMX
#include "standalone.inc"
#include "../../model/graph_dsp.c"

enum { ROWS=13 };
static token_row rows[ROWS],input[ROWS];
static float history[9][QG_X],reference[9][QG_X],weight[7*QG_X];
static graph g;
static routed_batch batch;
static uint32_t seed=92367;
static float sample(void) {
    seed=1664525u*seed+1013904223u;
    return (int32_t)seed*(1.0f/2147483648.0f);
}
static void normalize(const float *x,const float *w,float *out) {
    float norm=0;
    for (unsigned i=0;i<QG_H;++i) norm+=x[i]*x[i];
    float scale=1.0f/sqrtf(norm/QG_H+1e-6f);
    for (unsigned i=0;i<QG_H;++i) out[i]=x[i]*scale*w[i];
}
static float k[QG_H],q[QG_H];
static void scalar(token_row *r,unsigned pos) {
    for (unsigned head=0;head<4;++head) {
        unsigned start=head*QG_H;
        normalize(r->up+start,weight+start,k);
        normalize(r->hyper+start,weight+QG_X+start,q);
        float score=0;
        for (unsigned d=0;d<QG_H;++d) score+=k[d]*q[d];
        score/=sqrtf(QG_H);
        float gate=1.0f/(1.0f+expf(-(score==0?0:copysignf(sqrtf(fmaxf(fabsf(score),1e-6f)),score))));
        for (unsigned d=0;d<QG_H;++d) q[d]=gate*r->value[d];
        normalize(q,weight+2*QG_X+start,k);
        for (unsigned d=0;d<QG_H;++d) {
            unsigned i=start+d;
            float x=0;
            for (unsigned tap=0;tap<4;++tap)
                x+=weight[3*QG_X+4*i+tap]*(tap==3?k[d]:reference[(pos+3*tap)%9][i]);
            r->hyper[i]+=q[d]+x/(1.0f+expf(-x));
            reference[pos%9][i]=k[d];
        }
    }
}
static double relative(const float *a,const float *b,unsigned n) {
    double error=0,norm=0;
    for (unsigned i=0;i<n;++i) {
        double d=(double)a[i]-b[i];
        error+=d*d; norm+=(double)b[i]*b[i];
    }
    return sqrt(error/norm);
}
static void copy_rows(void) {
    static unsigned char src[9*32768+256],dst[sizeof(src)],ref[sizeof(src)];
    unsigned sizes[]={0,1,16,124,127,128,129,132,508,511,512,513,516,1040,4096,32768,49152,98304,131072,9*32768};
    for (unsigned i=0;i<sizeof(src);++i) src[i]=(i*37u+i/257u)&255u;
    for (unsigned i=0;i<sizeof(sizes)/sizeof(*sizes);++i) {
        unsigned off=i*13%128,at=i*5%128;
        memset(ref,0x92,sizeof(ref)); memset(dst,0x92,sizeof(dst));
        memcpy(ref+off,src+at,sizes[i]);
        qx_copy_bytes(dst+off,src+at,sizes[i]);
        assert(!memcmp(ref,dst,sizeof(dst)));
    }
    puts("PASS exact unaligned projection copies and untouched guards");
}

int main(void) {
    copy_rows();
    sim_enable_hmx();
    g.pos=103;g.count=ROWS;g.rows=rows;g.ple_history=history;g.batch=&batch;
    for (unsigned j=0;j<9;++j) for (unsigned i=0;i<QG_X;++i) history[j][i]=sample();
    memcpy(reference,history,sizeof(history));
    for (unsigned i=0;i<7*QG_X;++i) weight[i]=sample()+0.5f;
    for (unsigned j=0;j<ROWS;++j) {
        for (unsigned i=0;i<QG_X;++i) {
            rows[j].hyper[i]=sample()*3;
            rows[j].up[i]=j==4 ? 0 : sample();
        }
        for (unsigned i=0;i<QG_H;++i) rows[j].value[i]=j==10 ? 0 : sample();
    }
    memcpy(input,rows,sizeof(rows));
    uint64_t t0=hexagon_sim_read_pcycles();
    assert(!ple(&g,weight));
    uint64_t elapsed=hexagon_sim_read_pcycles()-t0;
    double worst=0;
    for (unsigned j=0;j<ROWS;++j) {
        scalar(input+j,g.pos+j);
        double rel=relative(rows[j].hyper,input[j].hyper,QG_X);
        assert(rel<2e-5);
        if (rel>worst) worst=rel;
    }
    double hist=relative(history[0],reference[0],9*QG_X);
    assert(hist<2e-5);
    printf("ple rows=%u hyper=%.7g history=%.7g pcycles=%llu\n",ROWS,worst,hist,(unsigned long long)elapsed);
    token_row *r=rows;
    for (unsigned i=0;i<QG_TOP;++i) { r->experts[i]=103-7*i;r->route[i]=sample(); }
    r->shared=sample();
    for (unsigned i=0;i<=QG_TOP;++i)
        for (unsigned d=0;d<QG_H;++d) batch.ready[i][d]=sample();
    batch.ready_mask=(1u<<(QG_TOP+1))-1;
    t0=hexagon_sim_read_pcycles();
    for (unsigned i=0;i<=QG_TOP;++i) {
        unsigned e=i==QG_TOP?QG_EXPERTS:r->experts[i];
        assert(merge_ready(&g,e) && !merge_ready(&g,e));
    }
    elapsed=hexagon_sim_read_pcycles()-t0;
    assert(!batch.ready_mask && !merge_ready(&g,55));
    for (unsigned d=0;d<QG_H;++d) {
        float sum=0;
        for (unsigned i=0;i<=QG_TOP;++i) sum+=(i==QG_TOP?r->shared:r->route[i])*batch.ready[i][d];
        assert(fabsf(r->result[d]-sum)<2e-6f);
    }
    printf("PASS 9 expert contributions, once each, pcycles=%llu\n",(unsigned long long)elapsed);
    return 0;
}
