/* Run one complete, real-weight DFlash2 block on v81. The Q8 activations
   of the device integer path introduce additional rounding vs Torch. */
#define QX_SIM_HMX
#include "standalone.inc"
#include "../../model/dflash_core.h"
/* The standalone default heap is smaller than the six model windows. */
static uint8_t weight_blob[QX_DF_BOOKS+128] __attribute__((aligned(128)));

static void *load(const char *name,unsigned bytes) {
    FILE *file=fopen(name,"rb");
    uint8_t *out=(bytes==QX_DF_BOOKS || bytes==QX_DF_Q4_BOOKS) ? weight_blob : memalign(128,bytes+128);
    if (!file || !out) { printf("cannot read %s (%u bytes, file=%p, allocation=%p)\n",name,bytes,(void *)file,out); fflush(stdout); abort(); }
    for (unsigned i=0;i<bytes;) {
        unsigned n=bytes-i>(1u<<20)?1u<<20:bytes-i;
        assert(fread(out+i,1,n,file)==n);
        i+=n;
    }
    fclose(file);
    return out;
}
static void compare(const char *name,const float *got,unsigned count) {
    const float *ref=load(name,count*sizeof(float));
    double error=0,norm=0,product=0,actual=0;
    for (unsigned i=0;i<count;++i) {
        error+=(got[i]-ref[i])*(got[i]-ref[i]);
        norm+=ref[i]*ref[i]; product+=ref[i]*got[i]; actual+=got[i]*got[i];
    }
    double similarity=product/sqrt(norm*actual);
    printf("%s rel_l2=%.8g cosine=%.8g\n",name,sqrt(error/norm),similarity); fflush(stdout);
    assert(sqrt(error/norm)<0.20 && similarity>0.98);
}
int main(void) {
    sim_enable_hmx();
    qx_dsp_context ctx={0};
    int enabled=0;
    assert(!qx_dsp_dense64_workspace(&ctx,2048,&enabled) && enabled && ctx.vtcm==vtcm);
    worker_count=8;
    enum { CTX=3, M=6 };
    qx_df_state s={.limit=CTX+M};
    s.work=memalign(128,sizeof(*s.work)); assert(s.work);
    const uint16_t *taps[DF_L],*x=load("taps",DF_L*CTX*DF_H*2);
    const float *embed=load("embeddings",2*DF_H*4);
    FILE *file=fopen("weights","rb");
    assert(file && fseek(file,0,SEEK_END)==0);
    long size=ftell(file);
    assert(size==QX_DF_BOOKS || size==QX_DF_Q4_BOOKS);
    assert(!fclose(file));
    const uint8_t *pack=load("weights",size);
    s.q4=size==QX_DF_Q4_BOOKS;
    assert(pack[8]==1+s.q4);
    s.section[0]=pack+QX_DF_HEADER;
    for (unsigned l=0;l<DF_L;++l) {
        taps[l]=x+l*CTX*DF_H;
        s.kv[l]=memalign(128,s.limit*2*DF_K*2); assert(s.kv[l]);
        s.section[l+1]=s.section[0]+QX_DF_GLOBAL_BYTES+l*(s.q4?QX_DF_Q4_LAYER_BYTES:QX_DF_LAYER_BYTES);
    }
    puts("loaded five layers"); fflush(stdout);
    uint64_t t0=hexagon_sim_read_pcycles();
    assert(!qx_df_append(&ctx,&s,0,CTX,taps));
    uint64_t t1=hexagon_sim_read_pcycles();
    printf("context pcycles=%llu\n",(unsigned long long)(t1-t0)); fflush(stdout);
    float *hidden=memalign(128,(M-1)*DF_H*4),*features=memalign(128,(M-1)*256*4);
    assert(hidden && features && !qx_df_forward(&ctx,&s,CTX,M,embed,hidden,features));
    printf("draft pcycles=%llu\n",(unsigned long long)(hexagon_sim_read_pcycles()-t1)); fflush(stdout);
    compare("hidden",hidden,(M-1)*DF_H);
    compare("feature",features,(M-1)*256);
    FILE *capture=fopen("verified.bin","wb");
    assert(capture);
    for (unsigned l=0;l<DF_L;++l)
        assert(fwrite(s.kv[l],2,s.limit*2*DF_K,capture)==s.limit*2*DF_K);
    assert(fwrite(hidden,4,(M-1)*DF_H,capture)==(M-1)*DF_H);
    assert(fwrite(features,4,(M-1)*256,capture)==(M-1)*256);
    assert(!fclose(capture));
    printf("PASS five layers and selector projection with production %s kernels\n",s.q4?"Q4_K":"Q8");
    return 0;
}
