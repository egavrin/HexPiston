// The file must be bound to the pinned model. Also reject bad row counts,
// out-of-range embedding IDs, nonfinite scores and missing sections.
#include "qx_dflash.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

int main(int argc,char **argv) {
    assert(argc==4);
    qx_df_pack *file=nullptr;
    char error[256]={};
    assert(qx_df_open(argv[2],&file,error,sizeof(error)) && !file && *error);
    if (qx_df_open(argv[1],&file,error,sizeof(error))) { std::fprintf(stderr,"%s\n",error); return 1; }
    const uint8_t *base=qx_df_section(file,0);
    assert(base && !qx_df_section(file,QX_DF_SECTIONS));
    unsigned bytes=qx_df_layer_bytes(file);
    assert(bytes==(base[8-QX_DF_HEADER]==2?27804672u:52446208u));
    assert(!qx_df_layer_bytes(nullptr));
    for (unsigned i=1;i<QX_DF_SECTIONS;++i)
        assert(qx_df_section(file,i)==base+QX_DF_GLOBAL_BYTES+(i-1)*bytes);
    assert(QX_DF_LAYER_BYTES==52446208 && QX_DF_GLOBAL_BYTES==22855680);
    FILE *f=std::fopen(argv[3],"rb"); assert(f);
    uint32_t token=0,n=0,expect[7],path[7];
    qx_df_candidates rows[7]={};
    unsigned cases=0,width=0,reference=0;
    while (std::fread(&token,4,1,f)==1) {
        assert(std::fread(&n,4,1,f)==1 && n>0 && n<=7);
        assert(std::fread(rows,sizeof(*rows),n,f)==n && std::fread(expect,4,n,f)==n);
        assert(std::fread(&reference,4,1,f)==1);
        assert(!qx_df_select(file,token,rows,n,path,&width));
        assert(!std::memcmp(expect,path,n*4) && width==reference);
        assert(!qx_df_select(file,token,rows,n,path,nullptr) && !std::memcmp(expect,path,n*4));
        ++cases;
    }
    assert(std::feof(f) && !std::ferror(f) && cases==21);
    std::fclose(f);
    // Extremes must stay finite. A flat suffix only shortens the verified
    // prefix, never the predicted path. A bad score in that suffix still fails.
    for (unsigned cut=0;cut<=7;++cut) {
        for (unsigned j=0;j<7;++j) {
            rows[j]={};
            for (unsigned i=0;i<QX_DF_TOP;++i) {
                rows[j].ids[i]=i;
                rows[j].logits[i]=(j<cut && i!=1)?-1e30f:1e30f;
            }
        }
        assert(!qx_df_select(file,0,rows,7,path,&width));
        assert(width==(cut?cut+1:2));
        for (unsigned j=0;j<7;++j) assert(path[j]==(j<cut));
    }
    // One certain position, then p=1/3, 2/5, or 1/2, followed by
    // p=1/2. Width depends on cumulative survival. The 2/5 tie stays.
    for (unsigned trial=0;trial<3;++trial) {
        for (unsigned j=0;j<3;++j) {
            rows[j]={};
            for (unsigned i=0;i<QX_DF_TOP;++i) {
                rows[j].ids[i]=i;
                rows[j].logits[i]=i==0?0.0f:-1000.0f;
            }
        }
        rows[1].logits[1]=rows[2].logits[1]=0;
        if (trial<2) rows[1].logits[2]=trial?-std::log(2.0f):0.0f;
        assert(!qx_df_select(file,0,rows,3,path,&width));
        assert(width==(trial?3u:2u));
        assert(path[0]==0 && path[1]==0 && path[2]==0);
        assert(!qx_df_select(file,0,rows,3,path,nullptr));
        assert(path[0]==0 && path[1]==0 && path[2]==0);
    }
    rows[0].logits[0]=1e30f;
    rows[6].logits[14]=NAN;
    assert(qx_df_select(file,0,rows,7,path,&width));
    assert(qx_df_select(file,0,rows,0,path,&width));
    assert(qx_df_select(file,0,rows,8,path,&width));
    assert(qx_df_select(file,QX_DF_VOCAB,rows,1,path,&width));
    rows[0].ids[3]=QX_DF_VOCAB;
    assert(qx_df_select(file,0,rows,1,path,&width));
    rows[0].ids[3]=1; rows[0].logits[1]=NAN;
    assert(qx_df_select(file,0,rows,1,path,&width));
    rows[0].logits[1]=0; rows[0].feature[4]=INFINITY;
    assert(qx_df_select(file,0,rows,1,path,&width));
    qx_df_close(file);
    std::puts("PASS selector 21 paths and widths, 8 flat suffixes, cumulative threshold, digest and invalid inputs");
}
