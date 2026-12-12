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
    for (unsigned i=1;i<QX_DF_SECTIONS;++i)
        assert(qx_df_section(file,i)==base+QX_DF_GLOBAL_BYTES+(i-1)*QX_DF_LAYER_BYTES);
    assert(QX_DF_LAYER_BYTES==52446208 && QX_DF_GLOBAL_BYTES==22855680);
    FILE *f=std::fopen(argv[3],"rb"); assert(f);
    uint32_t token=0,n=0,expect[7],path[7];
    qx_df_candidates rows[7]={};
    unsigned cases=0;
    while (std::fread(&token,4,1,f)==1) {
        assert(std::fread(&n,4,1,f)==1 && n>0 && n<=7);
        assert(std::fread(rows,sizeof(*rows),n,f)==n && std::fread(expect,4,n,f)==n);
        assert(!qx_df_select(file,token,rows,n,path) && !std::memcmp(expect,path,n*4));
        ++cases;
    }
    assert(std::feof(f) && !std::ferror(f) && cases==21);
    std::fclose(f);
    assert(qx_df_select(file,0,rows,0,path));
    assert(qx_df_select(file,0,rows,8,path));
    assert(qx_df_select(file,QX_DF_VOCAB,rows,1,path));
    rows[0].ids[3]=QX_DF_VOCAB;
    assert(qx_df_select(file,0,rows,1,path));
    rows[0].ids[3]=1; rows[0].logits[1]=NAN;
    assert(qx_df_select(file,0,rows,1,path));
    rows[0].logits[1]=0; rows[0].feature[4]=INFINITY;
    assert(qx_df_select(file,0,rows,1,path));
    qx_df_close(file);
    std::puts("PASS selector 21 complete autoregressive paths, digest and invalid inputs");
}
