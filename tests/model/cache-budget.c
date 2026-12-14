/* Exercise graph open and close with controlled MemAvailable and FastRPC
   mapping failures. On a phone we cannot trigger a partial allocation
   failure deterministically without exhausting system memory.
   Check the 4 GiB boundary, the fallback for unavailable data, budget
   validation, complete rollback, exhausted retries, INIT failure and
   exact-size unmap. Exercise all total budgets, differing per-layer
   capacities, a device that accepts only the equal split, and other
   pack formats. Never change a live layer's extent. */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdio.h>
#include <string.h>
static const char *memory;
static FILE *memory_file(const char *name,const char *mode) {
    assert(!strcmp(name,"/proc/meminfo") && mode[0]=='r');
    return memory ? fmemopen((void *)memory,strlen(memory),"r") : NULL;
}
#define fopen memory_file
#include "../../model/graph_host.c"
#undef fopen
enum { MIB=1<<20, LAYERS=40 };
static uint32_t live[LAYERS];
static unsigned current,threshold,failures,init_error,init_calls,other_pack;
static char token;
qx_weights *qx_pack_weights(const qx_pack *p) { return (qx_weights *)p; }
const char *qx_pack_variant(const qx_pack *p) { (void)p;return other_pack?"dense":"dense-q3k"; }
size_t qx_weights_count(const qx_weights *w) { (void)w;return QG_TENSORS; }
void qx_weights_advise_ple_random(const qx_weights *w) { (void)w; }
const qx_tensor *qx_weights_find(const qx_weights *w,const char *name) {
    static const qx_tensor embedding={.rank=2,.type=8,.dims={QG_H,QG_VOCAB},.row_bytes=QG_H/32*34};
    static const qx_tensor ple={.rank=2,.type=8,.dims={128,160003584},.row_bytes=136};
    (void)w;
    return !strcmp(name,"token_embd.weight")?&embedding:&ple;
}
int qx_hmx_extended_alloc(qx_hmx *s,uint32_t n,void **ptr,int32_t *fd) {
    (void)s;
    assert(n%MIB==0 && n>=18*MIB && n<=144*MIB && current<LAYERS && !live[current]);
    if (current==13 && n/MIB>threshold) { ++failures;return 12; }
    *fd=current+31;*ptr=live+current;live[current++]=n;
    return 0;
}
int qx_hmx_extended_free(void *p,int32_t fd,uint32_t n) {
    assert(fd>=31 && fd<31+LAYERS && live[fd-31]==n && p==live+fd-31 && current);
    live[fd-31]=0;--current;return 0;
}
int qx_hmx_reset(qx_hmx *s) { (void)s;return 0; }
int qx_hmx_stop(qx_hmx *s) { (void)s;return 0; }
int qx_hmx_bank_close(qx_hmx_bank **b) { assert(!*b);return 0; }
int qx_hmx_command(qx_hmx *s,uint32_t op,const void *in,size_t ni,void *out,size_t no) {
    (void)s;(void)in;(void)ni;(void)out;(void)no;
    assert(op==QG_INIT && current==LAYERS);
    ++init_calls;return init_error;
}
static void open_case(const char *limit,const char *meminfo,unsigned supported,unsigned expected,unsigned init) {
    qx_model_cache_budget(limit?(unsigned)atoi(limit):0);
    init_error=init;memory=meminfo;threshold=supported;failures=init_calls=0;
    qx_model *model=NULL;
    int rc=qx_model_open(&model,(qx_pack *)&token,(qx_hmx *)&token,QG_CONTEXT,0,39);
    if (expected && !init) {
        assert(!rc && model && init_calls==1 && current==LAYERS);
        assert(model->cache.budget==(uint64_t)expected*LAYERS*MIB);
        uint64_t bytes=0;
        for (unsigned i=0;i<LAYERS;++i) {
            size_t stride;unsigned slots;
            assert(routed_cache_layer(&model->cache,i,1138688,&stride,&slots)==model->cache.arena[i]);
            assert(stride==1138688+4096 && slots==live[i]/stride);
            bytes+=live[i];
            if (failures || other_pack || expected<=26 || expected==144) assert(live[i]==expected*MIB);
        }
        assert(bytes==model->cache.budget);
        if (!other_pack && !failures && expected==112) {
            assert(live[0]==144*MIB && live[19]==78*MIB && live[39]==144*MIB);
        }
        if (!other_pack && !failures && expected==72) {
            assert(live[0]==118*MIB && live[24]==46*MIB && live[39]==82*MIB);
        }
        assert(!qx_model_close(model));
    } else assert(rc && !model && init_calls==!!init);
    assert(!current);
    for (unsigned i=0;i<LAYERS;++i) assert(!live[i]);
    if (supported<18 || (expected==51 && limit && !strcmp(limit,"4480"))) assert(failures);
}
int main(void) {
    open_case(NULL,"MemTotal: 16225052 kB\nMemAvailable: 10485760 kB\n",144,144,0);
    open_case(NULL,"MemAvailable: 6291456 kB\n",144,102,0);
    open_case(NULL,"MemAvailable: 4194304 kB\n",144,51,0);
    open_case(NULL,"MemAvailable: 2097152 kB\n",144,18,0);
    open_case(NULL,"MemTotal: 12000000 kB\n",144,51,0);
    open_case(NULL,NULL,144,51,0);
    open_case("2040",NULL,144,51,0);
    open_case("5760",NULL,144,144,0);
    for (unsigned share=18;share<=144;++share) {
        char mib[16];snprintf(mib,sizeof(mib),"%u",share*LAYERS);
        open_case(mib,NULL,144,share,0);
    }
    other_pack=1;open_case("4480",NULL,144,112,0);other_pack=0;
    open_case("4480",NULL,112,112,0);
    assert(failures==1);
    open_case("4480",NULL,51,51,0);
    open_case("4480",NULL,17,0,0);
    open_case("2040",NULL,144,51,71);
    /* The CLI rejects text that is not a number from 720 to 5760. */
    const char *invalid[]={"719","721","5800"};
    for (unsigned i=0;i<sizeof(invalid)/sizeof(*invalid);++i) open_case(invalid[i],NULL,144,0,0);
    puts("PASS expert budgets, mapping fallbacks, exact unmap and graph initialization failure");
}
