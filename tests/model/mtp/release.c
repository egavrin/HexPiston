#include "qx_model.h"
#include "graph_wire.h"
#include <assert.h>
#include <stdio.h>

extern unsigned active_maps,active_leases;

int main(int argc,char **argv) {
    assert(argc==3);
    qx_weights *trunk=NULL,*ple=NULL;
    char error[256];
    assert(!qx_weights_open(argv[1],&trunk,error,sizeof(error)) && !qx_weights_open(argv[2],&ple,error,sizeof(error)));
    qx_model *m;
    assert(!qx_model_open(&m,trunk,ple,(qx_hmx *)1,9,0,39) && !qx_model_mtp_enable(m));
    uint32_t ids[]={9707,QG_EOS,9708},next;
    assert(qx_model_predict(m,ids,3,NULL,&next)==-5);
    qx_model_stats stats=qx_model_get_stats(m);
    assert(active_leases==stats.fixed_windows+1 && stats.routed_rpc_bytes==0);
    assert(qx_model_predict(m,ids,3,NULL,&next)!=0);
    assert(!qx_model_close(m) && !active_maps && !active_leases);
    qx_weights_close(trunk);qx_weights_close(ple);
    puts("release_failure=propagated inline_retry=0 reset_released_all=1");
    return 0;
}
