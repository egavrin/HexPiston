#include "activation.h"
#include "graph_wire.h"
#include "qx_dsp.h"
#include <string.h>

int qx_dsp_graph_command(qx_dsp_context *ctx,void **state,uint32_t op,
                         const void *input,size_t ni,void *output,size_t no) {
    (void)ctx;
    if (op!=QG_EXPERT_ACTIVATION || !state || !input || ni<sizeof(qg_request) || !output) return -1;
    qg_request p; memcpy(&p,input,sizeof(p));
    if (!p.rows || p.rows>QG_CHUNK) return -1;
    unsigned n=p.rows*512;
    if (ni!=sizeof(p)+n*8 || no!=n*4) return -1;
    const float *weights=(const float *)((const uint8_t *)input+sizeof(p));
    float *result=output;
    for (unsigned i=0;i<n;++i) result[i]=qx_silu(weights[i])*weights[n+i];
    return 0;
}
