/* Exercise the scalar activation on the actual cDSP. Compare to the host double-precision equation. */
#include "graph_wire.h"
#include "cli_close.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    const float cases[]={-65504,-128,-105,-90,-88.25f,-87.5f,-87,-86.5f,-45,-18,-4,-1,0,1,16,87,88.25f,128,65504};
    struct { qg_request p; float gate[512],up[512]; } in={.p={.rows=1}};
    float out[512];
    for (unsigned i=0;i<512;++i) { in.gate[i]=cases[i%(sizeof(cases)/sizeof(*cases))]; in.up[i]=1; }
    qx_hmx *hmx=NULL;
    int rc=qx_hmx_open(&hmx);
    if (!rc) rc=qx_hmx_command(hmx,QG_EXPERT_ACTIVATION,&in,sizeof(in),out,sizeof(out));
    if (!rc) for (unsigned i=0;i<sizeof(cases)/sizeof(*cases);++i) {
        double x=cases[i], expected=x<0 ? x*exp(x)/(1+exp(x)) : x/(1+exp(-x));
        double delta=fabs(out[i]-expected);
        printf("x=%g got=%.9g ref=%.9g\n",x,(double)out[i],expected);
        if (!isfinite(out[i]) || delta>fmax(1.17549435e-38,1e-5*fabs(expected))) rc=1;
    }
    if (close_session(&hmx)) rc=1;
    return rc!=0;
}
