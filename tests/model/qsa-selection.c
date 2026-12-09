/* Exercise the cDSP QSA operation with a preseeded cache and distinct group scores.
   This fixture needs no model weights, matrix kernel or production CPU fallback. */
#include "../../model/graph_dsp.c"
#include <stdio.h>
/* This fixture has no mapped weights. */
int qx_bank_release(qx_bank_lease *lease) { (void)lease; abort(); }
static int selection(unsigned pos) {
    graph *g=calloc(1,sizeof(*g));
    if (!g) return 1;
    g->limit=pos+1; g->pos=pos; g->count=1; g->last=3;
    g->rows=calloc(1,sizeof(token_row));
    unsigned full=(pos+1)/4;
    g->attn[3].index=calloc(((pos+4)/4)*128,4);
    if (!g->rows || !g->attn[3].index) { qx_dsp_graph_close(g); return 1; }
    for (unsigned b=0;b<full;++b) g->attn[3].index[b*128+100]=(float)(b+1)/1024;
    for (unsigned h=0;h<4;++h) g->rows->iq[h*128+100]=1;
    g->attn[3].tail[100]=1;
    float norms[768]; for (unsigned i=0;i<768;++i) norms[i]=1;
    int32_t ids[2051];
    int rc=qsa(g,3,norms,1);
    if (!rc) rc=diagnostic(g,&(qg_request){.id=QG_SELECTION,.layer=3},ids,sizeof(ids));
    for (unsigned i=0;!rc && i<2051;++i) {
        int32_t expected=-1;
        if (i<2048 && i/4<full) expected=(int32_t)(4*(full-1-i/4)+i%4);
        if (i>=2048 && i-2048<(pos+1)%4) expected=(int32_t)(4*full+i-2048);
        if (ids[i]!=expected) { fprintf(stderr,"pos=%u slot=%u expected=%d got=%d\n",pos,i,expected,ids[i]); rc=1; }
    }
    qx_dsp_graph_close(g); return rc;
}
int main(void) {
    int small=selection(0), dense=selection(2050), sparse=selection(2051), large=selection(2053);
    if (small || dense || sparse || large) return 1;
    puts("PASS exact selection at causal lengths 1, 2051, 2052, 2054"); return 0;
}
