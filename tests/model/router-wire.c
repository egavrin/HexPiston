/* Exercise inline router format validation and compact bank dispatch.
   The fixture aborts if routing calls a matrix kernel or bank transport. */
#include <assert.h>
#include <stdio.h>
#define QG_CLOCK_US() UINT64_C(0)
#include "../../model/graph_dsp.c"

enum { FP32=0, BF16=1 };
static uint8_t input[sizeof(qg_request)+QG_ROUTER_VALUES*4] __attribute__((aligned(128)));
static token_row row,before;
static prefill_slab slab;
static graph g;

int qx_dsp_matmul(qx_dsp_context *c,uint32_t m,uint32_t n,uint32_t k,const uint16_t *a,const uint16_t *b,float *o) { abort(); }
int qx_dsp_compact_matmul(qx_dsp_context *c,unsigned t,unsigned m,unsigned n,unsigned k,const uint16_t *a,const void *w,float *o) { abort(); }
int qx_dsp_dense_matmul(qx_dsp_context *c,unsigned v,unsigned t,unsigned m,unsigned n,unsigned k,const uint16_t *a,const void *w,size_t z,float *o) { abort(); }
int qx_dsp_prepare_dense_panel(qx_dsp_context *c,unsigned m,unsigned k,const uint16_t *a,qx_activation_panel *p) { abort(); }
int qx_dsp_dense_panel_matmul(qx_dsp_context *c,const qx_activation_panel *p,unsigned v,unsigned t,unsigned n,const void *w,size_t z,float *o) { abort(); }
int qx_dsp_compact_panel_matmul(qx_dsp_context *c,const qx_activation_panel *p,unsigned t,unsigned n,const void *w,float *o) { abort(); }
int qx_dsp_dense64_workspace(qx_dsp_context *c,unsigned k,int *enabled) { abort(); }
int qx_dsp_dense_matmul64(qx_dsp_context *c,unsigned v,unsigned t,unsigned m,unsigned n,unsigned k,const uint16_t *a,const void *w,size_t z,float *o,int stage,uint32_t *p) { abort(); }
int qx_dsp_staged_expert(qx_dsp_context *c,unsigned m,const uint16_t *a,const uint8_t *w,const uint32_t t[3],float *o,qx_expert_dma_counts *p) { abort(); }
int qx_dsp_slab_expert(qx_dsp_context *c,unsigned m,int shared,const uint16_t *a,const uint8_t *w,const uint32_t t[3],float *o,qx_expert_dma_counts *p,uint32_t *tiles) { abort(); }
#ifdef __hexagon__
int qx_dsp_gdn_workspace(qx_dsp_context *c,int *enabled) { abort(); }
void qx_dsp_gdn_matmul(qx_dsp_context *c,unsigned m,unsigned n,unsigned k,const uint16_t *a,const uint16_t *w,uint16_t *o) { abort(); }
void qx_dsp_gdn_matmul_pair(qx_dsp_context *c,unsigned m,unsigned n,unsigned k,const uint16_t *a,const uint16_t *b,const uint16_t *w,uint16_t *o,uint16_t *p) { abort(); }
#endif
int qx_dsp_q5_head_matmul(qx_dsp_context *c,const qx_q5_head_window *d,unsigned m,const uint16_t *a,const void *w,size_t z,float *o,size_t n,qx_activation_panel *p,qx_q5_head_pick *pick) { abort(); }
int qx_dsp_expert(qx_dsp_context *c,uint32_t m,uint32_t h,uint32_t z,const uint16_t *a,const uint16_t *g,const uint16_t *u,const uint16_t *d,float *o) { abort(); }
int qx_dsp_compact_expert(qx_dsp_context *c,unsigned m,const uint16_t *a,const uint8_t *w,const uint32_t t[3],float *o) { abort(); }
int qx_dsp_extended_expert(qx_dsp_context *c,unsigned m,const uint16_t *a,uint64_t s,uint32_t b,const uint32_t t[3],float *o) { abort(); }
int qx_dsp_decode_f32(unsigned t,const void *a,unsigned n,float *o) { abort(); }
size_t qx_dsp_expert_heap_bytes(const qx_dsp_context *c) { abort(); }
unsigned qx_dsp_workspace_bytes(const qx_dsp_context *c) { abort(); }
unsigned qx_dsp_row_bytes(unsigned t,unsigned c) { abort(); }
int qx_bank_acquire(const qx_bank_span *span,qx_bank_lease *lease) { abort(); }
int qx_bank_release(qx_bank_lease *lease) { abort(); }

static int request(unsigned opcode,qg_request p,unsigned bytes,uint32_t *ids) {
    memcpy(input,&p,sizeof(p));
    void *state=&g;
    return command_impl(NULL,&state,opcode,input,sizeof(p)+bytes,ids,ids?QG_TOP*4:0,NULL);
}
static void reject(qg_request p,unsigned bytes) {
    slab.stage=SLAB_PANEL_ACTIVE;
    g.slab=&slab;
    row=before;
    assert(request(QG_ROUTER,p,bytes,NULL)==-1);
    assert(slab.stage==SLAB_PANEL_ACTIVE);
    assert(!memcmp(&row,&before,sizeof(row)));
    uint32_t ids[QG_TOP];
    memset(ids,0xff,sizeof(ids));
    g.slab=NULL;
    assert(request(QG_ROUTER,p,bytes,ids)==-1);
    assert(!memcmp(&row,&before,sizeof(row)));
    for (unsigned k=0;k<QG_TOP;++k) assert(ids[k]==UINT32_MAX);
}
int main(void) {
    g.active=1; g.count=1; g.rows=&row;
    before.result[0]=1;
    qg_request fp32={.dst=FP32},bf16={.dst=BF16,.flag=1};
    reject(fp32,QG_ROUTER_VALUES*2);
    reject(bf16,QG_ROUTER_VALUES*4);
    reject((qg_request){.dst=2},QG_ROUTER_VALUES*2);
    reject((qg_request){.rows=1},QG_ROUTER_VALUES*4);

    uint32_t fp32_ids[QG_TOP],bf16_ids[QG_TOP];
    assert(!request(QG_ROUTER,fp32,QG_ROUTER_VALUES*4,fp32_ids));
    token_row expected=row;
    row=before;
    assert(!request(QG_ROUTER,bf16,QG_ROUTER_VALUES*2,bf16_ids));
    assert(!memcmp(fp32_ids,bf16_ids,sizeof(fp32_ids)));
    assert(!memcmp(&row,&expected,sizeof(row)));
    for (unsigned k=0;k<QG_TOP;++k) assert(bf16_ids[k]==k);

    qg_bank_spec packed={.kind=QG_BANK_PARAM,.type={QG_ROUTER},.rows=QG_ROUTER_VALUES};
    g.bank[0]=(compact_bank){.spec=packed,.data=input+sizeof(qg_request),.bytes=QG_ROUTER_VALUES*2};
    qg_request bank={.src=QG_ROUTER,.dst=FP32};
    row=before;
    assert(!request(QG_COMPACT_PARAM,bank,0,bf16_ids));
    assert(!memcmp(fp32_ids,bf16_ids,sizeof(fp32_ids)));
    assert(!memcmp(&row,&expected,sizeof(row)));
    puts("wire invalid=8 intact=8 valid_fp32=1 valid_bf16=1 compact_bf16=1 ascending_ties=1");
    return 0;
}
