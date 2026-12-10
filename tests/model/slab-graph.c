/* Exercise bad graph resumes and partial failures without a FastRPC device. */
#include <stdint.h>
static uint64_t fake_clock(void);
#define QG_CLOCK_US() fake_clock()
#include "../../model/graph_dsp.c"
#include <assert.h>
#include <stdio.h>

static int fail_decode,run_expert;
static unsigned releases,order[16],order_count;
static int check_order;
static uint64_t fake_clock(void) {
    static uint64_t now;
    return now+=UINT64_C(4000000);
}
int qx_dsp_decode_f32(unsigned type,const void *src,unsigned count,float *out) {
    (void)type; (void)src;
    if (fail_decode && --fail_decode==0) return -7;
    memset(out,0,count*sizeof(*out));
    return 0;
}
unsigned qx_dsp_row_bytes(unsigned type,unsigned cols) { (void)type; return cols; }
size_t qx_dsp_expert_heap_bytes(const qx_dsp_context *ctx) { (void)ctx; return 0; }
unsigned qx_dsp_workspace_bytes(const qx_dsp_context *ctx) { (void)ctx; return 0; }
int qx_dsp_compact_expert(qx_dsp_context *ctx,unsigned rows,const uint16_t *input,
                          const uint8_t *weights,const uint32_t types[3],float *out) {
    (void)ctx; (void)input; (void)weights; (void)types;
    if (!run_expert) return -7;
    float value=1;
    if (check_order) {
        order[order_count++]=*weights;
        value=*weights==1 ? 0x1p24f : *weights==2 ? -0x1p24f : 1;
    }
    for (unsigned i=0;i<rows*QG_H;++i) out[i]=value;
    return 0;
}
int qx_dsp_staged_expert(qx_dsp_context *ctx,unsigned rows,const uint16_t *input,
                         const uint8_t *weights,const uint32_t types[3],float *out,qx_expert_dma_counts *counts) {
    *counts=(qx_expert_dma_counts){0};
    return qx_dsp_compact_expert(ctx,rows,input,weights,types,out);
}
int qx_dsp_compact_matmul(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                         const uint16_t *input,const void *weights,float *out) {
    (void)ctx; (void)type; (void)m; (void)n; (void)k; (void)input; (void)weights; (void)out;
    return -7;
}
int qx_dsp_dense_matmul(qx_dsp_context *ctx,unsigned version,unsigned type,unsigned m,unsigned n,
                        unsigned k,const uint16_t *input,const void *weights,size_t bytes,float *out) {
    (void)version; (void)bytes;
    return qx_dsp_compact_matmul(ctx,type,m,n,k,input,weights,out);
}
int qx_dsp_q5_head_matmul(qx_dsp_context *ctx,const qx_q5_head_window *window,unsigned m,
                          const uint16_t *input,const void *weights,size_t bytes,float *out,size_t count) {
    (void)window; (void)bytes; (void)count;
    return qx_dsp_compact_matmul(ctx,13,m,0,0,input,weights,out);
}
int qx_bank_acquire(const qx_bank_span *span,qx_bank_lease *lease) { (void)span; (void)lease; return -7; }
int qx_bank_release(qx_bank_lease *lease) { lease->held=0; ++releases; return 0; }

typedef struct {
    qg_request request;
    uint64_t generation;
    uint8_t ple[2*136];
} resume_packet;

static int resume(void **state,const resume_packet *packet,unsigned ple_rows,qg_slab_reply *out) {
    return qx_dsp_graph_command(NULL,state,QG_SLAB_RESUME,packet,
                                sizeof(packet->request)+sizeof(packet->generation)+136*ple_rows,out,sizeof(*out));
}

static void check_partial_ple(void) {
    graph *g=calloc(1,sizeof(*g));
    void *state=g;
    g->limit=QG_CONTEXT; g->last=39; g->epoch=7; g->ticket=9; g->active=1;
    g->plan=calloc(1,sizeof(*g->plan)); g->plan_count=1;
    g->slab=calloc(1,sizeof(*g->slab));
    g->slab->base=12; g->slab->count=32; g->slab->layer=1; g->slab->cursor=8;
    g->slab->stage=SLAB_PANEL_ACTIVE;
    g->running=QG_SLAB_START;
    g->wait=(qg_reply){.kind=QG_NEED_PLE,.ticket=9,.count=2,.pc=0};
    g->pos=20; g->count=24;
    assert(prepare_rows(g,g->count)==0);
    memset(g->rows,0,g->count*sizeof(*g->rows));
    g->rows[0].mixed[0]=1;
    g->rows[0].mixed[128]=2;

    resume_packet valid={
        .request={.layer=7,.start=12,.rows=32,.id=9,.src=QG_NEED_PLE,.dst=1,.cols=8}
    };
    qg_slab_reply reply;
    for (unsigned field=0;field<8;++field) {
        resume_packet bad=valid;
        uint32_t words[8];
        memcpy(words,&bad.request,sizeof(words));
        ++words[field];
        memcpy(&bad.request,words,sizeof(words));
        assert(resume(&state,&bad,2,&reply)==-1);
        assert(g->wait.ticket==9 && g->pc==0 && g->pos==20 && !g->poisoned);
        assert(g->rows[0].mixed[0]==1 && g->rows[0].mixed[128]==2);
    }
    resume_packet bad=valid;
    bad.generation=1;
    assert(resume(&state,&bad,2,&reply)==-1);
    assert(resume(&state,&valid,1,&reply)==-1);
    assert(g->wait.ticket==9 && !g->poisoned && g->rows[0].mixed[0]==1);

    g->slab->ple_slots[0]=0; g->slab->ple_slots[1]=1;
    fail_decode=2;
    assert(resume(&state,&valid,2,&reply)==-7);
    assert(g->poisoned && g->active && g->pos==20);
    assert(g->rows[0].mixed[0]==0 && g->rows[0].mixed[128]==2);
    assert(resume(&state,&valid,2,&reply)==-1);
    assert(qx_dsp_graph_close(state)==0);
}

static void check_yield_with_lease(void) {
    graph *g=calloc(1,sizeof(*g));
    void *state=g;
    g->limit=QG_CONTEXT; g->last=39; g->epoch=7; g->ticket=9;
    g->plan=calloc(1,sizeof(*g->plan)); g->plan_count=1;
    g->batch=calloc(1,sizeof(*g->batch));
    uint64_t allocated;
    assert(slab_open(g,&(qg_request){.rows=33},&allocated)==0);
    prefill_slab *s=g->slab;
    s->cursor=33; s->stage=SLAB_GROUPED;
    s->counts[0]=s->counts[QG_EXPERTS]=33;
    for (unsigned i=0;i<s->count;++i) {
        s->members[i]=i*QG_TOP;
        slab_at(s,i)->route[0]=1;
    }
    const uint8_t weights=0;
    g->batch->stage[0]=(routed_stage_record){.spec={.key=qg_expert_key(0,0)},.data=&weights};
    g->batch->stage_remaining=1;
    g->stage_lease.held=1; g->stage_generation=5;
    g->running=QG_SLAB_START;
    g->wait=(qg_reply){.kind=QG_YIELD,.ticket=9,.pc=0};
    resume_packet valid={
        .request={.layer=7,.rows=33,.id=9,.src=QG_YIELD,.cols=33},
        .generation=5
    };
    qg_slab_reply reply;
    resume_packet stale=valid;
    stale.generation=4;
    assert(resume(&state,&stale,0,&reply)==-1 && !releases);
    run_expert=1;
    assert(resume(&state,&valid,0,&reply)==0);
    assert(reply.step.kind==QG_YIELD && reply.generation==5 && !releases);
    assert(slab_at(s,31)->result[0]==1 && slab_at(s,32)->result[0]==0);
    assert(resume(&state,&valid,0,&reply)==-1 && !releases);
    valid.request.id=reply.step.ticket;
    assert(resume(&state,&valid,0,&reply)==0);
    assert(reply.step.kind==QG_YIELD && !reply.generation && releases==1);
    assert(slab_at(s,31)->result[0]==1 && slab_at(s,32)->result[0]==1);
    assert(qx_dsp_graph_close(state)==0 && releases==1);
}

static void check_next_group_and_order(void) {
    graph *g=calloc(1,sizeof(*g));
    prefill_slab *s=calloc(1,sizeof(*s));
    routed_batch *batch=calloc(1,sizeof(*batch));
    g->running=QG_SLAB_START;
    g->slab=s;
    g->batch=batch;
    s->count=s->cursor=1;
    s->stage=SLAB_PANELS;
    s->pages[0]=calloc(1,sizeof(slab_row));
    slab_row *row=slab_at(s,0);
    const unsigned routed[]={21,12,30,17,28,8,7,3};
    for (unsigned k=0;k<QG_TOP;++k) {
        row->expert[k]=routed[k];
        row->route[k]=1;
        s->counts[routed[k]]=1;
    }
    assert(slab_groups(s,NULL)==0 && s->expert==3);
    const uint8_t weights[]={1,2,3};
    unsigned slot=QG_FIXED_SLOTS;
    g->bank[slot]=(compact_bank){.spec={.key=qg_expert_key(0,7)},.data=malloc(1)};
    qg_slab_reply reply={0};
    g->expert_cursor=3;
    assert(suspend_expert_group(g,0,&reply.step)==0);
    reply.prefetch_count=prefetch_expert_group(g,0,reply.prefetch);
    assert(reply.step.count==7 && reply.step.value[0]==qg_expert_key(0,3) && !reply.prefetch_count);

    /* Add a sparse later group with one resident expert. */
    s->counts[31]=s->counts[40]=s->counts[255]=1;
    g->bank[slot+1]=(compact_bank){.spec={.key=qg_expert_key(0,31)},.data=malloc(1)};
    assert(suspend_expert_group(g,0,&reply.step)==0);
    reply.prefetch_count=prefetch_expert_group(g,0,reply.prefetch);
    assert(reply.prefetch_count==2 && reply.prefetch[0]==qg_expert_key(0,40) &&
           reply.prefetch[1]==qg_expert_key(0,255));

    check_order=run_expert=1;
    for (unsigned i=0;i<3;++i) {
        unsigned expert=s->expert;
        assert(expert==((unsigned[]){3,7,8})[i]);
        assert(slab_apply_expert(NULL,g,expert,weights+i,(uint32_t[]){16,16,21},1,1)==0);
    }
    assert(order_count==3 && !memcmp(order,(unsigned[]){1,2,3},3*sizeof(unsigned)));
    assert(row->result[0]==1 && row->result[QG_H-1]==1);
    assert(qx_dsp_graph_close(g)==0);
}

int main(void) {
    check_partial_ple();
    check_yield_with_lease();
    check_next_group_and_order();
    puts("PASS slab stale resumes, expert yield, lease release, next group, and accumulation order");
    return 0;
}
