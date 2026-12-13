/* Exercise bad graph resumes and partial failures without a FastRPC device. */
#include <stdint.h>
static uint64_t fake_clock(void);
#define QG_CLOCK_US() fake_clock()
#include <stdlib.h>
static unsigned slab_allocations_left;
static void *fixture_calloc(size_t count,size_t bytes) {
    if (slab_allocations_left && !--slab_allocations_left) return NULL;
    return calloc(count,bytes);
}
#define calloc fixture_calloc
#include "../../model/graph_dsp.c"
#undef calloc
#include <assert.h>
#include <stdio.h>

static int fail_decode,run_expert;
static unsigned releases,order[16],order_count;
static int check_order,mark_integer;
static unsigned marked_batches;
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
unsigned qx_dsp_row_bytes(unsigned type,unsigned cols) {
    return type==8 ? cols/32*34 : type==13 ? cols/256*176 : cols;
}
size_t qx_dsp_expert_heap_bytes(const qx_dsp_context *ctx) { (void)ctx; return 0; }
unsigned qx_dsp_workspace_bytes(const qx_dsp_context *ctx) { (void)ctx; return 0; }
int qx_dsp_compact_expert(qx_dsp_context *ctx,unsigned rows,const uint16_t *input,
                          const uint8_t *weights,const uint32_t types[3],float *out) {
    (void)ctx; (void)input; (void)weights; (void)types;
    if (!run_expert) return -7;
    float value=1;
    if (mark_integer) {
        value=rows<=QX_INT_MAX_ROWS?2:1;
        ++marked_batches;
    }
    if (check_order) {
        order[order_count++]=*weights;
        value=*weights==1 ? 0x1p24f : *weights==2 ? -0x1p24f : 1;
    }
    for (unsigned i=0;i<rows*QG_H;++i) out[i]=value;
    return 0;
}
/* A yielded extended record remains pinned across both batches. */
static unsigned ref_rows,ref_calls;
static int ref_error;
enum { REF_RECORD=3*512*QG_H };

int qx_dsp_extended_expert(qx_dsp_context *ctx,unsigned rows,const uint16_t *input,uint64_t source,
                           uint32_t bytes,const uint32_t types[3],float *out) {
    (void)ctx; (void)input;
    assert(source==((UINT64_C(1)<<36)+(UINT64_C(7)<<32)+4096) && bytes==REF_RECORD);
    assert(types[0]==110 && types[1]==110 && types[2]==111);
    ++ref_calls; ref_rows+=rows;
    if (ref_error) return ref_error;
    for (unsigned i=0;i<rows*QG_H;++i) out[i]=2;
    return 0;
}
int qx_dsp_staged_expert(qx_dsp_context *ctx,unsigned rows,const uint16_t *input,
                         const uint8_t *weights,const uint32_t types[3],float *out,qx_expert_dma_counts *counts) {
    *counts=(qx_expert_dma_counts){0};
    return qx_dsp_compact_expert(ctx,rows,input,weights,types,out);
}
int qx_dsp_slab_expert(qx_dsp_context *ctx,unsigned rows,int shared,const uint16_t *input,
                       const uint8_t *weights,const uint32_t types[3],float *out,qx_expert_dma_counts *counts,
                       uint32_t *wide_tiles) {
    (void)shared;
    *wide_tiles=rows>QG_CHUNK?3072:0;
    return counts ? qx_dsp_staged_expert(ctx,rows,input,weights,types,out,counts) :
                    qx_dsp_compact_expert(ctx,rows,input,weights,types,out);
}
int qx_dsp_compact_matmul(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                         const uint16_t *input,const void *weights,float *out) {
    (void)ctx; (void)type; (void)m; (void)n; (void)k; (void)input; (void)weights; (void)out;
    return -7;
}
static unsigned group_limit,group_calls,group_next,group_failure;
int qx_dsp_dense64_workspace(qx_dsp_context *ctx,unsigned k,int *enabled) {
    (void)ctx; (void)k; *enabled=group_limit!=0; return 0;
}
int qx_dsp_tiled_prefill(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k,
                         const uint16_t *input,const uint8_t *weights,float *out) {
    (void)ctx;
    assert(type==QX_TYPE_Q3_K_TILED && weights && n==64 && k==QG_H);
    assert(m>=64 && m%64==0 && m<=256);
    if (m>group_limit) return 0;
    if (++group_calls==group_failure) return -13;
    for (unsigned r=0;r<m;++r,++group_next) {
        assert(input[r*k]==qx_half_bits(1+group_next));
        assert(input[(r+1)*k-1]==qx_half_bits(2+group_next));
        for (unsigned j=0;j<n;++j) out[r*n+j]=1000*group_next+j;
    }
    return 1;
}
int qx_dsp_dense_matmul(qx_dsp_context *ctx,unsigned version,unsigned type,unsigned m,unsigned n,
                        unsigned k,const uint16_t *input,const void *weights,size_t bytes,float *out) {
    (void)version; (void)bytes;
    return qx_dsp_compact_matmul(ctx,type,m,n,k,input,weights,out);
}
int qx_dsp_dense_matmul64(qx_dsp_context *ctx,unsigned version,unsigned type,unsigned m,unsigned n,unsigned k,
                          const uint16_t *input,const void *encoded,size_t bytes,float *out,
                          int stage_weights,uint32_t *prepared) {
    (void)stage_weights; (void)prepared;
    return qx_dsp_dense_matmul(ctx,version,type,m,n,k,input,encoded,bytes,out);
}
int qx_dsp_prepare_dense_panel(qx_dsp_context *c,unsigned m,unsigned k,const uint16_t *a,qx_activation_panel *p) {
    (void)c; (void)m; (void)k; (void)a; (void)p; return -7;
}
int qx_dsp_dense_panel_matmul(qx_dsp_context *c,const qx_activation_panel *p,unsigned v,unsigned t,unsigned n,const void *w,size_t z,float *o) {
    (void)c; (void)p; (void)v; (void)t; (void)n; (void)w; (void)z; (void)o; return -7;
}
int qx_dsp_compact_panel_matmul(qx_dsp_context *c,const qx_activation_panel *p,unsigned t,unsigned n,const void *w,float *o) {
    (void)c; (void)p; (void)t; (void)n; (void)w; (void)o; return -7;
}
#ifndef QX_TEST_HEAD_DISPATCH
int qx_dsp_q5_head_matmul(qx_dsp_context *ctx,const qx_q5_head_window *window,unsigned m,
                          const uint16_t *input,const void *weights,size_t bytes,float *out,size_t count,
                          qx_activation_panel *panel,qx_q5_head_pick *pick) {
    (void)window; (void)bytes; (void)count; (void)panel; (void)pick;
    return qx_dsp_compact_matmul(ctx,13,m,0,0,input,weights,out);
}
#endif
static const uint8_t *acquire_data;
int qx_bank_acquire(const qx_bank_span *span,qx_bank_lease *lease) {
    (void)span;
    if (!acquire_data) return -7;
    lease->data=acquire_data; lease->held=1;
    return 0;
}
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

static void check_yield_with_lease(int wide) {
    releases=0;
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
        slab_row *r=slab_at(s,i);
        s->members[i]=(qx_expert_row){r->input,r->result,1};
    }
    const uint8_t weights=0;
    g->batch->stage[0]=(routed_stage_record){.spec={.key=qg_expert_key(0,0),.type={wide?16:0,wide?16:0,wide?21:0}},
                                           .data=&weights};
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
    if (wide) {
        assert(reply.step.kind==QG_YIELD && !reply.generation && releases==1);
        assert(slab_at(s,31)->result[0]==1 && slab_at(s,32)->result[0]==1);
#ifdef QX_PREFILL_PROFILE
        assert(s->wide_expert_tiles==3072);
#endif
        assert(resume(&state,&valid,0,&reply)==-1 && releases==1);
        assert(qx_dsp_graph_close(state)==0 && releases==1);
        return;
    }
    assert(reply.step.kind==QG_YIELD && reply.generation==5 && !releases);
    assert(!graph_keeps_workspace(g));
    assert(slab_at(s,31)->result[0]==1 && slab_at(s,32)->result[0]==0);
    assert(resume(&state,&valid,0,&reply)==-1 && !releases);
    valid.request.id=reply.step.ticket;
    assert(resume(&state,&valid,0,&reply)==0);
    assert(reply.step.kind==QG_YIELD && !reply.generation && releases==1);
    assert(slab_at(s,31)->result[0]==1 && slab_at(s,32)->result[0]==1);
    assert(qx_dsp_graph_close(state)==0 && releases==1);
}

static void check_expert_widths(void) {
    const uint32_t routed[]={16,16,21},shared[]={8,8,8},other[]={16,16,16};
    assert(slab_expert_width(32,0,routed)==32 && slab_expert_width(33,0,routed)==33);
    assert(slab_expert_width(63,0,routed)==63 && slab_expert_width(64,0,routed)==32);
    assert(slab_expert_width(65,0,routed)==32 && slab_expert_width(33,0,other)==32);
    assert(slab_expert_width(63,QG_EXPERTS,shared)==32 && slab_expert_width(64,QG_EXPERTS,shared)==64);
    assert(slab_expert_width(128,QG_EXPERTS,shared)==64 && slab_expert_width(64,0,shared)==32);
    assert(slab_expert_width(65,QG_EXPERTS,routed)==32);
    const uint32_t tiled[]={QX_TYPE_Q2_K_TILED,QX_TYPE_Q2_K_TILED,QX_TYPE_Q3_K_TILED};
    assert(slab_expert_width(33,0,tiled)==32 && slab_expert_width(38,0,tiled)==32);
    assert(slab_expert_width(39,0,tiled)==39 && slab_expert_width(63,0,tiled)==63);
    assert(slab_expert_width(64,0,tiled)==64 && slab_expert_width(65,0,tiled)==64);
    assert(slab_expert_width(70,0,tiled)==64 && slab_expert_width(71,0,tiled)==71);
    assert(slab_expert_width(96,0,tiled)==96 && slab_expert_width(101,0,tiled)==96);
    assert(slab_expert_width(128,0,tiled)==128 && slab_expert_width(255,0,tiled)==255);
    assert(slab_expert_width(256,0,tiled)==256 && slab_expert_width(257,0,tiled)==256);
    const uint32_t tiled_shared[]={108,108,108};
    assert(slab_expert_width(4096,QG_EXPERTS,tiled_shared)==256);
    for (unsigned count=1;count<=QG_SLAB_MAX;++count) {
        unsigned fallback=slab_expert_width(count,0,tiled);
        unsigned direct=slab_scatter_width(count);
        assert(direct>=fallback && direct<=count && direct<=QX_GRAPH_MAX_ROWS);
        assert(direct==(count<QX_GRAPH_MAX_ROWS?count:QX_GRAPH_MAX_ROWS));
        /* A short workspace still uses the materialized path. */
        unsigned tail=slab_integer_tail(count);
        if (count>QG_CHUNK+QX_INT_MAX_ROWS && count<QX_PREFILL_MAX_ROWS)
            assert(fallback==count-tail);
        if (count>=QX_PREFILL_MAX_ROWS) assert(fallback==QX_PREFILL_MAX_ROWS);
    }
    const uint32_t q2k[]={10,10,12},mixed[]={10,10,21};
    assert(slab_expert_width(33,0,q2k)==33 && slab_expert_width(63,0,q2k)==63 && slab_expert_width(64,0,q2k)==32);
    assert(slab_expert_width(33,0,mixed)==32 && slab_expert_width(33,QG_EXPERTS,q2k)==32);
}

static void check_ref_resume(int fail) {
    graph *g=calloc(1,sizeof(*g));
    void *state=g;
    g->limit=QG_CONTEXT; g->last=39; g->epoch=7; g->ticket=9;
    g->plan=calloc(1,sizeof(*g->plan)); g->plan_count=1;
    g->plan[0].op=QG_COMPACT_EXPERT;
    g->batch=calloc(1,sizeof(*g->batch));
    uint64_t allocated;
    assert(!slab_open(g,&(qg_request){.rows=263},&allocated));
    prefill_slab *s=g->slab;
    s->cursor=s->count; s->stage=SLAB_GROUPED;
    s->counts[0]=s->counts[QG_EXPERTS]=s->count;
    for (unsigned i=0;i<s->count;++i) {
        slab_row *r=slab_at(s,i);
        s->members[i]=(qx_expert_row){r->input,r->result,0.5f};
    }
    g->running=QG_SLAB_START;
    g->wait=(qg_reply){.kind=QG_NEED_EXPERTS,.ticket=9,.count=1,.value={qg_expert_key(0,0)}};
    resume_packet packet={.request={.layer=7,.rows=263,.id=9,.src=QG_NEED_EXPERTS,.cols=263}};
    qg_expert_ref r={.spec={.key=qg_expert_key(0,0),.kind=QG_BANK_EXPERT,.type={110,110,111}},
                     .fd=7,.extent=REF_RECORD+4096,.offset=4096,.length=REF_RECORD};
    size_t bytes=sizeof(packet.request)+sizeof(packet.generation)+sizeof(r);
    qg_slab_reply reply;
    ref_rows=ref_calls=0;
    memcpy(packet.ple,&r,sizeof(r));
    assert(qx_dsp_graph_command(NULL,&state,QG_SLAB_RESUME,&packet,bytes-1,&reply,sizeof(reply))==-1);
    packet.generation=1;
    assert(qx_dsp_graph_command(NULL,&state,QG_SLAB_RESUME,&packet,bytes,&reply,sizeof(reply))==-1);
    packet.generation=0;
    assert(!ref_calls && !g->poisoned && !g->batch->filled);
    ref_error=fail?-7:0;
    int rc=qx_dsp_graph_command(NULL,&state,QG_SLAB_RESUME,&packet,bytes,&reply,sizeof(reply));
    assert(ref_calls==1 && ref_rows==256 && g->batch->stage_remaining==1);
    if (fail) {
        assert(rc==-7 && g->poisoned && !s->expert_offset);
    } else {
        assert(!rc && reply.step.kind==QG_YIELD && !reply.generation && s->expert_offset==256);
        packet.request.id=reply.step.ticket; packet.request.src=QG_YIELD;
        assert(!resume(&state,&packet,0,&reply));
        assert(ref_calls==2 && ref_rows==263 && !g->batch->stage_remaining && s->expert==QG_EXPERTS);
        assert(slab_at(s,0)->result[0]==1 && slab_at(s,262)->result[QG_H-1]==1);
    }
    ref_error=0;
    assert(!qx_dsp_graph_close(g));
}

static void check_large_group(int low_memory) {
    graph *g=calloc(1,sizeof(*g));
    g->limit=QG_CONTEXT; g->last=39;
    uint64_t allocated;
    assert(!slab_open(g,&(qg_request){.rows=319},&allocated));
    prefill_slab *s=g->slab;
    assert(s->wide && allocated>=319*sizeof(slab_row));
    if (low_memory) { free(s->wide); s->wide=NULL; }
    s->stage=SLAB_GROUPED; s->expert=3; s->counts[3]=s->count;
    for (unsigned i=0;i<s->count;++i) {
        slab_row *r=slab_at(s,i);
        s->members[i]=(qx_expert_row){r->input,r->result,(float)(i+1)};
    }
    const uint32_t tiled[]={110,110,111};
    const uint8_t weights=0;
    run_expert=1;
    unsigned first=low_memory?64:256;
    assert(!slab_apply_expert(NULL,g,3,&weights,tiled,QG_CHUNK,NULL));
    assert(s->expert_offset==first && s->expert==3);
    assert(slab_at(s,first-1)->result[0]==first && !slab_at(s,first)->result[0]);
    assert(!slab_apply_expert(NULL,g,3,&weights,tiled,QG_SLAB_MAX,NULL));
    for (unsigned i=0;i<s->count;++i) for (unsigned d=0;d<QG_H;++d)
        assert(slab_at(s,i)->result[d]==i+1);
    run_expert=0;
    assert(!qx_dsp_graph_close(g));
}

/* A repeated 2,048-token invocation must quantize exactly the same
   expert inputs as a single full slab. Mark the chosen activation type
   for each input as it travels through grouping, dispatch and reduction. */
static void check_expert_tails(int low_memory) {
    static const unsigned counts[][2]={
        {1,15},{6,33},{7,26},{32,33},{33,31},{38,38},{39,25},
        {65,7},{71,31},{0,35},{41,0},{257,259},{256,256},{155,169}
    };
    const uint32_t tiled[]={QX_TYPE_Q2_K_TILED,QX_TYPE_Q2_K_TILED,QX_TYPE_Q3_K_TILED};
    const uint8_t weights=0;
    graph *g=calloc(1,sizeof(*g));
    g->limit=QG_CONTEXT;g->last=39;
    uint64_t bytes;
    assert(!slab_open(g,&(qg_request){.rows=QG_CONTEXT},&bytes) && bytes);
    prefill_slab *s=g->slab;
    if (low_memory) { free(s->wide);s->wide=NULL; }
    s->cursor=s->count;s->stage=SLAB_PANELS;
    enum { TESTS=sizeof(counts)/sizeof(counts[0]) };
    for (unsigned part=0;part<2;++part) {
        unsigned r=part*QG_SLAB_FALLBACK;
        for (unsigned e=0;e<TESTS;++e)
            for (unsigned i=0;i<counts[e][part];++i)
                slab_at(s,r++)->expert[0]=e;
        assert(r<=(part+1)*QG_SLAB_FALLBACK);
        while (r<(part+1)*QG_SLAB_FALLBACK) slab_at(s,r++)->expert[0]=TESTS;
    }
    for (unsigned i=0;i<s->count;++i) {
        slab_row *row=slab_at(s,i);
        row->route[0]=1;
        for (unsigned k=1;k<QG_TOP;++k) row->expert[k]=TESTS+k;
        for (unsigned k=0;k<QG_TOP;++k) ++s->counts[row->expert[k]];
    }
    assert(!slab_groups(s,NULL));
    unsigned next[2]={0,QG_SLAB_FALLBACK};
    mark_integer=run_expert=1;
    for (unsigned e=0;e<TESTS;++e) {
        marked_batches=0;
        assert(s->expert==e);
        assert(!slab_apply_expert(NULL,g,e,&weights,tiled,QG_CHUNK,NULL));
        if (s->expert==e) assert(!slab_apply_expert(NULL,g,e,&weights,tiled,QG_SLAB_MAX,NULL));
        /* A 39+25 row group has no integer tail anywhere. */
        if (counts[e][0]==39) assert(marked_batches==1);
        unsigned member=s->starts[e];
        for (unsigned part=0;part<2;++part) {
            unsigned n=counts[e][part],tail=n%QG_CHUNK;
            for (unsigned i=0;i<n;++i) {
                unsigned row=next[part]++;
                const qx_expert_row *picked=s->members+member++;
                assert(picked->input==slab_at(s,row)->input && picked->scale==1);
                assert(picked->result==slab_at(s,row)->result);
                assert(row/QG_SLAB_FALLBACK==part);
                float want=tail<=QX_INT_MAX_ROWS && i>=n-tail?2:1;
                assert(slab_at(s,row)->result[0]==want && slab_at(s,row)->result[QG_H-1]==want);
            }
        }
    }
    mark_integer=run_expert=0;
    assert(!qx_dsp_graph_close(g));
    puts("PASS full slab preserves per-expert integer tails across the 2048-row boundary");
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
    assert(slab_rank(s,3)==3 && slab_rank(s,30)==3);
    const uint8_t weights[]={1,2,3};
    unsigned slot=QG_FIXED_SLOTS;
    g->bank[slot]=(compact_bank){.spec={.key=qg_expert_key(0,7)},.data=malloc(1),.bytes=1};
    ++g->bank_bytes[1];
    qg_slab_reply reply={0};
    g->expert_cursor=3;
    assert(suspend_expert_group(g,0,&reply.step)==0);
    assert(graph_keeps_workspace(g));
    reply.prefetch_count=prefetch_expert_group(g,0,reply.prefetch);
    assert(reply.step.count==7 && reply.step.value[0]==qg_expert_key(0,3) && !reply.prefetch_count);

    /* Add a sparse later group with one resident expert. */
    s->counts[31]=s->counts[40]=s->counts[255]=1;
    g->bank[slot+1]=(compact_bank){.spec={.key=qg_expert_key(0,31)},.data=malloc(1),.bytes=1};
    ++g->bank_bytes[1];
    assert(suspend_expert_group(g,0,&reply.step)==0);
    assert(graph_keeps_workspace(g));
    reply.prefetch_count=prefetch_expert_group(g,0,reply.prefetch);
    assert(reply.prefetch_count==2 && reply.prefetch[0]==qg_expert_key(0,40) &&
           reply.prefetch[1]==qg_expert_key(0,255));

    const uint8_t *future=(const uint8_t *)(reply.step.value+QG_REPLY_PREDICT+1);
    assert(reply.step.value[QG_REPLY_SAME_LAYER] && reply.step.value[QG_REPLY_PREDICT]==2);
    assert(future[0]==40 && future[1]==255);
    for (unsigned i=41;i<65;++i) s->counts[i]=1;
    assert(!suspend_expert_group(g,0,&reply.step));
    assert(reply.step.value[QG_REPLY_PREDICT]==2*QG_TOP && !reply.step.value[QG_SLAB_CAN_REF]);
    for (unsigned i=0;i<2*QG_TOP;++i) assert(future[i]==40+i);
    for (unsigned i=41;i<65;++i) s->counts[i]=0;

    check_order=run_expert=1;
    for (unsigned i=0;i<3;++i) {
        unsigned expert=s->expert;
        assert(expert==((unsigned[]){3,7,8})[i]);
        assert(slab_apply_expert(NULL,g,expert,weights+i,(uint32_t[]){16,16,21},1,NULL)==0);
    }
    assert(order_count==3 && !memcmp(order,(unsigned[]){1,2,3},3*sizeof(unsigned)));
    assert(row->result[0]==1 && row->result[QG_H-1]==1);
    assert(qx_dsp_graph_close(g)==0);
}

/* A Q8_0 head window arrives as a dense record. A head of another type than Q8_0 or Q5_K fails. */
static void check_dense_head(void) {
    enum { ROWS=32, BYTES=ROWS*QG_H/32*34 };
    static uint8_t weights[BYTES];
    const unsigned types[]={8,12};
    for (unsigned t=0;t<2;++t) {
        graph *g=calloc(1,sizeof(*g));
        uint8_t packet[sizeof(qx_bank_span)+sizeof(qg_fixed_entry)];
        qx_bank_span span={.length=BYTES};
        qg_fixed_entry e={.spec={.key=5*256,.kind=QG_BANK_HEAD,.type={types[t]},.rows=ROWS,.cols=QG_H},.bytes=BYTES};
        e.dense=(qg_dense_window){QX_DENSE_V1,types[t],ROWS};
        memcpy(packet,&span,sizeof(span));
        memcpy(packet+sizeof(span),&e,sizeof(e));
        uint32_t accepted=0;
        if (!t) {
            void *state=g;
            g->active=1;g->slab=calloc(1,sizeof(*g->slab));
            g->wait=(qg_reply){.kind=QG_NEED_BANK,.ticket=7,.count=1,.value={e.spec.key}};
            uint8_t cmd[sizeof(qg_request)+sizeof(packet)];
            qg_request request={.rows=1,.src=7};
            memcpy(cmd,&request,sizeof(request));
            memcpy(cmd+sizeof(request),packet,sizeof(packet));
            acquire_data=weights;
            g->running=QG_DECODE_START;
            assert(graph_command(NULL,&state,QG_FIXED_WINDOW,cmd,sizeof(cmd),&accepted,4)==-1);
            g->running=QG_SLAB_START;
            ++g->wait.ticket;
            assert(graph_command(NULL,&state,QG_FIXED_WINDOW,cmd,sizeof(cmd),&accepted,4)==-1);
            --g->wait.ticket;
            ++g->wait.value[0];
            assert(graph_command(NULL,&state,QG_FIXED_WINDOW,cmd,sizeof(cmd),&accepted,4)==-1);
            --g->wait.value[0];
            assert(!g->nwindow && !g->bank[0].data);
            acquire_data=NULL;
            assert(!graph_command(NULL,&state,QG_FIXED_WINDOW,cmd,sizeof(cmd),&accepted,4) && !accepted);
            acquire_data=weights;
            assert(!graph_command(NULL,&state,QG_FIXED_WINDOW,cmd,sizeof(cmd),&accepted,4) && accepted);
            assert(g->wait.kind==QG_NEED_BANK && g->wait.ticket==7 && g->bank[0].data==weights);
            assert(graph_command(NULL,&state,QG_FIXED_WINDOW,cmd,sizeof(cmd),&accepted,4)==-1);
            assert(!qx_dsp_graph_close(g));
            g=calloc(1,sizeof(*g));
        }
        acquire_data=weights;
        int rc=fixed_window(NULL,g,(qg_request){.rows=1},packet,sizeof(packet),&accepted);
        acquire_data=NULL;
        if (t) assert(rc==-1 && !g->bank[0].data);
        else assert(!rc && accepted==1 && g->bank[0].data==weights &&
                    g->bank[0].dense_version==QX_DENSE_V1 && !g->bank[0].head.version);
        assert(!qx_dsp_graph_close(g));
    }
}

static void check_full_slab(void) {
    graph *g=calloc(1,sizeof(*g));
    assert(g);
    g->limit=QG_CONTEXT;
    g->last=39;
    qg_request p={.rows=QG_CONTEXT+1};
    uint64_t bytes=99;
    assert(slab_open(g,&p,&bytes)==-1 && !g->slab && !g->active);
    p.rows=QG_CONTEXT;
    /* Exhaust the optional larger grant after two allocated pages. The
       second attempt should be able to start from exactly the same state. */
    slab_allocations_left=4;
    assert(!slab_open(g,&p,&bytes) && !bytes && !g->slab && !g->active && !g->pos);
    p.rows=2048;
    slab_allocations_left=3;
    assert(slab_open(g,&p,&bytes)==-2 && !g->slab && !g->active && !g->pos);
    p.rows=QG_CONTEXT;
    assert(!slab_open(g,&p,&bytes) && bytes>=QG_CONTEXT*sizeof(slab_row));
    prefill_slab *s=g->slab;
    s->cursor=s->count;
    s->stage=SLAB_PANELS;
    for (unsigned r=0;r<QG_CONTEXT;++r) {
        slab_row *row=slab_at(s,r);
        row->shared=-(float)(r+1);
        for (unsigned k=0;k<QG_TOP;++k) {
            row->expert[k]=k;
            row->route[k]=r*QG_TOP+k;
            ++s->counts[k];
        }
    }
    assert(!slab_groups(s,NULL));
    assert(s->counts[QG_EXPERTS]==QG_CONTEXT && s->counts[0]==QG_CONTEXT);
    for (unsigned r=0;r<QG_CONTEXT;++r) {
        slab_row *row=slab_at(s,r);
        for (unsigned k=0;k<=QG_TOP;++k) {
            const qx_expert_row *member=s->members+k*QG_CONTEXT+r;
            assert(member->input==row->input && member->result==row->result);
            assert(member->scale==(k==QG_TOP?row->shared:row->route[k]));
        }
    }
    // Packing the rank must preserve frequency, even at the largest slab
    // and last expert selection. The latest matching row breaks ties.
    assert(slab_rank(s,7)==(QG_CONTEXT+1u)*(QG_CONTEXT+1u)-1u);
    slab_at(s,QG_CONTEXT-1)->expert[7]=8;
    --s->counts[7];++s->counts[8];
    s->stage=SLAB_PANELS;
    assert(!slab_groups(s,NULL));
    assert(slab_rank(s,7)==(QG_CONTEXT-1u)*(QG_CONTEXT+1u)+QG_CONTEXT-1u);
    assert(slab_rank(s,7)<slab_rank(s,6));
    assert(!qx_dsp_graph_close(g));
    puts("PASS full context, final route and allocation retry boundary");
}

#include "slab-flow.inc"

int main(void) {
    for (unsigned i=0;i<=5;++i) check_slab_flow(i);
    check_full_slab();
    check_partial_ple();
    check_expert_widths();
    check_ref_resume(0);
    check_ref_resume(1);
    check_large_group(0);
    check_large_group(1);
    check_expert_tails(0);
    check_expert_tails(1);
    check_yield_with_lease(0);
    check_yield_with_lease(1);
    check_next_group_and_order();
    check_dense_head();
    puts("PASS slab expert widths, stale resumes, expert yield, lease release, next group, accumulation order, and Q8_0 head");
    return 0;
}
