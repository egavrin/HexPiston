/* Exercise the resident boundary with synthetic rows and the real DSP dispatcher. */
#ifdef QX_TEST_RESIDUAL_YIELD
#include <stdint.h>
static unsigned clock_reads;
static uint64_t test_time_us(void) {
    return clock_reads++ ? UINT64_C(4000000) : 0;
}
#define QG_CLOCK_US() test_time_us()
#else
#define QG_CLOCK_US() UINT64_C(0)
#endif
#include "../../model/graph_dsp.c"
#include <assert.h>
#include <stdio.h>

/* Matrix execution and mapped banks are outside this fixture. */
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
int qx_bank_acquire(const qx_bank_span *s,qx_bank_lease *l) { abort(); }
int qx_bank_release(qx_bank_lease *l) { abort(); }
unsigned qx_dsp_workspace_bytes(const qx_dsp_context *c) { abort(); }
size_t qx_dsp_expert_heap_bytes(const qx_dsp_context *c) { abort(); }
unsigned qx_dsp_row_bytes(unsigned t,unsigned k) { abort(); }
int qx_dsp_decode_f32(unsigned t,const void *in,unsigned n,float *out) { abort(); }
int qx_dsp_matmul(qx_dsp_context *c,uint32_t m,uint32_t n,uint32_t k,const uint16_t *a,const uint16_t *b,float *out) { abort(); }
int qx_dsp_compact_matmul(qx_dsp_context *c,unsigned t,unsigned m,unsigned n,unsigned k,const uint16_t *a,const void *b,float *out) { abort(); }
int qx_dsp_dense_matmul(qx_dsp_context *c,unsigned v,unsigned t,unsigned m,unsigned n,unsigned k,const uint16_t *a,const void *b,size_t bytes,float *out) { abort(); }
int qx_dsp_prepare_dense_panel(qx_dsp_context *c,unsigned m,unsigned k,const uint16_t *a,qx_activation_panel *p) { abort(); }
int qx_dsp_dense_panel_matmul(qx_dsp_context *c,const qx_activation_panel *p,unsigned v,unsigned t,unsigned n,const void *w,size_t z,float *o) { abort(); }
int qx_dsp_compact_panel_matmul(qx_dsp_context *c,const qx_activation_panel *p,unsigned t,unsigned n,const void *w,float *o) { abort(); }
int qx_dsp_dense64_workspace(qx_dsp_context *c,unsigned k,int *enabled) { abort(); }
int qx_dsp_dense_matmul64(qx_dsp_context *c,unsigned v,unsigned t,unsigned m,unsigned n,unsigned k,const uint16_t *a,const void *w,size_t z,float *o,int stage,uint32_t *p) { abort(); }
int qx_dsp_staged_expert(qx_dsp_context *c,unsigned m,const uint16_t *a,const uint8_t *w,const uint32_t t[3],float *o,qx_expert_dma_counts *p) { abort(); }
int qx_dsp_slab_expert(qx_dsp_context *c,unsigned m,int shared,const uint16_t *a,const uint8_t *w,const uint32_t t[3],float *o,qx_expert_dma_counts *p,uint32_t *tiles) { abort(); }
#ifdef __hexagon__
int qx_dsp_expert_union(qx_dsp_context *c,const uint64_t *s,unsigned n,unsigned b,
                        const qx_expert_route *r,const void *p,float *const *o,unsigned *d) { abort(); }
int qx_dsp_accumulate_expert(qx_dsp_context *c,unsigned m,const qx_expert_row *r,
                             const uint8_t *w,const uint32_t t[3]) { abort(); }
int qx_dsp_record_stream(qx_dsp_context *c,const uint64_t *s,unsigned n,unsigned b,unsigned rows,
                         qx_record_consumer f,void *o,int *h) { abort(); }
int HAP_mem_request(HAP_mem_req_payload_t *p) { abort(); }
int qurt_mem_cache_clean(qurt_addr_t a,qurt_size_t n,qurt_mem_cache_op_t op,qurt_mem_cache_type_t t) {
    assert(a && n && op==QURT_MEM_CACHE_FLUSH && t==QURT_MEM_DCACHE);
    return 0;
}
int qx_dsp_qsa_prefill(qx_dsp_context *c,const uint16_t *kv,const qx_qsa_row *r,unsigned n) { abort(); }
int qx_dsp_tiled_prefill(qx_dsp_context *c,unsigned type,unsigned m,unsigned n,unsigned k,const uint16_t *a,const uint8_t *w,float *o) { abort(); }
int qx_dsp_tiled_rows(qx_dsp_context *c,unsigned type,unsigned m,unsigned n,unsigned k,
                      const float *const *input,const uint8_t *weights,float *const *output,int packed) { abort(); }
int qx_dsp_gdn_workspace(qx_dsp_context *c,int *enabled) { abort(); }
void qx_dsp_gdn_matmul(qx_dsp_context *c,unsigned m,unsigned n,unsigned k,const float *a,const float *w,float *o) { abort(); }
void qx_dsp_gdn_matmul_pair(qx_dsp_context *c,unsigned m,unsigned n,unsigned k,const float *a,const float *b,const float *w,float *o,float *p) { abort(); }
static unsigned launches,workers=8;
void qx_workers_run(qx_dsp_context *c,qx_worker_job job,void *arg) {
    ++launches;
    for (unsigned i=workers;i;--i) job(arg,i-1,workers);
}
#endif
int qx_dsp_q5_head_matmul(qx_dsp_context *c,const qx_q5_head_window *w,unsigned m,const uint16_t *a,const void *b,size_t bytes,float *out,size_t count,qx_activation_panel *p,qx_q5_head_pick *pick) { abort(); }
int qx_dsp_expert(qx_dsp_context *c,uint32_t m,uint32_t h,uint32_t n,const uint16_t *a,const uint16_t *g,const uint16_t *u,const uint16_t *d,float *out) { abort(); }
int qx_dsp_compact_expert(qx_dsp_context *c,unsigned m,const uint16_t *a,const uint8_t *w,const uint32_t t[3],float *out) { abort(); }
int qx_dsp_extended_expert(qx_dsp_context *c,unsigned m,const uint16_t *a,uint64_t s,uint32_t b,const uint32_t t[3],float *o) { abort(); }
#pragma clang diagnostic pop

enum { SLOT=7, NORM_KEY=256, EPOCH=11, HINT=13 };
enum bank_case { HIT, MISS, BAD_KIND, BAD_TYPE, BAD_SIZE };
static graph control, resident;
static token_row *reference, *candidate;
static qg_instruction plan[3];
static struct { qg_request p; qg_bank_spec spec; float weights[QG_X]; } bank_packet;
static uint32_t seed;

static float sample(void) {
    seed=1664525u*seed+1013904223u;
    return (float)((int32_t)(seed>>8)-0x800000)*0x1p-22f;
}

static void init(unsigned count,unsigned plan_count) {
    memset(&control,0,sizeof(control));
    memset(&resident,0,sizeof(resident));
    reference=calloc(count,sizeof(*reference));
    candidate=malloc(count*sizeof(*candidate));
    assert(reference && candidate);
    seed=0x9e3779b9;
    for (unsigned j=0;j<count;++j) {
        token_row *r=reference+j;
        r->token=32+j;
        for (unsigned i=0;i<QG_X;++i) {
            r->hyper[i]=sample();
            r->up[i]=sample()>0?88.0f:-105.0f;
        }
        for (unsigned i=0;i<QG_H;++i) r->result[i]=sample();
        for (unsigned h=0;h<4;++h) r->down[256+h]=(h+1)*0.375f;
        r->hyper[0]=-0.0f;
        r->result[0]=-0.0f;
        r->hyper[QG_H]=0x1p-149f;
        for (unsigned i=0;i<QG_H;++i) {
            r->hyper[3*QG_H+i]=0x1p-125f*sample();
            r->result[i]*=0x1p-10f;
        }
        r->hyper[1]=-r->down[256]*r->result[1];
        r->down[259]=0x1p-127f;
    }
    memcpy(candidate,reference,count*sizeof(*reference));
    for (unsigned i=0;i<QG_X;++i) bank_packet.weights[i]=sample();
    bank_packet.p=(qg_request){.id=SLOT};
    bank_packet.spec=(qg_bank_spec){.key=NORM_KEY,.kind=QG_BANK_PARAM,.type={QG_HC_NORM},.rows=QG_X,.cols=QG_X};
    plan[0]=(qg_instruction){QG_INJECT,{0}};
    plan[1]=(qg_instruction){QG_COMPACT_PARAM,{.src=QG_HC_NORM,.start=NORM_KEY,.id=HINT}};
    plan[2]=(qg_instruction){QG_HC_MIX,{0}};

    control.rows=reference; resident.rows=candidate;
    control.count=resident.count=count;
    control.limit=resident.limit=QG_CONTEXT;
    control.indexed[0]=resident.indexed[0]=count;
    control.active=resident.active=1;
    control.next_token=resident.next_token=19;
    control.logit_rows=resident.logit_rows=QG_VOCAB;
    resident.plan=plan; resident.plan_count=plan_count; resident.epoch=EPOCH;
    resident.running=QG_DECODE_START;
}

static void make_bank(graph *g,enum bank_case mode) {
    compact_bank *b=g->bank+SLOT;
    *b=(compact_bank){.spec=bank_packet.spec,.data=(uint8_t *)bank_packet.weights,.bytes=sizeof(bank_packet.weights)};
    if (mode==BAD_KIND) b->spec.kind=QG_BANK_MATRIX;
    if (mode==BAD_TYPE) b->spec.type[0]=QG_PLE;
    if (mode==BAD_SIZE) b->bytes-=sizeof(float);
}

static int command(graph *g,unsigned op,qg_request p) {
    void *state=g;
    return qx_dsp_graph_command(NULL,&state,op,&p,sizeof(p),NULL,0);
}

static int run_plan(qg_reply *reply) {
    qsa_input input={0};
    qx_dsp_context *ctx=NULL;
#ifdef __hexagon__
    qx_dsp_context parallel={0};
    if (resident.count<=QX_DF_VERIFY) ctx=&parallel;
    launches=0;
#endif
    int rc=step_plan(ctx,&resident,reply,&input);
    free(input.input);
    return rc;
}

static void same_rows(void) {
    const uint8_t *a=(const uint8_t *)reference,*b=(const uint8_t *)candidate;
    for (size_t i=0;i<control.count*sizeof(*reference);i+=sizeof(uint32_t)) {
        uint32_t expected,observed;
        memcpy(&expected,a+i,sizeof(expected));
        memcpy(&observed,b+i,sizeof(observed));
        assert(expected==observed);
    }
    assert(control.bank_clock==resident.bank_clock && control.bank[SLOT].used==resident.bank[SLOT].used);
}

#ifdef __hexagon__
static void check_mix(unsigned count,unsigned threads) {
    init(count,0);
    for (unsigned i=0;i<count;++i) {
        for (unsigned d=0;d<QG_X;++d) {
            reference[i].norm[d]=reference[i].hyper[d];
            if (d%3) reference[i].up[d]=sample()*5.0f;
        }
        memset(reference[i].mixed,0xad,sizeof(reference[i].mixed));
        memcpy(candidate+i,reference+i,sizeof(*reference));
        hyper_mix(reference[i].up,reference[i].norm,reference[i].mixed,QG_H);
    }
    qx_dsp_context ctx={0};
    void *state=&resident;
    qg_request req={0};
    launches=0;workers=threads;resident.running=0;
    assert(!qx_dsp_graph_command(&ctx,&state,QG_HC_MIX,&req,sizeof(req),NULL,0));
    same_rows();
    assert(launches==1);
    workers=8;
    free(reference);free(candidate);
    printf("PASS mixer rows=%u workers=%u\n",count,threads);
}
#endif

static void check(unsigned count,enum bank_case mode,int adjacent) {
    printf("rows=%u bank_case=%u adjacent=%d\n",count,(unsigned)mode,adjacent);
    fflush(stdout);
    init(count,3);
    unsigned continuation=count==1?QG_HC_MIX:QG_INJECT;
    plan[2].op=continuation;
    if (!adjacent) {
        qg_instruction instr=plan[1];
        plan[1]=plan[2]; plan[2]=instr;
    }
    qg_request norm=plan[adjacent?1:2].p;
    norm.id=SLOT;
    if (mode!=MISS) {
        make_bank(&control,mode);
        make_bank(&resident,mode);
    }
    assert(!command(&control,QG_INJECT,(qg_request){0}));
    if (!adjacent) assert(!command(&control,continuation,(qg_request){0}));
    qg_reply reply;
    if (mode==MISS) {
        assert(!run_plan(&reply));
        assert(reply.kind==QG_NEED_BANK && reply.pc==1 && reply.count==1 && reply.value[0]==NORM_KEY);
        same_rows();
        qg_request resume={.layer=EPOCH,.id=reply.ticket,.src=reply.kind,.rows=reply.count};
        assert(decode_command(NULL,&resident,QG_DECODE_RESUME,resume,NULL,0,&reply)==-1);
        assert(resident.wait.kind==QG_NEED_BANK && resident.pc==1);
        same_rows();

        void *a=&control,*b=&resident;
        uint32_t accepted=0;
        assert(!qx_dsp_graph_command(NULL,&a,QG_COMPACT_UPLOAD,&bank_packet,sizeof(bank_packet),&accepted,sizeof(accepted)) && accepted);
        accepted=0;
        assert(!qx_dsp_graph_command(NULL,&b,QG_COMPACT_UPLOAD,&bank_packet,sizeof(bank_packet),&accepted,sizeof(accepted)) && accepted);
        assert(!decode_command(NULL,&resident,QG_DECODE_RESUME,resume,NULL,0,&reply));
    } else {
        assert(run_plan(&reply)==(mode==HIT?0:-1));
    }
#ifdef __hexagon__
    if (adjacent && mode==HIT && count<=QX_DF_VERIFY) assert(launches);
#endif
    assert(command(&control,QG_COMPACT_PARAM,norm)==(mode<=MISS?0:-1));
    if (mode>MISS) {
        assert(resident.pc==1 && resident.active);
        same_rows();
        free(reference); free(candidate);
        return;
    }
    if (adjacent) assert(!command(&control,continuation,(qg_request){0}));
    assert(!command(&control,QG_END,(qg_request){0}));
    same_rows();
    assert(reply.kind==QG_DONE && reply.count==1 && reply.value[0]==control.next_token);
    assert(resident.pc==3 && !resident.running && resident.active==control.active && resident.pos==control.pos);
    assert(!memcmp(resident.previous,control.previous,sizeof(control.previous)));
    assert(plan[adjacent?1:2].p.id==SLOT);
    if (mode==MISS) {
        assert(!command(&control,QG_COMPACT_DROP,(qg_request){.id=SLOT,.start=NORM_KEY}));
        assert(!command(&resident,QG_COMPACT_DROP,(qg_request){.id=SLOT,.start=NORM_KEY}));
    }
    free(reference); free(candidate);
}

#ifdef QX_TEST_RESIDUAL_YIELD
static void check_yield(void) {
    enum { STALE_TICKET=17 };
    init(1,3);
    make_bank(&control,HIT);
    make_bank(&resident,HIT);
    resident.ticket=STALE_TICKET;
    qg_request norm=plan[1].p;
    norm.id=SLOT;
    assert(!command(&control,QG_INJECT,(qg_request){0}));
    assert(!command(&control,QG_COMPACT_PARAM,norm));

    qg_reply reply;
    assert(!run_plan(&reply));
    assert(reply.kind==QG_YIELD && reply.pc==2 && reply.ticket==STALE_TICKET+1 && !reply.count);
    assert(resident.pc==2 && clock_reads==2);
    same_rows();

    void *state=&resident;
    qg_reply yielded=reply;
    qg_request resume={.layer=EPOCH,.id=STALE_TICKET,.src=QG_YIELD};
    assert(qx_dsp_graph_command(NULL,&state,QG_DECODE_RESUME,&resume,sizeof(resume),&reply,sizeof(reply))==-1);
    assert(resident.pc==2 && !resident.pos && resident.active && resident.running && !resident.poisoned);
    assert(!memcmp(&resident.wait,&yielded,sizeof(yielded)) && clock_reads==2);
    same_rows();

    resume.id=yielded.ticket;
    assert(!qx_dsp_graph_command(NULL,&state,QG_DECODE_RESUME,&resume,sizeof(resume),&reply,sizeof(reply)));
    assert(!command(&control,QG_HC_MIX,(qg_request){0}));
    assert(!command(&control,QG_END,(qg_request){0}));
    same_rows();
    assert(reply.kind==QG_DONE && reply.count==1 && reply.value[0]==control.next_token);
    assert(resident.pc==3 && !resident.running && !resident.wait.kind && resident.active==control.active && resident.pos==control.pos);
    assert(!memcmp(resident.previous,control.previous,sizeof(control.previous)));
    free(reference); free(candidate);
    puts("PASS yield at PC=2, stale ticket rejected, exact resumed state");
}
#endif

int main(int argc,char **argv) {
#ifdef QX_TEST_RESIDUAL_YIELD
    if (argc==2 && !strcmp(argv[1],"yield")) { check_yield(); return 0; }
#endif
    if (argc==2 && !strcmp(argv[1],"bench")) {
        init(1,2);
        make_bank(&resident,HIT);
        qg_reply reply;
        for (unsigned i=0;i<128;++i) {
            resident.pc=0; resident.pos=0; resident.active=1; resident.running=QG_DECODE_START;
            assert(!run_plan(&reply) && reply.kind==QG_DONE);
        }
        printf("boundaries=%u rows=1 final_bank_clock=%llu\n",128,(unsigned long long)resident.bank_clock);
        free(reference); free(candidate);
        return 0;
    }
    assert(argc==1);
#ifdef __hexagon__
    for (unsigned i=1;i<=7;++i) check_mix(i,i%2?8:5);
    check_mix(24,7);
#endif
    static const unsigned counts[]={1,2,3,4,5,6,32};
    for (unsigned i=0;i<sizeof(counts)/sizeof(*counts);++i) check(counts[i],HIT,1);
    check(1,HIT,0);
    check(1,MISS,1);
    check(1,BAD_KIND,1);
    check(1,BAD_TYPE,1);
    check(1,BAD_SIZE,1);
    puts("PASS full row bits, continued state, and bank hit, miss, and error paths");
    return 0;
}
