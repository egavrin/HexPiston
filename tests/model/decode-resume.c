/* Exercise the expert references of a decode resume and the workspace keep decision with the real DSP dispatcher.
   One layer selects eight routed experts. Expert 7 is a miss, the others and the shared expert are resident.
   Run: clang -std=gnu11 -O2 -Iinclude -Ihx tests/model/decode-resume.c -lm -o decode-resume && ./decode-resume */
#include <stdlib.h>
#include "activation.h"

static unsigned count_expert_work,converted,allocations;
static void count_half_rows(const float *x,unsigned n,uint16_t *out) {
    if (count_expert_work) converted+=n;
    qx_half_rows(x,n,out);
}
static void *count_malloc(size_t n) {
    if (count_expert_work) ++allocations;
    return malloc(n);
}
#define malloc count_malloc
#define qx_half_rows count_half_rows
#define QG_CLOCK_US() UINT64_C(0)
#include "../../model/graph_dsp.c"
#undef malloc
#undef qx_half_rows
#include <assert.h>
#include <stdio.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
unsigned qx_dsp_row_bytes(unsigned type,unsigned cols) { return cols/256; }
size_t qx_dsp_expert_heap_bytes(const qx_dsp_context *c) { return 0; }
unsigned qx_dsp_workspace_bytes(const qx_dsp_context *c) { return 0; }
int qx_dsp_decode_f32(unsigned t,const void *in,unsigned n,float *out) {
    assert(t==8 && n==128);
    uint32_t id;memcpy(&id,in,sizeof(id));
    for (unsigned i=0;i<n;++i) out[i]=(float)(id%100000+i);
    return 0;
}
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
int qx_dsp_q5_head_matmul(qx_dsp_context *c,const qx_q5_head_window *d,unsigned m,const uint16_t *a,const void *w,size_t z,float *o,size_t n,qx_activation_panel *p,qx_q5_head_pick *pick) { abort(); }
int qx_dsp_expert(qx_dsp_context *c,uint32_t m,uint32_t h,uint32_t z,const uint16_t *a,const uint16_t *g,const uint16_t *u,const uint16_t *d,float *o) { abort(); }
#pragma clang diagnostic pop

/* Each expert output is its first weight byte times a power of two, so the sum is exact and order-sensitive in the bits. */
static int fail_expert;
static const uint8_t *shared_bank;
static unsigned shared_calls;
int qx_dsp_compact_expert(qx_dsp_context *ctx,unsigned rows,const uint16_t *input,const uint8_t *weights,
                          const uint32_t types[3],float *out) {
    (void)ctx; (void)input; (void)types;
    if (weights==shared_bank) ++shared_calls;
    if (fail_expert) return -7;
    if (count_expert_work) {
        for (unsigned i=0;i<rows*QG_H;++i) out[i]=input[i]*(1+weights[0]%13)*0x1p-10f;
        return 0;
    }
    for (unsigned i=0;i<rows*QG_H;++i) out[i]=ldexpf(1.0f+weights[0],weights[0]%7)+i*0x1p-20f;
    return 0;
}
/* The host build maps FD f at (1<<36)+(f<<32). The arena of FD 3 holds the missed record at RECORD_AT. */
enum { REF_FD=3, EXTENT=1u<<22, RECORD_AT=8192 };
static uint8_t arena[EXTENT];
static unsigned extended_calls;
int qx_dsp_extended_expert(qx_dsp_context *ctx,unsigned rows,const uint16_t *input,uint64_t source,uint32_t bytes,
                           const uint32_t types[3],float *out) {
    uint64_t base=(UINT64_C(1)<<36)+((uint64_t)REF_FD<<32);
    assert(source>=base && source-base+bytes<=EXTENT);
    ++extended_calls;
    return qx_dsp_compact_expert(ctx,rows,input,arena+(source-base),types,out);
}
static const uint8_t *acquire_data;
static unsigned acquires,releases;
int qx_bank_acquire(const qx_bank_span *span,qx_bank_lease *lease) {
    (void)span;
    if (!acquire_data) return -7;
    ++acquires;
    lease->data=acquire_data; lease->held=1;
    return 0;
}
int qx_bank_release(qx_bank_lease *lease) { lease->held=0; ++releases; return 0; }

/* Gate and up take 8 bytes per row of 512 rows, down 2 bytes per row of 2048 rows. */
enum { EPOCH=7, MISS=7, RECORD=2*8*512+2*QG_H };
static const unsigned selected[QG_TOP]={3,9,17,40,41,99,200,250};
static uint8_t weights[QG_EXPERTS+1];
static uint8_t stage[4+sizeof(qg_bank_spec)+RECORD];
static qg_instruction plan[1];

static unsigned key(unsigned e) { return qg_expert_key(0,e); }
static qg_bank_spec miss_spec(void) {
    return (qg_bank_spec){.key=key(selected[MISS]),.kind=QG_BANK_EXPERT};
}
static graph *open_graph(void) {
    graph *g=calloc(1,sizeof(*g));
    assert(g && !prepare_rows(g,1));
    memset(g->rows,0,sizeof(*g->rows));
    g->limit=QG_CONTEXT; g->epoch=EPOCH; g->count=1; g->indexed[0]=1;
    g->active=1; g->logit_rows=QG_VOCAB; g->next_token=19;
    plan[0]=(qg_instruction){QG_COMPACT_EXPERT,{.layer=0}};
    g->plan=plan; g->plan_count=1;
    g->batch=calloc(1,sizeof(*g->batch));
    token_row *r=g->rows;
    for (unsigned k=0;k<QG_TOP;++k) { r->experts[k]=selected[k]; r->route[k]=0.125f*(k+1); }
    r->shared=0.75f;
    for (unsigned k=0;k<QG_TOP;++k) {
        if (k==MISS) continue;
        unsigned slot=QG_FIXED_SLOTS+k;
        g->bank[slot]=(compact_bank){.spec={.key=key(selected[k]),.kind=QG_BANK_EXPERT},.data=weights+selected[k],.bytes=1};
        ++g->bank_bytes[1];
    }
    g->bank[0]=(compact_bank){.spec={.key=key(QG_EXPERTS),.kind=QG_BANK_EXPERT},.data=weights+QG_EXPERTS};
    /* The token starts as a resumed yield at the expert instruction. */
    g->running=QG_DECODE_START;
    g->wait=(qg_reply){.kind=QG_YIELD,.ticket=1,.pc=0};
    g->ticket=1;
    return g;
}
static void close_graph(graph *g) {
    for (unsigned i=0;i<QG_BANKS;++i)
        if (g->bank[i].data>=weights && g->bank[i].data<weights+sizeof(weights)) g->bank[i].data=NULL;
    g->plan=NULL;
    assert(!qx_dsp_graph_close(g));
}
static int command(graph *g,unsigned op,qg_request p,const void *data,size_t bytes,void *out,size_t no) {
    static uint8_t packet[sizeof(qg_request)+QX_DF_VERIFY*16*136+128];
    assert(bytes<=sizeof(packet)-sizeof(p));
    memcpy(packet,&p,sizeof(p));
    if (bytes) memcpy(packet+sizeof(p),data,bytes);
    void *state=g;
    return qx_dsp_graph_command(NULL,&state,op,packet,sizeof(p)+bytes,out,no);
}
static qg_request resume(const qg_reply *r) {
    return (qg_request){.layer=EPOCH,.src=r->kind,.rows=r->count,.id=r->ticket};
}
static const qx_bank_span span={.fd=3,.identity=1,.generation=1,.length=sizeof(stage)};
static qg_expert_ref ref(void) {
    return (qg_expert_ref){.spec=miss_spec(),.fd=REF_FD,.extent=EXTENT,.offset=RECORD_AT,.length=RECORD};
}

/* Run the token to its expert wait and the READY call. */
static void reach_wait(graph *g,qg_reply *reply) {
    qg_reply yielded=g->wait;
    assert(!command(g,QG_DECODE_RESUME,resume(&yielded),NULL,0,reply,sizeof(*reply)));
    assert(reply->kind==QG_NEED_EXPERTS && reply->count==1 && reply->value[0]==key(selected[MISS]));
    assert(reply->value[QG_REPLY_READY]==QG_TOP && !(reply->pc&(QG_REPLY_STAGE_HELD|QG_REPLY_STAGE_REFUSED)));
    assert(graph_keeps_workspace(g));
    uint32_t ready=0;
    qg_request p={.layer=EPOCH,.id=reply->ticket};
    assert(!command(g,QG_ROUTED_READY,p,NULL,0,&ready,sizeof(ready)) && ready==QG_TOP);
    assert(graph_keeps_workspace(g));
}
static void finish_token(graph *g,const qg_reply *reply,float *result) {
    assert(reply->kind==QG_DONE && reply->count==1 && reply->value[0]==19);
    assert(!g->running && !g->stage_lease.held && !graph_keeps_workspace(g));
    memcpy(result,g->rows->result,sizeof(g->rows->result));
}

/* Replay two to 24 distinct rows. Compare every output after waiting
   for the minimum, a partial extension or the full advertised window.
   An invalid suffix must leave the original wait usable. */
static void replay_groups(unsigned rows,unsigned extra,float expected[24][QG_H]) {
    graph *g=open_graph();
    g->running=QG_REPLAY_START;g->trunk_count=1;
    assert(!prepare_rows(g,rows));
    g->count=rows;g->indexed[0]=rows;
    memset(g->rows,0,rows*sizeof(*g->rows));
    for (unsigned j=0;j<rows;++j) {
        g->rows[j].shared=0.75f;
        for (unsigned k=0;k<QG_TOP;++k) {
            g->rows[j].experts[k]=rows*k+j;
            g->rows[j].route[k]=(k+1)*0.125f;
        }
    }
    for (unsigned i=0;i<QG_TOP;++i) g->bank[QG_FIXED_SLOTS+i].data=NULL;
    g->bank_bytes[1]=0;
    /* Skip a resident bank within the advertised suffix. */
    g->bank[QG_FIXED_SLOTS]=(compact_bank){.spec={.key=key(18),.kind=QG_BANK_EXPERT},
        .data=weights+18,.bytes=1};
    ++g->bank_bytes[1];
    qg_reply next,wait=g->wait;
    extended_calls=0;
    assert(!command(g,QG_REPLAY_RESUME,resume(&wait),NULL,0,&next,sizeof(next)));
    shared_bank=weights+QG_EXPERTS;shared_calls=0;
    unsigned e=0,calls=0;
    while (next.kind==QG_NEED_EXPERTS) {
        wait=next;
        unsigned n=wait.count,hints=wait.value[QG_REPLY_PREDICT];
        /* All 44 advertised IDs can be hot while three unadvertised
           IDs still need a read. In this case overlap the second wait. */
        int full_window=calls==1 && rows==6 && extra==QG_PREDICT_MAX;
        assert(wait.value[QG_REPLY_READY]==(!calls || full_window));
        if (full_window) assert(!shared_calls);
        if (full_window || (!calls && extra && extra!=QG_PREDICT_MAX)) {
            uint32_t done=0;
            qg_request req={.layer=EPOCH,.id=wait.ticket};
            assert(!command(g,QG_ROUTED_READY,req,NULL,0,&done,sizeof(done)) && done==1);
            assert(command(g,QG_ROUTED_READY,req,NULL,0,&done,sizeof(done))==-1);
            assert(!g->poisoned && shared_calls==1);
            if (!calls) for (unsigned r=0;r<rows;++r)
                for (unsigned d=0;d<QG_H;++d) assert(g->rows[r].result[d]==0);
        } else if (calls) {
            /* Warm prefix with a cold gap must run shared work in its
               existing resume. All later waits still owe the reduction. */
            assert(shared_calls==1);
        }
        if (!calls) {
            if (rows==2) assert(n==2 && hints==14);
            else if (rows==5) assert(n==3 && hints==36);
            else if (rows==6) assert(n==8 && hints==36);
            else assert(n==8 && hints==(rows==10?71:104));
        } else if (rows==2) assert(n==(16-e<2?16-e:2));
        assert(n && n<=QG_TOP && hints<=(rows>6?104:36));
        const uint8_t *ids=(const uint8_t *)(wait.value+QG_REPLY_PREDICT+1);
        assert(!!hints==!!wait.value[QG_REPLY_SAME_LAYER]);
        if (!calls && rows>6) for (unsigned i=0;i<hints;++i)
            assert(ids[i]==i+n+(i+n>=18));
        qg_expert_ref refs[QG_TOP+QG_PREDICT_MAX+1];
        unsigned total=n+(hints<extra?hints:extra);
        for (unsigned i=0;i<total;++i) {
            if (e==18) ++e;
            assert(e<rows*QG_TOP && (i<n?wait.value[i]:key(ids[i-n]))==key(e));
            refs[i]=ref();refs[i].spec.key=key(e);refs[i].offset+=e*RECORD;
            memset(arena+refs[i].offset,weights[e],RECORD);
            ++e;
        }
        if (!calls && extra) {
            unsigned last=total-1;
            qg_expert_ref save=refs[last];refs[last]=refs[n-1];
            assert(command(g,QG_REPLAY_RESUME,resume(&wait),refs,total*sizeof(*refs),&next,sizeof(next))==-1);
            refs[last]=save;refs[last].offset=EXTENT;
            assert(command(g,QG_REPLAY_RESUME,resume(&wait),refs,total*sizeof(*refs),&next,sizeof(next))==-1);
            refs[last]=save;
            assert(command(g,QG_REPLAY_RESUME,resume(&wait),refs,total*sizeof(*refs)-1,&next,sizeof(next))==-1);
            if (extra==QG_PREDICT_MAX) {
                refs[total]=refs[0];
                assert(command(g,QG_REPLAY_RESUME,resume(&wait),refs,(total+1)*sizeof(*refs),&next,sizeof(next))==-1);
            }
            assert(!g->batch->stage_remaining && !g->batch->filled && !extended_calls && !g->poisoned);
        }
        assert(!command(g,QG_REPLAY_RESUME,resume(&wait),refs,total*sizeof(*refs),&next,sizeof(next)));
        ++calls;
    }
    assert(next.kind==QG_DONE && !g->running && extended_calls==rows*QG_TOP-(rows>2) && e==rows*QG_TOP && !g->batch->stage_remaining);
    for (unsigned j=0;j<rows;++j) {
        if (!extra) memcpy(expected[j],g->rows[j].result,sizeof(expected[j]));
        else assert(!memcmp(expected[j],g->rows[j].result,sizeof(expected[j])));
    }
    assert(shared_calls==1);
    shared_bank=NULL;
    /* With no extra hits, consume pairs except when the remaining
       window needs more than two keys to describe all 36 hints. */
    if (!extra) assert(calls==(rows==2?8:rows==5?19:rows==6?20:rows==10?24:38));
    if (extra==QG_PREDICT_MAX) assert(calls==(rows==24?5:rows>=6?2:1));
    printf("replay rows=%u suffix=%u resumes=%u records=%u\n",rows,extra,calls,extended_calls);
    close_graph(g);
}

/* Route a changing, non-contiguous subset of six rows through two
   successive layers. The reference selects and converts each row directly.
   An input may be reused in this layer only, including the shared expert.
   Never alias READY outputs or force prefix eviction for per-expert scratch. */
static void check_expert_work(void) {
    static float router[QG_ROUTER_VALUES],expected[QG_MTP_RESIDENT_ROWS][QG_H];
    uint32_t types[3]={0};
    graph *g=open_graph();
    assert(!prepare_rows(g,QG_MTP_RESIDENT_ROWS));
    for (unsigned which=0;which<3;++which) {
        g->running=which==0?QG_DECODE_START:which==1?QG_VERIFY_START:QG_REPLAY_START;
        g->count=which?QG_MTP_RESIDENT_ROWS:1;
        for (unsigned pass=0;pass<2;++pass) {
            for (unsigned j=0;j<g->count;++j) for (unsigned d=0;d<QG_H;++d)
                g->rows[j].mixed[d]=((int)(d%7)-3)*0.25f+j+pass+0.125f;
            route(NULL,g,router,0,NULL);
            memset(expected,0,sizeof(expected));
            for (unsigned j=0;j<g->count;++j) {
                token_row *r=g->rows+j;
                for (unsigned k=0;k<QG_TOP;++k) {
                    r->experts[k]=2*k+((j+pass+k)%2);
                    r->route[k]=(k+1)*0.03125f;
                }
            }
            allocations=converted=0;
            for (unsigned i=0;i<=2*QG_TOP;++i) {
                unsigned e=i==2*QG_TOP?QG_EXPERTS:i,n=0;
                for (unsigned j=0;j<g->count;++j) {
                    token_row *r=g->rows+j;
                    if (e!=QG_EXPERTS && r->experts[e/2]!=e) continue;
                    float y[QG_H];
                    for (unsigned d=0;d<QG_H;++d)
                        y[d]=qx_half_bits(r->mixed[d])*(1+weights[e]%13)*0x1p-10f;
                    hyper_inject(expected[j],e==QG_EXPERTS?r->shared:r->route[e/2],y,QG_H);
                    ++n;
                }
                if (!n) continue;
                count_expert_work=1;
                assert(!expert(NULL,g,e,weights+e,types,0,0));
                count_expert_work=0;
            }
            for (unsigned j=0;j<g->count;++j)
                assert(!memcmp(expected[j],g->rows[j].result,sizeof(expected[j])));
            printf("resident rows=%u conversions=%u allocations=%u\n",g->count,converted/QG_H,allocations);
            assert(!allocations && converted==g->count*QG_H);
        }
    }
    close_graph(g);
}

/* At most one embedding wait per resident block. Exercise all widths,
   history other than EOS, a reset mid-block, scattered cache hits,
   a completely warm replay, and rejection of malformed resumes. */
static void resident_embeddings(unsigned n,unsigned warm) {
    graph *g=open_graph();
    plan[0]=(qg_instruction){.op=QG_PLE_ROWS};
    if (n>1) g->running=QG_REPLAY_START;
    g->trunk_count=1;
    assert(!prepare_rows(g,n));
    g->count=n;g->indexed[0]=n;
    memset(g->rows,0,n*sizeof(*g->rows));
    uint32_t prev=73,older=11,keys[QX_DF_VERIFY*16],masks[QX_DF_VERIFY]={0};
    g->previous[0]=prev;g->previous[1]=older;
    uint8_t raw[QX_DF_VERIFY*16*136]={0};
    unsigned missing=0;
    for (unsigned j=0;j<n;++j) {
        uint32_t token=j==2?QG_EOS:10+j;
        g->rows[j].token=token;
        qg_ple_keys(token,prev,older,keys+16*j);
        older=token==QG_EOS?QG_EOS:prev;prev=token;
        for (unsigned h=0;h<16;++h) {
            uint32_t id=keys[16*j+h];
            if (warm==2 || (warm && (j+h)%3==0)) {
                uint8_t v[136]={0};memcpy(v,&id,4);remember_ple(g,id,v);
            } else {
                masks[j]|=1u<<h;
                memcpy(raw+136*missing++,&id,4);
            }
        }
    }
    qg_reply r;
    unsigned op=g->running+1;
    assert(!command(g,op,resume(&g->wait),NULL,0,&r,sizeof(r)));
    if (missing) {
        assert(r.kind==QG_NEED_PLE_PANEL && r.count==missing && r.ticket==2);
        assert(r.value[0]==73 && r.value[1]==11 && !memcmp(r.value+2,masks,4*n));
        qg_request p=resume(&r);
        --p.id;assert(command(g,op,p,raw,136*missing,&r,sizeof(r)));
        ++p.id;assert(command(g,op,p,raw,136*missing-1,&r,sizeof(r)));
        assert(!command(g,op,p,raw,136*missing,&r,sizeof(r)));
    }
    assert(r.kind==QG_DONE && g->pos==n && g->previous[0]==prev && g->previous[1]==older);
    for (unsigned i=0;i<16*n;++i) {
        assert(cached_ple(g,keys[i]));
        for (unsigned k=0;k<128;++k)
            assert(g->rows[i/16].mixed[128*(i%16)+k]==(float)(keys[i]%100000+k));
    }
    close_graph(g);
}
int main(void) {
    for (unsigned n=1;n<=QX_DF_VERIFY;++n) for (unsigned warm=0;warm<3;++warm)
        resident_embeddings(n,warm);
    printf("PASS one resident PLE wait for 1..%u rows, scattered hits, EOS, stale tickets and short replies\n",QX_DF_VERIFY);
    for (unsigned i=0;i<sizeof(weights);++i) weights[i]=(uint8_t)(i*37+5);
    qg_bank_spec s=miss_spec();
    uint32_t n=RECORD;
    memcpy(stage,&n,4);
    memcpy(stage+4,&s,sizeof(s));
    memset(stage+4+sizeof(s),weights[selected[MISS]],RECORD);
    static float before[QG_H],merged[QG_H],refused[QG_H];

    /* Before: a shared PUBLISH, then a resume without bytes. */
    graph *g=open_graph();
    qg_reply reply;
    reach_wait(g,&reply);
    acquire_data=stage;
    qg_layer_ack ack;
    qg_request publish={.layer=EPOCH,.id=reply.ticket,.rows=1,.flag=QG_PUBLISH_SHARED};
    assert(!command(g,QG_ROUTED_PUBLISH,publish,&span,sizeof(span),&ack,sizeof(ack)) && ack.count==1);
    assert(graph_keeps_workspace(g));
    assert(!command(g,QG_DECODE_RESUME,resume(&reply),NULL,0,&reply,sizeof(reply)));
    finish_token(g,&reply,before);
    assert(acquires==1 && releases==1);
    close_graph(g);

    /* After: the resume carries a cache reference. A stale ticket or a bad reference changes nothing. */
    memset(arena+RECORD_AT,weights[selected[MISS]],RECORD);
    acquires=releases=0;
    g=open_graph();
    reach_wait(g,&reply);
    qg_reply wait=reply;
    qg_expert_ref good=ref();
    qg_request stale=resume(&wait);
    --stale.id;
    assert(command(g,QG_DECODE_RESUME,stale,&good,sizeof(good),&reply,sizeof(reply))==-1);
    qg_expert_ref surplus[2]={good,good};
    assert(command(g,QG_DECODE_RESUME,resume(&wait),surplus,sizeof(surplus),&reply,sizeof(reply))==-1);
    qg_expert_ref bad[5];
    for (unsigned i=0;i<5;++i) bad[i]=good;
    bad[0].offset=RECORD_AT+64;               /* Not 128-byte aligned. */
    bad[1].length=RECORD-128;                 /* Not the record of the key. */
    bad[2].spec.key=key(selected[0]);         /* Another key. */
    bad[3].offset=EXTENT-RECORD+128;          /* Past the extent. */
    bad[4].fd=-1;
    for (unsigned i=0;i<5;++i) assert(command(g,QG_DECODE_RESUME,resume(&wait),bad+i,sizeof(good),&reply,sizeof(reply))==-1);
    assert(command(g,QG_DECODE_RESUME,resume(&wait),&good,sizeof(good)-1,&reply,sizeof(reply))==-1);
    assert(!g->poisoned && !g->batch->filled && !g->batch->stage_remaining && g->wait.kind==QG_NEED_EXPERTS &&
           g->wait.ticket==wait.ticket && !g->extended[0].va);
    /* The graph still waits. qx_dsp_graph_command clears keep_workspace for each failed command, so the service
       releases the resource after it. */
    assert(graph_keeps_workspace(g));
    extended_calls=0;
    assert(!command(g,QG_DECODE_RESUME,resume(&wait),&good,sizeof(good),&reply,sizeof(reply)));
    finish_token(g,&reply,merged);
    assert(!acquires && !releases && extended_calls==1);
    assert(g->extended[0].fd==REF_FD && g->extended[0].extent==EXTENT && (g->extended[0].va>>32));
    assert(!memcmp(before,merged,sizeof(before)));
    close_graph(g);

    /* A host cache hit has nothing to overlap with READY. Send references
       immediately and let the resident plan run the other experts in order. */
    g=open_graph();
    qg_reply hot=g->wait;
    assert(!command(g,QG_DECODE_RESUME,resume(&hot),NULL,0,&reply,sizeof(reply)));
    assert(reply.kind==QG_NEED_EXPERTS && reply.value[QG_REPLY_READY]==QG_TOP);
    assert(!command(g,QG_DECODE_RESUME,resume(&reply),&good,sizeof(good),&reply,sizeof(reply)));
    finish_token(g,&reply,merged);
    assert(!memcmp(before,merged,sizeof(before)));
    close_graph(g);

    /* Without references, inline publishes complete the wait. */
    g=open_graph();
    reach_wait(g,&reply);
    qg_request inline_publish={.layer=EPOCH,.id=reply.ticket,.rows=1,.flag=QG_PUBLISH_INLINE};
    assert(!command(g,QG_ROUTED_PUBLISH,inline_publish,stage,sizeof(stage),&ack,sizeof(ack)));
    assert(ack.count==1 && ack.slot[0]>=QG_FIXED_SLOTS && !ack.dropped);
    assert(!command(g,QG_DECODE_RESUME,resume(&reply),NULL,0,&reply,sizeof(reply)));
    finish_token(g,&reply,refused);
    assert(!memcmp(before,refused,sizeof(before)));
    close_graph(g);

    /* A failed expert after the references poisons the graph, and nothing keeps the workspace. */
    g=open_graph();
    reach_wait(g,&reply);
    fail_expert=1;
    assert(command(g,QG_DECODE_RESUME,resume(&reply),&good,sizeof(good),&reply,sizeof(reply))==-7);
    fail_expert=0;
    assert(g->poisoned && !graph_keeps_workspace(g));
    close_graph(g);

    /* Multi-row verification and replay know the next group exactly. The
       workspace stays live during the short handoff, never across a yield. */
    for (unsigned op=QG_VERIFY_START;op<=QG_REPLAY_START;op+=2) {
        g=open_graph();
        g->running=op;g->trunk_count=1;
        assert(!prepare_rows(g,2));
        g->count=2;g->rows[1]=g->rows[0];g->bank_bytes[1]=0;
        for (unsigned k=0;k<QG_TOP;++k) {
            g->bank[QG_FIXED_SLOTS+k].data=NULL;
            g->rows[0].experts[k]=2*k;
            g->rows[1].experts[k]=2*k+1;
        }
        assert(!graph_keeps_workspace(g));
        qg_reply yielded=g->wait;
        assert(!command(g,op+1,resume(&yielded),NULL,0,&reply,sizeof(reply)));
        assert(reply.kind==QG_NEED_EXPERTS && reply.count==2);
        assert(reply.value[QG_REPLY_PREDICT]==14 && reply.value[QG_REPLY_SAME_LAYER]==1);
        const uint8_t *next=(const uint8_t *)(reply.value+QG_REPLY_PREDICT+1);
        for (unsigned k=0;k<2;++k) assert(reply.value[k]==key(k));
        for (unsigned k=0;k<14;++k) assert(next[k]==2+k);
        assert(reply.value[QG_REPLY_READY]==1);
        uint32_t done=0;
        qg_request req={.layer=EPOCH,.id=reply.ticket+1};
        assert(command(g,QG_ROUTED_READY,req,NULL,0,&done,sizeof(done))==-1);
        --req.id;
        if (op==QG_VERIFY_START) {
            fail_expert=1;
            assert(command(g,QG_ROUTED_READY,req,NULL,0,&done,sizeof(done))==-7);
            fail_expert=0;
            assert(g->poisoned && !graph_keeps_workspace(g));
            close_graph(g);
            continue;
        }
        assert(!command(g,QG_ROUTED_READY,req,NULL,0,&done,sizeof(done)) && done==1);
        assert(graph_keeps_workspace(g));
        close_graph(g);
    }

    /* A replay resume carries references too. */
    g=open_graph();
    g->running=QG_REPLAY_START; g->trunk_count=1;
    static float replay[QG_H];
    qg_reply yielded=g->wait;
    assert(!command(g,QG_REPLAY_RESUME,resume(&yielded),NULL,0,&reply,sizeof(reply)));
    assert(reply.kind==QG_NEED_EXPERTS && reply.count==1 && reply.value[0]==key(selected[MISS]));
    assert(graph_keeps_workspace(g));
    uint32_t done=0;
    assert(!command(g,QG_ROUTED_READY,(qg_request){.layer=EPOCH,.id=reply.ticket},NULL,0,&done,sizeof(done)) && done==1);
    assert(!command(g,QG_REPLAY_RESUME,resume(&reply),&good,sizeof(good),&reply,sizeof(reply)));
    assert(reply.kind==QG_DONE && !g->running && !g->stage_lease.held && !graph_keeps_workspace(g));
    memcpy(replay,g->rows->result,sizeof(replay));
    assert(!memcmp(before,replay,sizeof(before)));
    close_graph(g);

    check_expert_work();
    static float expected[24][QG_H];
    for (unsigned extra=0;extra<=14;++extra) replay_groups(2,extra,expected);
    replay_groups(2,QG_PREDICT_MAX,expected);
    replay_groups(5,0,expected);
    replay_groups(5,3,expected);
    replay_groups(5,QG_PREDICT_MAX,expected);
    replay_groups(6,0,expected);
    replay_groups(6,24,expected);
    replay_groups(6,QG_PREDICT_MAX,expected);
    replay_groups(10,0,expected);
    replay_groups(10,QG_PREDICT_MAX,expected);
    replay_groups(24,0,expected);
    replay_groups(24,17,expected);
    replay_groups(24,QG_PREDICT_MAX,expected);

    /* A yield returns the workspace. */
    g=open_graph();
    assert(!graph_keeps_workspace(g));
    close_graph(g);
    puts("PASS resume references equal publish then resume, inline publish, stale ticket and bad references, replay, keep decision");
    return 0;
}
