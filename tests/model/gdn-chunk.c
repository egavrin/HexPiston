/* Exercise chunk boundaries, packed HMX operands, a loaded FP32 state, and the worker split of a decode step.
   Run on the host: clang -std=gnu11 -O2 -Iinclude -Ihx tests/model/gdn-chunk.c -lm. */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "qx_dsp.h"
#include "compact_workers.h"

struct qx_dsp_context {
    unsigned vtcm_bytes;
    unsigned char *vtcm;
    uint64_t tiles;
};

enum { WIDTH=32, TILE=2048 };
static inline unsigned packed(unsigned row,unsigned col) {
    return (row & ~1u)*WIDTH+2*col+(row&1);
}
static float accumulator[WIDTH][WIDTH];
static void gdn_hmx_clear(void) { memset(accumulator,0,sizeof(accumulator)); }
static void hmx_mac(const uint16_t *act,const uint16_t *weight) {
    const __fp16 *a=(const void *)act,*b=(const void *)weight;
    for (unsigned i=0;i<WIDTH;++i) for (unsigned j=0;j<WIDTH;++j)
        for (unsigned k=0;k<WIDTH;++k) accumulator[i][j]+=(float)a[packed(i,k)]*(float)b[packed(k,j)];
}
static void gdn_hmx_store(qx_dsp_context *ctx,unsigned out_tile,unsigned bias_tile,int retain) {
    __fp16 *out=(void *)(ctx->vtcm+out_tile*TILE);
    const __fp16 *bias=(const void *)(ctx->vtcm+bias_tile*TILE);
    for (unsigned i=0;i<WIDTH;++i) for (unsigned j=0;j<WIDTH;++j)
        out[packed(i,j)]=accumulator[i][j]*bias[2*j];
    if (!retain) gdn_hmx_clear();
}

#define QG_ROW_WORKERS 1
#define QG_GDN_CHUNK 1
#define QG_QSA_BATCH 1
#define main slab_graph_fixture_main
#include "slab-graph.c"
#undef main
#include "../../hx/gdn_hmx.inc"

int qx_dsp_gdn_workspace(qx_dsp_context *ctx,int *enabled) {
    *enabled=ctx->vtcm_bytes>=QX_GDN_HMX_WORKSPACE;
    if (!*enabled) return 0;
    uint32_t *bias=(void *)(ctx->vtcm+2*TILE);
    for (unsigned j=0;j<WIDTH;++j) { bias[j]=0x3c00; bias[WIDTH+j]=0; }
    gdn_hmx_init(ctx);
    return 0;
}

static uint32_t random_state=0x9e3779b9u;
static float sample(float scale) {
    random_state=1664525u*random_state+1013904223u;
    return scale*((float)(random_state>>8)*0x1p-23f-1);
}

static double relative_l2(const float *got,const float *want,size_t n) {
    double error=0,norm=0;
    for (size_t i=0;i<n;++i) {
        assert(isfinite(got[i]) && isfinite(want[i]));
        double diff=(double)got[i]-want[i];
        error+=diff*diff;
        norm+=(double)want[i]*want[i];
    }
    return norm ? sqrt(error/norm) : (error ? INFINITY : 0);
}

static void check(unsigned rows,unsigned pos,int zero) {
    static token_row a[129],b[129];
    static delta_cache reference,actual;
    static float w[8192*4+32+32+128];
    static gdn_chunk_scratch scratch;
    static _Alignas(2048) unsigned char memory[QX_GDN_HMX_WORKSPACE];
    qx_dsp_context ctx={sizeof(memory),memory,0};
    int enabled;
    assert(qx_dsp_gdn_workspace(&ctx,&enabled)==0 && enabled);
    memset(&reference,0,sizeof(reference));
    memset(a,0,rows*sizeof(*a));
    for (unsigned j=0;j<rows;++j) {
        for (unsigned c=0;c<12288;++c) a[j].qkv[c]=zero?0:sample(2);
        for (unsigned h=0;h<64;++h) a[j].ba[h]=sample(8);
    }
    for (unsigned i=0;i<8192*4;++i) w[i]=sample(0.7f);
    for (unsigned h=0;h<32;++h) {
        w[8192*4+h]=-ldexpf(1.0f,(int)(h%10)-8);
        w[8192*4+32+h]=sample(0.7f);
        if (pos && !zero) for (unsigned i=0;i<128;++i) for (unsigned d=0;d<128;++d)
            reference.memory[h][i][d]=sample(0.08f);
    }
    for (unsigned i=0;i<128;++i) w[8192*4+64+i]=0.5f+sample(0.25f);
    if (pos && !zero) for (unsigned j=0;j<4;++j) for (unsigned c=0;c<8192;++c)
        reference.conv[j][c]=sample(2);
    memcpy(b,a,rows*sizeof(*a));
    actual=reference;
    double max_row=0,max_state=0;
    unsigned chunks=0;
    for (unsigned start=0;start<rows;) {
        unsigned n=rows-start>=64?64:rows-start;
        for (unsigned j=0;j<n;j+=32)
            gdn_update(NULL,&reference,w,pos+start+j,n-j>32?32:n-j,a+start+j);
        if (n==64) {
            ++chunks;
            gdn_update_chunk(&actual,w,pos+start,b+start,b+start+32,&scratch,&ctx);
        } else {
            for (unsigned j=0;j<n;j+=32)
                gdn_update(NULL,&actual,w,pos+start+j,n-j>32?32:n-j,b+start+j);
        }
        assert(memcmp(reference.conv,actual.conv,sizeof(actual.conv))==0);
        for (unsigned j=0;j<n;++j) {
            double row=relative_l2(b[start+j].core,a[start+j].core,4096);
            max_row=fmax(max_row,row);
        }
        for (unsigned h=0;h<32;++h) {
            double state=relative_l2(actual.memory[h][0],reference.memory[h][0],128*128);
            max_state=fmax(max_state,state);
        }
        start+=n;
    }
    printf("rows=%u pos=%u zero=%d chunks=%u tiles=%llu row=%.9g state=%.9g\n",
           rows,pos,zero,chunks,(unsigned long long)ctx.tiles,max_row,max_state);
    assert(chunks==rows/64 && !!ctx.tiles==!!chunks);
    assert(max_row<1e-4 && max_state<1e-4);
}

static void seed_ple(token_row *rows,unsigned count) {
    for (unsigned j=0;j<count;++j) {
        rows[j].up[0]=1;
        rows[j].value[0]=0.0002f*(rows[j].token+1);
    }
}

static void check_schedule(unsigned rows,unsigned vtcm,unsigned expect_hmx,unsigned fail_panel,int fail_suffix) {
    enum { GDN_KEY=256, ROUTER_KEY=512, PLE_KEY=768, NORM_KEY=1024, LAYER=1, BASE=13 };
    enum { GDN_PC=3, INJECT_PC, NORM_PC, MIX_PC, ROUTER_PC };
    graph *g=calloc(1,sizeof(*g)),*reference=calloc(1,sizeof(*reference));
    void *state=g;
    g->limit=QG_CONTEXT; g->last=39; g->epoch=7; g->pos=BASE; g->indexed[LAYER]=BASE;
    g->previous[0]=19;g->previous[1]=18;
    static _Alignas(2048) unsigned char memory[QX_GDN_HMX_WORKSPACE];
    qx_dsp_context ctx={vtcm,memory,0};
    const qg_instruction plan[]={
        {.op=QG_PLE_ROWS},
        {.op=QG_COMPACT_PARAM,.p={.id=2,.start=PLE_KEY,.src=QG_PLE,.layer=LAYER}},
        {.op=QG_HC_DOWN},
        {.op=QG_COMPACT_PARAM,.p={.start=GDN_KEY,.src=QG_GDN,.layer=LAYER}},
        {.op=QG_INJECT},
        {.op=QG_COMPACT_PARAM,.p={.start=NORM_KEY,.src=QG_HC_NORM,.layer=LAYER}},
        {.op=QG_HC_MIX},
        {.op=QG_COMPACT_PARAM,.p={.id=1,.start=ROUTER_KEY,.src=QG_ROUTER,.layer=LAYER}}
    };
    g->plan_count=sizeof(plan)/sizeof(*plan);
    g->plan=malloc(sizeof(plan));
    memcpy(g->plan,plan,sizeof(plan));
    unsigned gd_bytes=(8192*4+32+32+128)*sizeof(float);
    unsigned rt_bytes=(QG_EXPERTS+1)*QG_H*sizeof(float);
    g->bank[1]=(compact_bank){.spec={.key=ROUTER_KEY,.kind=QG_BANK_PARAM,.type={QG_ROUTER},
                                       .rows=QG_ROUTER_VALUES,.cols=QG_ROUTER_VALUES},
                              .data=calloc(1,rt_bytes),.bytes=rt_bytes};
    float *ple_weights=calloc(7*QG_X,sizeof(float));
    g->bank[2]=(compact_bank){.spec={.key=PLE_KEY,.kind=QG_BANK_PARAM,.type={QG_PLE}},
                              .data=(uint8_t *)ple_weights,.bytes=7*QG_X*sizeof(float)};
    ple_weights[0]=ple_weights[QG_X]=ple_weights[2*QG_X]=1;
    ple_weights[3*QG_X]=0.25f; ple_weights[3*QG_X+3]=0.5f;
    uint64_t allocated;
    assert(slab_open(g,&(qg_request){.rows=rows,.start=BASE},&allocated)==0);
    prefill_slab *slab=g->slab;
    for (unsigned j=0;j<rows;++j) slab_at(slab,j)->token=20+j;
    slab->layer=LAYER; slab->stage=SLAB_PANELS;
    assert(prepare_rows(reference,QG_CHUNK)==0);
    memcpy(reference->previous,g->previous,sizeof(g->previous));
    start_plan(g,QG_SLAB_START);
    struct {
        qg_request request;
        uint64_t generation;
        uint8_t ple[QG_CHUNK*16*136];
    } packet={.request={.layer=7,.start=BASE,.rows=rows,.dst=LAYER}};
    qg_slab_reply reply={.layer=LAYER};
    assert(slab_wait(g,QG_YIELD,0,&reply)==0);
    unsigned cursor=0,pc=0,waits=0,misses=0,suffix_misses=0,ple_reads=0,prior_ticket=0,prior_ple_ticket=0;
    float expected_hyper[513];
    assert(rows<=513);
    const unsigned first_span=rows>=512?512:rows/64*64;
    while (slab->stage!=SLAB_GROUPED) {
        assert(++waits<200 && reply.layer==LAYER);
        assert(reply.cursor>cursor || (reply.cursor==cursor && reply.step.pc>=pc));
        cursor=reply.cursor; pc=reply.step.pc;
        unsigned ple_bytes=0;
        if (reply.step.kind==QG_NEED_BANK) {
            if (pc==GDN_PC) {
                assert(++misses==1 && !g->delta[LAYER] && g->indexed[LAYER]==BASE);
                assert(reply.step.value[0]==GDN_KEY);
                g->bank[0]=(compact_bank){.spec={.key=GDN_KEY,.kind=QG_BANK_PARAM,.type={QG_GDN}},
                                          .data=calloc(1,gd_bytes),.bytes=gd_bytes};
            } else {
                assert(++suffix_misses==1 && pc==NORM_PC && reply.step.value[0]==NORM_KEY);
                assert(g->pos==BASE && !slab->panels);
                if (rows>=GDN_TOKENS) {
                    assert(slab->phase==SLAB_SUFFIX && g->indexed[LAYER]==BASE+first_span);
                    assert(slab->group_panels==first_span/QG_CHUNK);
                    for (unsigned i=1;i<slab->group_panels;++i)
                        assert(slab->extra_rows[(i-1)*QG_CHUNK].hyper[0]==expected_hyper[i*QG_CHUNK]);
                    assert(g->rows[0].hyper[0]==expected_hyper[0]);
                    assert(slab->extra_rows[0].hyper[0]==expected_hyper[QG_CHUNK]);
                }
                g->bank[3]=(compact_bank){.spec={.key=NORM_KEY,.kind=QG_BANK_PARAM,.type={QG_HC_NORM}},
                                          .data=calloc(QG_X,sizeof(float)),
                                          .bytes=(QG_X-fail_suffix)*sizeof(float)};
            }
        } else if (reply.step.kind==QG_NEED_PLE) {
            assert(pc==0 && reply.step.count==g->count*16);
            unsigned offset=QG_CHUNK*ple_reads++;
            unsigned first=offset/512*512,full=(rows-first)/64*64;
            unsigned expected_cursor=offset-first<full?first:offset;
            assert(cursor==expected_cursor);
            ple_bytes=reply.step.count*136;
            reference->pos=BASE+offset; reference->count=g->count;
            slab_load_rows(slab,offset,reference->count,reference->rows);
            uint32_t ids[QG_CHUNK*16];
            ple_rows(reference,ids);
            assert(memcmp(reply.ple_ids,ids,g->count*16*sizeof(uint32_t))==0);
            seed_ple(reference->rows,reference->count);
            assert(ple(reference,ple_weights)==0);
            for (unsigned j=0;j<reference->count;++j) {
                expected_hyper[offset+j]=reference->rows[j].hyper[0];
                advance_previous(reference->previous,reference->rows[j].token);
            }
            token_row *active=cursor==offset?g->rows:slab->extra_rows+offset-cursor-QG_CHUNK;
            assert(active && active[0].token==20+offset);
            seed_ple(active,g->count);
            if (prior_ticket) {
                packet.request.id=cursor!=offset?prior_ple_ticket:prior_ticket;
                packet.request.src=QG_NEED_PLE;
                packet.request.cols=cursor;
                packet.request.flag=pc;
                qg_slab_reply unused;
                assert(qx_dsp_graph_command(&ctx,&state,QG_SLAB_RESUME,&packet,
                           sizeof(packet.request)+sizeof(packet.generation)+ple_bytes,&unused,sizeof(unused))==-1);
                assert(!g->poisoned && g->wait.ticket==reply.step.ticket && g->indexed[LAYER]==BASE+cursor);
            }
            prior_ple_ticket=reply.step.ticket;
            if (fail_panel==ple_reads) {
                active[0].mixed[0]=1; active[0].mixed[128]=2;
                fail_decode=2;
            }
        } else {
            assert(reply.step.kind==QG_YIELD);
            if (pc==INJECT_PC) {
                for (unsigned j=0;j<g->count;++j) {
                    slab_rows(g)[j].result[0]=1;
                    expected_hyper[cursor+j]+=1;
                }
                if (slab->phase==SLAB_SUFFIX) {
                    assert(g->indexed[LAYER]==BASE+cursor+slab->group_panels*QG_CHUNK);
                    for (unsigned i=1;i<slab->group_panels;++i) for (unsigned j=0;j<QG_CHUNK;++j) {
                        slab->extra_rows[(i-1)*QG_CHUNK+j].result[0]=1+i;
                        expected_hyper[cursor+i*QG_CHUNK+j]+=1+i;
                    }
                }
            }
        }
        if (slab->phase==SLAB_PREFIX) {
            assert(g->indexed[LAYER]==BASE+cursor && g->pos==BASE+cursor && g->count==QG_CHUNK);
            assert(g->rows[0].token==20+cursor && slab->extra_rows[0].token==20+cursor+QG_CHUNK);
        }
        if (slab->phase==SLAB_ROUTING && slab->panel) {
            assert(pc==ROUTER_PC+(slab->stage==SLAB_ROUTED));
            assert(g->indexed[LAYER]==BASE+cursor+(slab->group_panels-slab->panel)*QG_CHUNK);
            assert(g->previous[0]==19+cursor);
        }
        prior_ticket=reply.step.ticket;
        packet.request.id=reply.step.ticket;
        packet.request.src=reply.step.kind;
        packet.request.cols=cursor;
        packet.request.flag=pc;
        size_t bytes=sizeof(packet.request)+sizeof(packet.generation)+ple_bytes;
        int rc=qx_dsp_graph_command(&ctx,&state,QG_SLAB_RESUME,&packet,bytes,&reply,sizeof(reply));
        if (fail_suffix && pc==NORM_PC && packet.request.src==QG_NEED_BANK) {
            assert(rc==-1 && g->poisoned && !slab->panels && g->pos==BASE && g->pc==NORM_PC);
            assert(g->indexed[LAYER]==BASE+first_span && slab->cursor==0);
            assert(qx_dsp_graph_command(&ctx,&state,QG_SLAB_RESUME,&packet,bytes,&reply,sizeof(reply))==-1);
            break;
        }
        if (fail_panel && fail_panel==ple_reads) {
            token_row *active=fail_panel==1?g->rows:slab->extra_rows+(fail_panel-2)*QG_CHUNK;
            assert(rc==-7 && g->poisoned && !g->delta[LAYER] && !g->ple_history && !ctx.tiles);
            assert(g->indexed[LAYER]==BASE && g->pos==BASE && active[0].mixed[0]==0 && active[0].mixed[128]==2);
            assert(qx_dsp_graph_command(&ctx,&state,QG_SLAB_RESUME,&packet,bytes,&reply,sizeof(reply))==-1);
            break;
        }
        assert(rc==0);
    }
    if (!fail_panel && !fail_suffix) {
        /* Two Gram products per shared Q/K pair save 16 * (2 * 4 * 13)
           tiles per chunk. Each value head keeps its separate state. */
        assert(slab->gdn_hmx_chunks==expect_hmx && ctx.tiles==13696ull*expect_hmx);
        assert(g->indexed[LAYER]==BASE+rows && slab->panels==(rows+QG_CHUNK-1)/QG_CHUNK && ple_reads==slab->panels);
        assert(memcmp(reference->ple_history,g->ple_history,9*sizeof(*g->ple_history))==0);
        for (unsigned j=0;j<rows;++j) {
            assert(slab_at(slab,j)->hyper[0]==expected_hyper[j]);
            assert(slab_at(slab,j)->inject[0]==1);
            assert(slab_at(slab,j)->route[0]==1.0f/QG_TOP);
        }
    }
    assert(qx_dsp_graph_close(state)==0 && qx_dsp_graph_close(reference)==0);
    printf("slab=%u vtcm=%u chunks=%u waits=%u bank_misses=%u suffix_misses=%u ple_reads=%u failed_panel=%u failed_suffix=%d\n",
           rows,vtcm,expect_hmx,waits,misses,suffix_misses,ple_reads,fail_panel,fail_suffix);
}

enum { QSA_LAYER=3, QSA_KEY=256, QSA_ROUTER_KEY=512, QSA_PC=1, QSA_SUFFIX_PC, QSA_ROUTER_PC };

/* Force out-of-order query preparation and exercise the last scratch slot. */
static unsigned parallel_panels,row_jobs;
void qx_workers_run(qx_dsp_context *ctx,qx_worker_job job,void *arg) {
    assert(ctx);
    if (job==qsa_prepare_queries) ++parallel_panels;
    else ++row_jobs;
    for (unsigned i=QX_WORKER_MAX;i;--i) job(arg,i-1,QX_WORKER_MAX);
}
/* Projection sizes, retry when a smaller grant is available, and no
   partial scatter after a failing second batch. The fake backend checks
   the first and last packed element of every row. */
static void check_grouped_projection(void) {
    graph *g=calloc(1,sizeof(*g));
    assert(g && !prepare_rows(g,QG_CHUNK));
    g->limit=QG_CONTEXT;g->last=39;
    uint64_t bytes=0;
    assert(!slab_open(g,&(qg_request){.rows=512},&bytes));
    prefill_slab *s=g->slab;
    assert(s->extra_rows && s->group_capacity==16);
    g->running=QG_SLAB_START; g->count=QG_CHUNK;
    qg_request q={.src=MIXED,.dst=QKV,.rows=64,.cols=QG_H,.start=32};
    const uint8_t raw=1;
    unsigned type=QX_TYPE_Q3_K_TILED;
    for (unsigned panels=2;panels<=16;panels+=2) for (unsigned mode=0;mode<5;++mode) {
        s->phase=mode%2?SLAB_PREFIX:SLAB_SUFFIX;
        s->group_panels=panels; s->group_done=0;
        for (unsigned p=0;p<panels;++p) {
            token_row *a=p?s->extra_rows+(p-1)*QG_CHUNK:g->rows;
            memset(a,0,QG_CHUNK*sizeof(*a));
            for (unsigned j=0;j<QG_CHUNK;++j) {
                a[j].mixed[0]=1+j+QG_CHUNK*p;
                a[j].mixed[QG_H-1]=2+j+QG_CHUNK*p;
                for (unsigned i=31;i<=96;++i) a[j].qkv[i]=-17;
            }
        }
        group_next=group_calls=0;
        group_limit=(unsigned[]){256,128,64,0,64}[mode];
        group_failure=mode==4 && panels>2 ? 2:0;
        int rc=matrix(NULL,g,&q,&raw,(size_t)q.rows*qx_dsp_row_bytes(type,QG_H),type,NULL,0,NULL);
        assert(rc==(!group_limit?-7:group_failure?-13:0));
        assert(s->group_done==!rc);
        if (!rc) {
            assert(group_next==QG_CHUNK*panels);
            if (group_limit==256) assert(group_calls==(panels+7)/8);
            if (group_limit==64) assert(group_calls==panels/2);
        }
        for (unsigned p=0;p<panels;++p) {
            token_row *a=p?s->extra_rows+(p-1)*QG_CHUNK:g->rows;
            for (unsigned j=0;j<QG_CHUNK;++j) {
                assert(a[j].qkv[31]==-17 && a[j].qkv[96]==-17);
                for (unsigned i=0;i<64;++i)
                    assert(a[j].qkv[32+i]==(rc?-17.f:(float)(1000*(j+QG_CHUNK*p)+i)));
            }
        }
    }
    group_limit=group_failure=0;
    assert(!qx_dsp_graph_close(g));
    puts("PASS dense groups of 2 to 16 panels, reduced grant, zero grant and second batch failure");
}

static void check_index_projection(void) {
    /* The fixture projection returns -7 on use. The first indexed query
       needs 513 complete groups. No later row may consume an omitted key. */
    graph *g=calloc(1,sizeof(*g));
    assert(g);
    g->limit=QG_CONTEXT; g->count=1; g->pos=2050;
    assert(prepare_rows(g,QG_CHUNK)==0);
    memset(g->rows,0,QG_CHUNK*sizeof(*g->rows));
    qg_request q={.src=MIXED,.dst=INDEX_Q,.rows=512,.cols=QG_H};
    uint8_t raw=0;
    size_t bytes=q.rows*qx_dsp_row_bytes(8,QG_H);
    g->running=QG_DECODE_START;
    assert(matrix(NULL,g,&q,&raw,bytes,8,NULL,0,NULL)==0);
    assert(matrix(NULL,g,&q,&raw,bytes-1,8,NULL,0,NULL)==-1);
    q.dst=KEY;
    assert(matrix(NULL,g,&q,&raw,bytes,8,NULL,0,NULL)==-7);
    q.dst=INDEX_Q;
    ++g->pos;
    assert(matrix(NULL,g,&q,&raw,bytes,8,NULL,0,NULL)==-7);
    g->slab=calloc(1,sizeof(*g->slab)); assert(g->slab);
    g->running=QG_SLAB_START; g->count=QG_CHUNK; g->pos=1987;
    g->slab->phase=SLAB_PREFIX;
    for (unsigned panels=2;panels<=16;panels+=2) {
        g->slab->group_panels=panels;
        g->slab->base=g->pos=2051-panels*QG_CHUNK;
        assert(matrix(NULL,g,&q,&raw,bytes,8,NULL,0,NULL)==0);
        ++g->slab->base; ++g->pos;
        assert(matrix(NULL,g,&q,&raw,bytes,8,NULL,0,NULL)==-7);
    }
    g->running=0;
    assert(qx_dsp_graph_close(g)==0);
    puts("PASS INDEX_Q skipped only before group 513, including groups of 2 to 16 panels");
}

static void seed_qsa_rows(token_row *rows,unsigned count) {
    for (unsigned j=0;j<count;++j) {
        token_row *r=rows+j;
        float value=(float)r->token*0.003f;
        for (unsigned h=0;h<16;++h) {
            r->qkv[h*512]=value;
            r->qkv[h*512+1]=0.1f*(h+1);
            r->qkv[h*512+256]=value;
        }
        for (unsigned h=0;h<2;++h) {
            r->key[h*256]=value;
            r->key[h*256+1]=0.25f;
            r->value[h*256]=(h+1)*value;
        }
        for (unsigned h=0;h<4;++h) r->iq[h*128]=value;
        r->ik[0]=value;
        r->ik[1]=0.5f;
    }
}

/* The batch prepared all rows, but HMX declined (possibly after writing
   its first KV head). Recompute from prepared queries, without appending KV
   twice, normalizing twice or losing the mask at the 512-group boundary. */
static unsigned declined,wide_calls,accepted_panels;
static int accept_wide,small_scratch;
int qx_dsp_qsa_prefill(qx_dsp_context *ctx,const uint16_t *kv,const qx_qsa_row *row,unsigned count) {
    assert(ctx && kv && count>=4 && count<=512);
    assert(count<=QG_CHUNK || !(count%64));
    if (count>QG_CHUNK) ++wide_calls;
    for (unsigned j=0;j<count;++j) {
        assert(row[j].pos==row[0].pos+j);
        unsigned n=0,full=(row[j].pos+1)/4;
        for (unsigned i=0;i<full;++i) n+=row[j].keep[i];
        assert(n==(full>512?512:full));
        memset(row[j].out,0xff,4096*sizeof(float));
    }
    if (count>QG_CHUNK && accept_wide) {
        float *scores=malloc(16*QG_CONTEXT*sizeof(float)); assert(scores);
        attention_cache c={.kv=(uint16_t *)kv};
        for (unsigned j=0;j<count;++j) {
            token_row *r=(token_row *)((char *)row[j].q - offsetof(token_row,qkv));
            assert(row[j].out==r->core);
            qsa_query query={.row=r,.pos=row[j].pos,.keep=(uint8_t *)row[j].keep,.scores=scores};
            qsa_reduce(NULL,&c,&query,1,NULL);
        }
        free(scores);
        accepted_panels+=count/QG_CHUNK;
        return 1;
    }
    if (count<=QG_CHUNK) ++declined;
    return 0;
}

static graph *qsa_schedule(unsigned base,unsigned rows,int single,float *core) {
    graph *g=calloc(1,sizeof(*g));
    assert(g);
    g->limit=QG_CONTEXT; g->last=39; g->epoch=7; g->pos=base; g->indexed[QSA_LAYER]=base;
    g->previous[0]=base-1; g->previous[1]=base-2;
    assert(prepare_cache(g,QSA_LAYER)==0);
    attention_cache *cache=g->attn+QSA_LAYER;
    for (unsigned pos=0;pos<base;++pos) for (unsigned h=0;h<2;++h) {
        cache->kv[pos*1024+h*256]=qx_half_bits((float)(pos%73)*0.01f);
        cache->kv[pos*1024+512+h*256]=qx_half_bits((float)(pos%31)*0.03f);
    }
    for (unsigned i=0;i<base/4;++i) cache->index[i*128]=(float)(i%97)*0.01f;
    cache->tail[0]=0.125f; cache->tail[1]=0.25f;
    const qg_instruction plan[]={
        {.op=QG_HC_DOWN},
        {.op=QG_COMPACT_PARAM,.p={.start=QSA_KEY,.src=QG_QSA,.layer=QSA_LAYER}},
        {.op=QG_HC_MIX},
        {.op=QG_COMPACT_PARAM,.p={.start=QSA_ROUTER_KEY,.src=QG_ROUTER,.layer=QSA_LAYER}}
    };
    g->plan_count=sizeof(plan)/sizeof(*plan);
    g->plan=malloc(sizeof(plan)); assert(g->plan);
    memcpy(g->plan,plan,sizeof(plan));
    unsigned router_bytes=(QG_EXPERTS+1)*QG_H*sizeof(float);
    g->bank[1]=(compact_bank){.spec={.key=QSA_ROUTER_KEY,.kind=QG_BANK_PARAM,.type={QG_ROUTER},
                                       .rows=QG_ROUTER_VALUES,.cols=QG_ROUTER_VALUES},
                              .data=calloc(1,router_bytes),.bytes=router_bytes};
    uint64_t allocated;
    assert(slab_open(g,&(qg_request){.rows=rows,.start=base},&allocated)==0);
    prefill_slab *s=g->slab;
    if (small_scratch) { free(s->wide); s->wide=NULL; s->wide_bytes=0; }
    if (single) {
        free(s->extra_rows);
        s->extra_rows=NULL;
    }
    for (unsigned j=0;j<rows;++j) slab_at(s,j)->token=100+j;
    s->layer=QSA_LAYER; s->stage=SLAB_PANELS;
    start_plan(g,QG_SLAB_START);
    qg_slab_reply reply;
    assert(slab_wait(g,QG_YIELD,0,&reply)==0);
    qx_dsp_context ctx={0};
    void *state=g;
    unsigned waits=0,misses=0,paired=0,computed=0;
    while (s->stage!=SLAB_GROUPED) {
        const unsigned cursor=s->cursor,pc=reply.step.pc;
        assert(++waits<140);
        if (reply.step.kind==QG_NEED_BANK) {
            assert(++misses==1 && pc==QSA_PC && reply.step.value[0]==QSA_KEY);
            assert(g->indexed[QSA_LAYER]==base && cache->tail[0]==0.125f);
            float *weights=malloc(768*sizeof(*weights)); assert(weights);
            for (unsigned i=0;i<768;++i) weights[i]=1;
            g->bank[0]=(compact_bank){.spec={.key=QSA_KEY,.kind=QG_BANK_PARAM,.type={QG_QSA}},
                                      .data=(uint8_t *)weights,.bytes=768*sizeof(*weights)};
        } else {
            assert(reply.step.kind==QG_YIELD);
            if (pc==QSA_PC) {
                assert(g->indexed[QSA_LAYER]==base+cursor);
                assert((s->phase==SLAB_PREFIX)==(!single && rows-cursor>=2*QG_CHUNK));
                seed_qsa_rows(g->rows,g->count);
                if (s->phase==SLAB_PREFIX) {
                    unsigned count=rows-cursor<512?(rows-cursor)/64*2:16;
                    assert(s->group_panels==count);
                    for (unsigned i=1;i<count;++i) seed_qsa_rows(s->extra_rows+(i-1)*QG_CHUNK,g->count);
                }
            }
            if (pc==QSA_SUFFIX_PC) {
                unsigned panels=s->phase==SLAB_SUFFIX?s->group_panels:1;
                paired+=panels/2;
                assert(g->indexed[QSA_LAYER]==base+cursor+panels*g->count);
                assert(g->pos==base+cursor && g->previous[0]==(cursor?99+cursor:base-1));
                assert(g->previous[1]==(cursor?98+cursor:base-2));
                for (unsigned p=0;p<panels;++p) {
                    token_row *panel=p?s->extra_rows+(p-1)*QG_CHUNK:g->rows;
                    for (unsigned j=0;j<g->count;++j)
                        memcpy(core+(cursor+p*g->count+j)*4096,panel[j].core,sizeof(panel[j].core));
                }
                computed+=panels*g->count;
            }
            if (s->phase==SLAB_ROUTING) assert(pc==QSA_ROUTER_PC+(s->stage==SLAB_ROUTED));
        }
        resume_packet packet={.request={.layer=7,.start=base,.rows=rows,.src=reply.step.kind,
                                        .dst=QSA_LAYER,.cols=cursor,.id=reply.step.ticket,.flag=pc}};
        assert(qx_dsp_graph_command(single?NULL:&ctx,&state,QG_SLAB_RESUME,&packet,
                   sizeof(packet.request)+sizeof(packet.generation),&reply,sizeof(reply))==0);
    }
    assert(misses==1 && computed==rows && paired==(single?0:rows/(2*QG_CHUNK)));
    assert(g->indexed[QSA_LAYER]==base+rows && s->panels==(rows+QG_CHUNK-1)/QG_CHUNK);
    return g;
}

static void check_qsa_schedule(unsigned base,unsigned rows) {
    size_t bytes=(size_t)rows*4096*sizeof(float);
    float *a=malloc(bytes),*b=malloc(bytes); assert(a && b);
    declined=wide_calls=accepted_panels=parallel_panels=0;
    accept_wide=rows==193 || rows==257 || rows==513;
    small_scratch=rows==64;
    graph *paired=qsa_schedule(base,rows,0,a),*single=qsa_schedule(base,rows,1,b);
    unsigned expected=small_scratch?0:rows/512+(rows%512>=64);
    assert(wide_calls==expected);
    assert(accepted_panels==(accept_wide?rows/64*2:0));
    assert(declined+accepted_panels==rows/QG_CHUNK+(rows%QG_CHUNK>=4));
    assert(parallel_panels==declined+accepted_panels);
    const attention_cache *p=paired->attn+QSA_LAYER,*s=single->attn+QSA_LAYER;
    assert(!memcmp(a,b,bytes) && !memcmp(p->tail,s->tail,sizeof(p->tail)));
    assert(!memcmp(p->kv,s->kv,(base+rows)*1024*sizeof(*p->kv)));
    assert(!memcmp(p->index,s->index,(base+rows)/4*128*sizeof(*p->index)));
    assert(!memcmp(paired->slab->counts,single->slab->counts,sizeof(paired->slab->counts)));
    assert(qx_dsp_graph_close(paired)==0 && qx_dsp_graph_close(single)==0);
    free(a); free(b);
    printf("qsa base=%u rows=%u paired and single CORE, KV, index, tail, and route counts match\n",base,rows);
}

/* The single-thread decode step before the worker split: conv and norm for all rows, then each head in causal order. */
static void serial_update(delta_cache *cache,const float *w,unsigned pos,unsigned count,token_row *rows) {
    const float *a=w+8192*4,*dt=a+32,*norm=dt+32;
    for (unsigned j=0;j<count;++j) {
        token_row *r=rows+j;
        unsigned p=(pos+j)%4;
        for (unsigned c=0;c<8192;++c) {
            float current=r->qkv[c];
            r->qkv[c]=qx_silu(w[c*4]*cache->conv[(p+1)%4][c]+w[c*4+1]*cache->conv[(p+2)%4][c]+
                              w[c*4+2]*cache->conv[(p+3)%4][c]+w[c*4+3]*current);
            cache->conv[p][c]=current;
        }
        for (unsigned h=0;h<16;++h) {
            float *q=r->qkv+h*128,*k=q+2048;
            float qs=1.0f/sqrtf((dot(q,q,128)+1e-6f)*128),ks=1.0f/sqrtf(dot(k,k,128)+1e-6f);
            for (unsigned d=0;d<128;++d) { q[d]*=qs; k[d]*=ks; }
        }
    }
    for (unsigned h=0;h<32;++h) for (unsigned j=0;j<count;++j) {
        token_row *r=rows+j;
        float *q=r->qkv+(h%16)*128,*k=q+2048,*v=r->qkv+4096+h*128,*z=v+4096,*out=r->core+h*128;
        float beta=qx_sigmoid(r->ba[h]),decay=gdn_decay(a[h],r->ba[32+h]+dt[h]);
        float delta[128]={0};
        for (unsigned i=0;i<128;++i) for (unsigned d=0;d<128;++d) {
            float *s=&cache->memory[h][i][d]; *s*=decay; delta[d]+=k[i]*(*s);
        }
        for (unsigned d=0;d<128;++d) { delta[d]=(v[d]-delta[d])*beta; out[d]=0; }
        for (unsigned i=0;i<128;++i) for (unsigned d=0;d<128;++d) {
            float *s=&cache->memory[h][i][d]; *s+=k[i]*delta[d]; out[d]+=q[i]*(*s);
        }
        gdn_gate(out,norm,z);
    }
}

/* Each worker count, with the workers run in reverse order, must give the serial bits for the state, ring, and rows. */
static void check_workers(unsigned rows,unsigned pos) {
    static token_row input[5],want[5],got[5];
    static delta_cache initial,reference,actual;
    static float w[8192*4+32+32+128];
    assert(rows<=5);
    for (unsigned j=0;j<rows;++j) {
        for (unsigned c=0;c<12288;++c) input[j].qkv[c]=sample(2);
        for (unsigned h=0;h<64;++h) input[j].ba[h]=sample(8);
    }
    for (unsigned i=0;i<8192*4;++i) w[i]=sample(0.7f);
    for (unsigned h=0;h<32;++h) {
        w[8192*4+h]=-ldexpf(1.0f,(int)(h%10)-8);
        w[8192*4+32+h]=sample(0.7f);
        for (unsigned i=0;i<128;++i) for (unsigned d=0;d<128;++d) initial.memory[h][i][d]=sample(0.08f);
    }
    for (unsigned i=0;i<128;++i) w[8192*4+64+i]=0.5f+sample(0.25f);
    for (unsigned j=0;j<4;++j) for (unsigned c=0;c<8192;++c) initial.conv[j][c]=sample(2);
    reference=initial;
    memcpy(want,input,rows*sizeof(*input));
    serial_update(&reference,w,pos,rows,want);
    static const unsigned counts[]={1,3,8,16};
    for (unsigned c=0;c<sizeof(counts)/sizeof(*counts);++c) {
        actual=initial;
        memcpy(got,input,rows*sizeof(*input));
        gdn_job job={&actual,w,pos,rows,got};
        for (unsigned i=counts[c];i>0;--i) gdn_update_job(&job,i-1,counts[c]);
        assert(!memcmp(&actual,&reference,sizeof(actual)));
        assert(!memcmp(got,want,rows*sizeof(*got)));
    }
    actual=initial;
    memcpy(got,input,rows*sizeof(*input));
    gdn_update(NULL,&actual,w,pos,rows,got);
    assert(!memcmp(&actual,&reference,sizeof(actual)) && !memcmp(got,want,rows*sizeof(*got)));
    printf("workers rows=%u pos=%u counts=1,3,8,16 state, ring, and rows match the serial step\n",rows,pos);
}

int main(void) {
    check_workers(1,0);
    check_workers(5,13);
    check(63,0,0);
    check(64,0,0);
    check(65,13,0);
    check(129,13,0);
    check(64,13,1);
    check_schedule(63,QX_GDN_HMX_WORKSPACE,0,0,0);
    check_schedule(64,QX_GDN_HMX_WORKSPACE,1,0,0);
    check_schedule(65,8192,0,0,0);
    check_schedule(129,QX_GDN_HMX_WORKSPACE,2,0,0);
    check_schedule(193,8192,0,0,0);
    check_schedule(257,QX_GDN_HMX_WORKSPACE,4,0,0);
    check_schedule(257,QX_GDN_HMX_WORKSPACE,0,8,0);
    check_schedule(257,QX_GDN_HMX_WORKSPACE,0,0,1);
    check_schedule(513,8192,0,0,0);
    check_schedule(513,QX_GDN_HMX_WORKSPACE,8,0,0);
    check_schedule(64,QX_GDN_HMX_WORKSPACE,0,1,0);
    check_schedule(64,QX_GDN_HMX_WORKSPACE,0,2,0);
    check_schedule(64,QX_GDN_HMX_WORKSPACE,1,0,1);
    check_grouped_projection();
    check_index_projection();
    check_qsa_schedule(2019,66);
    check_qsa_schedule(1921,129);
    check_qsa_schedule(5,193);
    check_qsa_schedule(3,257);
    check_qsa_schedule(3,513);
    check_qsa_schedule(3,64);
    check_qsa_schedule(3,34);
    check_qsa_schedule(3,7);
    assert(row_jobs>100);
    printf("PASS %u row jobs under reverse worker scheduling and serial graph comparisons\n",row_jobs);
}
