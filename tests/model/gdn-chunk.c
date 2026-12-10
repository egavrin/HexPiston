/* Exercise chunk boundaries, packed HMX operands, and a loaded FP32 state. */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "qx_dsp.h"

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

#define QG_GDN_CHUNK 1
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
            gdn_update(&reference,w,pos+start+j,n-j>32?32:n-j,a+start+j);
        if (n==64) {
            ++chunks;
            gdn_update_chunk(&actual,w,pos+start,b+start,b+start+32,&scratch,&ctx);
        } else {
            for (unsigned j=0;j<n;j+=32)
                gdn_update(&actual,w,pos+start+j,n-j>32?32:n-j,b+start+j);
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

static void check_schedule(unsigned rows,unsigned vtcm,unsigned expect_hmx,unsigned fail_panel) {
    enum { GDN_KEY=256, ROUTER_KEY=512, PLE_KEY=768, LAYER=1, BASE=13 };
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
        {.op=QG_HC_MIX},
        {.op=QG_COMPACT_PARAM,.p={.id=1,.start=ROUTER_KEY,.src=QG_ROUTER,.layer=LAYER}}
    };
    g->plan_count=sizeof(plan)/sizeof(*plan);
    g->plan=malloc(sizeof(plan));
    memcpy(g->plan,plan,sizeof(plan));
    unsigned gd_bytes=(8192*4+32+32+128)*sizeof(float);
    unsigned rt_bytes=(QG_EXPERTS+1)*QG_H*sizeof(float);
    g->bank[1]=(compact_bank){.spec={.key=ROUTER_KEY,.kind=QG_BANK_PARAM,.type={QG_ROUTER}},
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
    unsigned cursor=0,pc=0,waits=0,misses=0,ple_reads=0,prior_ticket=0,prior_ple_ticket=0;
    float expected_hyper[129];
    while (slab->stage!=SLAB_GROUPED) {
        assert(++waits<100 && reply.layer==LAYER);
        assert(reply.cursor>cursor || (reply.cursor==cursor && reply.step.pc>=pc));
        cursor=reply.cursor; pc=reply.step.pc;
        unsigned ple_bytes=0;
        if (reply.step.kind==QG_NEED_BANK) {
            assert(++misses==1 && pc==3 && !g->delta[LAYER] && g->indexed[LAYER]==BASE);
            assert(reply.step.value[0]==GDN_KEY);
            g->bank[0]=(compact_bank){.spec={.key=GDN_KEY,.kind=QG_BANK_PARAM,.type={QG_GDN}},
                                      .data=calloc(1,gd_bytes),.bytes=gd_bytes};
        } else if (reply.step.kind==QG_NEED_PLE) {
            assert(pc==0 && reply.step.count==g->count*16);
            unsigned offset=QG_CHUNK*ple_reads++;
            unsigned expected_cursor=slab->pair==SLAB_PAIR_PREFIX?(offset/GDN_TOKENS)*GDN_TOKENS:offset;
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
            token_row *active=cursor==offset?g->rows:slab->pair_rows;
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
        } else assert(reply.step.kind==QG_YIELD);
        if (slab->pair==SLAB_PAIR_PREFIX) {
            assert(g->indexed[LAYER]==BASE+cursor && g->pos==BASE+cursor && g->count==QG_CHUNK);
            assert(g->rows[0].token==20+cursor && slab->pair_rows[0].token==20+cursor+QG_CHUNK);
        }
        if (slab->pair==SLAB_PAIR_SECOND)
            assert(g->indexed[LAYER]==BASE+cursor+QG_CHUNK && g->previous[0]==19+cursor);
        prior_ticket=reply.step.ticket;
        packet.request.id=reply.step.ticket;
        packet.request.src=reply.step.kind;
        packet.request.cols=cursor;
        packet.request.flag=pc;
        size_t bytes=sizeof(packet.request)+sizeof(packet.generation)+ple_bytes;
        int rc=qx_dsp_graph_command(&ctx,&state,QG_SLAB_RESUME,&packet,bytes,&reply,sizeof(reply));
        if (fail_panel && fail_panel==ple_reads) {
            token_row *active=fail_panel==1?g->rows:slab->pair_rows;
            assert(rc==-7 && g->poisoned && !g->delta[LAYER] && !g->ple_history && !ctx.tiles);
            assert(g->indexed[LAYER]==BASE && g->pos==BASE && active[0].mixed[0]==0 && active[0].mixed[128]==2);
            assert(qx_dsp_graph_command(&ctx,&state,QG_SLAB_RESUME,&packet,bytes,&reply,sizeof(reply))==-1);
            break;
        }
        assert(rc==0);
    }
    if (!fail_panel) {
        assert(slab->gdn_hmx_chunks==expect_hmx && ctx.tiles==15360ull*expect_hmx);
        assert(g->indexed[LAYER]==BASE+rows && slab->panels==(rows+QG_CHUNK-1)/QG_CHUNK && ple_reads==slab->panels);
        assert(memcmp(reference->ple_history,g->ple_history,9*sizeof(*g->ple_history))==0);
        for (unsigned j=0;j<rows;++j) {
            assert(slab_at(slab,j)->hyper[0]==expected_hyper[j]);
            assert(slab_at(slab,j)->inject[0]==1);
            assert(slab_at(slab,j)->route[0]==1.0f/QG_TOP);
        }
    }
    assert(qx_dsp_graph_close(state)==0 && qx_dsp_graph_close(reference)==0);
    printf("slab=%u vtcm=%u chunks=%u waits=%u bank_misses=%u ple_reads=%u failed_panel=%u\n",
           rows,vtcm,expect_hmx,waits,misses,ple_reads,fail_panel);
}

int main(void) {
    check(63,0,0);
    check(64,0,0);
    check(65,13,0);
    check(129,13,0);
    check(64,13,1);
    check_schedule(63,QX_GDN_HMX_WORKSPACE,0,0);
    check_schedule(64,QX_GDN_HMX_WORKSPACE,1,0);
    check_schedule(65,8192,0,0);
    check_schedule(129,QX_GDN_HMX_WORKSPACE,2,0);
    check_schedule(64,QX_GDN_HMX_WORKSPACE,0,1);
    check_schedule(64,QX_GDN_HMX_WORKSPACE,0,2);
}
