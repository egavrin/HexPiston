/* Count the RPC calls of one decode token without a FastRPC device. A scripted DSP gives each layer two routed misses.
   A mapped stage goes to the DSP in the resume: each layer takes READY and RESUME, and no PUBLISH.
   A refused stage repeats the wait, and that layer and all later ones publish inline.
   Run: clang -std=gnu11 -O2 -Iinclude -Ihx tests/model/decode-calls.c -lm -Wl,-undefined,dynamic_lookup -o decode-calls
   (on Linux, use -Wl,--unresolved-symbols=ignore-all) && ./decode-calls */
#include "../../model/graph_host.c"
#include <assert.h>

enum { LAYERS=40, MISSES=2, READY=QG_TOP+1-MISSES, RECORD=64, NEXT_TOKEN=19 };

struct qx_hmx_bank { uint8_t data[4096]; uint64_t generation; uint32_t used; };
int qx_hmx_bank_open(qx_hmx *s,uint32_t capacity,qx_hmx_bank **out) {
    (void)s; (void)capacity;
    *out=calloc(1,sizeof(**out));
    return *out?0:-1;
}
int qx_hmx_bank_begin(qx_hmx_bank *b,void **payload) { ++b->generation; *payload=b->data; return 0; }
int qx_hmx_bank_publish(qx_hmx_bank *b,uint32_t used) { assert(used<=sizeof(b->data)); b->used=used; return 0; }
int qx_hmx_bank_slice(const qx_hmx_bank *b,uint32_t offset,uint32_t length,qx_bank_span *span) {
    assert(!offset && length==b->used);
    *span=(qx_bank_span){.fd=3,.identity=1,.generation=b->generation,.length=length};
    return 0;
}
int qx_hmx_bank_close(qx_hmx_bank **b) { free(*b); *b=NULL; return 0; }
int qx_pack_get(const qx_pack *pack,unsigned layer,unsigned expert,qx_pack_record *out) {
    (void)pack; (void)layer; (void)expert;
    *out=(qx_pack_record){.bytes=RECORD};
    return 0;
}
int qx_pack_read(const qx_pack *pack,unsigned layer,unsigned expert,void *out,size_t bytes) {
    (void)pack; (void)layer;
    memset(out,expert,bytes);
    return 0;
}
int qx_pack_read_adjacent(const qx_pack *pack,unsigned layer,unsigned first,unsigned count,void *const out[],size_t capacity) {
    (void)pack; (void)layer; (void)first; (void)count; (void)out; (void)capacity;
    return 1;
}

/* The scripted DSP. */
static unsigned layer,ticket,refuse_layer=UINT32_MAX,calls[4],next_slot=QG_FIXED_SLOTS;
static uint64_t generation;
static int refused;
static unsigned start_flags;
enum { START, READY_CALL, RESUME, PUBLISH };
static void expert_wait(qg_reply *r,unsigned flags) {
    *r=(qg_reply){.kind=QG_NEED_EXPERTS,.ticket=++ticket,.count=MISSES,.pc=layer|flags};
    for (unsigned i=0;i<MISSES;++i) r->value[i]=qg_expert_key(layer,10+i);
    r->value[QG_REPLY_READY]=flags?0:READY;
}
int qx_hmx_command(qx_hmx *hmx,uint32_t op,const void *in,size_t ni,void *out,size_t no) {
    (void)hmx;
    qg_request p; memcpy(&p,in,sizeof(p));
    const uint8_t *data=(const uint8_t *)in+sizeof(p);
    size_t bytes=ni-sizeof(p);
    if (op==QG_DECODE_START) {
        ++calls[START];
        assert(!bytes && no==sizeof(qg_reply) && p.id==7);
        expert_wait(out,start_flags);
        return 0;
    }
    assert(p.id==ticket && p.layer==1 && !p.start);
    if (op==QG_ROUTED_READY) {
        ++calls[READY_CALL];
        assert(!bytes && no==4);
        *(uint32_t *)out=READY;
        return 0;
    }
    if (op==QG_ROUTED_PUBLISH) {
        ++calls[PUBLISH];
        /* Only an inline publish is left. */
        assert(refused && p.flag==QG_PUBLISH_INLINE && p.src==0 && p.rows==MISSES && no==sizeof(qg_layer_ack));
        assert(bytes==MISSES*(4+sizeof(qg_bank_spec)+RECORD));
        qg_layer_ack *ack=out;
        memset(ack,0,sizeof(*ack));
        ack->count=MISSES;
        for (unsigned i=0;i<MISSES;++i) ack->slot[i]=next_slot++;
        return 0;
    }
    assert(op==QG_DECODE_RESUME && no==sizeof(qg_reply));
    ++calls[RESUME];
    assert(p.src==QG_NEED_EXPERTS && p.rows==MISSES);
    if (refused) assert(!bytes);
    else {
        qx_bank_span span;
        assert(bytes==sizeof(span));
        memcpy(&span,data,sizeof(span));
        assert(span.generation>generation && span.length==MISSES*(4+sizeof(qg_bank_spec)+RECORD));
        generation=span.generation;
        if (layer==refuse_layer) {
            refused=1;
            expert_wait(out,QG_REPLY_STAGE_REFUSED);
            return 0;
        }
    }
    if (++layer==LAYERS) {
        qg_reply *r=out;
        *r=(qg_reply){.kind=QG_DONE,.count=1};
        r->value[0]=NEXT_TOKEN;
        return 0;
    }
    expert_wait(out,0);
    return 0;
}

static qx_model *open_model(void) {
    qx_model *m=calloc(1,sizeof(*m));
    assert(m);
    m->packet=malloc(QX_HMX_SLOT_BYTES);
    m->plan=calloc(LAYERS,sizeof(*m->plan));
    assert(m->packet && m->plan);
    for (unsigned i=0;i<LAYERS;++i) m->plan[i]=(qg_instruction){QG_COMPACT_EXPERT,{.layer=i}};
    m->plan_count=LAYERS;
    m->epoch=1;
    m->stats.fixed_windows=1;
    m->cache.budget=LAYERS*MISSES*RECORD*2;
    m->cache.arena=malloc(m->cache.budget);
    assert(m->cache.arena);
    return m;
}
static void close_model(qx_model *m) {
    close_routed_pool(m);
    if (m->route_stage) qx_hmx_bank_close(&m->route_stage);
    free(m->cache.arena); free(m->plan); free(m->packet); free(m);
}
static unsigned token(qx_model *m) {
    layer=ticket=0; refused=0; generation=0;
    memset(calls,0,sizeof(calls));
    const uint32_t id=7;
    uint32_t next=0;
    assert(!resident_plan(m,QG_DECODE_START,&id,1,&next,NULL));
    assert(next==NEXT_TOKEN && layer==LAYERS && !m->route_stage_pending);
    return calls[START]+calls[READY_CALL]+calls[RESUME]+calls[PUBLISH];
}

int main(void) {
    qx_model *m=open_model();
    unsigned total=token(m);
    printf("calls per token: start=%u ready=%u resume=%u publish=%u total=%u\n",
           calls[START],calls[READY_CALL],calls[RESUME],calls[PUBLISH],total);
    /* Before the merge the same token took a PUBLISH for each layer: 1+3*40=121 calls. */
    assert(calls[START]==1 && calls[READY_CALL]==LAYERS && calls[RESUME]==LAYERS && !calls[PUBLISH] && total==1+2*LAYERS);
    assert(!m->stage_disabled && m->stats.routed_groups==LAYERS);
    close_model(m);

    m=open_model();
    refuse_layer=5;
    total=token(m);
    printf("refused at layer 5: start=%u ready=%u resume=%u publish=%u total=%u\n",
           calls[START],calls[READY_CALL],calls[RESUME],calls[PUBLISH],total);
    /* Layer 5 adds one resume and one inline publish. Later layers take READY, PUBLISH, and RESUME. */
    assert(calls[READY_CALL]==LAYERS && calls[RESUME]==LAYERS+1 && calls[PUBLISH]==LAYERS-5);
    assert(m->stage_disabled && !m->route_stage && m->stats.routed_map_fallbacks==1);
    close_model(m);

    /* The inline path alone, as without a stage, keeps three calls per layer. */
    m=open_model();
    m->stage_disabled=1;
    refuse_layer=UINT32_MAX;
    layer=ticket=0; refused=1; generation=0;
    memset(calls,0,sizeof(calls));
    const uint32_t id=7;
    uint32_t next=0;
    assert(!resident_plan(m,QG_DECODE_START,&id,1,&next,NULL) && next==NEXT_TOKEN);
    assert(calls[START]==1 && calls[READY_CALL]==LAYERS && calls[PUBLISH]==LAYERS && calls[RESUME]==LAYERS);
    close_model(m);

    /* A refused flag without a staged resume is a protocol error. */
    m=open_model();
    layer=ticket=0; refused=0;
    start_flags=QG_REPLY_STAGE_REFUSED;
    assert(resident_plan(m,QG_DECODE_START,&id,1,&next,NULL)==-1);
    close_model(m);
    puts("PASS decode token takes READY and RESUME per layer, refused stage falls back to inline publish");
    return 0;
}
