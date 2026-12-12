/* Count the RPC calls of one decode token without a FastRPC device. A scripted DSP gives each layer two routed misses.
   The first token overlaps READY with reads. A fully cached layer needs only RESUME.
   The slots stay pinned until the resume reply. A slot that changed meanwhile fails the token.
   Without cache slots, each layer publishes inline.
   Run with bash tests/model/decode-pipeline.sh. */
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
    *out=(qx_pack_record){.bytes=RECORD,.projection={{.type=110},{.type=110},{.type=111}}};
    return 0;
}
int qx_pack_read(const qx_pack *pack,unsigned layer,unsigned expert,void *out,size_t bytes) {
    (void)pack; (void)layer;
    memset(out,expert,bytes);
    return 0;
}
int qx_pack_read_range(const qx_pack *pack,unsigned layer,unsigned expert,uint64_t offset,void *out,size_t bytes) {
    (void)offset;
    return qx_pack_read(pack,layer,expert,out,bytes);
}

/* The scripted DSP. */
static unsigned layer,ticket,stale_layer=UINT32_MAX,calls[4],next_slot=QG_FIXED_SLOTS;
static int refused;
static qx_model *current;
static unsigned start_flags;
enum { START, READY_CALL, RESUME, PUBLISH };
static void expert_wait(qg_reply *r,unsigned flags) {
    *r=(qg_reply){.kind=QG_NEED_EXPERTS,.ticket=++ticket,.count=MISSES,.pc=layer|flags};
    for (unsigned i=0;i<MISSES;++i) r->value[i]=qg_expert_key(layer,10+i);
    r->value[QG_REPLY_READY]=flags?0:READY;
}
static int (*command_script)(uint32_t,const void *,size_t,void *,size_t);
int qx_hmx_command(qx_hmx *hmx,uint32_t op,const void *in,size_t ni,void *out,size_t no) {
    if (command_script) return command_script(op,in,ni,out,no);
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
        /* One reference for each key, in order, to a pinned slot that holds the record bytes. */
        assert(bytes==MISSES*sizeof(qg_expert_ref));
        const routed_cache *c=&current->cache;
        for (unsigned i=0;i<MISSES;++i) {
            qg_expert_ref r;
            memcpy(&r,data+i*sizeof(r),sizeof(r));
            assert(r.spec.key==qg_expert_key(layer,10+i) && r.spec.kind==QG_BANK_EXPERT && r.length==RECORD);
            assert(r.fd==100+(int)layer && r.extent==routed_cache_share(c) && r.offset%4096==0 && r.offset<r.extent);
            const uint8_t *record=c->arena[layer]+r.offset;
            for (unsigned b=0;b<RECORD;++b) assert(record[b]==10+i);
            routed_slot *slot=(routed_slot *)(c->arena[layer]+r.offset-ROUTED_SLOT_ALIGN);
            assert(slot->valid && slot->pins==1 && current->pin_count==MISSES);
            if (layer==stale_layer) ++slot->generation;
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
    /* Four slots of 8 KiB in each layer. */
    m->cache.budget=LAYERS*4*8192;
    uint8_t *block=aligned_alloc(4096,m->cache.budget);
    assert(block);
    for (unsigned l=0;l<LAYERS;++l) { m->cache.arena[l]=block+l*4*8192; m->cache.fd[l]=100+l; }
    current=m;
    return m;
}
static void drop_cache(qx_model *m) {
    free(m->cache.arena[0]);
    memset(m->cache.arena,0,sizeof(m->cache.arena));
}
static void close_model(qx_model *m) {
    close_routed_pool(m);
    if (m->route_stage) qx_hmx_bank_close(&m->route_stage);
    drop_cache(m); free(m->plan); free(m->packet); free(m);
}
static unsigned token(qx_model *m) {
    layer=ticket=0;
    memset(calls,0,sizeof(calls));
    const uint32_t id=7;
    uint32_t next=0;
    assert(!resident_plan(m,QG_DECODE_START,&id,1,&next,NULL));
    assert(next==NEXT_TOKEN && layer==LAYERS && !m->route_stage_pending && !m->pin_count);
    return calls[START]+calls[READY_CALL]+calls[RESUME]+calls[PUBLISH];
}

int main(void) {
    qx_model *m=open_model();
    unsigned total=token(m);
    printf("calls per token: start=%u ready=%u resume=%u publish=%u total=%u\n",
           calls[START],calls[READY_CALL],calls[RESUME],calls[PUBLISH],total);
    /* Before the merge the same token took a PUBLISH for each layer: 1+3*40=121 calls. */
    assert(calls[START]==1 && calls[READY_CALL]==LAYERS && calls[RESUME]==LAYERS && !calls[PUBLISH] && total==1+2*LAYERS);
    assert(!m->route_stage && m->stats.routed_groups==LAYERS && m->cache.misses==LAYERS*MISSES);
    /* The second token hits every slot: no read, the same references, and all pins released. */
    uint64_t read=m->cache.read_bytes;
    total=token(m);
    printf("warm calls per token: start=%u ready=%u resume=%u publish=%u total=%u\n",
           calls[START],calls[READY_CALL],calls[RESUME],calls[PUBLISH],total);
    assert(!calls[READY_CALL] && total==1+LAYERS && m->cache.read_bytes==read && m->cache.hits==LAYERS*MISSES);
    for (unsigned l=0;l<LAYERS;++l)
        for (unsigned i=0;i<4;++i) assert(!((routed_slot *)(m->cache.arena[l]+i*8192))->pins);
    /* Evict one expert of one layer. Its sibling slot still hits. Only this
       layer has useful read work to overlap with a READY command. */
    routed_slot *slot=routed_cache_find(&m->cache,7,10);
    assert(slot && !slot->pins);
    slot->valid=0;
    total=token(m);
    assert(calls[READY_CALL]==1 && total==2+LAYERS && m->cache.read_bytes==read+RECORD);
    close_model(m);

    /* A slab reference follows its lease generation. It stays pinned during
       the next prefetch, then unpins on the first non-yield reply. */
    m=open_model(); layer=ticket=0;
    qg_reply wait;
    expert_wait(&wait,0);
    wait.value[QG_REPLY_READY]=0;
    uint64_t generation=0;
    unsigned bytes=0;
    memset(payload(m),0xa5,sizeof(generation));
    assert(!refill_layer(m,&wait,0,(qg_request){0},&generation,NULL,&bytes));
    assert(!generation && m->pin_count==MISSES && bytes==MISSES*sizeof(qg_expert_ref));
    for (unsigned i=0;i<sizeof(generation);++i) assert(((uint8_t *)payload(m))[i]==0xa5);
    qg_expert_ref refs[MISSES];
    memcpy(refs,(const uint8_t *)payload(m)+sizeof(generation),bytes);
    for (unsigned i=0;i<MISSES;++i) {
        assert(refs[i].spec.key==qg_expert_key(0,10+i) && refs[i].length==RECORD && refs[i].fd==100);
        assert(m->pins[i].slot->pins==1);
    }
    assert(!release_pins(m) && !m->pin_count);
    close_model(m);

    /* A referenced slot that changes before the reply fails the token, and its pin is released. */
    m=open_model();
    stale_layer=5;
    layer=ticket=0;
    const uint32_t id=7;
    uint32_t next=0;
    assert(resident_plan(m,QG_DECODE_START,&id,1,&next,NULL)==-1);
    assert(layer==6 && !m->pin_count);
    stale_layer=UINT32_MAX;
    close_model(m);

    /* Without cache slots, each layer publishes inline: three calls per layer. */
    m=open_model();
    drop_cache(m);
    layer=ticket=0; refused=1;
    memset(calls,0,sizeof(calls));
    assert(!resident_plan(m,QG_DECODE_START,&id,1,&next,NULL) && next==NEXT_TOKEN);
    assert(calls[START]==1 && calls[READY_CALL]==LAYERS && calls[PUBLISH]==LAYERS && calls[RESUME]==LAYERS);
    refused=0;
    close_model(m);

    /* A refused flag without a staged resume is a protocol error. */
    m=open_model();
    layer=ticket=0; refused=0;
    start_flags=QG_REPLY_STAGE_REFUSED;
    assert(resident_plan(m,QG_DECODE_START,&id,1,&next,NULL)==-1);
    close_model(m);
    puts("PASS decode overlaps READY only with work, sends pinned references in RESUME, stale slot fails, no slot publishes inline");
    return 0;
}
