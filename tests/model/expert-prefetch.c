/* Read routed experts ahead of the layer that asks for them, without a FastRPC device.
   A scripted DSP asks for experts 10 and 11 in each layer and predicts a set for the next layer.
   Run with bash tests/model/decode-pipeline.sh. */
#include "../../model/graph_host.c"
#include <assert.h>
#include <unistd.h>

enum { LAYERS=40, MISSES=2, READY=QG_TOP+1-MISSES, RECORD=3*ROUTED_SLOT_ALIGN+64, NEXT_TOKEN=19, SLOTS=16 };

struct qx_hmx_bank { uint8_t data[65536]; uint64_t generation; uint32_t used; };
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
static unsigned record_size=RECORD;
int qx_pack_get(const qx_pack *pack,unsigned layer,unsigned expert,qx_pack_record *out) {
    (void)pack; (void)layer; (void)expert;
    *out=(qx_pack_record){.bytes=record_size};
    return 0;
}

int qx_pack_read(const qx_pack *pack,unsigned layer,unsigned expert,void *out,size_t bytes) {
    abort(); /* Every expert in this fixture must go through the range reader. */
}

/* Reads of one layer can wait at a gate until a helper thread opens it. */
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed=PTHREAD_COND_INITIALIZER;
/* reads counts the first range of each expert read, ranges counts all ranges. A miss reads four ranges. */
static unsigned reads[LAYERS][256],ranges,gate_layer=UINT32_MAX,gated;
static int gate_open,fail_layer=-1;
static qx_model *current;
static int hold_suffix,overlap_demand,fail_first;
static void release_suffix(void) {
    pthread_mutex_lock(&lock);
    hold_suffix=0;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
}
/* Make one range of the primary wait the straggler. Both following
   records must finish on idle readers before this range can finish. */
static void wait_for_suffix(void) {
    routed_pool *pool=current->readers;
    struct timespec limit;
    assert(!clock_gettime(CLOCK_REALTIME,&limit));
    limit.tv_sec+=5;
    pthread_mutex_lock(&pool->lock);
    for (;;) {
        unsigned done=0;
        for (unsigned i=0;i<AHEAD_LIMIT;++i) done+=pool->ahead[i].state==AHEAD_DONE;
        if (done==2) break;
        assert(!pthread_cond_timedwait(&pool->changed,&pool->lock,&limit) &&
               "idle readers never completed the exact suffix during demand");
    }
    assert(pool->pending);
    pthread_mutex_unlock(&pool->lock);
}
int qx_pack_read_range(const qx_pack *pack,unsigned layer,unsigned expert,uint64_t offset,void *out,size_t bytes) {
    (void)pack;
    assert(layer<LAYERS && expert<256 && offset%ROUTED_SLOT_ALIGN==0 && offset+bytes<=RECORD);
    int whole=record_size!=RECORD && bytes==record_size;
    if (whole) assert(!offset && (uintptr_t)out%ROUTED_SLOT_ALIGN==0);
    else assert(bytes==(offset==3*ROUTED_SLOT_ALIGN?64u:(unsigned)ROUTED_SLOT_ALIGN));
    pthread_mutex_lock(&lock);
    if (!offset) ++reads[layer][expert];
    ++ranges;
    if (whole && expert==QG_EXPERTS-1) pthread_cond_broadcast(&changed);
    while (hold_suffix && expert>=12) pthread_cond_wait(&changed,&lock);
    if (layer==gate_layer) {
        ++gated;
        pthread_cond_broadcast(&changed);
        struct timespec deadline;
        assert(!clock_gettime(CLOCK_REALTIME,&deadline));
        deadline.tv_sec+=5;
        while (!gate_open) assert(!pthread_cond_timedwait(&changed,&lock,&deadline));
    }
    pthread_mutex_unlock(&lock);
    if (overlap_demand && expert==10 && !offset) wait_for_suffix();
    if (whole && expert==QG_PREDICT_MAX+1) return -5;
    memset(out,record_size==RECORD?expert:expert+layer,bytes);
    /* One failed range is enough to fail the record. */
    if (fail_first && expert==12 && !offset) return -5;
    return (int)layer==fail_layer && expert>=12 && offset==ROUTED_SLOT_ALIGN?-5:0;
}
static void *open_gate(void *arg) {
    (void)arg;
    pthread_mutex_lock(&lock);
    while (!gated) pthread_cond_wait(&changed,&lock);
    pthread_mutex_unlock(&lock);
    nanosleep(&(struct timespec){.tv_nsec=100000000},NULL);
    pthread_mutex_lock(&lock);
    gate_open=1;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    return NULL;
}

/* The scripted DSP. It checks each staged record against the expert that its key names. */
static unsigned layer,ticket,ready_calls,verify_shared;
static uint8_t predict[QG_PREDICT_MAX];
static unsigned predicted;
/* The DSP computes long enough for every read ahead to finish.
   Before the gated layer it computes only until every reader waits at the gate. */
static void wait_reads_ahead(qx_model *m) {
    routed_pool *pool=m->readers;
    if (!pool) return;
    if (layer+1==gate_layer) {
        pthread_mutex_lock(&lock);
        while (gated<ROUTED_READERS) pthread_cond_wait(&changed,&lock);
        pthread_mutex_unlock(&lock);
        return;
    }
    pthread_mutex_lock(&pool->lock);
    for (unsigned i=0;i<AHEAD_LIMIT;++i)
        while (pool->ahead[i].state==AHEAD_QUEUED || pool->ahead[i].state==AHEAD_RUNNING)
            pthread_cond_wait(&pool->changed,&pool->lock);
    pthread_mutex_unlock(&pool->lock);
}
static void expert_wait(qg_reply *r) {
    *r=(qg_reply){.kind=QG_NEED_EXPERTS,.ticket=++ticket,.count=MISSES,.pc=layer};
    for (unsigned i=0;i<MISSES;++i) r->value[i]=qg_expert_key(layer,10+i);
    r->value[QG_REPLY_READY]=READY;
    r->value[QG_REPLY_PREDICT]=predicted;
    memcpy(r->value+QG_REPLY_PREDICT+1,predict,predicted);
}
/* Each resume reference points at the cache slot of its expert, which holds the whole record. */
static void check_refs(const qg_expert_ref *refs) {
    for (unsigned i=0;i<MISSES;++i) {
        qg_expert_ref r; memcpy(&r,refs+i,sizeof(r));
        assert(r.length==RECORD && r.spec.key==qg_expert_key(layer,10+i));
        assert(r.extent==routed_cache_share(&current->cache) && r.offset+r.length<=r.extent);
        const uint8_t *data=current->cache.arena[layer]+r.offset;
        for (unsigned b=0;b<RECORD;++b) assert(data[b]==10+i);
    }
}
int qx_hmx_command(qx_hmx *hmx,uint32_t op,const void *in,size_t ni,void *out,size_t no) {
    (void)hmx; (void)no;
    qg_request p; memcpy(&p,in,sizeof(p));
    const uint8_t *data=(const uint8_t *)in+sizeof(p);
    if (op==QG_DECODE_START) { expert_wait(out); return 0; }
    assert(p.id==ticket);
    if (op==QG_ROUTED_READY) {
        if (verify_shared) {
            /* The primary readers are held until the shared expert starts. */
            pthread_mutex_lock(&lock);
            assert(!gate_open && gate_layer==layer);
            gate_open=1;
            pthread_cond_broadcast(&changed);
            pthread_mutex_unlock(&lock);
        }
        ++ready_calls; *(uint32_t *)out=verify_shared?1:READY; return 0;
    }
    assert(op==QG_DECODE_RESUME && ni==sizeof(p)+MISSES*sizeof(qg_expert_ref));
    wait_reads_ahead(current);
    check_refs((const qg_expert_ref *)data);
    if (++layer==LAYERS) {
        qg_reply *r=out;
        *r=(qg_reply){.kind=QG_DONE,.count=1};
        r->value[0]=NEXT_TOKEN;
        return 0;
    }
    expert_wait(out);
    return 0;
}

static qx_model *open_slots(unsigned slots) {
    qx_model *m=calloc(1,sizeof(*m));
    assert(m);
    m->packet=malloc(QX_HMX_SLOT_BYTES);
    m->plan=calloc(LAYERS,sizeof(*m->plan));
    assert(m->packet && m->plan);
    for (unsigned i=0;i<LAYERS;++i) m->plan[i]=(qg_instruction){QG_COMPACT_EXPERT,{.layer=i}};
    m->plan_count=LAYERS;
    m->epoch=1;
    m->stats.fixed_windows=1;
    m->cache.budget=(size_t)LAYERS*slots*(ROUTED_SLOT_ALIGN+4*ROUTED_SLOT_ALIGN);
    uint8_t *block=aligned_alloc(ROUTED_SLOT_ALIGN,m->cache.budget);
    assert(block);
    for (unsigned l=0;l<40;++l) m->cache.arena[l]=block+l*routed_cache_share(&m->cache);
    memset(reads,0,sizeof(reads)); ranges=0;
    current=m;
    return m;
}
static qx_model *open_model(void) { return open_slots(SLOTS); }
static void close_model(qx_model *m) {
    close_routed_pool(m);
    if (m->route_stage) qx_hmx_bank_close(&m->route_stage);
    free(m->cache.arena[0]); free(m->plan); free(m->packet); free(m);
}
static void token(qx_model *m) {
    layer=ticket=ready_calls=0;
    const uint32_t id=7;
    uint32_t next=0;
    assert(!resident_plan(m,QG_DECODE_START,&id,1,&next,NULL));
    assert(next==NEXT_TOKEN && layer==LAYERS);
}
static void set_prediction(const uint8_t *ids,unsigned n) { memcpy(predict,ids,n); predicted=n; }

static void check_slab_window(void) {
    /* A freed entry at the front can belong to a later batch. */
    routed_pool p={0};
    routed_slot slot[2]={{.batch=9},{.batch=8}};
    p.ahead[0]=(routed_ahead){.state=AHEAD_QUEUED,.bytes=RECORD,.slot=slot};
    p.ahead[1]=(routed_ahead){.state=AHEAD_RUNNING,.bytes=RECORD,.slot=slot+1};
    assert(next_ahead(&p)==p.ahead+1);
    p.ahead[1].issued=RECORD;
    assert(next_ahead(&p)==p.ahead);
    qx_model *m=open_slots(48);
    assert(open_routed_pool(m));
    m->cache.batch=1;
    queue_slab_head(m,77);
    assert(!m->stats.prefetch_reads);
    queue_slab_head(m,1224);
    /* A final wait can leave reads in flight, even after the last RPC. */
    drain_slab_reads(m);
    assert(!m->readers->active && !next_ahead(m->readers));
    for (unsigned i=0;i<AHEAD_LIMIT;++i) assert(!m->readers->ahead[i].state);
    assert(m->stats.prefetch_reads==QG_PREDICT_MAX);
    for (unsigned i=0;i<QG_PREDICT_MAX;++i) assert(reads[1][i]==1);
    qg_reply r={.kind=QG_NEED_EXPERTS,.pc=1,.count=QG_TOP};
    for (unsigned i=0;i<QG_TOP;++i) r.value[i]=qg_expert_key(1,i);
    r.count=QG_TOP+1;
    settle_ahead(m,&r);
    assert(!m->stats.prefetch_used);
    r.count=QG_TOP;
    settle_ahead(m,&r);
    assert(m->stats.prefetch_used==QG_TOP && m->cache.read_bytes==QG_PREDICT_MAX*RECORD);
    m->layer=39;
    queue_slab_head(m,3340);
    assert(m->stats.prefetch_reads==QG_PREDICT_MAX);
    close_model(m);
}

/* Model a long dense projection followed by three exact requests. An
   optional read fails, so the exact range reader must recover that row. */
static void check_slab_tail(void) {
    record_size=3*ROUTED_SLOT_ALIGN;
    qx_model *m=open_slots(48);
    routed_pool *pool=open_routed_pool(m);
    assert(pool);
    m->cache.batch=1;
    const uint8_t ids[]={QG_PREDICT_MAX,QG_PREDICT_MAX+1,QG_EXPERTS-1};
    for (unsigned l=1;l<=2;++l) {
        queue_slab_head(m,1224);
        struct timespec limit;
        assert(!clock_gettime(CLOCK_REALTIME,&limit));
        limit.tv_sec+=5;
        pthread_mutex_lock(&lock);
        while (!reads[l][QG_EXPERTS-1]) assert(!pthread_cond_timedwait(&changed,&lock,&limit));
        pthread_mutex_unlock(&lock);
        pthread_mutex_lock(&pool->lock);
        while (pool->active || next_ahead(pool)) assert(!pthread_cond_timedwait(&pool->changed,&pool->lock,&limit));
        pthread_mutex_unlock(&pool->lock);
        m->layer=l;
        qg_reply r={0};
        r.value[QG_REPLY_PREDICT]=sizeof(ids);
        r.value[QG_REPLY_SAME_LAYER]=1;
        memcpy(r.value+QG_REPLY_PREDICT+1,ids,sizeof(ids));
        queue_ahead(m,&r);
        drain_slab_reads(m);
        assert(!pool->active && !next_ahead(pool));
        for (unsigned i=0;i<sizeof(ids);++i) {
            routed_slot *s=routed_cache_find(&m->cache,l,ids[i]);
            assert(s && s->valid==ROUTED_PREFETCHED && reads[l][ids[i]]==1+(i==1));
            for (unsigned j=0;j<record_size;++j) assert(routed_cache_data(s)[j]==(uint8_t)(ids[i]+l));
        }
        uint64_t total=(uint64_t)l*QG_EXPERTS*record_size;
        assert(m->cache.read_bytes==total && m->stats.compact_read_bytes==total && pool->activity.bytes==total);
    }
    close_model(m);
    record_size=RECORD;
}
/* The cache starts full. A cold demand must evict the farthest
   hints, even if every cached expert is in the advertised suffix. */
static void check_wait_window(unsigned slots,unsigned hints,int cold) {
    qx_model *m=open_slots(slots);
    layer=LAYERS-1;
    qg_reply wait={.kind=QG_NEED_EXPERTS,.ticket=++ticket,.count=8,.pc=layer};
    wait.value[QG_REPLY_PREDICT]=hints;
    wait.value[QG_REPLY_SAME_LAYER]=1;
    for (unsigned i=0;i<8;++i) wait.value[i]=qg_expert_key(layer,10+i);
    for (unsigned i=0;i<hints;++i) ((uint8_t *)(wait.value+QG_REPLY_PREDICT+1))[i]=18+i;
    ++m->cache.batch;
    for (unsigned i=0;i<slots;++i) {
        unsigned e=(cold?18:10)+i;
        int hit=0;
        routed_slot *s=routed_cache_slot(&m->cache,layer,e,RECORD,&hit);
        assert(s && !hit);
        s->valid=1;
        memset(routed_cache_data(s),e,RECORD);
    }
    unsigned bytes=0,pins=slots<44?slots:44;
    assert(!refill_layer(m,&wait,0,(qg_request){0},NULL,NULL,&bytes));
    assert(m->pin_count==pins && bytes==pins*sizeof(qg_expert_ref) && ranges==(cold?32:0));
    assert(exact_suffix(&wait)==hints && !wait.value[QG_REPLY_READY]);
    for (unsigned i=0;i<pins;++i) {
        const qg_expert_ref *r=(const qg_expert_ref *)payload(m)+i;
        assert(r->spec.key==qg_expert_key(layer,10+i) && m->pins[i].slot->pins==1);
        assert(m->cache.arena[layer][r->offset]==10+i);
    }
    assert(!release_pins(m) && !m->pin_count);
    wait.value[QG_REPLY_PREDICT]=105;
    assert(!exact_suffix(&wait));
    close_model(m);
}

int main(void) {
    check_slab_window();
    check_slab_tail();
    /* A right prediction: only layer 0 reads on demand. Expert 12 is a wrong guess in each later layer. */
    qx_model *m=open_model();
    set_prediction((const uint8_t[]){10,11,12},3);
    token(m);
    close_routed_pool(m);
    assert(m->cache.misses==MISSES && m->cache.hits==(LAYERS-1)*MISSES);
    assert(ready_calls==1);
    assert(m->stats.prefetch_reads==(LAYERS-1)*3 && m->stats.prefetch_used==(LAYERS-1)*MISSES);
    assert(m->stats.prefetch_wasted==LAYERS-1 && !m->stats.prefetch_joined);
    for (unsigned l=0;l<LAYERS;++l) assert(reads[l][10]==1 && reads[l][11]==1 && reads[l][12]==(l>0));
    assert(ranges==4*(MISSES+(LAYERS-1)*3));
    /* Count every fetched record, including unused predictions. */
    uint64_t source=(uint64_t)RECORD*(MISSES+(LAYERS-1)*3);
    assert(m->cache.read_bytes==source && qx_model_get_stats(m).compact_read_bytes==source);
    /* The next token hits the cache everywhere and reads nothing. Cached predictions are not read again. */
    uint64_t misses=m->cache.misses,prefetched=m->stats.prefetch_reads;
    token(m);
    close_routed_pool(m);
    assert(m->cache.misses==misses && m->stats.prefetch_reads==prefetched);
    assert(!ready_calls);
    assert(qx_model_get_stats(m).compact_read_bytes==source);
    close_model(m);

    /* A wrong prediction is harmless: every layer reads on demand and the slot references stay right. */
    m=open_model();
    set_prediction((const uint8_t[]){20,21,22},3);
    token(m);
    close_routed_pool(m);
    assert(m->cache.misses==LAYERS*MISSES && !m->stats.prefetch_used);
    assert(ready_calls==LAYERS);
    assert(m->stats.prefetch_reads==(LAYERS-1)*3 && m->stats.prefetch_wasted==(LAYERS-1)*3);
    assert(qx_model_get_stats(m).compact_read_bytes==(uint64_t)RECORD*(LAYERS*MISSES+(LAYERS-1)*3));
    close_model(m);

    /* A failed prefetch read leaves no record, and its slot is free again. Good reads of the same layer stay. */
    m=open_model();
    fail_layer=5;
    set_prediction((const uint8_t[]){10,11,12,13},4);
    token(m);
    close_routed_pool(m);
    assert(m->cache.misses==MISSES && m->stats.prefetch_used==(LAYERS-1)*MISSES);
    assert(reads[5][12]==1 && !routed_cache_find(&m->cache,5,12) && !routed_cache_find(&m->cache,5,13));
    routed_slot *kept=routed_cache_find(&m->cache,6,12);
    assert(kept && kept->valid==1 && routed_cache_data(kept)[0]==12);
    fail_layer=-1;
    close_model(m);

    /* Reads ahead of layer 1 wait at a gate. Layer 1 joins its running reads and does not repeat them.
       The ranges of experts 10 and 11 keep eight readers busy, and the layer drops the reads that did not start. */
    m=open_model();
    set_prediction((const uint8_t[]){10,11,30,31,32,33,34,35,36,37},10);
    gate_layer=1; gated=0; gate_open=0;
    pthread_t helper;
    assert(!pthread_create(&helper,NULL,open_gate,NULL));
    token(m);
    pthread_join(helper,NULL);
    close_routed_pool(m);
    assert(reads[1][10]==1 && reads[1][11]==1);
    assert(m->stats.prefetch_joined>=1 && m->stats.prefetch_join_us && m->stats.prefetch_dropped>=2);
    assert(m->cache.misses==MISSES);
    gate_layer=UINT32_MAX;
    close_model(m);

    /* A verify/replay batch can name its next group even on the final
       layer. Demand readers must find those exact records and the first
       group must remain pinned until the DSP returns it. */
    m=open_model();layer=LAYERS-1;
    set_prediction((const uint8_t[]){12,13},2);
    qg_reply wait;
    expert_wait(&wait);wait.value[QG_REPLY_READY]=0;wait.value[QG_REPLY_SAME_LAYER]=1;
    unsigned bytes=0;
    hold_suffix=1;
    assert(!refill_layer(m,&wait,0,(qg_request){0},NULL,NULL,&bytes));
    assert(bytes==MISSES*sizeof(qg_expert_ref) && m->pin_count==MISSES);
    release_suffix();
    queue_ahead(m,&wait);wait_reads_ahead(m);
    check_refs(payload(m));
    assert(!release_pins(m));
    assert(reads[layer][12]==1 && reads[layer][13]==1);
    for (unsigned k=0;k<MISSES;++k) wait.value[k]=qg_expert_key(layer,12+k);
    wait.value[QG_REPLY_PREDICT]=0;
    settle_ahead(m,&wait);
    assert(!refill_layer(m,&wait,0,(qg_request){0},NULL,NULL,&bytes));
    assert(m->stats.prefetch_used==MISSES && !m->stats.prefetch_wasted);
    assert(reads[layer][12]==1 && reads[layer][13]==1 && ranges==16);
    assert(qx_model_get_stats(m).compact_read_bytes==4*RECORD);
    assert(!release_pins(m));
    close_model(m);
    /* An available shared expert overlaps first-pair misses. A hot
       primary must not pay for an additional round trip. */
    m=open_model();layer=LAYERS-1;
    gate_layer=layer;gate_open=gated=ready_calls=0;verify_shared=1;
    set_prediction((const uint8_t[]){12,13},2);
    expert_wait(&wait);wait.value[QG_REPLY_READY]=1;wait.value[QG_REPLY_SAME_LAYER]=1;
    assert(!refill_layer(m,&wait,0,(qg_request){0},NULL,NULL,&bytes));
    assert(ready_calls==1 && m->stats.routed_ready_experts==1);
    check_refs(payload(m));assert(!release_pins(m));
    wait_reads_ahead(m);settle_ahead(m,&wait);
    assert(!refill_layer(m,&wait,0,(qg_request){0},NULL,NULL,&bytes));
    assert(ready_calls==1 && m->stats.routed_ready_experts==1);
    check_refs(payload(m));assert(!release_pins(m));
    verify_shared=0;gate_layer=UINT32_MAX;
    close_model(m);
    /* A warm first pair can be served before the first read on this
       host. Hold all later I/O until both hot references are in flight. */
    m=open_model();layer=LAYERS-1;
    ++m->cache.batch;
    for (unsigned k=0;k<MISSES;++k) {
        int hit=0;
        routed_slot *s=routed_cache_slot(&m->cache,layer,10+k,RECORD,&hit);
        assert(s && !hit);s->valid=1;memset(routed_cache_data(s),10+k,RECORD);
    }
    set_prediction((const uint8_t[]){12,13,14,15,16,17},6);
    expert_wait(&wait);wait.value[QG_REPLY_READY]=0;wait.value[QG_REPLY_SAME_LAYER]=1;
    assert(!m->readers);
    hold_suffix=1;
    assert(!refill_layer(m,&wait,0,(qg_request){0},NULL,NULL,&bytes));
    assert(bytes==MISSES*sizeof(qg_expert_ref) && m->pin_count==MISSES);
    assert(m->readers && m->stats.prefetch_reads==6);
    check_refs(payload(m));
    release_suffix();wait_reads_ahead(m);
    check_refs(payload(m));
    assert(!release_pins(m));
    wait.count=6;wait.value[QG_REPLY_PREDICT]=0;
    for (unsigned k=0;k<6;++k) wait.value[k]=qg_expert_key(layer,12+k);
    settle_ahead(m,&wait);
    assert(!refill_layer(m,&wait,0,(qg_request){0},NULL,NULL,&bytes));
    assert(bytes==6*sizeof(qg_expert_ref) && m->stats.prefetch_used==6 && ranges==24);
    for (unsigned k=0;k<6;++k) assert(reads[layer][12+k]==1);
    assert(!release_pins(m));
    close_model(m);
    /* Two demanded records followed by twelve additional IDs. Supply
       only the contiguous hit prefix and never skip over a missing ID.
       On the second wait, use the finished reads without another copy. */
    m=open_model();layer=LAYERS-1;
    uint8_t suffix[12];
    for (unsigned i=0;i<12;++i) suffix[i]=12+i;
    set_prediction(suffix,12);
    expert_wait(&wait);wait.value[QG_REPLY_READY]=0;wait.value[QG_REPLY_SAME_LAYER]=1;
    ++m->cache.batch;
    for (unsigned i=0;i<12;++i) if (i!=3 && i!=9) {
        int hit=0;
        routed_slot *s=routed_cache_slot(&m->cache,layer,suffix[i],RECORD,&hit);
        assert(s && !hit);s->valid=1;memset(routed_cache_data(s),suffix[i],RECORD);
    }
    hold_suffix=1;
    assert(!refill_layer(m,&wait,0,(qg_request){0},NULL,NULL,&bytes));
    assert(bytes==5*sizeof(qg_expert_ref) && m->pin_count==5);
    release_suffix();
    queue_ahead(m,&wait);wait_reads_ahead(m);
    assert(m->stats.prefetch_reads==2 && reads[layer][15]==1 && reads[layer][21]==1);
    for (unsigned i=0;i<5;++i) {
        const qg_expert_ref *r=(const qg_expert_ref *)payload(m)+i;
        assert(r->spec.key==qg_expert_key(layer,10+i) && m->pins[i].slot->pins==1);
        assert(m->cache.arena[layer][r->offset]==10+i);
    }
    assert(!release_pins(m));
    wait.count=8;
    for (unsigned i=0;i<8;++i) wait.value[i]=qg_expert_key(layer,15+i);
    wait.value[QG_REPLY_PREDICT]=1;
    *(uint8_t *)(wait.value+QG_REPLY_PREDICT+1)=23;
    settle_ahead(m,&wait);
    assert(!refill_layer(m,&wait,0,(qg_request){0},NULL,NULL,&bytes));
    assert(bytes==9*sizeof(qg_expert_ref) && m->pin_count==9);
    assert(m->stats.prefetch_used==2 && !m->stats.prefetch_wasted && ranges==16);
    assert(!release_pins(m));
    /* All records are hot, including the last group. */
    set_prediction(suffix,12);
    expert_wait(&wait);wait.value[QG_REPLY_READY]=0;wait.value[QG_REPLY_SAME_LAYER]=1;
    assert(!refill_layer(m,&wait,0,(qg_request){0},NULL,NULL,&bytes));
    assert(bytes==14*sizeof(qg_expert_ref) && m->pin_count==14 && ranges==16);
    assert(!release_pins(m));
    close_model(m);
    /* On a cold layer a slow demand range need not stall the following
       reads. Fold completed records into the very first resume. If the
       first suffix read failed, keep the later hit behind the gap. */
    for (int failed=0;failed<2;++failed) {
        m=open_model();layer=LAYERS-1;
        set_prediction((const uint8_t[]){12,13},2);
        expert_wait(&wait);wait.value[QG_REPLY_READY]=0;wait.value[QG_REPLY_SAME_LAYER]=1;
        overlap_demand=1;fail_first=failed;
        assert(!refill_layer(m,&wait,0,(qg_request){0},NULL,NULL,&bytes));
        overlap_demand=fail_first=0;
        unsigned count=failed?2:4;
        assert(bytes==count*sizeof(qg_expert_ref) && m->pin_count==count);
        assert(m->stats.prefetch_reads==2 && ranges==16);
        assert(m->stats.prefetch_used==(failed?0:2));
        for (unsigned i=0;i<count;++i) {
            const qg_expert_ref *r=(const qg_expert_ref *)payload(m)+i;
            assert(r->spec.key==qg_expert_key(layer,10+i) && m->pins[i].slot->pins==1);
            for (unsigned b=0;b<RECORD;++b) assert(m->cache.arena[layer][r->offset+b]==10+i);
        }
        assert(!release_pins(m));
        if (failed) {
            assert(!routed_cache_find(&m->cache,layer,12));
            wait.value[0]=qg_expert_key(layer,12);wait.count=1;
            wait.value[QG_REPLY_PREDICT]=1;
            *(uint8_t *)(wait.value+QG_REPLY_PREDICT+1)=13;
            settle_ahead(m,&wait);
            assert(!refill_layer(m,&wait,0,(qg_request){0},NULL,NULL,&bytes));
            assert(bytes==2*sizeof(qg_expert_ref) && m->pin_count==2);
            assert(m->stats.prefetch_used==1 && reads[layer][12]==2 && reads[layer][13]==1);
            assert(!release_pins(m));
        }
        assert(m->cache.read_bytes==4*RECORD);
        close_model(m);
    }
    assert(sizeof(qg_reply)==164 && QG_REPLY_SAME_LAYER==36);
    assert(QG_RESUME_REFS==44 && QG_PREDICT_MAX==36);
    check_wait_window(44,36,0);
    check_wait_window(112,104,0);
    check_wait_window(44,104,1);
    check_wait_window(10,104,1);
    check_wait_window(8,104,1);
    puts("PASS up to 104 exact hints with at most 44 ordered pins and room for all demand reads");
    puts("PASS idle readers finish two cold suffix records during demand, failed gap retries once");
    puts("PASS contiguous hot suffix, cold gap, late hits, all-hot and 14 pins");
    puts("PASS exact same-layer prefetch preserves pins and reads each record once");
    puts("PASS prefetch reads ahead, joins running reads, drops queued reads, and a wrong or failed guess is harmless");
    return 0;
}
