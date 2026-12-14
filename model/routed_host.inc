typedef struct {
    expert_record record;
    unsigned expert;
    uint8_t *data;
    routed_slot *cache_slot;
    int cache_hit;
    unsigned left; /* Units of the job still in flight, under the pool lock. */
    int failed;
} routed_read;
typedef struct {
    qx_model *model;
    routed_read *jobs;
    unsigned layer,count;
    double start,end;
    unsigned bytes,ranges;
    int rc;
    uint8_t **bounce;     /* The bounce buffer of the thread that runs this reader. */
    size_t *bounce_bytes;
} routed_reader;
typedef struct {
    uint64_t logical_bytes,pack_bytes,pack_ranges;
    double wait_s;
#ifdef QX_PREFILL_PROFILE
    uint64_t reader_wall_us,overlap_us,replay_hits,replay_bytes;
#endif
} routed_io;
#ifdef QX_PREFILL_PROFILE
enum { ROUTED_REPLAY_VALID=2 };
#endif

/* A cache slot is DMA-BUF memory, where an O_DIRECT read fails with EFAULT. A read for a slot lands in
   the aligned bounce buffer of its thread, then a CPU copy puts it in the slot. The DSP reads the slot by
   cache-bypass DMA, and no source states that the engine snoops the CPU caches (no DMA-BUF sync either).
   So the copy cleans its lines to the point of coherency: one dc cvac for each line, then dsb sy. */
static void clean_slot(const uint8_t *p,unsigned bytes) {
#if defined(__aarch64__) && defined(__ANDROID__)
    uint64_t ctr;
    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
    uintptr_t line=4u<<((ctr>>16)&15),at=(uintptr_t)p&~(line-1);
    for (;at<(uintptr_t)p+bytes;at+=line) __asm__ volatile("dc cvac, %0" : : "r"(at) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
#else
    (void)p; (void)bytes;
#endif
}
static uint8_t *bounce_buffer(uint8_t **bounce,size_t *capacity,unsigned bytes) {
    if (*capacity<bytes) {
        free(*bounce); *bounce=NULL; *capacity=0;
        if (posix_memalign((void **)bounce,ROUTED_SLOT_ALIGN,bytes)) { *bounce=NULL; return NULL; }
        *capacity=bytes;
    }
    return *bounce;
}
static int read_slot(const qx_pack *pack,unsigned layer,unsigned expert,unsigned offset,uint8_t *slot,unsigned bytes,
                     uint8_t **bounce,size_t *capacity) {
    uint8_t *dst=bounce_buffer(bounce,capacity,bytes);
    if (!dst) return -2;
    TRY(qx_pack_read_range(pack,layer,expert,offset,dst,bytes));
    memcpy(slot+offset,dst,bytes);
    clean_slot(slot+offset,bytes);
    return 0;
}
/* Read bytes from offset of a job. A hit copies from its cache slot to the job data, if any.
   A miss goes to its slot through the bounce buffer, then to the job data, if any. */
static int read_unit(routed_reader *r,routed_read *job,unsigned offset,unsigned bytes) {
    if (job->cache_hit) {
        if (job->data) memcpy(job->data+offset,routed_cache_data(job->cache_slot)+offset,bytes);
        return 0;
    }
    if (job->cache_slot) {
        uint8_t *slot=routed_cache_data(job->cache_slot);
        TRY(read_slot(r->model->pack,r->layer,job->expert,offset,slot,bytes,r->bounce,r->bounce_bytes));
        if (job->data) memcpy(job->data+offset,slot+offset,bytes);
    } else TRY(qx_pack_read_range(r->model->pack,r->layer,job->expert,offset,job->data+offset,bytes));
    ++r->ranges;
    r->bytes+=bytes;
    return 0;
}
static void finish_job(routed_read *job,int rc) {
    if (rc) job->failed=1;
    if (!--job->left && !job->failed && job->cache_slot && !job->cache_hit) job->cache_slot->valid=1;
}

/* One reader per routed expert of a layer keeps all flash reads of the layer in flight. A miss splits into
   ROUTED_CHUNKS aligned ranges, queued before the hit copies, so that idle readers share the slowest flash read. */
enum { ROUTED_READERS=QG_TOP, ROUTED_CHUNKS=4 };
typedef struct { routed_read *job; unsigned offset,bytes; } routed_unit;
static unsigned miss_chunk(unsigned bytes) {
    return (bytes+ROUTED_CHUNKS*ROUTED_SLOT_ALIGN-1)/(ROUTED_CHUNKS*ROUTED_SLOT_ALIGN)*ROUTED_SLOT_ALIGN;
}
/* A read ahead of the layer that the DSP predicts, split into the same ranges as a miss.
   Only the main thread changes the cache slot state. Readers fill the slot data and,
   under the pool lock, count the ranges; the entry is done when the last range ends. */
enum { AHEAD_FREE, AHEAD_QUEUED, AHEAD_RUNNING, AHEAD_DONE, AHEAD_LIMIT=2*QG_PREDICT_MAX };
typedef struct {
    routed_slot *slot;
    unsigned layer,expert,bytes,state,issued,left;
    int rc;
} routed_ahead;
typedef struct { double seconds; uint64_t bytes,ranges; } ahead_stats;
/* The first QG_PREDICT_MAX rows go straight to cache slots. During a
   long slab, idle readers can also fill one layer of aligned bounce
   storage. Only exact requests promote those rows to the DMA cache. */
typedef struct {
    uint8_t *data,ready[QG_EXPERTS];
    unsigned layer,next,stride,users;
    uint64_t unused;
} slab_tail;
struct routed_pool {
    slab_tail tail;
    pthread_mutex_t lock;
    pthread_cond_t changed;
    pthread_t threads[ROUTED_READERS];
    unsigned count,next,total,pending;
    int stop;
    routed_reader *demand;
    routed_unit units[QG_TOP*ROUTED_CHUNKS];
    qx_model *model;
    struct slab_ple_batch *ple;
    routed_ahead ahead[AHEAD_LIMIT];
    unsigned active;
    double active_since;
    ahead_stats activity;
    uint8_t *bounce[ROUTED_READERS];
    size_t bounce_bytes[ROUTED_READERS];
};
static routed_pool *open_routed_pool(qx_model *m);
#include "ple_host.inc"
/* The next range of a read ahead, oldest entry first. */
static routed_ahead *next_ahead(routed_pool *pool) {
    routed_ahead *oldest=NULL;
    for (unsigned i=0;i<AHEAD_LIMIT;++i) {
        routed_ahead *a=pool->ahead+i;
        if ((a->state==AHEAD_QUEUED || a->state==AHEAD_RUNNING) && a->issued<a->bytes &&
            (!oldest || a->slot->batch<oldest->slot->batch)) oldest=a;
    }
    return oldest;
}

static void *read_worker(void *arg) {
    routed_pool *pool=arg;
    pthread_mutex_lock(&pool->lock);
    while (!pool->stop) {
        if (pool->next<pool->total) {
            routed_unit *u=pool->units+pool->next++;
            unsigned self=0;
            while (!pthread_equal(pthread_self(),pool->threads[self])) ++self;
            routed_reader *r=pool->demand+self;
            r->bounce=pool->bounce+self; r->bounce_bytes=pool->bounce_bytes+self;
            pthread_mutex_unlock(&pool->lock);
            if (!r->start) r->start=now();
            int rc=read_unit(r,u->job,u->offset,u->bytes);
            if (!r->rc) r->rc=rc;
            r->end=now();
            pthread_mutex_lock(&pool->lock);
            finish_job(u->job,rc);
            --pool->pending;
            pthread_cond_broadcast(&pool->changed);
            continue;
        }
        /* Real reads go first. A range of a read ahead starts only while no real range waits. */
        routed_ahead *a=next_ahead(pool);
        if (a) {
            unsigned self=0;
            while (!pthread_equal(pthread_self(),pool->threads[self])) ++self;
            unsigned offset=a->issued,chunk=miss_chunk(a->bytes),bytes=a->bytes-offset<chunk?a->bytes-offset:chunk;
            slab_tail *t=&pool->tail;
            uint8_t *src=NULL;
            if (!offset && a->layer==t->layer && a->bytes==t->stride && t->ready[a->expert]) {
                src=t->data+(a->expert-QG_PREDICT_MAX)*t->stride;
                t->ready[a->expert]=0;
                ++t->users;
                bytes=a->bytes;
                t->unused-=bytes; /* publish_ahead will count this record. */
            }
            a->issued+=bytes;++a->left;a->state=AHEAD_RUNNING;
            if (!pool->active++) pool->active_since=now();
            pthread_mutex_unlock(&pool->lock);
            int rc=0;
            uint8_t *dst=routed_cache_data(a->slot);
            if (src) {
                memcpy(dst,src,bytes);
                clean_slot(dst,bytes);
            } else rc=read_slot(pool->model->pack,a->layer,a->expert,offset,dst,bytes,
                               pool->bounce+self,pool->bounce_bytes+self);
            pthread_mutex_lock(&pool->lock);
            if (!--pool->active) pool->activity.seconds+=now()-pool->active_since;
            if (src) --t->users;
            else if (rc) a->rc=rc;
            else { ++pool->activity.ranges; pool->activity.bytes+=bytes; }
            if (!--a->left && a->issued==a->bytes) a->state=AHEAD_DONE;
            pthread_cond_broadcast(&pool->changed);
            continue;
        }
        if (slab_ple_work(pool)) continue;
        slab_tail *t=&pool->tail;
        if (t->data && t->next<QG_EXPERTS) {
            unsigned e=t->next++;
            uint8_t *dst=t->data+(e-QG_PREDICT_MAX)*t->stride;
            ++t->users;
            if (!pool->active++) pool->active_since=now();
            pthread_mutex_unlock(&pool->lock);
            int rc=qx_pack_read_range(pool->model->pack,t->layer,e,0,dst,t->stride);
            pthread_mutex_lock(&pool->lock);
            if (!--pool->active) pool->activity.seconds+=now()-pool->active_since;
            --t->users;
            if (!rc) {
                t->ready[e]=1;
                t->unused+=t->stride;
                pool->activity.bytes+=t->stride;
                ++pool->activity.ranges;
            }
            pthread_cond_broadcast(&pool->changed);
            continue;
        }
        pthread_cond_wait(&pool->changed,&pool->lock);
    }
    pthread_mutex_unlock(&pool->lock);
    return NULL;
}
static routed_pool *open_routed_pool(qx_model *m) {
    if (m->readers || m->readers_disabled) return m->readers;
    routed_pool *pool=calloc(1,sizeof(*pool));
    if (pool) {
        pool->model=m;
        if (!pthread_mutex_init(&pool->lock,NULL)) {
            if (!pthread_cond_init(&pool->changed,NULL)) {
                pthread_mutex_lock(&pool->lock);
                while (pool->count<ROUTED_READERS && !pthread_create(&pool->threads[pool->count],NULL,read_worker,pool)) ++pool->count;
                pthread_mutex_unlock(&pool->lock);
                if (pool->count) return m->readers=pool;
                pthread_cond_destroy(&pool->changed);
            }
            pthread_mutex_destroy(&pool->lock);
        }
        free(pool);
    }
    m->readers_disabled=1;
    return NULL;
}
static void close_routed_pool(qx_model *m) {
    routed_pool *pool=m->readers;
    if (!pool) return;
    pthread_mutex_lock(&pool->lock);
    pool->stop=1;
    pthread_cond_broadcast(&pool->changed);
    pthread_mutex_unlock(&pool->lock);
    for (unsigned i=0;i<pool->count;++i) pthread_join(pool->threads[i],NULL);
    for (unsigned i=0;i<AHEAD_LIMIT;++i) if (pool->ahead[i].state) *pool->ahead[i].slot=(routed_slot){0};
    pthread_cond_destroy(&pool->changed);
    pthread_mutex_destroy(&pool->lock);
    for (unsigned i=0;i<ROUTED_READERS;++i) free(pool->bounce[i]);
    free(pool->tail.data);free(pool);m->readers=NULL;
}

static double overlap(double a,double b,double c,double d) {
    double lo=a>c?a:c,hi=b<d?b:d;return hi>lo?hi-lo:0;
}
static void queue_reads(routed_pool *pool,routed_reader workers[ROUTED_READERS]) {
#ifdef QX_PREFILL_PROFILE
    qx_prefill_profile *profile=workers[0].model->profile;
    double start=profile?now():0;
#endif
    pthread_mutex_lock(&pool->lock);
    unsigned total=0;
    for (unsigned hit=0;hit<2;++hit) for (unsigned i=0;i<workers[0].count;++i) {
        routed_read *job=workers[0].jobs+i;
        /* A hit without a destination has no work: the DSP reads its cache slot. */
        if (job->cache_hit!=(int)hit || (hit && !job->data)) continue;
        unsigned bytes=job->record.total,chunk=hit?bytes:miss_chunk(bytes);
        job->left=0; job->failed=0;
        for (unsigned offset=0;offset<bytes;offset+=chunk,++job->left)
            pool->units[total++]=(routed_unit){job,offset,bytes-offset<chunk?bytes-offset:chunk};
    }
    pool->demand=workers;pool->next=0;pool->total=pool->pending=total;
    pthread_cond_broadcast(&pool->changed);
    pthread_mutex_unlock(&pool->lock);
#ifdef QX_PREFILL_PROFILE
    if (profile) profile->reader_dispatch_s+=now()-start;
#endif
}
static int finish_reads(qx_model *m,routed_pool *pool,routed_reader workers[ROUTED_READERS],
                        double compute_start,double compute_end,uint64_t *overlap_us,routed_io *usage) {
    if (pool) {
#ifdef QX_PREFILL_PROFILE
        double start=m->profile?now():0;
#endif
        pthread_mutex_lock(&pool->lock);
        while (pool->pending) pthread_cond_wait(&pool->changed,&pool->lock);
        pool->demand=NULL;
        pthread_mutex_unlock(&pool->lock);
#ifdef QX_PREFILL_PROFILE
        if (m->profile) {
            double waited=now()-start;
            m->profile->reader_wait_s+=waited;
            if (usage) usage->wait_s+=waited;
        }
#endif
    }
    double lo=0,hi=0;
    int rc=0;
    for (unsigned i=0;i<ROUTED_READERS;++i) {
        routed_reader *r=workers+i;
        if (!r->start) continue;
        if (!lo || r->start<lo) lo=r->start;
        if (r->end>hi) hi=r->end;
        m->stats.compact_read_bytes+=r->bytes;
        m->cache.read_bytes+=r->bytes;
        if (usage) {
            usage->pack_bytes+=r->bytes;
            usage->pack_ranges+=r->ranges;
        }
        if (!rc) rc=r->rc;
    }
    /* All readers start when the batch is queued, so their busy time is the single span lo..hi. */
    double wall=hi-lo;
    m->stats.compact_read_seconds+=wall;
    m->stats.routed_read_wall_us+=(uint64_t)(wall*1e6);
#ifdef QX_PREFILL_PROFILE
    if (m->profile) {
        if (pool) m->profile->reader_wall_us+=(uint64_t)(wall*1e6);
        else m->profile->serial_reader_s+=wall;
        if (usage) usage->reader_wall_us+=(uint64_t)(wall*1e6);
    }
#endif
    *overlap_us=(uint64_t)(overlap(compute_start,compute_end,lo,hi)*1e6);
    return rc;
}
/* Nonzero only for exact, ordered hints. Never extend next-layer guesses. */
static unsigned exact_suffix(const qg_reply *reply) {
    unsigned n=reply->value[QG_REPLY_PREDICT];
    return reply->value[QG_REPLY_SAME_LAYER]==1 && n<=QG_VERIFY_AHEAD ? n : 0;
}
static void queue_ahead(qx_model *m,const qg_reply *reply);
/* Under the pool lock. Never expose a partially filled or failed slot. */
static void publish_ahead(qx_model *m,routed_ahead *a) {
    if (a->state!=AHEAD_DONE) return;
    if (a->rc) *a->slot=(routed_slot){0};
    else {
        a->slot->valid=ROUTED_PREFETCHED;
        m->cache.read_bytes+=a->bytes;
        m->stats.compact_read_bytes+=a->bytes;
    }
    a->state=AHEAD_FREE;
}
/* A job without data needs a cache slot. Without one, read_layer reads nothing and returns ROUTED_NO_SLOT. */
enum { ROUTED_NO_SLOT=-3 };
static int read_layer(qx_model *m,const qg_reply *reply,routed_read jobs[QG_TOP],int run_ready,routed_io *usage) {
    ++m->cache.batch;
    /* Reserve current hits before the first miss can evict one of them.
       Protect the nearest future hits that fit alongside every demand. */
    unsigned n=exact_suffix(reply);
    if (n && m->layer<40 && m->cache.record_bytes[m->layer]) {
        const uint8_t *ids=(const uint8_t *)(reply->value+QG_REPLY_PREDICT+1);
        size_t stride; unsigned slots;
        routed_cache_layer(&m->cache,m->layer,m->cache.record_bytes[m->layer],&stride,&slots);
        if (slots<reply->count+n) n=slots>reply->count?slots-reply->count:0;
        for (unsigned i=0;i<reply->count+n;++i) {
            unsigned e=i<reply->count?jobs[i].expert:ids[i-reply->count];
            routed_slot *slot=routed_cache_find(&m->cache,m->layer,e);
            if (slot && slot->valid!=ROUTED_PREFETCHING) slot->batch=m->cache.batch;
        }
    }
    for (unsigned i=0;i<reply->count;++i) {
        routed_read *j=jobs+i;
        j->cache_slot=routed_cache_slot(&m->cache,m->layer,j->expert,j->record.total,&j->cache_hit);
        if (!j->cache_slot && !j->data) return ROUTED_NO_SLOT;
    }
    int work=0;
    for (unsigned i=0;i<reply->count;++i) {
        routed_read *j=jobs+i;
        if (!j->cache_hit || j->data) work=1;
#ifdef QX_PREFILL_PROFILE
        if (j->cache_hit && j->cache_slot->valid==ROUTED_REPLAY_VALID) {
            j->cache_slot->valid=1;
            if (usage) {
                ++usage->replay_hits;
                usage->replay_bytes+=j->record.total;
            }
        }
#endif
        if (run_ready) {
            if (j->cache_hit) {++m->cache.hits;m->cache.hit_bytes+=j->record.total;}
            else ++m->cache.misses;
        }
    }
    /* The host pins cache hits in place. Without a read or a stage
       copy, READY would just move work from RESUME to an extra RPC. */
    int early=!jobs[0].data && exact_suffix(reply);
    if (!work) {
        /* A hot leading pair may be the first request after prefill.
           Start the exact reads before handing the pins to the DSP. */
        if (early && open_routed_pool(m)) queue_ahead(m,reply);
        return 0;
    }
    routed_reader workers[ROUTED_READERS]={0};
    for (unsigned i=0;i<ROUTED_READERS;++i)
        workers[i]=(routed_reader){.model=m,.jobs=jobs,.layer=m->layer,.count=reply->count};
    routed_pool *pool=open_routed_pool(m);
    if (pool) {
        queue_reads(pool,workers);
        /* All primary slots are reserved. As soon as the last demand
           range is claimed, idle readers may start the exact suffix. */
        if (early) queue_ahead(m,reply);
    }
    else {
        routed_reader *r=workers;
        uint8_t *bounce=NULL; size_t bounce_bytes=0;
        r->bounce=&bounce; r->bounce_bytes=&bounce_bytes;
        r->start=now();
        for (unsigned j=0;j<reply->count && !r->rc;++j) {
            jobs[j].left=1; jobs[j].failed=0;
            r->rc=read_unit(r,jobs+j,0,jobs[j].record.total);
            finish_job(jobs+j,r->rc);
        }
        r->end=now();
        free(bounce);
    }
    /* A verifier offers only its shared expert. Keep the existing
       ordinary-decode hit counters separate and never spend a round
       trip after a synchronous read, a slab refill or a hot prefix. */
    if (pool && !usage && !jobs[0].data && reply->value[QG_REPLY_READY]==1) run_ready=1;
    double ready_start=now();int rc=0;uint32_t ready=0;
    if (run_ready && reply->value[QG_REPLY_READY]) {
        qg_request p={.layer=m->epoch,.start=m->position,.id=reply->ticket};
        rc=rpc(m,QG_ROUTED_READY,p,0,&ready,sizeof(ready));
        if (!rc && ready!=reply->value[QG_REPLY_READY]) rc=-1;
    }
    double ready_end=now();
    uint64_t overlap_us;
    int read_status=finish_reads(m,pool,workers,ready_start,ready_end,&overlap_us,usage);
    if (early && pool) {
        /* Fold completed records into this RESUME without waiting for
           any outstanding ones. pin_references stops at the first gap. */
        pthread_mutex_lock(&pool->lock);
        for (unsigned i=0;i<AHEAD_LIMIT;++i) publish_ahead(m,pool->ahead+i);
        pthread_mutex_unlock(&pool->lock);
    }
    if (run_ready && reply->value[QG_REPLY_READY]) {
        m->stats.routed_ready_rpc_us+=(uint64_t)((ready_end-ready_start)*1e6);
        m->stats.routed_overlap_us+=overlap_us;
        m->stats.routed_ready_experts+=ready;
    }
    return rc ? rc : read_status;
}
static int apply_ack(qx_model *m,const qg_layer_ack *ack,routed_read jobs[QG_TOP],unsigned first,unsigned n) {
    if (ack->count!=n || ack->dropped>QG_ROUTED_SLOTS) return -1;
    for (unsigned i=0;i<ack->dropped;++i) {
        unsigned slot=ack->drop[i].slot;
        if (slot<QG_FIXED_SLOTS || slot>=QG_BANKS) return -1;
        host_bank *b=m->bank+slot;
        if (!b->bytes || b->key!=ack->drop[i].key || b->group!=QG_COPY_ROUTED) return -1;
        m->copy_bytes[QG_COPY_ROUTED]-=b->bytes;m->bank_bytes[1]-=b->bytes;
        ++m->stats.compact_evictions;m->stats.compact_evicted_bytes+=b->bytes;*b=(host_bank){0};
    }
    for (unsigned i=0;i<n;++i) {
        unsigned slot=ack->slot[i];expert_record *r=&jobs[first+i].record;
        if (slot<QG_FIXED_SLOTS || slot>=QG_BANKS || m->bank[slot].bytes) return -1;
        m->bank[slot]=(host_bank){.bytes=r->total,.key=r->spec.key,.group=QG_COPY_ROUTED};
        m->copy_bytes[QG_COPY_ROUTED]+=r->total;m->bank_bytes[1]+=r->total;
        ++m->stats.compact_uploads;
        m->stats.compact_upload_bytes+=r->total;m->stats.routed_rpc_bytes+=r->total;
    }
    uint64_t live=m->copy_bytes[0]+m->copy_bytes[1]+m->copy_bytes[2];
    if (live>m->stats.copy_peak_bytes) m->stats.copy_peak_bytes=live;
    return 0;
}
static int publish_reads(qx_model *m,const qg_reply *reply,routed_read jobs[QG_TOP],qg_request p) {
    for (unsigned first=0;first<reply->count;) {
        unsigned n=0,bytes=0;uint8_t *buf=payload(m);
        while (first+n<reply->count) {
            routed_read *j=jobs+first+n;unsigned size=j->record.total;
            if (4+sizeof(qg_bank_spec)+size>QX_HMX_SLOT_BYTES-sizeof(qg_request)-bytes) break;
            memcpy(buf+bytes,&size,4);bytes+=4;
            memcpy(buf+bytes,&j->record.spec,sizeof(j->record.spec));bytes+=sizeof(j->record.spec);
            memcpy(buf+bytes,j->data,size);bytes+=size;++n;
        }
        if (!n) return -1;
        qg_layer_ack ack;
        p.src=first; p.rows=n;
        TRY(rpc(m,QG_ROUTED_PUBLISH,p,bytes,&ack,sizeof(ack)));
        TRY(apply_ack(m,&ack,jobs,first,n));
        ++m->stats.routed_groups;first+=n;
    }
    return 0;
}
/* Release the pins of the last resume when its reply arrives. A slot that changed meanwhile fails the call. */
static int release_pins(qx_model *m) {
    int rc=0;
    for (unsigned i=0;i<m->pin_count;++i)
        if (routed_cache_unpin(m->pins[i].slot,m->pins[i].generation)) rc=-1;
    m->pin_count=0;
    return rc;
}
static int pin_record(qx_model *m,uint8_t *out,routed_slot *slot,const expert_record *record) {
    uint32_t generation;
    if (m->pin_count>=QG_RESUME_REFS || routed_cache_pin(slot,&generation)) return -1;
    m->pins[m->pin_count].slot=slot;
    m->pins[m->pin_count++].generation=generation;
    qg_expert_ref r={.spec=record->spec,.fd=m->cache.fd[m->layer],
                     .extent=routed_cache_extent(&m->cache,m->layer),
                     .offset=(uint32_t)routed_cache_offset(&m->cache,m->layer,slot),.length=record->total};
    memcpy(out,&r,sizeof(r));
    return 0;
}
/* Keep the wait first. Additional hits may stop anywhere but cannot skip a
   missing expert, otherwise the DSP could suspend with a live reference. */
static int pin_references(qx_model *m,const qg_reply *reply,routed_read jobs[QG_TOP],unsigned prefix,unsigned *bytes) {
    if (m->pin_count) return -1;
    uint8_t *out=(uint8_t *)payload(m)+prefix;
    for (unsigned i=0;i<reply->count;++i)
        if (pin_record(m,out+i*sizeof(qg_expert_ref),jobs[i].cache_slot,&jobs[i].record)) goto fail;
    unsigned extra=prefix?0:exact_suffix(reply);
    const uint8_t *ids=(const uint8_t *)(reply->value+QG_REPLY_PREDICT+1);
    for (unsigned i=0;i<extra && m->pin_count<QG_RESUME_REFS;++i) {
        routed_slot *slot=routed_cache_find(&m->cache,m->layer,ids[i]);
        if (!slot || slot->valid==ROUTED_PREFETCHING) break;
        expert_record record;
        if (describe_expert(m,ids[i],&record) || record.total!=m->cache.record_bytes[m->layer] ||
            pin_record(m,out+m->pin_count*sizeof(qg_expert_ref),slot,&record)) goto fail;
        if (slot->valid==ROUTED_PREFETCHED) { slot->valid=1; ++m->stats.prefetch_used; }
        slot->batch=m->cache.batch;
        ++m->stats.routed_reads;
    }
    *bytes=m->pin_count*sizeof(qg_expert_ref);
    ++m->stats.routed_groups;
    return 0;
fail:
    release_pins(m);return -1;
}
/* With resume, the cache slot references go to the payload for the caller's resume, *resume holds their bytes,
   and no publish RPC or copy runs. Without a slot for each expert, or without resume, the experts are published
   (from the mapped stage when it fits, else inline) and *resume stays zero. */
static int refill_layer(qx_model *m,const qg_reply *reply,int run_ready,qg_request publish,
                        uint64_t *generation,routed_io *usage,unsigned *resume) {
    if (!reply->count || reply->count>QG_TOP || reply->value[QG_REPLY_READY]>QG_TOP+1-reply->count ||
        m->plan[reply->pc].op!=QG_COMPACT_EXPERT) return -1;
    m->layer=m->plan[reply->pc].p.layer;
    unsigned base=qg_expert_key(m->layer,0),total=0;
    routed_read jobs[QG_TOP];
    for (unsigned i=0;i<reply->count;++i) {
        unsigned key=reply->value[i];
        if (key<base || key>=base+QG_EXPERTS || find_bank(m,key)!=QG_BANKS) return -1;
        for (unsigned j=0;j<i;++j) if (key==reply->value[j]) return -1;
        jobs[i].expert=key-base;TRY(describe_expert(m,jobs[i].expert,&jobs[i].record));
        if (jobs[i].record.total>QG_COPY_ROUTED_LIMIT-total) return -1;
        total+=jobs[i].record.total;
    }
    if (usage) usage->logical_bytes+=total;
    ++m->stats.routed_batches;m->stats.routed_reads+=reply->count;
    if (total>m->stats.routed_peak_batch) m->stats.routed_peak_batch=total;
    int ran_ready=0;
    int allow_refs=resume!=NULL;
    if (generation && allow_refs) {
        /* Slabs can consume the v5 tiled expert directly from VTCM. Keep
           the original mapped stage for other record layouts. */
        for (unsigned i=0;i<reply->count;++i) {
            const uint32_t *t=jobs[i].record.spec.type;
            if (t[0]!=QX_TYPE_Q2_K_TILED || t[1]!=t[0] ||
                (t[2]!=QX_TYPE_Q3_K_TILED && t[2]!=QX_TYPE_Q4_K_TILED)) allow_refs=0;
        }
    }
    if (resume) *resume=0;
    if (allow_refs) {
        for (unsigned i=0;i<reply->count;++i) jobs[i].data=NULL;
        int rc=read_layer(m,reply,jobs,run_ready,usage);
        if (rc!=ROUTED_NO_SLOT) return rc ? rc : pin_references(m,reply,jobs,generation?sizeof(*generation):0,resume);
    }
    unsigned wire=total+reply->count*(4+sizeof(qg_bank_spec));
    int can_map=generation && stage_fits(m,wire);
    if (can_map && !m->stage_disabled) {
        void *base=NULL;
        if (!begin_stage(m,&base)) {
            uint8_t *dst=base;
            for (unsigned i=0;i<reply->count;++i) {
                expert_record *r=&jobs[i].record;
                memcpy(dst,&r->total,4);dst+=4;
                memcpy(dst,&r->spec,sizeof(r->spec));dst+=sizeof(r->spec);
                jobs[i].data=dst;dst+=r->total;
            }
            TRY(read_layer(m,reply,jobs,run_ready,usage));ran_ready=1;
            qx_bank_span span;
            if (!qx_hmx_bank_publish(m->route_stage,wire) && !qx_hmx_bank_slice(m->route_stage,0,wire,&span)) {
                /* A failed RPC can leave a live lease until reset. */
                m->route_stage_pending=1;
                qg_request p=publish;
                p.rows=reply->count; p.flag=QG_PUBLISH_SHARED;
                memcpy(payload(m),&span,sizeof(span));qg_layer_ack ack;
                TRY(rpc(m,QG_ROUTED_PUBLISH,p,sizeof(span),&ack,sizeof(ack)));
                if (ack.dropped || (ack.count && ack.count!=reply->count)) return -1;
                if (ack.count) {
                    for (unsigned i=0;i<reply->count;++i)
                        if (ack.slot[i]!=QG_BANKS) return -1;
                    if (generation) *generation=span.generation;
                    ++m->stats.routed_groups;
                    return 0;
                }
                m->route_stage_pending=0;
            }
        }
        TRY(disable_stage(m));
    }
    uint8_t *buf=malloc(total);if (!buf) return -2;
    unsigned offset=0;
    for (unsigned i=0;i<reply->count;++i) {jobs[i].data=buf+offset;offset+=jobs[i].record.total;}
    int rc=read_layer(m,reply,jobs,run_ready && !ran_ready,usage);
    if (!rc) rc=publish_reads(m,reply,jobs,publish);
    free(buf);return rc;
}

/* Before an expert wait of a layer is served: drop reads ahead that did not start, join running reads of
   the requested experts, and publish finished reads. A requested prefetched record counts as used.
   Unused prefetched records of the layer become the first victims, so a wrong guess costs one slot. */
static void settle_ahead(qx_model *m,const qg_reply *reply) {
    if (!reply->count || reply->count>QG_TOP) return;
    if (reply->kind!=QG_NEED_EXPERTS || reply->pc>=m->plan_count || m->plan[reply->pc].op!=QG_COMPACT_EXPERT) return;
    unsigned layer=m->plan[reply->pc].p.layer,base=qg_expert_key(layer,0);
    if (layer>=40) return;
    routed_pool *pool=m->readers;
    unsigned future=exact_suffix(reply);
    const uint8_t *ids=(const uint8_t *)(reply->value+QG_REPLY_PREDICT+1);
    if (pool) {
        double start=0;
        pthread_mutex_lock(&pool->lock);
        for (unsigned i=0;i<AHEAD_LIMIT;++i) {
            routed_ahead *a=pool->ahead+i;
            if (a->state==AHEAD_QUEUED) {
                if (a->layer==layer && memchr(ids,(int)a->expert,future)) continue;
                *a->slot=(routed_slot){0};a->state=AHEAD_FREE;++m->stats.prefetch_dropped;
            }
        }
        for (unsigned i=0;i<AHEAD_LIMIT;++i) {
            routed_ahead *a=pool->ahead+i;
            if (a->state==AHEAD_RUNNING && a->layer==layer) {
                unsigned k=0;
                while (k<reply->count && reply->value[k]!=base+a->expert) ++k;
                if (k==reply->count) continue;
                if (!start) start=now();
                while (a->state!=AHEAD_DONE) pthread_cond_wait(&pool->changed,&pool->lock);
                ++m->stats.prefetch_joined;
            }
            publish_ahead(m,a);
        }
        pthread_mutex_unlock(&pool->lock);
        if (start) m->stats.prefetch_join_us+=(uint64_t)((now()-start)*1e6);
    }
    for (unsigned i=0;i<reply->count && i<QG_TOP;++i) {
        if (reply->value[i]<base || reply->value[i]>=base+QG_EXPERTS) continue;
        routed_slot *s=routed_cache_find(&m->cache,layer,reply->value[i]-base);
        if (s && s->valid==ROUTED_PREFETCHED) { s->valid=1;++m->stats.prefetch_used; }
    }
    if (!future) m->stats.prefetch_wasted+=routed_cache_demote(&m->cache,layer);
}
/* A verified batch knows the next group in this layer. A single row
   predicts the next layer instead. Protect cached IDs before reserving
   slots, including on the final layer where there is no next router. */
static void queue_ahead(qx_model *m,const qg_reply *reply) {
    routed_pool *pool=m->readers;
    unsigned n=reply->value[QG_REPLY_PREDICT],same=reply->value[QG_REPLY_SAME_LAYER];
    unsigned layer=m->layer+!same;
    if (!pool || !n || n>(same?QG_VERIFY_AHEAD:QG_PREDICT_MAX) || same>1 || layer>=40) return;
    const uint8_t *ids=(const uint8_t *)(reply->value+QG_REPLY_PREDICT+1);
    /* Demand workers may still be setting valid in finish_job. Protect
       both the initial hit scan and the subsequent reservations. */
    pthread_mutex_lock(&pool->lock);
    for (unsigned i=0;i<n;++i) {
        routed_slot *s=routed_cache_find(&m->cache,layer,ids[i]);
        if (s && s->valid!=ROUTED_PREFETCHING) s->batch=m->cache.batch;
    }
    unsigned free_entry=0,queued=0;
    for (unsigned i=0;i<n;++i) {
        if (routed_cache_find(&m->cache,layer,ids[i])) continue;
        while (free_entry<AHEAD_LIMIT && pool->ahead[free_entry].state) ++free_entry;
        if (free_entry==AHEAD_LIMIT) break;
        qx_pack_record record;
        if (qx_pack_get(m->pack,layer,ids[i],&record) || !record.bytes ||
            record.bytes>QX_HMX_SLOT_BYTES-sizeof(qg_request)-sizeof(qg_bank_spec)) continue;
        int hit;
        routed_slot *slot=routed_cache_slot(&m->cache,layer,ids[i],(unsigned)record.bytes,&hit);
        if (!slot || hit) continue;
        slot->valid=ROUTED_PREFETCHING;
        pool->ahead[free_entry]=(routed_ahead){.slot=slot,.layer=layer,.expert=ids[i],.bytes=(unsigned)record.bytes,.state=AHEAD_QUEUED};
        ++m->stats.prefetch_reads;
        queued=1;
    }
    if (queued) pthread_cond_broadcast(&pool->changed);
    pthread_mutex_unlock(&pool->lock);
}
