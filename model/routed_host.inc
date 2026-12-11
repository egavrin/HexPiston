typedef struct {
    expert_record record;
    unsigned expert;
    uint8_t *data;
    routed_slot *cache_slot;
    int cache_hit;
} routed_read;
typedef struct {
    qx_model *model;
    routed_read *jobs;
    unsigned layer,count;
    double start,end;
    unsigned bytes,ranges;
    int rc;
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

/* A miss lands in its aligned cache slot, which the pack reads directly, and then goes to the stage. */
static uint8_t *read_destination(const routed_read *job) {
    return job->cache_slot ? routed_cache_data(job->cache_slot) : job->data;
}
static void finish_read_job(routed_reader *r,routed_read *job) {
    r->bytes+=job->record.total;
    if (job->cache_slot) {
        if (job->data) memcpy(job->data,routed_cache_data(job->cache_slot),job->record.total);
        job->cache_slot->valid=1;
    }
}
static int read_job(routed_reader *r,routed_read *job) {
    unsigned bytes=job->record.total;
    if (job->cache_hit) {
        memcpy(job->data,routed_cache_data(job->cache_slot),bytes);
        return 0;
    }
    TRY(qx_pack_read(r->model->pack,r->layer,job->expert,read_destination(job),bytes));
    ++r->ranges;
    finish_read_job(r,job);
    return 0;
}

static unsigned read_run_count(const routed_read *jobs,unsigned count) {
    unsigned n=1;
    while (n<count && n<QX_PACK_RUN_MAX && !jobs->cache_hit && !jobs[n].cache_hit &&
           jobs[n].expert==jobs[n-1].expert+1) ++n;
    return n;
}
static int read_run(routed_reader *r,routed_read *jobs,unsigned count) {
    if (count>1) {
        void *out[QX_PACK_RUN_MAX];
        for (unsigned i=0;i<count;++i) out[i]=read_destination(jobs+i);
        int rc=qx_pack_read_adjacent(r->model->pack,r->layer,jobs->expert,count,out,jobs->record.total);
        if (rc<0) return rc;
        if (!rc) {
            ++r->ranges;
            for (unsigned i=0;i<count;++i) finish_read_job(r,jobs+i);
            return 0;
        }
    }
    int rc=0;
    for (unsigned i=0;i<count;++i) {
        int result=read_job(r,jobs+i);
        if (!rc) rc=result;
    }
    return rc;
}

/* One reader per routed expert of a layer keeps all flash reads of the layer in flight. */
enum { ROUTED_READERS=QG_TOP };
struct routed_pool {
    pthread_mutex_t lock;
    pthread_cond_t changed;
    pthread_t threads[ROUTED_READERS];
    unsigned count,next,pending;
    int stop;
    routed_reader *demand;
};

static void *read_worker(void *arg) {
    routed_pool *pool=arg;
    pthread_mutex_lock(&pool->lock);
    while (!pool->stop) {
        if (pool->pending && pool->next<pool->demand[0].count) {
            unsigned j=pool->next;
            unsigned self=0;
            while (!pthread_equal(pthread_self(),pool->threads[self])) ++self;
            routed_reader *r=pool->demand+self;
            unsigned n=read_run_count(r->jobs+j,r->count-j);
            pool->next+=n;
            pthread_mutex_unlock(&pool->lock);
            if (!r->start) r->start=now();
            int rc=read_run(r,r->jobs+j,n);
            if (!r->rc) r->rc=rc;
            r->end=now();
            pthread_mutex_lock(&pool->lock);
            pool->pending-=n;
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
    pthread_cond_destroy(&pool->changed);
    pthread_mutex_destroy(&pool->lock);
    free(pool);m->readers=NULL;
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
    pool->demand=workers;pool->next=0;pool->pending=workers[0].count;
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
static int read_layer(qx_model *m,const qg_reply *reply,routed_read jobs[QG_TOP],int run_ready,routed_io *usage) {
    ++m->cache.batch;
    for (unsigned i=0;i<reply->count;++i) {
        routed_read *j=jobs+i;
        j->cache_slot=routed_cache_slot(&m->cache,m->layer,j->expert,j->record.total,&j->cache_hit);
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
    routed_reader workers[ROUTED_READERS]={0};
    for (unsigned i=0;i<ROUTED_READERS;++i)
        workers[i]=(routed_reader){.model=m,.jobs=jobs,.layer=m->layer,.count=reply->count};
    routed_pool *pool=open_routed_pool(m);
    if (pool) queue_reads(pool,workers);
    else {
        routed_reader *r=workers;
        r->start=now();
        for (unsigned j=0;j<reply->count && !r->rc;++j) r->rc=read_job(r,jobs+j);
        r->end=now();
    }
    double ready_start=now();int rc=0;uint32_t ready=0;
    if (run_ready && reply->value[QG_REPLY_READY]) {
        qg_request p={.layer=m->epoch,.start=m->position,.id=reply->ticket};
        rc=rpc(m,QG_ROUTED_READY,p,0,&ready,sizeof(ready));
        if (!rc && ready!=reply->value[QG_REPLY_READY]) rc=-1;
    }
    double ready_end=now();
    uint64_t overlap_us;
    int read_status=finish_reads(m,pool,workers,ready_start,ready_end,&overlap_us,usage);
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
/* With resume, a mapped stage goes back in *resume for the caller's resume, and no publish RPC runs.
   Otherwise *resume keeps zero length. */
static int refill_layer(qx_model *m,const qg_reply *reply,int run_ready,qg_request publish,
                        uint64_t *generation,routed_io *usage,qx_bank_span *resume) {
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
    unsigned wire=total+reply->count*(4+sizeof(qg_bank_spec));
    int can_map=stage_fits(m,wire);
    int ran_ready=0;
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
                if (resume) {
                    *resume=span;
                    ++m->stats.routed_groups;
                    return 0;
                }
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
