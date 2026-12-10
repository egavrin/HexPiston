typedef struct {
    expert_record record;
    unsigned expert;
    uint8_t *data;
    routed_slot *cache_slot;
    int cache_hit,shared_revisit;
} routed_read;
typedef struct {
    qx_model *model;
    routed_read *jobs;
    unsigned layer,count;
    double start,end;
    unsigned bytes,copy_bytes,revisit_bytes;
    int rc;
} routed_reader;

static int read_job(routed_reader *r,routed_read *job) {
    unsigned bytes=job->record.total;
    if (job->cache_hit) {
        memcpy(job->data,routed_cache_data(job->cache_slot),bytes);
        r->copy_bytes+=bytes;
        return 0;
    }
    TRY(qx_pack_read(r->model->pack,r->layer,job->expert,job->data,bytes));
    r->bytes+=bytes;
    if (job->shared_revisit) r->revisit_bytes+=bytes;
    if (job->cache_slot) {
        memcpy(routed_cache_data(job->cache_slot),job->data,bytes);
        job->cache_slot->valid=1;
        r->copy_bytes+=bytes;
    }
    return 0;
}

struct routed_pool {
    pthread_mutex_t lock;
    pthread_cond_t changed;
    pthread_t threads[2];
    unsigned count,next,pending;
    int stop;
    routed_reader *demand;
};

static void *read_worker(void *arg) {
    routed_pool *pool=arg;
    pthread_mutex_lock(&pool->lock);
    while (!pool->stop) {
        if (pool->pending && pool->next<pool->demand[0].count) {
            unsigned j=pool->next++;
            routed_reader *r=pool->demand+(pthread_equal(pthread_self(),pool->threads[0])?0:1);
            pthread_mutex_unlock(&pool->lock);
            if (!r->start) r->start=now();
            int rc=read_job(r,r->jobs+j);
            if (!r->rc) r->rc=rc;
            r->end=now();
            pthread_mutex_lock(&pool->lock);
            --pool->pending;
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
                while (pool->count<2 && !pthread_create(&pool->threads[pool->count],NULL,read_worker,pool)) ++pool->count;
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
static int read_layer(qx_model *m,const qg_reply *reply,routed_read jobs[QG_TOP],int run_ready) {
    ++m->cache.batch;
    for (unsigned i=0;i<reply->count;++i) {
        routed_read *j=jobs+i;
        j->cache_slot=routed_cache_slot(&m->cache,m->layer,j->expert,j->record.total,&j->cache_hit);
        if (run_ready) {
            if (j->cache_hit) {++m->cache.hits;m->cache.hit_bytes+=j->record.total;}
            else ++m->cache.misses;
        }
    }
    routed_reader workers[2]={0};
    for (unsigned i=0;i<2;++i)
        workers[i]=(routed_reader){.model=m,.jobs=jobs,.layer=m->layer,.count=reply->count};
    routed_pool *pool=open_routed_pool(m);
    if (pool) {
        pthread_mutex_lock(&pool->lock);
        pool->demand=workers;pool->next=0;pool->pending=reply->count;
        pthread_cond_broadcast(&pool->changed);
        pthread_mutex_unlock(&pool->lock);
    } else {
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
    if (pool) {
        pthread_mutex_lock(&pool->lock);
        while (pool->pending) pthread_cond_wait(&pool->changed,&pool->lock);
        pool->demand=NULL;
        pthread_mutex_unlock(&pool->lock);
    }
    m->stats.routed_demand_wait_us+=(uint64_t)((now()-ready_end)*1e6);
    double lo=now(),hi=0,concurrent=0,io=0;
    for (unsigned i=0;i<2;++i) {
        routed_reader *r=workers+i;
        if (!r->start) continue;
        if (r->start<lo) lo=r->start;
        if (r->end>hi) hi=r->end;
        m->stats.compact_read_bytes+=r->bytes;
        m->cache.read_bytes+=r->bytes;
        m->stats.routed_graph_host_copy_bytes+=r->copy_bytes;
        m->stats.routed_shared_reread_bytes+=r->revisit_bytes;
        io+=r->end-r->start;
        concurrent+=overlap(ready_start,ready_end,r->start,r->end);
        if (!rc) rc=r->rc;
    }
    if (workers[0].start && workers[1].start) {
        double a=workers[0].start>workers[1].start?workers[0].start:workers[1].start;
        double b=workers[0].end<workers[1].end?workers[0].end:workers[1].end;
        concurrent-=overlap(ready_start,ready_end,a,b);
        if (b>a) io-=b-a;
    }
    m->stats.compact_read_seconds+=io;
    m->stats.routed_read_wall_us+=(uint64_t)((hi-lo)*1e6);
    if (run_ready && reply->value[QG_REPLY_READY]) {
        m->stats.routed_ready_rpc_us+=(uint64_t)((ready_end-ready_start)*1e6);
        m->stats.routed_overlap_us+=(uint64_t)((concurrent>0?concurrent:0)*1e6);
        m->stats.routed_ready_experts+=ready;
    }
    return rc;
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
        m->stats.routed_dsp_copy_bytes+=r->total;
        m->stats.compact_upload_bytes+=r->total;m->stats.routed_rpc_bytes+=r->total;
    }
    uint64_t live=m->copy_bytes[0]+m->copy_bytes[1]+m->copy_bytes[2];
    if (live>m->stats.copy_peak_bytes) m->stats.copy_peak_bytes=live;
    return 0;
}
static int publish_reads(qx_model *m,const qg_reply *reply,routed_read jobs[QG_TOP]) {
    for (unsigned first=0;first<reply->count;) {
        unsigned n=0,bytes=0;uint8_t *buf=payload(m);
        while (first+n<reply->count) {
            routed_read *j=jobs+first+n;unsigned size=j->record.total;
            if (4+sizeof(qg_bank_spec)+size>QX_HMX_SLOT_BYTES-sizeof(qg_request)-bytes) break;
            memcpy(buf+bytes,&size,4);bytes+=4;
            memcpy(buf+bytes,&j->record.spec,sizeof(j->record.spec));bytes+=sizeof(j->record.spec);
            memcpy(buf+bytes,j->data,size);bytes+=size;++n;
            m->stats.routed_graph_host_copy_bytes+=size;
        }
        if (!n) return -1;
        qg_layer_ack ack;qg_request p={.layer=m->epoch,.start=m->position,.id=reply->ticket,.src=first,.rows=n};
        ++m->stats.routed_publish_calls;
        TRY(rpc(m,QG_ROUTED_PUBLISH,p,bytes,&ack,sizeof(ack)));
        TRY(apply_ack(m,&ack,jobs,first,n));
        ++m->stats.routed_groups;first+=n;
    }
    return 0;
}
static int refill_layer(qx_model *m,const qg_reply *reply,int run_ready) {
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
        unsigned e=jobs[i].expert;
        jobs[i].shared_revisit=!!(m->shared_seen[m->layer][e/32]&(UINT32_C(1)<<(e%32)));
        m->stats.routed_shared_revisits+=jobs[i].shared_revisit;
        if (jobs[i].record.total>QG_COPY_ROUTED_LIMIT-total) return -1;
        total+=jobs[i].record.total;
    }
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
            TRY(read_layer(m,reply,jobs,run_ready));ran_ready=1;
            qx_bank_span span;
            if (!qx_hmx_bank_publish(m->route_stage,wire) && !qx_hmx_bank_slice(m->route_stage,0,wire,&span)) {
                qg_request p={.layer=m->epoch,.start=m->position,.id=reply->ticket,.rows=reply->count,.flag=QG_PUBLISH_SHARED};
                memcpy(payload(m),&span,sizeof(span));qg_layer_ack ack;
                /* A failed RPC can leave a live lease until reset. */
                m->route_stage_pending=1;
                ++m->stats.routed_publish_calls;
                TRY(rpc(m,QG_ROUTED_PUBLISH,p,sizeof(span),&ack,sizeof(ack)));
                if (ack.dropped || (ack.count && ack.count!=reply->count)) return -1;
                if (ack.count) {
                    for (unsigned i=0;i<reply->count;++i) {
                        if (ack.slot[i]!=QG_BANKS) return -1;
                        unsigned e=jobs[i].expert;
                        m->shared_seen[m->layer][e/32]|=UINT32_C(1)<<(e%32);
                    }
                    ++m->stats.routed_groups;++m->stats.routed_shared_groups;
                    m->stats.routed_shared_bytes+=total;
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
    int rc=read_layer(m,reply,jobs,run_ready && !ran_ready);
    if (!rc) rc=publish_reads(m,reply,jobs);
    free(buf);return rc;
}
