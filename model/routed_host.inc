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
    unsigned layer,count,lane,lanes;
    double start,end;
    unsigned bytes;
    int rc;
} routed_reader;

static void *read_lane(void *arg) {
    routed_reader *r=arg;qx_model *m=r->model;
    r->start=now();
    for (unsigned j=r->lane;j<r->count && !r->rc;j+=r->lanes) {
        routed_read *job=r->jobs+j;expert_record *record=&job->record;
        if (job->cache_hit) {
            memcpy(job->data,routed_cache_data(job->cache_slot),record->total);
            continue;
        }
        if (m->pack) r->rc=qx_pack_read(m->pack,r->layer,job->expert,job->data,record->total);
        else {
            unsigned off=0;
            for (unsigned i=0;i<3 && !r->rc;++i) {
                unsigned n=record->bytes[i];
                r->rc=qx_weights_raw(m->trunk,record->tensor[i],(uint64_t)job->expert*n,job->data+off,n);
                off+=n;
            }
        }
        if (!r->rc) {
            r->bytes+=record->total;
            if (job->cache_slot) {
                memcpy(routed_cache_data(job->cache_slot),job->data,record->total);
                job->cache_slot->valid=1;
            }
        }
    }
    r->end=now();return NULL;
}

static double overlap(double a,double b,double c,double d) {
    double lo=a>c?a:c,hi=b<d?b:d;return hi>lo?hi-lo:0;
}
static int read_layer(qx_model *m,const qg_reply *reply,routed_read jobs[QG_TOP],int run_ready) {
    ++m->cache.batch;
    for (unsigned i=0;i<reply->count;++i) {
        routed_read *j=jobs+i;
        j->cache_slot=routed_cache_slot(&m->cache,m->layer,j->expert,j->record.total,&j->cache_hit);
        if (run_ready && m->cache.report) {
            if (j->cache_hit) {++m->cache.hits;m->cache.hit_bytes+=j->record.total;}
            else ++m->cache.misses;
        }
    }
    const unsigned lanes=reply->count>1?2:1;
    routed_reader workers[2]={0};pthread_t threads[2];int launched[2]={0};
    for (unsigned i=0;i<lanes;++i) {
        workers[i]=(routed_reader){.model=m,.jobs=jobs,.layer=m->layer,.count=reply->count,.lane=i,.lanes=lanes};
        if (!pthread_create(threads+i,NULL,read_lane,workers+i)) launched[i]=1;
        else read_lane(workers+i);
    }
    double ready_start=now();int rc=0;uint32_t ready=0;
    if (run_ready && reply->value[QG_TOP]) {
        qg_request p={.layer=m->epoch,.start=m->position,.id=reply->ticket};
        rc=rpc(m,QG_ROUTED_READY,p,0,&ready,sizeof(ready));
        if (!rc && ready!=reply->value[QG_TOP]) rc=-1;
    }
    double ready_end=now();
    for (unsigned i=0;i<lanes;++i) if (launched[i]) pthread_join(threads[i],NULL);
    double lo=workers[0].start,hi=workers[0].end,concurrent=0,io=0;
    for (unsigned i=0;i<lanes;++i) {
        routed_reader *r=workers+i;
        if (r->start<lo) lo=r->start;
        if (r->end>hi) hi=r->end;
        m->stats.compact_read_bytes+=r->bytes;
        m->cache.read_bytes+=r->bytes;
        io+=r->end-r->start;
        concurrent+=overlap(ready_start,ready_end,r->start,r->end);
        if (!rc) rc=r->rc;
    }
    if (lanes==2) {
        double a=workers[0].start>workers[1].start?workers[0].start:workers[1].start;
        double b=workers[0].end<workers[1].end?workers[0].end:workers[1].end;
        concurrent-=overlap(ready_start,ready_end,a,b);
        if (b>a) io-=b-a;
    }
    m->stats.compact_read_seconds+=io;
    m->stats.routed_read_wall_us+=(uint64_t)((hi-lo)*1e6);
    if (run_ready && reply->value[QG_TOP]) {
        m->stats.routed_ready_rpc_us+=(uint64_t)((ready_end-ready_start)*1e6);
        m->stats.routed_overlap_us+=(uint64_t)((concurrent>0?concurrent:0)*1e6);
        m->stats.routed_ready_experts+=ready;
    }
    return rc;
}
static int apply_ack(qx_model *m,const qg_layer_ack *ack,routed_read jobs[QG_TOP],unsigned first,unsigned n,int mapped) {
    if (ack->count!=n || ack->dropped>QG_ROUTED_SLOTS) return -1;
    for (unsigned i=0;i<ack->dropped;++i) {
        unsigned slot=ack->drop[i].slot;
        if (slot<QG_FIXED_SLOTS || slot>=QG_BANKS) return -1;
        host_bank *b=m->bank+slot;
        if (b->mapped || !b->bytes || b->key!=ack->drop[i].key || b->group!=QG_COPY_ROUTED) return -1;
        m->copy_bytes[QG_COPY_ROUTED]-=b->bytes;m->bank_bytes[1]-=b->bytes;
        ++m->stats.compact_evictions;m->stats.compact_evicted_bytes+=b->bytes;*b=(host_bank){0};
    }
    for (unsigned i=0;i<n;++i) {
        unsigned slot=ack->slot[i];expert_record *r=&jobs[first+i].record;
        if (slot<QG_FIXED_SLOTS || slot>=QG_BANKS || m->bank[slot].bytes) return -1;
        m->bank[slot]=(host_bank){.bytes=r->total,.key=r->spec.key,.group=QG_COPY_ROUTED};
        m->copy_bytes[QG_COPY_ROUTED]+=r->total;m->bank_bytes[1]+=r->total;
        ++m->stats.compact_uploads;
        if (mapped) m->stats.routed_staged_bytes+=r->total;
        else {m->stats.compact_upload_bytes+=r->total;m->stats.routed_rpc_bytes+=r->total;}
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
        }
        if (!n) return -1;
        qg_layer_ack ack;qg_request p={.layer=m->epoch,.start=m->position,.id=reply->ticket,.src=first,.rows=n};
        TRY(rpc(m,QG_ROUTED_PUBLISH,p,bytes,&ack,sizeof(ack)));
        TRY(apply_ack(m,&ack,jobs,first,n,0));
        ++m->stats.routed_groups;first+=n;
    }
    return 0;
}
static int refill_layer(qx_model *m,const qg_reply *reply) {
    if (!reply->count || reply->count>QG_TOP || reply->value[QG_TOP]>QG_TOP+1-reply->count ||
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
    ++m->stats.routed_batches;m->stats.routed_reads+=reply->count;
    if (total>m->stats.routed_peak_batch) m->stats.routed_peak_batch=total;
    unsigned wire=total+reply->count*(4+sizeof(qg_bank_spec));
    const char *map=getenv("QX_ROUTED_MAP");
    int can_map=stage_fits(m,wire) && (!map || strcmp(map,"0"));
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
            TRY(read_layer(m,reply,jobs,1));ran_ready=1;
            qx_bank_span span;
            if (!qx_hmx_bank_publish(m->route_stage,wire) && !qx_hmx_bank_slice(m->route_stage,0,wire,&span)) {
                qg_request p={.layer=m->epoch,.start=m->position,.id=reply->ticket,.rows=reply->count,.flag=1};
                memcpy(payload(m),&span,sizeof(span));qg_layer_ack ack;
                TRY(rpc(m,QG_ROUTED_PUBLISH,p,sizeof(span),&ack,sizeof(ack)));
                if (ack.count) {
                    TRY(apply_ack(m,&ack,jobs,0,reply->count,1));
                    ++m->stats.routed_groups;return 0;
                }
            }
        }
        TRY(disable_stage(m));
    }
    uint8_t *buf=malloc(total);if (!buf) return -2;
    unsigned offset=0;
    for (unsigned i=0;i<reply->count;++i) {jobs[i].data=buf+offset;offset+=jobs[i].record.total;}
    int rc=read_layer(m,reply,jobs,!ran_ready);
    if (!rc) rc=publish_reads(m,reply,jobs);
    free(buf);return rc;
}
