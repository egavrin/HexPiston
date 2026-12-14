/* A slab scans expert IDs once. Give its completed reads a range of LRU
   ages ordered by prompt use, so the last numeric IDs cannot evict all the
   hot rows. Outstanding prefetches and subsequent decode hits stay newer.
   Pins and generation numbers are independent of the replacement order. */
static void slab_rank_slots(routed_cache *c,const qg_slab_reply *r,uint64_t floor,unsigned extent) {
    for (unsigned i=0;i<r->step.count;++i) {
        unsigned rank=r->priority[i];
        if (!rank || rank>=extent) continue;
        unsigned id=r->step.value[i]-qg_expert_key(r->layer,0);
        routed_slot *s=routed_cache_find(c,r->layer,id);
        if (s && s->valid==1) s->batch=floor+rank;
    }
}
static int slab_read_rpc(qx_model *m,unsigned op,qg_request p,unsigned bytes,qg_slab_reply *reply,
                         routed_pool *pool,routed_reader batch,routed_io *usage) {
    /* Readers write only to reserved host cache slots. The mapped stage stays read-only. */
    routed_reader workers[ROUTED_READERS];
    for (unsigned i=0;i<ROUTED_READERS;++i) workers[i]=batch;
    queue_reads(pool,workers);
    double start=now();
    int rc=rpc(m,op,p,bytes,reply,sizeof(*reply));
    double end=now();
    uint64_t overlap_us;
    /* A failed read leaves an invalid slot for the next demand read to retry. */
    finish_reads(m,pool,workers,start,end,&overlap_us,usage);
    m->stats.routed_overlap_us+=overlap_us;
#ifdef QX_PREFILL_PROFILE
    if (usage) usage->overlap_us+=overlap_us;
#endif
    return rc;
}
/* Reader spans can cross an arbitrary number of graph calls. Count their
   union, including a range that is still running at either boundary. */
static ahead_stats slab_activity(routed_pool *pool) {
    if (!pool) return (ahead_stats){0};
    pthread_mutex_lock(&pool->lock);
    ahead_stats x=pool->activity;
    if (pool->active) x.seconds+=now()-pool->active_since;
    pthread_mutex_unlock(&pool->lock);
    return x;
}

/* The last RPC can return before unused next-layer guesses finish. */
static void drain_slab_reads(qx_model *m) {
    routed_pool *pool=m->readers;
    if (!pool) return;
    pthread_mutex_lock(&pool->lock);
    pool->tail.next=QG_EXPERTS;
    while (pool->active || next_ahead(pool)) pthread_cond_wait(&pool->changed,&pool->lock);
    for (unsigned i=0;i<AHEAD_LIMIT;++i) publish_ahead(m,pool->ahead+i);
    m->cache.read_bytes+=pool->tail.unused;
    m->stats.compact_read_bytes+=pool->tail.unused;
    free(pool->tail.data);
    pool->tail=(slab_tail){0};
    pthread_mutex_unlock(&pool->lock);
}

/* Long prompts visit most experts in ascending order. During the next
   layer's dense work the readers can already fetch its first records. */
static void queue_slab_head(qx_model *m,unsigned count) {
    if (count<1024 || m->layer>=39) return;
    qg_reply hint={0};
    hint.value[QG_REPLY_PREDICT]=QG_PREDICT_MAX;
    uint8_t *ids=(uint8_t *)(hint.value+QG_REPLY_PREDICT+1);
    for (unsigned i=0;i<QG_PREDICT_MAX;++i) ids[i]=i;
    queue_ahead(m,&hint);
    routed_pool *pool=m->readers;
    unsigned stride=m->cache.record_bytes[m->layer+1];
    if (!pool || !stride || stride%ROUTED_SLOT_ALIGN) return;
    pthread_mutex_lock(&pool->lock);
    slab_tail *t=&pool->tail;
    t->next=QG_EXPERTS;
    /* Never block a layer transition on an optional read or recycle
       its source while another thread is copying it. */
    if (!t->users && (!t->data || t->stride==stride)) {
        size_t bytes=(size_t)(QG_EXPERTS-QG_PREDICT_MAX)*stride;
        if (!t->data && posix_memalign((void **)&t->data,ROUTED_SLOT_ALIGN,bytes)) t->data=NULL;
        if (t->data) {
            t->layer=m->layer+1;
            t->stride=stride;
            t->next=QG_PREDICT_MAX;
            memset(t->ready,0,sizeof(t->ready));
            pthread_cond_broadcast(&pool->changed);
        }
    }
    pthread_mutex_unlock(&pool->lock);
}

static int slab_rpc(qx_model *m,unsigned op,qg_request p,unsigned bytes,qg_slab_reply *reply,
                    const uint32_t *keys,unsigned count,routed_io *usage) {
    if (!count && m->pin_count && m->readers) {
        double start=slab_activity(m->readers).seconds;
        int rc=rpc(m,op,p,bytes,reply,sizeof(*reply));
        m->stats.routed_overlap_us+=(uint64_t)((slab_activity(m->readers).seconds-start)*1e6);
        return rc;
    }
    if (!count || (!m->route_stage_pending && !m->pin_count))
        return rpc(m,op,p,bytes,reply,sizeof(*reply));
    routed_pool *pool=open_routed_pool(m);
    if (!pool) return rpc(m,op,p,bytes,reply,sizeof(*reply));

    routed_read jobs[QG_TOP];
    unsigned queued=0,base=qg_expert_key(m->layer,0);
    ++m->cache.batch;
    for (unsigned i=0;i<count;++i) {
        if (keys[i]<base || keys[i]>=base+QG_EXPERTS || (i && keys[i]<=keys[i-1])) return -1;
        routed_read job={.expert=keys[i]-base};
        TRY(describe_expert(m,job.expert,&job.record));
        job.cache_slot=routed_cache_slot(&m->cache,m->layer,job.expert,job.record.total,&job.cache_hit);
        if (job.cache_slot && !job.cache_hit) jobs[queued++]=job;
    }
    if (!queued) return rpc(m,op,p,bytes,reply,sizeof(*reply));

    routed_reader batch={.model=m,.jobs=jobs,.layer=m->layer,.count=queued};
    return slab_read_rpc(m,op,p,bytes,reply,pool,batch,usage);
}

typedef struct {
    routed_io io;
    routed_slot *slots[QX_PACK_RUN_MAX];
    unsigned layer,first,attempted,transition_seen;
    double transition_s,demand_refill_s;
} slab_replay;

#ifdef QX_PREFILL_PROFILE
static int slab_replay_rpc(qx_model *m,unsigned op,qg_request p,unsigned bytes,qg_slab_reply *reply,
                           slab_replay *replay) {
    replay->attempted=1;
    routed_pool *pool=open_routed_pool(m);
    qx_pack_record record;
    if (!pool || qx_pack_get(m->pack,replay->layer,replay->first,&record) ||
        record.bytes>QX_HMX_SLOT_BYTES-sizeof(qg_request)-sizeof(qg_bank_spec))
        return rpc(m,op,p,bytes,reply,sizeof(*reply));

    routed_read jobs[QX_PACK_RUN_MAX];
    unsigned queued=0;
    ++m->cache.batch;
    for (unsigned i=0;i<QX_PACK_RUN_MAX;++i) {
        routed_read job={.expert=replay->first+i,.record={.total=record.bytes}};
        job.cache_slot=routed_cache_slot(&m->cache,replay->layer,job.expert,job.record.total,&job.cache_hit);
        if (job.cache_slot && !job.cache_hit) {
            replay->slots[i]=job.cache_slot;
            jobs[queued++]=job;
        }
    }
    if (!queued) return rpc(m,op,p,bytes,reply,sizeof(*reply));

    routed_reader batch={.model=m,.jobs=jobs,.layer=replay->layer,.count=queued};
    int rc=slab_read_rpc(m,op,p,bytes,reply,pool,batch,&replay->io);
    for (unsigned i=0;i<queued;++i) {
        routed_slot *slot=jobs[i].cache_slot;
        if (slot->valid) slot->valid=ROUTED_REPLAY_VALID;
        else *slot=(routed_slot){0};
    }
    return rc;
}
static void drop_slab_replay(const slab_replay *replay) {
    for (unsigned i=0;i<QX_PACK_RUN_MAX;++i) {
        routed_slot *slot=replay->slots[i];
        if (slot && slot->valid==ROUTED_REPLAY_VALID) *slot=(routed_slot){0};
    }
}
#endif

static int slab_run(qx_model *m,const uint32_t *ids,unsigned count,unsigned panel,uint32_t *next,
                    slab_replay *replay,int *split) {
    TRY(prepare_fixed(m,next!=NULL));
    TRY(publish_plan(m));
    uint64_t allocated=0;
    TRY(rpc(m,QG_SLAB_OPEN,(qg_request){.rows=count,.start=m->position},0,&allocated,sizeof(allocated)));
    if (!allocated) {
        if (count<=QG_SLAB_FALLBACK) return -1;
        *split=1;
        return 0;
    }
    for (unsigned off=0;off<count;off+=panel) {
        unsigned n=count-off<panel?count-off:panel;
        TRY(compact_embeddings(m,ids+off,n));
        TRY(rpc(m,QG_SLAB_FILL,(qg_request){.start=off,.rows=n},n*(4+QG_EMBED_BYTES),NULL,0));
    }

    qg_request p={.layer=m->epoch,.start=m->position,.rows=count,.flag=next!=NULL};
    unsigned op=QG_SLAB_START,bytes=0,ticket=0,layer=0,cursor=0,pc=0;
    uint64_t generation=0,overlap_before=m->stats.routed_overlap_us;
    ahead_stats initial=slab_activity(m->readers);
    uint32_t prefetch[QG_TOP];
    unsigned prefetch_count=0;
    unsigned panels=40*((count+panel-1)/panel);
    uint64_t floor=m->cache.batch;
    unsigned extent=(count+1)*(count+1);
    m->cache.batch+=extent;
    routed_io *demand_io=NULL,*prefetch_io=NULL;
#ifdef QX_PREFILL_PROFILE
    routed_io demand={0},ahead={0},target_demand={0};
    uint64_t joined=m->stats.prefetch_join_us;
    if (m->profile) { demand_io=&demand;prefetch_io=&ahead; }
#else
    (void)replay;
#endif
    for (;;) {
        qg_slab_reply reply;
        int rc;
#ifdef QX_PREFILL_PROFILE
        int transition=replay && !replay->transition_seen && !prefetch_count && m->route_stage_pending &&
                       op==QG_SLAB_RESUME && p.src==QG_NEED_EXPERTS && p.dst+1==replay->layer;
        double transition_start=transition?now():0;
        if (transition && replay->first<QG_EXPERTS)
            rc=slab_replay_rpc(m,op,p,bytes,&reply,replay);
        else
#endif
            rc=slab_rpc(m,op,p,bytes,&reply,prefetch,prefetch_count,prefetch_io);
#ifdef QX_PREFILL_PROFILE
        if (transition) {
            replay->transition_seen=1;
            replay->transition_s=now()-transition_start;
        }
#endif
        if (rc) {
            fprintf(stderr,"slab_failure pos=%u layer=%u cursor=%u pc=%u kind=%u ticket=%u\n",
                    m->position,layer,cursor,pc,p.src,ticket);
            return rc;
        }
        const qg_reply *step=&reply.step;
        /* A yield may suspend the same expert between row batches. A
           failed command may still own an active DMA descriptor. */
        if (step->kind!=QG_YIELD && m->pin_count) TRY(release_pins(m));
        if (reply.prefetch_count>QG_TOP || (reply.prefetch_count && step->kind!=QG_NEED_EXPERTS)) return -1;
        prefetch_count=0;
        if (reply.generation && (!m->route_stage_pending || reply.generation!=generation ||
            step->kind!=QG_YIELD)) return -1;
        generation=reply.generation;
        m->route_stage_pending=generation!=0;
        if (step->kind==QG_DONE) {
            drain_slab_reads(m);
            ahead_stats final=slab_activity(m->readers);
            double elapsed=final.seconds-initial.seconds;
            m->stats.compact_read_seconds+=elapsed;
            m->stats.routed_read_wall_us+=(uint64_t)(elapsed*1e6);
            unsigned experts=step->value[2],gdn_chunks=step->value[QG_SLAB_GDN_CHUNKS];
            unsigned dma_panels=step->value[QG_SLAB_DMA_PANELS],dma_handoffs=step->value[QG_SLAB_DMA_HANDOFFS];
            if (reply.layer!=40 || reply.cursor!=count || step->count!=(unsigned)(next!=NULL) ||
                step->value[1]!=panels || experts<40*(QG_TOP+1) || experts>40*(QG_EXPERTS+1) ||
                gdn_chunks>30*(count/(2*QG_CHUNK)) || dma_handoffs>dma_panels || (next && step->value[0]>=QG_VOCAB)) return -1;
            uint64_t us[QG_TIME_COUNT];
            memcpy(us,step->value+3,sizeof(us));
            m->stats.resident_head_us+=us[QG_TIME_HEAD];m->stats.resident_dense_us+=us[QG_TIME_DENSE];
            m->stats.resident_moe_us+=us[QG_TIME_MOE];m->stats.resident_gdn_us+=us[QG_TIME_GDN];
            m->stats.resident_qsa_us+=us[QG_TIME_QSA];
            m->stats.slab_panels+=panels;
            m->stats.slab_experts+=experts;
            m->stats.compact_experts+=experts;
            m->stats.expert_sets+=experts;
            m->stats.ple_rows+=16*count;
            if (next) m->stats.compact_head_windows+=(QG_VOCAB+QG_HEAD_ROWS-1)/QG_HEAD_ROWS;
            if (allocated>m->stats.slab_peak_bytes) m->stats.slab_peak_bytes=allocated;
            ++m->stats.prefill_slabs;
            fprintf(stderr,"prefill_slab start=%u rows=%u panel=%u layers=40 panel_visits=%u expert_records=%u route_assignments=%u scratch_bytes=%llu gdn_hmx_chunks=%u"
                           " prefetch_io_rpc_overlap_us=%llu dma_panels=%u dma_handoffs=%u\n",
                    m->position,count,panel,panels,experts,count*40*QG_TOP,(unsigned long long)allocated,gdn_chunks,
                    (unsigned long long)(m->stats.routed_overlap_us-overlap_before),dma_panels,dma_handoffs);
#ifdef QX_PREFILL_PROFILE
            if (m->profile) {
                ahead.pack_bytes+=final.bytes-initial.bytes;
                ahead.pack_ranges+=final.ranges-initial.ranges;
                double wait=(m->stats.prefetch_join_us-joined)*1e-6;
                ahead.wait_s+=wait;
                m->profile->reader_wait_s+=wait;
                m->profile->reader_wall_us+=(uint64_t)(elapsed*1e6);
            }
            demand.logical_bytes+=target_demand.logical_bytes;
            demand.pack_bytes+=target_demand.pack_bytes;
            demand.pack_ranges+=target_demand.pack_ranges;
            demand.wait_s+=target_demand.wait_s;
            if (m->profile)
                fprintf(stderr,"prefill_dense64 start=%u rows=%u staged_projections=%u\n",
                        m->position,count,reply.prefetch[QG_SLAB_DENSE_STAGED]);
            if (m->profile)
                fprintf(stderr,"prefill_expert_wide start=%u rows=%u prep_tiles=%u\n",
                        m->position,count,reply.prefetch[QG_SLAB_WIDE_EXPERT_TILES]);
            if (m->profile)
                fprintf(stderr,"prefill_routed_io start=%u rows=%u logical_bytes=%llu demand_pack_bytes=%llu"
                               " prefetch_pack_bytes=%llu demand_pack_ranges=%llu prefetch_pack_ranges=%llu"
                               " demand_reader_wait_us=%llu prefetch_reader_wait_us=%llu\n",
                        m->position,count,(unsigned long long)demand.logical_bytes,(unsigned long long)demand.pack_bytes,
                        (unsigned long long)ahead.pack_bytes,(unsigned long long)demand.pack_ranges,
                        (unsigned long long)ahead.pack_ranges,(unsigned long long)(demand.wait_s*1e6),
                        (unsigned long long)(ahead.wait_s*1e6));
            if (replay) {
                const routed_io *io=&replay->io;
                m->profile->slab_replay.attempted=replay->attempted;
                m->profile->slab_replay.transition_seen=replay->transition_seen;
                m->profile->slab_replay.pack_bytes=io->pack_bytes;
                m->profile->slab_replay.pack_ranges=io->pack_ranges;
                m->profile->slab_replay.supplied_hits=target_demand.replay_hits;
                m->profile->slab_replay.supplied_bytes=target_demand.replay_bytes;
                m->profile->slab_replay.reader_wait_us=(uint64_t)(io->wait_s*1e6);
                m->profile->slab_replay.reader_wall_us=io->reader_wall_us;
                m->profile->slab_replay.overlap_us=io->overlap_us;
                m->profile->slab_replay.transition_resume_us=(uint64_t)(replay->transition_s*1e6);
                m->profile->slab_replay.demand_refill_us=(uint64_t)(replay->demand_refill_s*1e6);
                m->profile->slab_replay.demand_reader_wait_us=(uint64_t)(target_demand.wait_s*1e6);
                m->profile->slab_replay.demand_pack_bytes=target_demand.pack_bytes;
                m->profile->slab_replay.demand_pack_ranges=target_demand.pack_ranges;
            }
#endif
            if (next) *next=step->value[0];
            return 0;
        }
        if (step->ticket<=ticket || reply.layer<layer || reply.layer>40 || reply.cursor>count ||
            (reply.layer==layer && (reply.cursor<cursor || (reply.cursor==cursor && step->pc<pc))) ||
            step->pc>m->plan_count || (step->kind!=QG_YIELD && step->pc==m->plan_count)) return -1;
        layer=reply.layer; cursor=reply.cursor; pc=step->pc; ticket=step->ticket;
        p=(qg_request){.layer=m->epoch,.start=m->position,.rows=count,.id=ticket,
                       .src=step->kind,.dst=layer,.cols=cursor,.flag=pc};
        op=QG_SLAB_RESUME;
        bytes=sizeof(generation);
        const qg_instruction *ins=m->plan+pc;
        if (step->kind==QG_YIELD) {
            if (step->count) return -1;
            ++m->stats.resident_yields;
        } else {
            ++m->stats.resident_misses;
            if (step->kind==QG_NEED_PLE) {
                if (ins->op!=QG_PLE_ROWS || layer!=1 || !step->count || step->count>QG_CHUNK*16) return -1;
                TRY(read_slab_ple(m,reply.ple_ids,step->count,(uint8_t *)payload(m)+bytes));
                bytes+=136*step->count;
            } else if (step->kind==QG_NEED_EXPERTS) {
                if (cursor!=count || ins->op!=QG_COMPACT_EXPERT || ins->p.layer!=layer) return -1;
                qg_request publish={.layer=m->epoch,.start=m->position,.id=ticket,.dst=layer,.cols=cursor};
                unsigned ref_bytes=0;
                unsigned *refs=step->value[QG_SLAB_CAN_REF]==1 ? &ref_bytes : NULL;
                unsigned hints=step->value[QG_REPLY_PREDICT];
                if (hints>QG_SLAB_AHEAD || step->value[QG_REPLY_SAME_LAYER]!=!!hints) return -1;
                /* Reference resumes use the same pool as verification.
                   Leave replay and mapped-stage publication synchronous. */
                if (!refs || replay) reply.step.value[QG_REPLY_SAME_LAYER]=0;
                if (!replay) settle_ahead(m,step);
#ifdef QX_PREFILL_PROFILE
                if (replay && layer==replay->layer) {
                    double start=now();
                    TRY(refill_layer(m,step,0,publish,&generation,&target_demand,refs));
                    replay->demand_refill_s+=now()-start;
                } else
#endif
                    TRY(refill_layer(m,step,0,publish,&generation,demand_io,refs));
                slab_rank_slots(&m->cache,&reply,floor,extent);
                bytes+=ref_bytes;
                if (m->pin_count && !replay) {
                    if (!reply.prefetch_count) queue_slab_head(m,count);
                } else {
                    prefetch_count=reply.prefetch_count;
                    memcpy(prefetch,reply.prefetch,prefetch_count*sizeof(*prefetch));
                }
            } else if (step->kind==QG_NEED_BANK) {
                unsigned key=step->value[0];
                if (step->count!=1 || find_bank(m,key)!=QG_BANKS) return -1;
                if (m->loading && m->loading->count) {
                    TRY(finish_window(m,m->loading,ticket,key));
                    TRY(start_window(m,m->loading));
                }
                if (find_bank(m,key)==QG_BANKS) {
                    if (ins->op==QG_COMPACT_EXPERT) {
                        if (ins->p.layer!=layer || key!=qg_expert_key(layer,QG_EXPERTS)) return -1;
                        m->layer=layer;
                        unsigned slot;
                        TRY(ensure_expert(m,QG_EXPERTS,&slot));
                    } else TRY(refill_fixed(m,ins,key));
                }
            } else return -1;
        }
        memcpy(payload(m),&generation,sizeof(generation));
    }
}

static int prefill_slab_parts(qx_model *m,const uint32_t *ids,unsigned count,unsigned panel,uint32_t *next) {
    slab_replay *experiment=NULL;
#ifdef QX_PREFILL_PROFILE
    slab_replay replay={0};
    if (m->profile && !m->position && count==QG_PREFILL_CAPTURE_ROWS) {
        replay.layer=m->profile->slab_replay.layer;
        replay.first=m->profile->slab_replay.first;
        if (replay.layer && replay.layer<40 &&
            (replay.first<=QG_EXPERTS-QX_PACK_RUN_MAX || replay.first==QG_EXPERTS)) experiment=&replay;
    }
#endif
    int split=0;
    int rc=slab_run(m,ids,count,panel,next,experiment,&split);
#ifdef QX_PREFILL_PROFILE
    if (experiment) drop_slab_replay(experiment);
#endif
    if (!rc && split) {
        /* No rows were consumed. Only the last sub-slab needs logits. */
        TRY(prefill_slab_parts(m,ids,QG_SLAB_FALLBACK,panel,NULL));
        return prefill_slab_parts(m,ids+QG_SLAB_FALLBACK,count-QG_SLAB_FALLBACK,panel,next);
    }
    if (rc) m->failed=1;
    else {
        if (m->mtp || m->df) memcpy(m->draft_ids+m->position,ids,count*4);
        m->position+=count;
        /* The first prediction includes the complete draft context cost.
           Verification rounds subsequently project only newly accepted rows. */
        if (m->df && !m->df_disabled && (rc=df_project_committed(m))) m->failed=1;
    }
    return rc;
}

int qx_model_prefill_slab(qx_model *m,const uint32_t *ids,unsigned count,unsigned panel,float *logits,uint32_t *next) {
    if (panel!=QG_CHUNK || logits) return -1;
    if (!m || m->failed ||
        !ids || !count || count>QG_SLAB_MAX || count>m->context-m->position) return -1;
    for (unsigned i=0;i<count;++i) if (ids[i]>=QG_VOCAB) return -1;
    slab_ple_start(m,ids,count);
    int rc=prefill_slab_parts(m,ids,count,panel,next);
    slab_ple_finish(m);
    if (rc) close_routed_pool(m);
    int cleanup=end_fixed(m);
    if (cleanup) m->failed=1;
    return rc?rc:cleanup;
}
