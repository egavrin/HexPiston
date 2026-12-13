/* At position zero all bigram/trigram keys are known before the first
   layer runs. Keep the first occurrence of each key in prompt order. The
   table holds one-based row numbers and is never more than half full. */
enum { PLE_GROUP=32, PLE_BYTES=136 };
typedef struct slab_ple_batch {
    uint32_t *ids;
    uint8_t *data;
    unsigned mask,count,next,pending;
    qx_row_io io;
    double wait_s;
    unsigned supplied,retries;
    int8_t done[(QG_SLAB_MAX*16+PLE_GROUP-1)/PLE_GROUP];
    uint32_t table[];
} slab_ple_batch;

static unsigned ple_bucket(const slab_ple_batch *b,uint32_t id) {
    unsigned k=(id*UINT32_C(2654435761))&b->mask;
    while (b->table[k] && b->ids[b->table[k]-1]!=id) k=(k+1)&b->mask;
    return k;
}

static void slab_ple_start(qx_model *m,const uint32_t *tokens,unsigned count) {
    if (m->position) return;
    routed_pool *pool=open_routed_pool(m);
    if (!pool) return;
    unsigned cap=32;
    while (cap<32*count) cap*=2;
    slab_ple_batch *b=calloc(1,sizeof(*b)+(cap+16*count)*sizeof(uint32_t));
    if (!b) return;
    b->mask=cap-1;b->ids=b->table+cap;
    uint32_t prev=QG_EOS,older=QG_EOS,keys[16];
    for (unsigned i=0;i<count;++i) {
        qg_ple_keys(tokens[i],prev,older,keys);
        older=tokens[i]==QG_EOS?QG_EOS:prev;
        prev=tokens[i];
        for (unsigned j=0;j<16;++j) {
            unsigned k=ple_bucket(b,keys[j]);
            if (!b->table[k]) {
                b->ids[b->count]=keys[j];
                b->table[k]=++b->count;
            }
        }
    }
    b->data=malloc(b->count*PLE_BYTES);
    if (!b->data) { free(b);return; }
    pthread_mutex_lock(&pool->lock);
    pool->ple=b;
    pthread_cond_broadcast(&pool->changed);
    pthread_mutex_unlock(&pool->lock);
}

/* Called under the reader lock after expert demand and read-ahead. Each
   worker owns a disjoint slice until it publishes the group's result. */
static int slab_ple_work(routed_pool *pool) {
    slab_ple_batch *b=pool->ple;
    if (!b || b->next==b->count) return 0;
    qx_model *m=pool->model;
    unsigned first=b->next,n=b->count-first;
    if (n>PLE_GROUP) n=PLE_GROUP;
    b->next+=n;
    ++b->pending;
    pthread_mutex_unlock(&pool->lock);
    qx_row_io io={0};
    int rc=qx_weights_ple_panel(m->trunk,m->ple_table,b->ids+first,n,
                                b->data+first*PLE_BYTES,n*PLE_BYTES,&io);
    pthread_mutex_lock(&pool->lock);
    b->io.bytes+=io.bytes;b->io.ranges+=io.ranges;
    b->done[first/PLE_GROUP]=rc?-1:1;
    --b->pending;
    pthread_cond_broadcast(&pool->changed);
    return 1;
}

/* The DSP remains authoritative. Cache hits, repeated IDs and the order
   of its requests do not have to match the speculative read schedule. */
static int read_slab_ple(qx_model *m,const uint32_t *ids,unsigned count,void *out) {
    routed_pool *pool=m->readers;
    slab_ple_batch *b=pool?pool->ple:NULL;
    if (b) {
        unsigned slots[QG_CHUNK*16];
        for (unsigned i=0;i<count;++i) {
            unsigned at=b->table[ple_bucket(b,ids[i])];
            if (!at) goto retry;
            slots[i]=at-1;
        }
        pthread_mutex_lock(&pool->lock);
        for (unsigned i=0;i<count;++i) {
            unsigned group=slots[i]/PLE_GROUP;
            if (!b->done[group]) {
                double start=now();
                while (!b->done[group]) pthread_cond_wait(&pool->changed,&pool->lock);
                b->wait_s+=now()-start;
            }
            if (b->done[group]<0) { pthread_mutex_unlock(&pool->lock);goto retry; }
        }
        pthread_mutex_unlock(&pool->lock);
        for (unsigned i=0;i<count;++i)
            memcpy((uint8_t *)out+i*PLE_BYTES,b->data+slots[i]*PLE_BYTES,PLE_BYTES);
        b->supplied+=count;
        return 0;
    }
retry:
    if (b) ++b->retries;
    return read_ple(m,m->ple_table,ids,count,out);
}

static void slab_ple_finish(qx_model *m) {
    routed_pool *pool=m->readers;
    slab_ple_batch *b=pool?pool->ple:NULL;
    if (!b) return;
    pthread_mutex_lock(&pool->lock);
    pool->ple=NULL;
    while (b->pending) pthread_cond_wait(&pool->changed,&pool->lock);
    pthread_mutex_unlock(&pool->lock);
    m->stats.ple_read_ranges+=b->io.ranges;
    m->stats.compact_read_bytes+=b->io.bytes;
    m->stats.compact_read_seconds+=b->wait_s;
#ifdef QX_PREFILL_PROFILE
    if (m->profile) m->profile->storage_s+=b->wait_s;
#endif
    fprintf(stderr,"prefill_ple unique=%u ranges=%u supplied=%u retries=%u demand_wait_us=%llu\n",
            b->count,b->io.ranges,b->supplied,b->retries,(unsigned long long)(b->wait_s*1e6));
    free(b->data);
    free(b);
}
