/* At position zero all bigram/trigram keys are known before the first
   layer runs. Keep the first occurrence of each key in prompt order. The
   table holds one-based row numbers and is never more than half full. */
enum { PLE_GROUP=32, PLE_BYTES=136 };
typedef struct slab_ple_batch {
    uint32_t *ids;
    uint8_t *data;
    unsigned mask,count,next,pending,group;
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
    b->mask=cap-1;b->ids=b->table+cap;b->group=PLE_GROUP;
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
    if (n>b->group) n=b->group;
    b->next+=n;
    ++b->pending;
    pthread_mutex_unlock(&pool->lock);
    qx_row_io io={0};
    int rc=qx_weights_ple_panel(m->trunk,m->ple_table,b->ids+first,n,
                                b->data+first*PLE_BYTES,n*PLE_BYTES,&io);
    pthread_mutex_lock(&pool->lock);
    b->io.bytes+=io.bytes;b->io.ranges+=io.ranges;
    b->done[first/b->group]=rc?-1:1;
    --b->pending;
    pthread_cond_broadcast(&pool->changed);
    return 1;
}

/* A resident block has at most 96 requested rows. Partition its distinct
   reads across the existing pool. A stack batch stays live until the last
   worker has published its result, including on an I/O error. */
static int read_ple_demand(qx_model *m,uint32_t *ids,unsigned n,uint8_t *out) {
    routed_pool *pool=n>1?open_routed_pool(m):NULL;
    if (!pool || pool->count<2 || pool->ple) return read_ple(m,m->ple_table,ids,n,out);
    unsigned group=(n+pool->count-1)/pool->count;
    slab_ple_batch batch={.ids=ids,.data=out,.count=n,.group=group};
    double start=now();
    pthread_mutex_lock(&pool->lock);
    pool->ple=&batch;
    pthread_cond_broadcast(&pool->changed);
    while (batch.next<n || batch.pending) pthread_cond_wait(&pool->changed,&pool->lock);
    pool->ple=NULL;
    pthread_mutex_unlock(&pool->lock);
    double elapsed=now()-start;
    m->stats.ple_read_ranges+=batch.io.ranges;
    m->stats.compact_read_bytes+=batch.io.bytes;
    m->stats.compact_read_seconds+=elapsed;
#ifdef QX_PREFILL_PROFILE
    if (m->profile) m->profile->storage_s+=elapsed;
#endif
    for (unsigned i=0;i<n;i+=group)
        if (batch.done[i/group]!=1) return read_ple(m,m->ple_table,ids,n,out);
    return 0;
}

static int read_resident_ple(qx_model *m,const qg_reply *r,const uint32_t *tokens,unsigned rows,uint8_t *out) {
    uint32_t prev=r->value[0],older=r->value[1],keys[16],ids[QX_DF_VERIFY*16];
    unsigned order[QX_DF_VERIFY*16],n=0,used=0;
    if (!rows || rows>QX_DF_VERIFY || !r->count || r->count>rows*16 ||
        prev>=QG_VOCAB || older>=QG_VOCAB) return -1;
    for (unsigned j=0;j<QX_DF_VERIFY;++j) {
        unsigned mask=r->value[2+j];
        if (mask>65535 || (j>=rows && mask)) return -1;
        if (j>=rows) continue;
        uint32_t token=tokens[j];
        if (token>=QG_VOCAB) return -1;
        qg_ple_keys(token,prev,older,keys);
        older=token==QG_EOS?QG_EOS:prev;prev=token;
        for (unsigned h=0;h<16;++h) if (mask&(1u<<h)) {
            unsigned i=0;
            while (i<n && ids[i]!=keys[h]) ++i;
            if (i==n) ids[n++]=keys[h];
            order[used++]=i;
        }
    }
    if (used!=r->count) return -1;
    TRY(read_ple_demand(m,ids,n,out));
    /* First occurrence order guarantees order[i]<=i. Expand in reverse
       so a repeated key never overwrites a still-needed source row. */
    for (unsigned i=used;i--;) if (order[i]!=i)
        memcpy(out+i*PLE_BYTES,out+order[i]*PLE_BYTES,PLE_BYTES);
    return 0;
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
