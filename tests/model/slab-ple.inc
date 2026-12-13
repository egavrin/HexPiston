/* The scripted backend can hold several random reads in flight at once,
   fail one of them, or withhold all workers. Check the real reader pool
   and its cancellation path without relying on disk or RPC timing. */
static pthread_t caller;
static pthread_mutex_t ple_lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ple_changed=PTHREAD_COND_INITIALIZER;
static unsigned ple_active,ple_rows_read,ple_sync,ple_hold,ple_fail;

static uint8_t row_byte(uint32_t id,unsigned i) { return (id>>(8*(i%4)))+17*i; }
int qx_weights_ple_panel(const qx_weights *w,const qx_tensor *t,const uint32_t *ids,
                         size_t n,void *out,size_t cap,qx_row_io *io) {
    (void)w;(void)t;
    assert(n && n<=512 && cap>=n*136);
    *io=(qx_row_io){0};
    pthread_mutex_lock(&ple_lock);
    int sync=pthread_equal(pthread_self(),caller);
    if (sync) ++ple_sync;
    else {
        ple_rows_read+=n;
        ++ple_active;
        if (ple_active>=2) { ple_hold=0;pthread_cond_broadcast(&ple_changed); }
        struct timespec deadline;
        clock_gettime(CLOCK_REALTIME,&deadline);
        deadline.tv_sec+=10;
        while (ple_hold) assert(!pthread_cond_timedwait(&ple_changed,&ple_lock,&deadline));
        --ple_active;
    }
    int error=!sync && ple_fail;
    if (error) ple_fail=0;
    pthread_mutex_unlock(&ple_lock);
    if (error) return -5;
    for (unsigned i=0;i<n;++i) for (unsigned j=0;j<136;++j)
        ((uint8_t *)out)[136*i+j]=row_byte(ids[i],j);
    *io=(qx_row_io){.bytes=n*72,.ranges=n};
    return 0;
}
int qx_weights_ple_rows(const qx_weights *w,const qx_tensor *t,const uint32_t *ids,
                        size_t n,void *out,size_t cap,qx_row_io *io) {
    assert(n<=16);
    return qx_weights_ple_panel(w,t,ids,n,out,cap,io);
}

static void check_ple_response(qx_model *m,const uint32_t *keys,unsigned count) {
    uint8_t raw[64*136];
    assert(count<=64 && !read_slab_ple(m,keys,count,raw));
    for (unsigned i=0;i<count;++i) for (unsigned j=0;j<136;++j)
        assert(raw[136*i+j]==row_byte(keys[i],j));
}
static void check_slab_ple(void) {
    /* Independent bigram/trigram goldens for [17,23,EOS]. EOS resets
       both history slots. The second occurrence must not read the file. */
    static const uint32_t keys[]={
        2868500,13074133,29717803,34910596,42426166,58590002,66780164,76229537,
        87313836,93489641,101433594,117220806,125896644,133998260,149440795,152254715,
        3682005,10554021,27307786,37374920,47443620,59673728,60894859,73198160,
        89603116,90402805,101430838,117983424,128957012,136269126,148512301,159931140,
        5453469,18140208,27753195,31914292,44176454,59002120,65948351,75926564,
        87197004,92718208,104681077,117135342,126992510,139896969,142209320,157487690};
    uint32_t tokens[QG_SLAB_MAX],shuffled[]={keys[47],keys[2],keys[47],keys[0]},other=42;
    for (unsigned i=0;i<QG_SLAB_MAX;++i) tokens[i]=i%3==2?QG_EOS:i%3?23:17;
    qx_model *m=calloc(1,sizeof(*m));
    caller=pthread_self();
    assert(m);
    m->readers_disabled=1;
    slab_ple_start(m,tokens,6);
    check_ple_response(m,keys,16);
    slab_ple_finish(m);
    assert(ple_sync==1 && !ple_rows_read);
    m->readers_disabled=0;
    m->stats=(qx_model_stats){0};
    ple_hold=1;
    slab_ple_start(m,tokens,QG_SLAB_MAX);
    check_ple_response(m,shuffled,4);
    check_ple_response(m,keys,48);
    slab_ple_finish(m);
    assert(!ple_hold && !ple_active && ple_rows_read==48 && ple_sync==1);
    assert(m->stats.ple_read_ranges==48 && m->stats.compact_read_bytes==48*72);

    /* Failed groups and foreign keys must go through checked demand I/O.
       A short slab starting after existing context cannot assume EOS. */
    ple_fail=1;
    slab_ple_start(m,tokens,6);
    check_ple_response(m,keys,48);
    check_ple_response(m,&other,1);
    slab_ple_finish(m);
    assert(!ple_fail && ple_sync==3 && ple_rows_read==96);
    m->position=1;
    slab_ple_start(m,tokens,6);
    check_ple_response(m,keys,1);
    slab_ple_finish(m);
    assert(ple_sync==4 && ple_rows_read==96);
    m->position=0;
    for (unsigned i=0;i<QG_SLAB_MAX;++i) tokens[i]=i;
    /* Simulate an early RPC error. No worker may retain a reference after
       finish, even when the next run reuses the same allocation. */
    for (unsigned i=0;i<16;++i) {
        slab_ple_start(m,tokens,QG_SLAB_MAX);
        slab_ple_finish(m);
        assert(!ple_active && !m->readers->ple);
    }
    close_routed_pool(m);
    free(m);
    puts("PASS slab PLE overlap, EOS, deduplication, reordered replies, retry and cancellation");
}
