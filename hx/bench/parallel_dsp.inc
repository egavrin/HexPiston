// QuRT joinable workers share one RPC lifetime. Only the RPC thread calls HMX.
struct ParallelGroup;
struct ParallelWorker {
    ParallelGroup *group;
    unsigned index;
    qurt_thread_t tid;
    qurt_sem_t start;
    void *stack;
};
struct ParallelGroup {
    qb_parallel_request request;
    qb_parallel_result result;
    qurt_sem_t done;
    bool stop;
    ParallelWorker worker[8];
    const uint32_t *ddr;
    const uint8_t *raw;
    uint16_t *decoded;
};

static uint64_t parallel_scan(const uint32_t *source,unsigned words,unsigned passes) {
    auto *v=(const volatile HVX_Vector *)source;
    HVX_Vector a=Q6_V_vzero(),b=a,c=a,d=a;
    for (unsigned pass=0;pass<passes;++pass)
        for (unsigned i=0;i<words/32;i+=4) {
            a=Q6_Vw_vadd_VwVw(a,v[i]); b=Q6_Vw_vadd_VwVw(b,v[i+1]);
            c=Q6_Vw_vadd_VwVw(c,v[i+2]); d=Q6_Vw_vadd_VwVw(d,v[i+3]);
        }
    HVX_Vector sum=Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(a,b),Q6_Vw_vadd_VwVw(c,d));
    uint32_t lanes[32];
    memcpy(lanes,&sum,sizeof(lanes));
    uint64_t total=0;
    for (auto lane:lanes) total+=lane;
    return total;
}

static void parallel_entry(void *arg) {
    auto *w=(ParallelWorker *)arg;
    auto &g=*w->group;
    unsigned i=w->index;
    int rc=0;
    qurt_sem_up(&g.done);
    for (;;) {
        qurt_sem_down(&w->start);
        if (g.stop) break;
        // v81 QuRT acquires an HVX context on first use.
        g.result.start_us[i]=HAP_perf_get_time_us();
        if (!g.request.kind) {
            unsigned words=QB_PAR_DDR_BYTES/4/g.request.workers;
            g.result.checksum[i]=parallel_scan(g.ddr+i*words,words,g.request.flushed?1:4);
        } else {
            Format f=format(16);
            unsigned rows=QB_PAR_COLUMNS/g.request.workers;
            for (unsigned j=i*rows;j<(i+1)*rows;++j)
                decode_row(f,g.raw+(size_t)j*8*f.block,2048,g.decoded+j*2048);
        }
        g.result.end_us[i]=HAP_perf_get_time_us();
        g.result.thread_status[i]=rc;
        qurt_sem_up(&g.done);
    }
    qurt_thread_exit(rc);
}

static int parallel_open(ParallelGroup &g) {
    const unsigned stack_bytes=32768;
    qurt_sem_init_val(&g.done,0);
    for (unsigned i=0;i<g.request.workers;++i) {
        auto &w=g.worker[i];
        w.group=&g; w.index=i; w.stack=memalign(128,stack_bytes);
        if (!w.stack) return AEE_ENOMEMORY;
        qurt_sem_init_val(&w.start,0);
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_detachstate(&attr,QURT_THREAD_ATTR_CREATE_JOINABLE);
        qurt_thread_attr_set_stack_addr(&attr,w.stack);
        qurt_thread_attr_set_stack_size(&attr,stack_bytes);
        qurt_thread_attr_set_priority(&attr,qurt_thread_get_priority(qurt_thread_get_id()));
        qurt_thread_attr_set_name(&attr,"qx_bench_hvx");
        int rc=qurt_thread_create(&w.tid,&attr,parallel_entry,&w);
        if (rc) {
            qurt_sem_destroy(&w.start); free(w.stack); w.stack=nullptr;
            g.result.thread_status[i]=rc;
            return rc;
        }
        ++g.result.created;
        qurt_sem_down(&g.done);
    }
    return 0;
}

static void parallel_submit(ParallelGroup &g) {
    for (unsigned i=0;i<g.result.created;++i) qurt_sem_up(&g.worker[i].start);
}
static void parallel_collect(ParallelGroup &g) {
    for (unsigned i=0;i<g.result.created;++i) qurt_sem_down(&g.done);
    g.result.completed=0;
    for (unsigned i=0;i<g.result.created;++i) {
        if (!g.result.thread_status[i]) ++g.result.completed;
        else { g.result.stage=2; g.result.status=g.result.thread_status[i]; }
    }
}

static bool parallel_close(ParallelGroup &g) {
    g.stop=true;
    parallel_submit(g);
    bool joined=true;
    for (unsigned i=0;i<g.result.created;++i) {
        auto &w=g.worker[i];
        int status=0;
        int rc=qurt_thread_join(w.tid,&status);
        if (rc) g.result.join_rc=rc;
        if (rc && rc!=QURT_ENOTHREAD) {
            joined=false;
            g.result.status=rc;
            continue;
        }
        if (status && !g.result.status) g.result.status=status;
        qurt_sem_destroy(&w.start);
        free(w.stack);
    }
    if (joined) qurt_sem_destroy(&g.done);
    return joined;
}

static int parallel_probe(qx_dsp_context *ctx,unsigned op,const void *input,size_t ni,void *output,size_t no) {
    qb_parallel_request q;
    memcpy(&q,input,sizeof(q));
    if ((q.workers!=1 && q.workers!=2 && q.workers!=4 && q.workers!=8) || q.flushed>1 ||
        q.overlap>1 || q.verify>q.kind || q.reserved>1 || (q.reserved && (q.kind || q.workers!=1)) || q.seed>255 || q.kind>1 || q.kind!=(op==QB_PACKED)) return AEE_EBADPARM;
    const unsigned m=32,n=512,k=2048;
    Format f=format(16);
    size_t xbytes=m*k*2,wbytes=n*8*f.block;
    if (ni!=sizeof(q)+(q.kind?xbytes+wbytes+(q.verify?n*k*2:0):0) ||
        no!=sizeof(qb_parallel_result)+(q.kind?m*n*4:0)) return AEE_EBADPARM;
    auto *g=(ParallelGroup *)calloc(1,sizeof(ParallelGroup));
    if (!g) return AEE_ENOMEMORY;
    g->request=q;
    auto &r=g->result;
    uint32_t *ddr=nullptr;
    uint16_t *buffers=nullptr;
    const auto *a=(const uint16_t *)((const uint8_t *)input+sizeof(q));
    const auto *raw=q.kind?(const uint8_t *)(a+m*k):nullptr;
    auto *y=(float *)((uint8_t *)output+sizeof(r));
    bool joined=true;
    r.stage=1;
    if (!q.kind) {
        ddr=(uint32_t *)memalign(128,QB_PAR_DDR_BYTES);
        if (!ddr) r.status=AEE_ENOMEMORY;
        else {
            for (unsigned i=0;i<QB_PAR_DDR_BYTES/4;++i) ddr[i]=q.seed+(i&127)+(i>>16);
            if (q.flushed) r.status=qurt_mem_cache_clean ? qurt_mem_cache_clean((qurt_addr_t)ddr,QB_PAR_DDR_BYTES,
                                               QURT_MEM_CACHE_FLUSH_INVALIDATE,QURT_MEM_DCACHE):AEE_EUNSUPPORTED;
        }
    } else {
        buffers=(uint16_t *)memalign(128,2*QB_PAR_COLUMNS*k*2);
        if (!buffers) r.status=AEE_ENOMEMORY;
    }
    g->ddr=ddr;
    if (!q.reserved && (!qurt_thread_create || !qurt_thread_join || !qurt_thread_exit || !qurt_thread_get_id ||
        !qurt_thread_get_priority || !qurt_sem_init_val || !qurt_sem_add || !qurt_sem_down ||
        !qurt_sem_destroy)) {
        r.status=AEE_EUNSUPPORTED; r.stage=2;
    }
    // HAP_power.md documents that a compute session powers HVX by default.
    // The FastRPC session owns that vote and its cleanup.
    if (!r.status && q.reserved) {
        r.stage=3;
        uint64_t start=HAP_perf_get_time_us();
        r.checksum[0]=parallel_scan(ddr,QB_PAR_DDR_BYTES/4,q.flushed?1:4);
        r.wall_us=r.work_us=HAP_perf_get_time_us()-start;
        r.completed=1;
    } else if (!r.status) {
        uint64_t start=HAP_perf_get_time_us();
        r.stage=2;
        r.status=parallel_open(*g);
        uint64_t work=HAP_perf_get_time_us();
        if (!r.status && !q.kind) { r.stage=3; parallel_submit(*g); parallel_collect(*g); }
        if (!r.status && q.kind) {
            r.stage=3;
            qx_activation_panel act;
            r.status=qx_dsp_prepare_panel(ctx,m,k,a,&act);
            auto multiply=[&](unsigned panel) {
                uint64_t t=HAP_perf_get_time_us();
                qx_dsp_panel_matmul(ctx,&act,QB_PAR_COLUMNS,buffers+(panel%2)*QB_PAR_COLUMNS*k,
                                    y+panel*QB_PAR_COLUMNS,n);
                r.owner_hmx_us+=HAP_perf_get_time_us()-t;
                ++r.panels;
            };
            for (unsigned panel=0;!r.status && panel<n/QB_PAR_COLUMNS;++panel) {
                g->raw=raw+(size_t)panel*QB_PAR_COLUMNS*8*f.block;
                g->decoded=buffers+(panel%2)*QB_PAR_COLUMNS*k;
                parallel_submit(*g);
                if (q.overlap && panel) multiply(panel-1);
                parallel_collect(*g);
                if (r.status) break;
                if (q.verify) {
                    const unsigned count=QB_PAR_COLUMNS*k;
                    if (memcmp(g->decoded,raw+wbytes+panel*count*2,count*2)) { r.status=AEE_EFAILED; break; }
                    r.checked_weights+=count;
                }
                if (!q.overlap) multiply(panel);
            }
            if (!r.status && q.overlap) multiply(n/QB_PAR_COLUMNS-1);
        }
        r.work_us=HAP_perf_get_time_us()-work;
        joined=parallel_close(*g);
        r.wall_us=HAP_perf_get_time_us()-start;
    }
    memcpy(output,&r,sizeof(r));
    free(ddr); free(buffers);
    if (joined) free(g);
    return 0;
}
