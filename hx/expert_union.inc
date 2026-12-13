/* Workers load record i on their own DMA channels while projecting
   gate/up for i-1 and down for i-3. The owner prepares the middle
   rows for i-2. A worker must drain its transfer before returning. */
enum {
    UNION_SLOTS=4, UNION_GATE_TILE=WIDTH*672, UNION_DOWN_TILE=WIDTH*220,
    UNION_GATE_BYTES=1024*672, UNION_BYTES=UNION_GATE_BYTES+2048*220
};
_Static_assert(QX_EXPERT_INPUTS==QX_INT_MAX_ROWS,"expert route capacity");

typedef struct {
    expert_activations fallback;
    float gate[2][QX_EXPERT_INPUTS*1024];
    float sum[QX_EXPERT_INPUTS][2048];
} union_scratch;

typedef struct {
    const uint8_t *gate,*down;
    const qx_int_row *input,*middle;
    unsigned count;
    const qx_expert_route *route;
    float *pair;
    float (*sum)[2048];
    int_panels_kernel kernel;
    qx_dma *dma;
    uint8_t *next;
    uint64_t source,dma_wait,busy[QX_WORKER_MAX];
    int status[QX_WORKER_MAX];
} expert_union_job;

static void union_matrices(void *arg,unsigned index,unsigned workers) {
    expert_union_job *j=arg;
    /* Each worker moves one contiguous slice on its own DMA channel.
       Partition 128-byte units so a partial worker pool covers the tail. */
    if (j->next) {
        qx_dma *dma=j->dma+index;
        unsigned first=128*((UNION_BYTES/128)*index/workers);
        unsigned end=128*((UNION_BYTES/128)*(index+1)/workers);
        if (qx_dma_open(dma)) { j->status[index]=QX_TILE_FALLBACK;return; }
        int rc=qx_dma_start64(dma,j->source+first,j->next,UNION_BYTES,first,end-first);
        if (rc) { j->status[index]=rc; return; }
    }
    uint64_t start=qx_dsp_ticks();
    /* One call per panel keeps L2 prefetch out of VTCM. Workers own
       disjoint channels. Each down step adds exactly the next expert. */
    if (j->gate) {
        unsigned first=32*index/workers,end=32*(index+1)/workers;
        for (unsigned t=first;t<end;++t)
            j->kernel(QX_TYPE_Q2_K_TILED,WIDTH,2048,j->gate+t*UNION_GATE_TILE,
                      j->input,j->count,j->pair+t*WIDTH,1024);
    }
    if (j->down) {
        const qx_expert_route *route=j->route;
        float tile[QX_INT_MAX_ROWS*WIDTH] __attribute__((aligned(128)));
        unsigned first=64*index/workers,end=64*(index+1)/workers;
        for (unsigned t=first;t<end;++t) {
            j->kernel(QX_TYPE_Q3_K_TILED,WIDTH,512,j->down+t*UNION_DOWN_TILE,
                      j->middle,route->count,tile,WIDTH);
            for (unsigned r=0;r<route->count;++r)
                add_expert_tile(j->sum[route->pick[r]]+t*WIDTH,qx_hvx_float(route->scale[r]),
                                ((const HVX_Vector *)tile)[r]);
        }
    }
    j->busy[index]=qx_dsp_ticks()-start;
    if (j->next) j->status[index]=int_panels_wait(&j->dma_wait,j->dma+index);
}

/* Middle rows use the parity opposite to both worker projections.
   The gate of the previous step is complete before the owner reads it. */
static int union_activate(const float *pairs,qx_int_row *rows,unsigned count) {
    uint16_t middle[512] __attribute__((aligned(128)));
    for (unsigned r=0;r<count;++r) {
        const float *gate=pairs+r*1024;
        qx_swiglu_half(gate,gate+512,512,middle);
        if (qx_int_quantize(middle,512,rows+r)) return 0;
    }
    return 1;
}

static const qx_int_row *union_input(const qx_int_row *rows,const qx_expert_route *r,qx_int_row *gather) {
    if (r->pick[r->count-1]-r->pick[0]+1==r->count) return rows+r->pick[0];
    for (unsigned l=0;l<r->count;++l) {
        const qx_int_row *in=rows+r->pick[l];
        memcpy(gather[l].q,in->q,2048);
        memcpy(gather[l].uhalf,in->uhalf,64*sizeof(*in->uhalf));
        memcpy(gather[l].scale,in->scale,8*sizeof(float));
    }
    return gather;
}

/* Transfer one FP32 accumulator in 128-byte vectors. A scalar copy
   from VTCM can cost more than projecting a short expert group. */
static void union_copy(float *dst,const float *src) {
    for (unsigned i=0;i<2048;i+=WIDTH)
        qx_hvx_store(dst+i,qx_hvx_load(src+i));
}

int qx_dsp_expert_union(qx_dsp_context *ctx,const uint64_t *sources,unsigned n,unsigned bytes,
                        const qx_expert_route *routes,const void *prepared,float *const *output,unsigned *done) {
    *done=0;
    unsigned grant=ctx->vtcm_bytes;
    unsigned reserved=3*TILE+sizeof(union_scratch);
    if (n<3 || bytes!=UNION_BYTES || !prepared || !ctx->locked || !ctx->stream_dma ||
        ctx->expert_pipeline_mode==QX_EXPERT_REFERENCE ||
        grant<reserved+3*UNION_BYTES || dma_busy(ctx)) return 0;
    unsigned slots=grant>=reserved+UNION_SLOTS*UNION_BYTES?UNION_SLOTS:3;
    unsigned off=(grant-slots*UNION_BYTES)&~127u;
    union_scratch *s=(union_scratch *)(ctx->vtcm+3*TILE);
    expert_activations *rows=expert_rows(ctx);
    if (!rows) rows=&s->fallback;
    uint8_t *ring=ctx->vtcm+off;
    qx_compact_workers *workers=qx_workers_for_dense(ctx);
    ctx->expert_heap_peak=0;
    /* A later nonfinite middle row can decline this entire segment.
       Publish the running sum only after all jobs and DMA have drained. */
    unsigned used=0;
    for (unsigned e=0;e<n;++e)
        for (unsigned r=0;r<routes[e].count;++r) used|=1u<<routes[e].pick[r];
    /* Keep the four-phase clock even on a three-record grant. Skip
       the fourth DMA, then reuse slot zero only after down has read it.
       A missing phase propagates through all three compute stages. The
       sentinel n denotes an idle stage, including during the drain. */
    unsigned issued=0,gate=n,activate=n,down=n;
    for (unsigned i=0;issued<n || gate<n || activate<n || down<n;++i) {
        expert_union_job j={.sum=s->sum,.kernel=int_panels_matmul,.dma=ctx->stream_dma};
        unsigned next=n,slot=i%UNION_SLOTS;
        if (slot<slots && issued<n) {
            next=issued++;
            j.source=sources[next];
            j.next=ring+slot*bytes;
        }
        if (gate<n) {
            j.gate=ring+((i-1)%UNION_SLOTS)*bytes;
            j.input=union_input(prepared,routes+gate,rows->gather);
            j.count=routes[gate].count;
            j.pair=s->gate[(i-1)&1];
        }
        if (down<n) {
            j.down=ring+((i-3)%UNION_SLOTS)*bytes+UNION_GATE_BYTES;
            j.middle=rows->middle[(i-1)&1];
            j.route=routes+down;
        }
        uint64_t start=qx_dsp_ticks();
        int project=j.next || j.gate || j.down;
        if (project) {
            if (workers) qx_workers_start_job(workers,union_matrices,&j);
            else qx_workers_run(ctx,union_matrices,&j);
        }
        if (!i) {
            for (unsigned r=0;r<QX_EXPERT_INPUTS;++r)
                if (used&(1u<<r)) union_copy(s->sum[r],output[r]);
        }
        unsigned bank=i&1;
        int valid=activate==n || union_activate(s->gate[bank],rows->middle[bank],routes[activate].count);
        if (project && workers) qx_workers_join_job(workers);
        /* An unavailable channel declines the union. An actual transfer
           failure takes precedence, since its source may still be live. */
        for (unsigned w=0;w<QX_WORKER_MAX;++w) {
            if (j.status[w]==QX_TILE_FALLBACK) valid=0;
            else if (j.status[w]) return j.status[w];
        }
        down=activate;activate=gate;gate=next;
        if (ctx->counters) {
            qx_kernel_counters *c=&ctx->counters->kernel[QX_KERNEL_EXPERT];
            uint64_t slowest=0;
            for (unsigned w=0;w<QX_WORKER_MAX;++w) if (j.busy[w]>slowest) slowest=j.busy[w];
            c->run_us+=qx_dsp_ticks()-start;
            c->kernel_us+=slowest;
            c->dma_wait_us+=j.dma_wait;
            ++c->calls;
        }
        if (!valid) return 0;
    }
    for (unsigned r=0;r<QX_EXPERT_INPUTS;++r)
        if (used&(1u<<r)) union_copy(output[r],s->sum[r]);
    if (ctx->stream_rows) ctx->stream_rows[2]+=(uint64_t)n*3072;
    if (ctx->counters) ctx->counters->kernel[QX_KERNEL_EXPERT].bytes+=(uint64_t)n*bytes;
    *done=n;
    return 0;
}
