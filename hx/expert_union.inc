/* Four records in flight. While DMA fills i+1, HVX projects gate/up for
   i and down for i-2. The owner prepares the middle rows for i-1. No
   transfer has to finish in the short time it takes to apply SwiGLU. */
enum {
    UNION_SLOTS=4, UNION_GATE_TILE=WIDTH*672, UNION_DOWN_TILE=WIDTH*220,
    UNION_GATE_BYTES=1024*672, UNION_BYTES=UNION_GATE_BYTES+2048*220
};
_Static_assert(QX_EXPERT_INPUTS==QX_INT_MAX_ROWS,"expert route capacity");

typedef struct {
    qx_int_row gather[QX_EXPERT_INPUTS];
    qx_int_row middle[2][QX_EXPERT_INPUTS];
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
    uint64_t busy[QX_WORKER_MAX];
} expert_union_job;

static void union_matrices(void *arg,unsigned index,unsigned workers) {
    expert_union_job *j=arg;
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
}

/* Middle rows use the parity opposite to both worker projections.
   The gate of the previous step is complete before the owner reads it. */
static int union_activate(union_scratch *s,unsigned bank,unsigned count) {
    uint16_t middle[512] __attribute__((aligned(128)));
    for (unsigned r=0;r<count;++r) {
        const float *gate=s->gate[bank]+r*1024;
        qx_swiglu_half(gate,gate+512,512,middle);
        if (qx_int_quantize(middle,512,s->middle[bank]+r)) return 0;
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

int qx_dsp_expert_union(qx_dsp_context *ctx,const uint64_t *sources,unsigned n,unsigned bytes,
                        const qx_expert_route *routes,const void *prepared,float *const *output,unsigned *done) {
    *done=0;
    qx_dma *dma=ctx->expert_dma;
    unsigned grant=ctx->vtcm_bytes;
    if (n<4 || bytes!=UNION_BYTES || !prepared || !ctx->locked || !dma || !ctx->stream_dma ||
        ctx->expert_pipeline_mode==QX_EXPERT_REFERENCE ||
        grant<3*TILE+sizeof(union_scratch)+UNION_SLOTS*UNION_BYTES ||
        dma_busy(ctx) || qx_dma_open(dma)) return 0;
    unsigned off=(grant-UNION_SLOTS*UNION_BYTES)&~127u;
    union_scratch *s=(union_scratch *)(ctx->vtcm+3*TILE);
    uint8_t *ring=ctx->vtcm+off;
    qx_compact_workers *workers=qx_workers_for_dense(ctx);
    ctx->expert_heap_peak=0;
    int rc=qx_dma_start64(dma,sources[0],ctx->vtcm,grant,off,bytes);
    if (rc) return rc;
    /* A later nonfinite middle row can decline this entire segment.
       Publish the running sum only after all jobs and DMA have drained. */
    unsigned used=0;
    for (unsigned e=0;e<n;++e)
        for (unsigned r=0;r<routes[e].count;++r) used|=1u<<routes[e].pick[r];
    for (unsigned r=0;r<QX_EXPERT_INPUTS;++r)
        if (used&(1u<<r)) memcpy(s->sum[r],output[r],sizeof(s->sum[r]));
    for (unsigned i=0;i<n+2;++i) {
        if (i<n && (rc=wait_record(ctx,dma))) return rc;
        if (i+1<n) {
            unsigned at=off+((i+1)%UNION_SLOTS)*bytes;
            rc=qx_dma_start64(dma,sources[i+1],ctx->vtcm,grant,at,bytes);
            if (rc) return rc;
        }
        expert_union_job j={.sum=s->sum,.kernel=int_panels_matmul};
        if (i<n) {
            j.gate=ring+(i%UNION_SLOTS)*bytes;
            j.input=union_input(prepared,routes+i,s->gather);
            j.count=routes[i].count;
            j.pair=s->gate[i&1];
        }
        if (i>=2) {
            j.down=ring+((i-2)%UNION_SLOTS)*bytes+UNION_GATE_BYTES;
            j.middle=s->middle[i&1];
            j.route=routes+i-2;
        }
        uint64_t start=qx_dsp_ticks();
        if (workers) qx_workers_start_job(workers,union_matrices,&j);
        else qx_workers_run(ctx,union_matrices,&j);
        int valid=!i || i>n || union_activate(s,(i-1)&1,routes[i-1].count);
        if (workers) qx_workers_join_job(workers);
        if (ctx->counters) {
            qx_kernel_counters *c=&ctx->counters->kernel[QX_KERNEL_EXPERT];
            uint64_t slowest=0;
            for (unsigned w=0;w<QX_WORKER_MAX;++w) if (j.busy[w]>slowest) slowest=j.busy[w];
            c->run_us+=qx_dsp_ticks()-start;
            c->kernel_us+=slowest;
            ++c->calls;
        }
        if (!valid) return dma->active?wait_record(ctx,dma):0;
    }
    for (unsigned r=0;r<QX_EXPERT_INPUTS;++r)
        if (used&(1u<<r)) memcpy(output[r],s->sum[r],sizeof(s->sum[r]));
    if (ctx->stream_rows) ctx->stream_rows[2]+=(uint64_t)n*3072;
    if (ctx->counters) ctx->counters->kernel[QX_KERNEL_EXPERT].bytes+=(uint64_t)n*bytes;
    *done=n;
    return 0;
}
