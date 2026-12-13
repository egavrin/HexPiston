/* Complete v5 records, in increasing expert-ID order. Reserve two banks
   of three records so the next bank can fill during the three compute
   phases. The input subsets may differ for every expert in a bank. */
enum {
    UNION_GROUP=3, UNION_ROWS=UNION_GROUP*QX_INT_MAX_ROWS,
    UNION_GATE_TILE=WIDTH*672, UNION_DOWN_TILE=WIDTH*220,
    UNION_GATE_BYTES=1024*672, UNION_BYTES=UNION_GATE_BYTES+2048*220
};
_Static_assert(QX_EXPERT_INPUTS==QX_INT_MAX_ROWS,"expert route capacity");

typedef struct {
    const qx_expert_route *route;
    const uint8_t *bank;
    const qx_int_row *input[UNION_GROUP];
    qx_int_row *temp;
    float *gate;
    float *const *output;
    unsigned count;
    int_panels_kernel kernel;
    int failed[UNION_ROWS];
    uint64_t busy[QX_WORKER_MAX];
} expert_union_job;

/* The same 32-channel kernels as the individual VTCM path. Keep the
   prefetch of each call within its own fully transferred record. */
static void union_gate(void *arg,unsigned index,unsigned workers) {
    expert_union_job *j=arg;
    uint64_t start=qx_dsp_ticks();
    unsigned first=32*index/workers,end=32*(index+1)/workers;
    for (unsigned e=0;e<j->count;++e) {
        const uint8_t *w=j->bank+e*UNION_BYTES;
        float *gate=j->gate+e*QX_INT_MAX_ROWS*1024;
        for (unsigned t=first;t<end;++t)
            j->kernel(QX_TYPE_Q2_K_TILED,WIDTH,2048,w+t*UNION_GATE_TILE,j->input[e],
                      j->route[e].count,gate+t*WIDTH,1024);
    }
    j->busy[index]=qx_dsp_ticks()-start;
}

/* The gate phase has finished reading the gathered inputs. Reuse their
   slots for per-expert down activations, including quantizer scratch. */
static void union_activate(void *arg,unsigned index,unsigned workers) {
    expert_union_job *j=arg;
    uint64_t start=qx_dsp_ticks();
    uint16_t middle[512] __attribute__((aligned(128)));
    unsigned task=0;
    for (unsigned e=0;e<j->count;++e) {
        for (unsigned r=0;r<j->route[e].count;++r,++task) if (task%workers==index) {
            unsigned slot=e*QX_INT_MAX_ROWS+r;
            const float *gate=j->gate+slot*1024;
            qx_swiglu_half(gate,gate+512,512,middle);
            j->failed[slot]=qx_int_quantize(middle,512,j->temp+slot);
        }
    }
    j->busy[index]=qx_dsp_ticks()-start;
}

/* One worker owns all contributions to its output channels. A single
   tile of down results is live. The order and FP32 rounding are unchanged. */
static void union_down(void *arg,unsigned index,unsigned workers) {
    expert_union_job *j=arg;
    uint64_t start=qx_dsp_ticks();
    float tile[QX_INT_MAX_ROWS*WIDTH] __attribute__((aligned(128)));
    unsigned first=64*index/workers,end=64*(index+1)/workers;
    for (unsigned t=first;t<end;++t) {
        for (unsigned e=0;e<j->count;++e) {
            const qx_expert_route *route=j->route+e;
            const uint8_t *w=j->bank+e*UNION_BYTES+UNION_GATE_BYTES;
            j->kernel(QX_TYPE_Q3_K_TILED,WIDTH,512,w+t*UNION_DOWN_TILE,j->temp+e*QX_INT_MAX_ROWS,
                      route->count,tile,WIDTH);
            for (unsigned r=0;r<route->count;++r)
                add_expert_tile(j->output[route->pick[r]]+t*WIDTH,qx_hvx_float(route->scale[r]),
                                ((const HVX_Vector *)tile)[r]);
        }
    }
    j->busy[index]=qx_dsp_ticks()-start;
}

static void union_run(qx_dsp_context *ctx,expert_union_job *j,qx_worker_job phase) {
    uint64_t start=qx_dsp_ticks();
    qx_workers_run(ctx,phase,j);
    if (ctx->counters) {
        qx_kernel_counters *c=&ctx->counters->kernel[QX_KERNEL_EXPERT];
        uint64_t slowest=0;
        for (unsigned i=0;i<QX_WORKER_MAX;++i) if (j->busy[i]>slowest) slowest=j->busy[i];
        c->run_us+=qx_dsp_ticks()-start;
        c->kernel_us+=slowest;
        ++c->calls;
    }
}

int qx_dsp_expert_union(qx_dsp_context *ctx,const uint64_t *sources,unsigned n,unsigned bytes,
                        const qx_expert_route *routes,const void *prepared,float *const *output,unsigned *done) {
    *done=0;
    qx_dma *dma=ctx->expert_dma;
    unsigned grant=ctx->vtcm_bytes;
    size_t scratch=3*TILE+UNION_ROWS*(sizeof(qx_int_row)+1024*sizeof(float));
    if (n<=UNION_GROUP || bytes!=UNION_BYTES || !prepared || !ctx->locked || !dma || !ctx->stream_dma ||
        ctx->expert_pipeline_mode==QX_EXPERT_REFERENCE || grant<scratch+2*UNION_GROUP*UNION_BYTES ||
        dma_busy(ctx) || qx_dma_open(dma)) return 0;
    unsigned off=(grant-2*UNION_GROUP*UNION_BYTES)&~127u;
    const qx_int_row *rows=prepared;
    qx_int_row *temp=(qx_int_row *)(ctx->vtcm+3*TILE);
    unsigned active=1+(n-1)%UNION_GROUP,bank=0;
    ctx->expert_heap_peak=0;
    /* Prime the short group first. Every subsequent bank has exactly
       three records, one transfer per phase on the session descriptor. */
    for (unsigned i=0;i<active;++i) {
        int rc=qx_dma_start64(dma,sources[i],ctx->vtcm,grant,off+i*bytes,bytes);
        if (rc || (rc=wait_record(ctx,dma))) return rc;
    }
    while (*done<n) {
        expert_union_job j={.bank=ctx->vtcm+off+bank*UNION_GROUP*bytes,.route=routes+*done,
                            .count=active,.temp=temp,.gate=(float *)(temp+UNION_ROWS),
                            .output=output,.kernel=int_panels_matmul};
        for (unsigned e=0;e<active;++e) {
            const qx_expert_route *r=j.route+e;
            if (r->pick[r->count-1]-r->pick[0]+1==r->count) j.input[e]=rows+r->pick[0];
            else {
                qx_int_row *gather=temp+e*QX_INT_MAX_ROWS;
                for (unsigned l=0;l<r->count;++l) {
                    const qx_int_row *in=rows+r->pick[l];
                    memcpy(gather[l].q,in->q,2048);
                    memcpy(gather[l].uhalf,in->uhalf,64*sizeof(*in->uhalf));
                    memcpy(gather[l].scale,in->scale,8*sizeof(float));
                }
                j.input[e]=gather;
            }
        }
        const qx_worker_job phase[]={union_gate,union_activate,union_down};
        unsigned next=*done+active;
        for (unsigned p=0;p<UNION_GROUP;++p) {
            if (next<n) {
                unsigned at=off+((bank^1)*UNION_GROUP+p)*bytes;
                int rc=qx_dma_start64(dma,sources[next+p],ctx->vtcm,grant,at,bytes);
                if (rc) return rc;
            }
            union_run(ctx,&j,phase[p]);
            if (next<n) {
                int rc=wait_record(ctx,dma);
                if (rc) return rc;
            }
            /* No accumulator in this group has changed yet. The caller
               can resume with the ordinary non-finite fallback. */
            if (phase[p]==union_activate)
                for (unsigned i=0;i<active*QX_INT_MAX_ROWS;++i) if (j.failed[i]) return 0;
        }
        if (ctx->stream_rows) ctx->stream_rows[2]+=(uint64_t)active*3072;
        if (ctx->counters) ctx->counters->kernel[QX_KERNEL_EXPERT].bytes+=(uint64_t)active*bytes;
        *done=next;
        bank^=1;
        active=UNION_GROUP;
    }
    return 0;
}
