/* Verify complete-record DMA against ordinary pointer execution. The DMA
   stub touches the destination only at wait. Catch early reads, reordered
   expert sums, stale activations, skipped cache hits, partial grants, and
   release or reuse of a still-active DMA source on failure. */
#define QX_SIM_HMX
#define QX_SIM_EXTENDED
#define QX_SIM_TABLE_PAGES
#define QX_SIM_TIME_WORKERS
#include "standalone.inc"
#include "qx_k_panel.h"
#include "activation_table.h"
#include "../../model/graph_dsp.c"

enum { N=4,LAYER=7,BYTES=1138688,GATE_UP=1024*672 };
static const unsigned ids[N]={4,7,19,202};
static const uint32_t types[]={QX_TYPE_Q2_K_TILED,QX_TYPE_Q2_K_TILED,QX_TYPE_Q3_K_TILED};
static uint8_t weights[N][BYTES] __attribute__((aligned(128)));
static token_row rows[QG_MTP_RESIDENT_ROWS];
static float expected[QG_MTP_RESIDENT_ROWS][QG_H];
static graph g;
static routed_batch batch;
static qx_int_row gate[2*QG_MTP_RESIDENT_ROWS],ref;
static void verify_gate(unsigned m) {
    assert(batch.gate_state==1);
    for (unsigned j=0;j<m;++j) {
        const uint16_t *in=m==1?batch.input:batch.converted+j*QG_H;
        assert(!qx_int_quantize_scalar(in,QG_H,&ref));
        assert(!memcmp(ref.q,gate[j].q,QG_H));
        assert(!memcmp(ref.scale,gate[j].scale,QG_H/256*sizeof(float)));
        assert(!memcmp(ref.uhalf,gate[j].uhalf,QG_H/32*sizeof(ref.uhalf[0])));
    }
}
static qx_dma bulk,stream[QX_WORKER_MAX];
static qg_instruction plan={.op=QG_COMPACT_EXPERT,.p={.layer=LAYER}};
static uint64_t counts[4];
int qx_bank_release(qx_bank_lease *lease) { (void)lease;abort(); }
int qx_bank_acquire(const qx_bank_span *span,qx_bank_lease *lease) { (void)span;(void)lease;abort(); }
int HAP_mem_request(HAP_mem_req_payload_t *p) { (void)p;abort(); }
static void setup(unsigned m,unsigned gap) {
    memset(&g,0,sizeof(g));memset(&batch,0,sizeof(batch));
    g.plan=&plan;g.plan_count=1;g.rows=rows;g.count=m;g.batch=&batch;
    g.running=m==1?QG_DECODE_START:QG_VERIFY_START;
    for (unsigned j=0;j<m;++j) {
        token_row *r=rows+j;
        memset(r->result,0,sizeof(r->result));
        for (unsigned k=0;k<QG_H;++k) r->mixed[k]=((int)((k+23*j)*719%509)-254)*0.001f;
        for (unsigned k=0;k<QG_TOP;++k) {
            r->experts[k]=k<N?ids[N-1-k]:240+k;
            r->route[k]=0.12f*(k+1);
        }
        if (j%2) r->experts[2]=230;
        if (gap) r->experts[N]=gap==1?10:35;
    }
    for (unsigned i=0;i<N;++i) {
        routed_stage_record *r=batch.stage+N-1-i;
        r->spec.key=qg_expert_key(LAYER,ids[i]);
        memcpy(r->spec.type,types,sizeof(types));
        r->source=SIM_EXPERT_VA+(uint64_t)i*BYTES;
        r->length=BYTES;
    }
    batch.stage_remaining=N;
    sim_during_work=sim_largest_transfer=sim_transfers=sim_read=sim_overlap=sim_worker_runs=0;
    memset(counts,0,sizeof(counts));
}
/* Each worker moves one aligned slice. Only the first record is
   loaded without a projection, including for uneven divisions. */
static void check_stripes(unsigned records) {
    unsigned workers=worker_count?worker_count:1;
    unsigned longest=128*((BYTES/128+workers-1)/workers);
    assert(sim_transfers==records*workers);
    assert(sim_largest_transfer==longest && sim_read==records*BYTES);
    assert(sim_during_work==sim_transfers-workers);
    printf("worker transfers=%u longest=%u overlapped=%u\n",sim_transfers,longest,sim_during_work);
}
static void check(unsigned m,unsigned grant,unsigned gap) {
    qx_dsp_context ctx={0};
    setup(m,gap);
    unsigned n=gap?gap+1:N;
    for (unsigned i=0;i<n;++i) assert(!expert(&ctx,&g,ids[i],weights[i],types,0,BYTES));
    for (unsigned j=0;j<m;++j) {
        memcpy(expected[j],rows[j].result,sizeof(expected[j]));
        assert(isfinite(expected[j][0]) && expected[j][0]!=0);
    }
    assert(!qx_dsp_release(&ctx));
    setup(m,gap);
    qx_row_cache cache={0};
    /* The pointer path above exercises an unavailable cache. Poison
       both the optional rows and non-contiguous gather scratch here. */
    memset(gate,0x9a,sizeof(gate));
    batch.gate_rows=gate;
    ctx=(qx_dsp_context){.expert_dma=&bulk,.stream_dma=stream,.stream_rows=counts};
    if (grant==VTCM_BYTES) ctx.row_cache=&cache;
    available=grant;
    int enabled=0;
    assert(!qx_dsp_gdn_workspace(&ctx,&enabled) && enabled && ctx.vtcm_bytes==grant);
    uint64_t callbacks=worker_cycles;
    uint64_t start=hexagon_sim_read_pcycles();
    for (unsigned i=0;i<n;) {
        g.expert_cursor=ids[i];
        routed_stage_record *r=stage_expert(&g,qg_expert_key(LAYER,ids[i]));
        assert(r && !consume_stage_expert(&ctx,&g,r,ids[i]));
        while (i<n && ids[i]<=g.expert_cursor) ++i;
    }
    uint64_t elapsed=hexagon_sim_read_pcycles()-start;
    verify_gate(m);
    assert(!ctx.expert_gate_rows);
    for (unsigned j=0;j<m;++j) assert(!memcmp(expected[j],rows[j].result,sizeof(expected[j])));
    assert(batch.stage_remaining==N-n && g.resident_experts==n && sim_read==(size_t)n*BYTES);
    assert(counts[2]==n*3072 && !counts[3]);
    assert(!bulk.active && !sim_pending && !qx_dma_any_active(stream,QX_WORKER_MAX));
    assert(ctx.vtcm_bytes==grant && ctx.expert_dma==&bulk && ctx.stream_dma==stream);
    printf("expert_stream m=%u grant=%u records=%u transfers=%u overlap=%u cycles=%llu\n",
           m,grant,n,sim_transfers,n>=3 && grant>=(4u<<20)?sim_during_work:sim_overlap,elapsed);
    printf("expert union launches=%u records=%u rows=%u\n",sim_worker_runs,n,m);
    printf("union callbacks=%llu\n",(unsigned long long)(worker_cycles-callbacks));
    if (grant>=4u<<20 && n>=3) {
        assert(sim_worker_runs<=n+3+(m>1));
        check_stripes(n);
    } else if (grant>=4u<<20) assert(sim_transfers==n && sim_overlap>=n-1);
    else assert(sim_transfers>n && !sim_overlap);
    if (ctx.row_cache) assert(cache.expert && !((uintptr_t)cache.expert&127));
    qx_row_cache_free(&cache);
    assert(!cache.expert);
    assert(!qx_dsp_release(&ctx));
}
/* The expert union exceeds the VTCM ring. Route overlapping subsets
   of the input rows, including a whole batch through eight experts. */
static void check_union(unsigned M,unsigned grant,unsigned records,unsigned fail_after,int timeout) {
    assert(records>=QG_TOP && records<=13);
    available=grant;
    qx_dsp_context ctx={.verifying=M>6};
    setup(M,0);
    for (unsigned j=0;j<M;++j)
        for (unsigned i=0;i<QG_H;++i) rows[j].result[i]=(float)(1+j+i%7)*-0.03125f;
    for (unsigned j=0;j<M;++j)
        for (unsigned k=0;k<QG_TOP;++k)
            rows[j].experts[k]=(3*j+5*k)%records;
    for (unsigned e=0;e<records;++e)
        assert(!expert(&ctx,&g,e,weights[e%N],types,0,BYTES));
    for (unsigned j=0;j<M;++j) {
        memcpy(expected[j],rows[j].result,sizeof(expected[j]));
        for (unsigned i=0;i<QG_H;++i) rows[j].result[i]=(float)(1+j+i%7)*-0.03125f;
    }
    assert(!qx_dsp_release(&ctx));
    memset(&batch,0,sizeof(batch));batch.gate_rows=gate;
    memset(gate,0xaf,sizeof(gate));
    batch.stage_remaining=records;
    for (unsigned i=0;i<records;++i) {
        routed_stage_record *r=batch.stage+records-1-i;
        r->spec.key=qg_expert_key(LAYER,i);
        memcpy(r->spec.type,types,sizeof(types));
        r->source=SIM_EXPERT_VA+(uint64_t)(i%N)*BYTES;
        r->length=BYTES;
    }
    ctx=(qx_dsp_context){.verifying=M>6,.expert_dma=&bulk,.stream_dma=stream,.stream_rows=counts};
    int enabled=0;
    assert(!qx_dsp_gdn_workspace(&ctx,&enabled) && enabled && ctx.vtcm_bytes==grant);
    sim_during_work=sim_largest_transfer=sim_transfers=sim_read=sim_overlap=sim_worker_runs=0;
    qx_row_cache cache={0};
    if (grant==VTCM_BYTES) ctx.row_cache=&cache;
    sim_async_jobs=0;
    sim_poison_dma=grant==(4u<<20);
    /* Callbacks run in descending worker order. Fail on the last
       slice of the requested record, after all its other slices. */
    sim_fail_after=(fail_after+1)*(worker_count?worker_count:1)-1;
    sim_start_fail=fail_after && !timeout;sim_wait_fail=timeout;
    for (unsigned j=0;j<M;++j) {
        rows[j].core[4095]=123.0f;
        rows[j].down[0]=-456.0f;
    }
    int rc=consume_stage_expert(&ctx,&g,batch.stage+records-1,0);
    for (unsigned j=0;j<M;++j)
        assert(rows[j].core[4095]==123.0f && rows[j].down[0]==-456.0f);
    if (fail_after) {
        assert(rc && sim_transfers==sim_fail_after+timeout);
        assert(batch.stage_remaining==records && !g.resident_experts);
        if (timeout) {
            assert(sim_pending==stream && stream[0].active && qx_dsp_release(&ctx)==AEE_EBADSTATE);
            sim_wait_fail=0;
            assert(!qx_dma_wait(stream,100000));
        }
        assert(!sim_pending && !bulk.active && !qx_dma_any_active(stream,QX_WORKER_MAX));
        for (unsigned j=0;j<M;++j)
            for (unsigned i=0;i<QG_H;++i)
                assert(rows[j].result[i]==(float)(1+j+i%7)*-0.03125f);
        sim_fail_after=sim_start_fail=0;
    } else {
        assert(!rc && !batch.stage_remaining && g.resident_experts==records);
        assert(g.expert_cursor==records-1);
        check_stripes(records);
        assert(sim_read==records*BYTES && counts[2]==records*3072 && !counts[3]);
        /* On a short grant every third down matrix must retire before
           the same slot can receive another full DMA record. */
        unsigned gaps=grant==(4u<<20)?(records-1)/3:0;
        /* If only one record follows the last gap, its activation has
           no projection to overlap. Do not submit an empty worker job. */
        unsigned matrices=records+2+gaps-(gaps && records%3==1);
        assert(sim_worker_runs<=matrices+2);
        assert(!worker_count || sim_async_jobs==matrices+1);
        for (unsigned j=0;j<M;++j) assert(!memcmp(rows[j].result,expected[j],sizeof(expected[j])));
        verify_gate(M);
        printf("PASS ordered union rows=%u records=%u launches=%u overlap=%u grant=%u\n",
               M,records,sim_worker_runs,sim_during_work,grant);
    }
    sim_poison_dma=0;
    if (ctx.row_cache) assert(cache.expert);
    qx_row_cache_free(&cache);
    assert(!cache.expert);
    assert(!pending && ctx.vtcm_bytes==grant && !ctx.expert_gate_rows);
    assert(ctx.expert_dma==&bulk && ctx.stream_dma==stream);
    assert(!qx_dsp_release(&ctx));
}
static void failures(void) {
    available=VTCM_BYTES;
    for (unsigned wait=0;wait<2;++wait) {
        qx_dsp_context ctx={.expert_dma=&bulk,.stream_dma=stream};
        int enabled;
        assert(!qx_dsp_gdn_workspace(&ctx,&enabled) && enabled);
        setup(1,0); batch.gate_rows=gate;
        sim_fail_after=worker_count-1;sim_start_fail=!wait;sim_wait_fail=wait;
        g.expert_cursor=ids[0];
        assert(consume_stage_expert(&ctx,&g,batch.stage+N-1,ids[0])!=0);
        assert(!ctx.expert_gate_rows && ctx.vtcm_bytes==VTCM_BYTES && ctx.expert_dma==&bulk && ctx.stream_dma==stream);
        sim_wait_fail=sim_start_fail=sim_fail_after=0;
        if (wait) {
            assert(stream->active && sim_pending==stream && qx_dsp_release(&ctx)==AEE_EBADSTATE);
            assert(!qx_dma_wait(stream,100000));
        }
        assert(!sim_pending && !qx_dsp_release(&ctx));
    }
}
/* A 33- or 257-row expert runs through HMX and then one integer row.
   Hold the packed data across that boundary. An expert above 64 rows
   also has to work when the wide heap allocation is unavailable. */
/* Exercise the real allocator too. The short page must have the same
   vector alignment as the first, including every alternate row. */
static void check_pages(void) {
    memset(&g,0,sizeof(g));g.limit=QG_CONTEXT;g.last=39;
    uint64_t bytes=0;
    qg_request p={.rows=QG_CHUNK+3};
    assert(!slab_open(&g,&p,&bytes) && bytes>=p.rows*sizeof(slab_row));
    for (unsigned i=0;i<p.rows;++i) {
        slab_row *r=slab_at(g.slab,i);
        assert(!(((uintptr_t)r->input|(uintptr_t)r->result|(uintptr_t)r->hyper)&127));
    }
    free_slab(g.slab);g.slab=NULL;
    puts("PASS full and short slab pages with vector-aligned activations and accumulators");
}
static void check_slab(unsigned grant,int wide,unsigned m,unsigned records) {
    enum { MAX_ROWS=1025 };
    const unsigned lengths[N]={33,71,137,m};
    static prefill_slab slab;
    static slab_row tokens[MAX_ROWS] __attribute__((aligned(128)));
    static float golden[MAX_ROWS][QG_H];
    available=grant;
    qx_dsp_context ctx={0};
    setup(1,0);
    batch.stage_remaining=records;
    g.running=QG_SLAB_START;
    g.slab=&slab;
    memset(&slab,0,sizeof(slab));
    slab.count=slab.cursor=m;slab.layer=LAYER;slab.stage=SLAB_GROUPED;
    if (wide) assert((slab.wide=malloc(QX_PREFILL_MAX_ROWS*QG_H*6)));
    for (unsigned j=0;j<m;++j) {
        if (!(j%QG_CHUNK)) slab.pages[j/QG_CHUNK]=tokens+j;
        memset(tokens[j].result,0,sizeof(tokens[j].result));
        for (unsigned k=0;k<QG_H;++k)
            tokens[j].input[k]=qx_half_bits(((int)((j*31+k)*451%317)-158)*0.002f);
    }
    unsigned at=0;
    for (unsigned i=N-records;i<N;++i) {
        slab.starts[ids[i]]=at;slab.counts[ids[i]]=lengths[i];
        for (unsigned j=0;j<lengths[i];++j) {
            tokens[j].route[i]=0.11f*(i+1);
            slab.members[at++]=(qx_expert_row){tokens[j].input,tokens[j].result,tokens[j].route[i]};
        }
    }
    slab.counts[QG_EXPERTS]=m;slab.expert=ids[N-records];
    /* Use full materialized panels as an independent reference. A short
       group and the tail of a long one must round in exactly the same way. */
    uint16_t *x=memalign(128,QG_CHUNK*QG_H*2);
    float *out=memalign(128,QG_CHUNK*QG_H*4);
    assert(x && out);
    for (unsigned i=N-records;i<N;++i) {
        for (unsigned offset=0;offset<lengths[i];offset+=QG_CHUNK) {
            unsigned n=lengths[i]-offset<QG_CHUNK?lengths[i]-offset:QG_CHUNK;
            for (unsigned j=0;j<n;++j) memcpy(x+j*QG_H,tokens[offset+j].input,QG_H*2);
            memset(x+n*QG_H,0,(QG_CHUNK-n)*QG_H*2);
            uint32_t tiles=0;
            assert(!qx_dsp_slab_expert(&ctx,QG_CHUNK,0,x,weights[i],types,out,NULL,&tiles));
            for (unsigned j=0;j<n;++j) {
                slab_row *r=tokens+offset+j;
                hyper_inject(r->result,r->route[i],out+j*QG_H,QG_H);
            }
        }
    }
    free(x);free(out);
    if (wide) memset(slab.wide,0x6d,QX_PREFILL_MAX_ROWS*QG_H*6);
    for (unsigned j=0;j<m;++j) {
        memcpy(golden[j],tokens[j].result,sizeof(golden[j]));
        assert(isfinite(golden[j][0]) && golden[j][0]!=0);
        memset(tokens[j].result,0,sizeof(tokens[j].result));
    }
    slab.expert=ids[N-records];slab.expert_offset=0;
    ctx.expert_dma=&bulk;ctx.stream_dma=stream;
    qg_slab_reply reply={0};
    HVX_Vector *top=(HVX_Vector *)(vtcm+grant-QX_GATE_TABLE_BYTES);
    int table=wide && grant==VTCM_BYTES;
    if (table) memset(top,0xff,QX_GATE_TABLE_BYTES);
    uint64_t longest=async_longest,callbacks=worker_cycles;
    uint64_t start=hexagon_sim_read_pcycles();
    assert(!slab_step(&ctx,&g,&reply));
    uint64_t cycles=hexagon_sim_read_pcycles()-start;
    assert(reply.step.kind==QG_NEED_BANK && reply.step.value[0]==qg_expert_key(LAYER,QG_EXPERTS));
    assert(!batch.stage_remaining && g.resident_experts==records && slab.expert==QG_EXPERTS && !slab.expert_offset);
    for (unsigned j=0;j<m;++j) assert(!memcmp(golden[j],tokens[j].result,sizeof(golden[j])));
    if (wide) for (unsigned j=0;j<QX_PREFILL_MAX_ROWS*QG_H*6;++j)
        assert(((const uint8_t *)slab.wide)[j]==0x6d);
    assert(!ctx.expert_silu && !pending && !sim_pending && ctx.vtcm_bytes==grant);
    if (table) {
        /* The sources and both complete integer tails must leave the table intact. */
        assert(ctx.vtcm_page>=QX_GATE_TABLE_BYTES);
        HVX_Vector *ref=(HVX_Vector *)(vtcm+1048576);
        qx_gate_table(ref,0,1,1);
        assert(!memcmp(top,ref,QX_GATE_TABLE_BYTES));
    } else assert(!ctx.vtcm_page);
    assert(!qx_dsp_release(&ctx));
    printf("slab_stream wide=%u grant=%u records=%u transfers=%u bytes=%u overlap=%u cycles=%llu rows=%u\n",
           wide,grant,records,sim_transfers,(unsigned)sim_read,sim_overlap,cycles,m);
    printf("slab workers total=%llu longest=%llu\n",(unsigned long long)(worker_cycles-callbacks),
           (unsigned long long)(async_longest-longest));
    assert(sim_read==records*BYTES && sim_transfers==records && sim_overlap>=records-1);
    free(slab.wide);
}
/* Compare an allocated slab to the same pages without projection
   scratch. Midway through expert 5 switch to the untiled fallback. */
static void check_reduction(int interrupt) {
    enum { M=65 };
    static prefill_slab control;
    static float golden[M][QG_X];
    static uint8_t raw[BYTES] __attribute__((aligned(128)));
    const uint32_t plain[]={10,10,11};
    qx_k_tile_rows(10,1024,2048,weights[1],raw,0);
    qx_k_tile_rows(11,2048,512,weights[1]+GATE_UP,raw+GATE_UP,0);
    memset(&g,0,sizeof(g));g.limit=QG_CONTEXT;g.last=39;
    uint64_t bytes;
    assert(!slab_open(&g,&(qg_request){.rows=M},&bytes));
    prefill_slab *allocated=g.slab;
    /* Exercise both real scratch areas on a short simulator case. */
    assert(allocated->partial_rows>=M && allocated->wide_bytes>=(M-QG_CHUNK)*PARTIAL_BYTES);
    allocated->partial_rows=QG_CHUNK;
    memset(&control,0,sizeof(control));
    memcpy(control.pages,allocated->pages,sizeof(control.pages));
    for (unsigned run=0;run<2;++run) {
        qx_dsp_context ctx={0};
        prefill_slab *s=g.slab=run?allocated:&control;
        s->count=s->cursor=M;s->stage=SLAB_PANELS;
        for (unsigned i=0;i<M;++i) {
            slab_row *r=slab_at(s,i);
            memset(r,0,sizeof(*r));
            for (unsigned j=0;j<QG_H;++j) r->input[j]=qx_half_bits(((int)((i+31*j)%271)-133)*0.001f);
            for (unsigned j=0;j<QG_X;++j) r->hyper[j]=0.001f*(int)(j%11);
            for (unsigned j=0;j<4;++j) r->inject[j]=0.31f*(j+1);
            for (unsigned k=0;k<QG_TOP;++k) {
                r->expert[k]=(i*5+k*3)%11;
                r->route[k]=0.019f*(k+1);
                ++s->counts[r->expert[k]];
            }
            r->shared=0.41f;
        }
        assert(!slab_groups(s,NULL));
        /* Profiling captures the router's score order after grouping. */
        for (unsigned i=0;i<M;++i) for (unsigned k=0;k<QG_TOP;++k) {
            assert(slab_at(s,i)->expert[k]==(i*5+k*3)%11);
            assert(slab_at(s,i)->route[k]==0.019f*(k+1));
        }
        while (s->expert<=QG_EXPERTS) {
            unsigned e=s->expert;
            int split=interrupt && e==5,tail=split && s->expert_offset;
            if (tail) assert(s->expert_offset==13);
            assert(!slab_apply_expert(&ctx,&g,e,tail?raw:weights[e%N],tail?plain:types,
                                      split && !tail?13:QG_SLAB_MAX,NULL));
        }
        if (run && !interrupt) for (unsigned i=0;i<M;++i) for (unsigned j=0;j<QG_H;++j)
            assert(slab_at(s,i)->result[j]==0 && "expert scatter touched the FP32 accumulator");
        graph_rows_run(&ctx,M,slab_advance_job,s);
        for (unsigned i=0;i<M;++i) {
            if (!run) memcpy(golden[i],slab_at(s,i)->hyper,sizeof(golden[i]));
            else assert(!memcmp(golden[i],slab_at(s,i)->hyper,sizeof(golden[i])));
        }
        assert(!pending && !qx_dsp_release(&ctx));
    }
    free_slab(allocated);g.slab=NULL;
    printf("PASS ordered expert reduction, 65 rows and four residuals, untiled tail=%d\n",interrupt);
}
int main(void) {
    sim_enable_hmx();worker_count=4;
    check_pages();
    uint32_t seed=54839;
    for (unsigned i=0;i<N;++i) {
        for (unsigned j=0;j<BYTES;++j) weights[i][j]=(seed=seed*1664525u+1013904223u)>>24;
        for (unsigned off=0;off<BYTES;off+=off<GATE_UP?32*84:32*220) {
            for (unsigned j=0;j<128;j+=2) {
                weights[i][off+j]=0;weights[i][off+j+1]=off<GATE_UP?0x1c:0x0c;
            }
        }
    }
    sim_expert=weights[0];sim_bytes=sizeof(weights);
    check_reduction(0);check_reduction(1);
    /* The last staged record alone serves 256 HMX rows and an integer tail. */
    check_slab(VTCM_BYTES,1,257,1);
    check(1,VTCM_BYTES,0);
    check(6,4u<<20,0);
    worker_count=8;
    check(2,VTCM_BYTES,0);
    check(4,VTCM_BYTES,0);
    check(5,VTCM_BYTES,0);
    worker_count=3;
    check(3,VTCM_BYTES,2);
    worker_count=4;
    check(3,VTCM_BYTES,1);
    check(3,VTCM_BYTES,2);
    check(6,4u<<20,2);
    check(1,3u<<20,0);
    /* A failed quantization stays declined for this set. A new router
       must clear the decline and invalidate earlier successful rows. */
    setup(3,0);
    batch.gate_rows=gate;
    batch.converted[QG_H+31]=0x7c00;
    qx_dsp_context ctx={0};
    unsigned picked[]={0,2};
    assert(!prepared_gate(&ctx,&batch,3,picked,2) && batch.gate_state<0);
    static float router[(QG_EXPERTS+1)*QG_H];
    route(&ctx,&g,router,0,NULL);
    assert(!batch.gate_state && !batch.prepared);
    memset(batch.converted,0,sizeof(batch.converted));
    assert(prepared_gate(&ctx,&batch,3,picked,2));
    verify_gate(3);
    route(&ctx,&g,router,0,NULL);
    assert(!batch.gate_state);
    check_union(6,VTCM_BYTES,13,0,0);
    check_union(6,VTCM_BYTES,13,5,0);
    worker_count=8;
    check_union(6,VTCM_BYTES,11,0,0);
    check_union(6,VTCM_BYTES,13,12,0);
    check_union(24,VTCM_BYTES,8,0,0);
    check_union(24,VTCM_BYTES,13,12,0);
    worker_count=4;
    check_union(6,4u<<20,13,0,0);
    check_union(6,4u<<20,8,3,0);
    check_union(6,4u<<20,8,6,1);
    check_union(24,4u<<20,13,0,0);
    check_union(24,4u<<20,8,6,1);
    worker_count=0;
    check(1,4u<<20,2);
    worker_count=4;
    failures();
    check_slab(VTCM_BYTES,1,257,N);
    check_slab(4u<<20,0,257,N);
    /* Same FP32 result when the staged DMA slots leave insufficient
       space for a single sixteen-panel expert and force a smaller retry. */
    worker_count=8;
    check_slab(VTCM_BYTES,1,515,N);
    check_slab(VTCM_BYTES,1,1025,1);
    check_slab(4u<<20,1,515,N);
    puts("PASS record overlap, mixed routing, ordered accumulation, small grant, gap and failure ownership");
    return 0;
}
