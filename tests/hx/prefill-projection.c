/* Black-box v5 projection through the production DSP objects, including HMX.
   Compare the full activation-to-result path with unpacking GGUF rows, decoding
   them and running the original FP16 matrix routine. The simulator supplies a
   single HMX context, and no Android, QuRT scheduler or FastRPC service. */
#define QX_SIM_HMX
#define QX_SIM_TABLE_PAGES
#define QX_SIM_EXTENDED
#define QX_SIM_TIME_WORKERS
#include "standalone.inc"
#include "qx_k_panel.h"
#include "activation.h"
#include "../../model/hyper_rows.h"

static uint32_t seed=27;
static uint8_t random_byte(void) {
    seed=seed*1664525u+1013904223u;
    return (uint8_t)(seed>>24);
}
static void write_half(void *dst,float x) {
    __fp16 h=x;
    memcpy(dst,&h,2);
}
static void projection(qx_dsp_context *ctx,unsigned base,unsigned m,unsigned n,unsigned k,unsigned workers) {
    size_t bytes=n*qx_dsp_row_bytes(base,k);
    uint8_t *gguf=memalign(128,bytes),*tiles=memalign(128,bytes+128);
    uint16_t *x=memalign(128,2*m*k),*w=memalign(128,2*n*k);
    float *expected=memalign(128,4*m*n),*actual=memalign(128,4*(m*n+32));
    assert(gguf && tiles && x && w && expected && actual);
    unsigned block=base==30 ? 2 : base==8 ? 34 : qx_k_block_bytes(base);
    for (size_t b=0;b<bytes;b+=block) {
        if (base==30) {
            uint16_t bf=(uint16_t)(0x3980+(random_byte()<<2));
            if (random_byte()&1) bf|=0x8000;
            memcpy(gguf+b,&bf,2);
            continue;
        }
        for (unsigned i=0;i<block;++i) gguf[b+i]=random_byte();
        unsigned offset=base==10?80:base==11?108:0;
        write_half(gguf+b+offset,((int)random_byte()-128)*0.000003f);
        if (base==10 || base==12) write_half(gguf+b+offset+2,random_byte()*0.00001f);
    }
    for (unsigned i=0;i<m*k;++i) write_half(x+i,((int)random_byte()-127)*0.003f);
    unsigned skew=(m&1);
    if (base==30) memcpy(tiles+skew,gguf,bytes);
    else qx_k_tile_rows(base,n,k,tiles+skew,gguf,1);
    memset(gguf,0,bytes);
    memset(actual,0xa5,4*(m*n+32));
    printf("projection type=%u m=%u n=%u k=%u workers=%u\n",base,m,n,k,workers);
    hexagon_sim_clear_timer();
    hexagon_sim_start_timer();
    if (base==30) memcpy(gguf,tiles+skew,bytes);
    else qx_k_tile_rows(base,n,k,tiles+skew,gguf,0);
    qx_compact_decode_rows(base,gguf,n,k,w);
    assert(!qx_dsp_matmul(ctx,m,n,k,x,w,expected));
    hexagon_sim_end_timer();
    printf("row decode + FP16 projection ");
    hexagon_sim_show_timer(stdout);

    unsigned type=base==30?30:qx_k_tile_type(base);
    if (base==30 && m%32==0) {
        // The prepared panel API retains the original compact path. Time
        // both paths in this binary, with the same data and simulator.
        hexagon_sim_clear_timer();
        hexagon_sim_start_timer();
        for (unsigned j=0;j<m;j+=32) {
            qx_activation_panel panel;
            assert(!qx_dsp_prepare_panel(ctx,32,k,x+j*k,&panel));
            assert(!qx_dsp_compact_panel_matmul(ctx,&panel,type,n,tiles+skew,actual+j*n));
        }
        hexagon_sim_end_timer();
        printf("prepared 32-row panels ");
        hexagon_sim_show_timer(stdout);
        assert(!memcmp(expected,actual,4*m*n));
        memset(actual,0xa5,4*(m*n+32));
        // Also check dispatch from the ordinary single panel entry point.
        hexagon_sim_clear_timer();
        hexagon_sim_start_timer();
        for (unsigned j=0;j<m;j+=32)
            assert(!qx_dsp_compact_matmul(ctx,type,32,n,k,x+j*k,tiles+skew,actual+j*n));
        hexagon_sim_end_timer();
        printf("compact 32-row panels ");
        hexagon_sim_show_timer(stdout);
        assert(!memcmp(expected,actual,4*m*n));
        memset(actual,0xa5,4*(m*n+32));
    }
    worker_count=workers;
    if (m>64 && m%64==0) {
        // Compare the original 64-row schedule with one expansion for
        // four to eight panels. Use identical quantized bytes each time.
        hexagon_sim_clear_timer();
        hexagon_sim_start_timer();
        for (unsigned start=0;start<m;start+=64)
            assert(qx_dsp_tiled_prefill(ctx,type,64,n,k,x+start*k,tiles+skew,actual+start*n)==1);
        hexagon_sim_end_timer();
        printf("tiled 64-row batches ");
        hexagon_sim_show_timer(stdout);
        assert(!memcmp(expected,actual,4*m*n));
        memset(actual,0xa5,4*(m*n+32));
    }
    uint64_t before=ctx->tiles;
    hexagon_sim_clear_timer();
    hexagon_sim_start_timer();
    /* The packed API remains capped at 256. Compare a full graph
       stripe below with both this split and the original FP16 path. */
    int rc=1;
    for (unsigned r=0;r<m && rc==1;r+=QX_PREFILL_MAX_ROWS) {
        unsigned count=m-r<QX_PREFILL_MAX_ROWS?m-r:QX_PREFILL_MAX_ROWS;
        rc=qx_dsp_tiled_prefill(ctx,type,count,n,k,x+r*k,tiles+skew,actual+r*n);
    }
    hexagon_sim_end_timer();
    printf("tiled projection ");
    hexagon_sim_show_timer(stdout);
    assert(rc==1 && !pending && ctx->tiles-before==((m+31)/32)*((n+31)/32)*(k/32));
    unsigned nonzero=0;
    for (unsigned i=0;i<m*n;++i) {
        if (actual[i]!=expected[i]) {
            printf("mismatch at %u expected=%g actual=%g\n",i,expected[i],actual[i]);
            abort();
        }
        nonzero+=actual[i]!=0;
    }
    assert(nonzero>m*n/2);
    for (unsigned i=0;i<32;++i) {
        unsigned bits;
        memcpy(&bits,actual+m*n+i,4);
        assert(bits==0xa5a5a5a5u);
    }
    /* Scatter the input and output rows, leaving unaligned gaps on both
       sides of each field, as in two independent token_row allocations. */
    float *src=malloc((k+3)*m*sizeof(*src)),*dst=malloc((n+5)*m*sizeof(*dst));
    const float *sources[QX_GRAPH_MAX_ROWS];
    float *outputs[QX_GRAPH_MAX_ROWS];
    assert(src && dst);
    memset(dst,0xa5,(n+5)*m*sizeof(*dst));
    for (unsigned i=0;i<m;++i) {
        float *row=src+(m-1-i)*(k+3)+1;
        for (unsigned j=0;j<k;++j) {
            __fp16 f;
            memcpy(&f,x+i*k+j,2);
            row[j]=(float)f;
            /* Values between two representable halves round back to f. */
            if (j%3==0) row[j]*=1.00006103515625f;
        }
        sources[i]=row;
        outputs[i]=dst+i*(n+5)+1;
    }
    const float *last=sources[m-1];
    sources[m-1]=NULL;
    assert(qx_dsp_tiled_rows(ctx,type,m,n,k,sources,tiles+skew,outputs,0)==0);
    sources[m-1]=last;
    unsigned prev_grant=ctx->vtcm_bytes;
    ctx->vtcm_bytes=8192;
    assert(qx_dsp_tiled_rows(ctx,type,m,n,k,sources,tiles+skew,outputs,0)==0);
    ctx->vtcm_bytes=prev_grant;
    for (unsigned i=0;i<(n+5)*m*4;++i) assert(((uint8_t *)dst)[i]==0xa5);
    before=ctx->tiles;
    async_longest=async_total=0;
    uint64_t callbacks=worker_cycles,started=hexagon_sim_read_pcycles();
    assert(qx_dsp_tiled_rows(ctx,type,m,n,k,sources,tiles+skew,outputs,0)==1 && !pending);
    uint64_t elapsed=hexagon_sim_read_pcycles()-started;
    callbacks=worker_cycles-callbacks;
    assert(elapsed>=callbacks);
    printf("scatter type=%u m=%u n=%u k=%u serial=%llu callbacks=%llu queue=%llu\n",
           base,m,n,k,(unsigned long long)elapsed,(unsigned long long)callbacks,
           (unsigned long long)(elapsed-callbacks));
    if (workers) {
        printf("bank work type=%u m=%u n=%u k=%u workers=%u total=%llu longest=%llu\n",
               base,m,n,k,workers,async_total,async_longest);
        /* One 8192-channel input stripe is enough work for eight workers.
           This is a load balance check. The simulator runs jobs serially. */
        if (n==32 && k==8192 && workers==8) {
            fflush(stdout);
            assert(async_total && async_longest*2<async_total);
        }
    }
    assert(ctx->tiles-before==((m+31)/32)*((n+31)/32)*(k/32));
    for (unsigned i=0;i<m;++i) {
        assert(!memcmp(expected+i*n,outputs[i],4*n));
        for (unsigned j=0;j<5;++j) {
            uint32_t bits;
            memcpy(&bits,(j?outputs[i]+n+j-1:outputs[i]-1),4);
            assert(bits==0xa5a5a5a5u);
        }
    }
    if (m==65 && n==1060 && k==256) {
        /* Leave exactly two weight stripes after the three input panels.
           Poison the rest of VTCM as if it held a compressed expert. */
        unsigned aligned=(((uintptr_t)ctx->vtcm+3*2048+16383)&~(uintptr_t)16383)-(uintptr_t)ctx->vtcm;
        unsigned size=aligned+5*32*k*2;
        assert(size+65536<=prev_grant);
        ctx->vtcm_bytes=size;
        memset(ctx->vtcm+size,0xa7,65536);
        memset(dst,0xa5,(n+5)*m*sizeof(*dst));
        assert(qx_dsp_tiled_rows(ctx,type,m,n,k,sources,tiles+skew,outputs,0)==1 && !pending);
        for (unsigned i=0;i<m;++i) assert(!memcmp(expected+i*n,outputs[i],4*n));
        for (unsigned i=0;i<65536;++i) assert(ctx->vtcm[size+i]==0xa7);
        ctx->vtcm_bytes=prev_grant;
    }
    if (k>=n && m%64==0) {
        for (unsigned i=0;i<m;++i) outputs[i]=(float *)sources[i];
        assert(qx_dsp_tiled_rows(ctx,type,m,n,k,sources,tiles+skew,outputs,0)==1 && !pending);
        for (unsigned i=0;i<m;++i) assert(!memcmp(expected+i*n,outputs[i],4*n));
    }
    free(src);free(dst);
    unsigned grant=ctx->vtcm_bytes;
    ctx->vtcm_bytes=8192;
    assert(qx_dsp_tiled_prefill(ctx,type,m,n,k,x,tiles+skew,actual)==0 && !pending);
    ctx->vtcm_bytes=grant;
    assert(qx_dsp_tiled_prefill(ctx,type,6,n,k,x,tiles+skew,actual)==0 && !pending);
    assert(qx_dsp_tiled_prefill(ctx,type,257,n,k,x,tiles+skew,actual)==0 && !pending);
    worker_count=0;
    free(gguf); free(tiles); free(x); free(w); free(expected); free(actual);
    puts("PASS exact, nonzero, guard and fallback");
    fflush(stdout);
}
/* Run complete experts in one pass and against ordinary 64-row batches.
   A 640 KiB grant only fits the latter. The split includes a partial panel. */
static void check_accumulation(qx_dsp_context *ctx,unsigned m,const uint32_t types[3],
                               const uint16_t *x,const uint8_t *weights,const float *expected) {
    enum { H=2048, STRIDE=H+5 };
    qx_expert_row rows[QX_GRAPH_MAX_ROWS];
    float *actual=memalign(128,m*STRIDE*sizeof(float));
    float *want=memalign(128,m*STRIDE*sizeof(float));
    assert(actual && want);
    for (unsigned i=0;i<m*STRIDE;++i) actual[i]=((int)(i%211)-97)*0x1.0p-8f;
    memcpy(want,actual,m*STRIDE*sizeof(float));
    for (unsigned i=0;i<m;++i) {
        unsigned j=m-1-i;
        rows[i]=(qx_expert_row){x+j*H,actual+j*STRIDE+1,((int)(i%7)-3)*0.17f};
    }
    /* A previous low-grant fallback may have used heap. Include every
       declined and successful direct call in this measurement. */
    ctx->expert_heap_peak=0;
    unsigned grant=ctx->vtcm_bytes;
    ctx->vtcm_bytes=8192;
    assert(qx_dsp_accumulate_expert(ctx,m,rows,weights,types)==0 && !pending);
    assert(qx_dsp_accumulate_expert(ctx,6,rows,weights,types)==0 && !pending);
    ctx->vtcm_bytes=grant;
    assert(qx_dsp_accumulate_expert(ctx,0,rows,weights,types)==0 && !pending);
    assert(qx_dsp_accumulate_expert(ctx,QX_GRAPH_MAX_ROWS+1,rows,weights,types)==0 && !pending);
    float *last=rows[m-1].result;rows[m-1].result=NULL;
    assert(qx_dsp_accumulate_expert(ctx,m,rows,weights,types)==0 && !pending);
    rows[m-1].result=last;
    /* A deferred batch needs an aligned destination for every row. */
    rows[0].partial=(uint16_t *)actual;
    assert(!qx_dsp_accumulate_expert(ctx,m,rows,weights,types) && !pending);
    for (unsigned i=0;i<m;++i) rows[i].partial=(uint16_t *)actual+i*H;
    ++rows[m-1].partial;
    assert(!qx_dsp_accumulate_expert(ctx,m,rows,weights,types) && !pending);
    for (unsigned i=0;i<m;++i) rows[i].partial=NULL;
    assert(!memcmp(want,actual,m*STRIDE*sizeof(float)));
    for (unsigned i=0;i<m;++i) {
        unsigned j=m-1-i;
        hyper_inject(want+j*STRIDE+1,rows[i].scale,expected+j*H,H);
    }
    /* Prefixes of a 7-row projection must match the materialized HMX
       result, including guards. The reversed rows leave a clean prefix. */
    if (m==7) for (unsigned n=1;n<m;++n) {
        unsigned first=(m-n)*STRIDE;
        assert(qx_dsp_accumulate_expert(ctx,n,rows,weights,types)==1 && !pending);
        for (unsigned i=0;i<first;++i) assert(actual[i]==((int)(i%211)-97)*0x1.0p-8f);
        assert(!memcmp(actual+first,want+first,n*STRIDE*sizeof(float)));
        for (unsigned i=first;i<m*STRIDE;++i) actual[i]=((int)(i%211)-97)*0x1.0p-8f;
    }
    const unsigned grants[]={grant,4u<<20,2u<<20};
    for (unsigned t=0;t<(worker_count==8?3u:1u);++t) {
        ctx->vtcm_bytes=grants[t];
        assert(grants[t]<=grant);
        if (grants[t]<grant) memset(ctx->vtcm+grants[t],0xa5,grant-grants[t]);
        for (unsigned i=0;i<m*STRIDE;++i) actual[i]=((int)(i%211)-97)*0x1.0p-8f;
        if (m>QX_PREFILL_MAX_ROWS && grants[t]==(2u<<20)) {
            assert(!qx_dsp_accumulate_expert(ctx,m,rows,weights,types) && !pending);
            for (unsigned i=0;i<m*STRIDE;++i) assert(actual[i]==((int)(i%211)-97)*0x1.0p-8f);
            for (unsigned i=grants[t];i<grant;++i) assert(ctx->vtcm[i]==0xa5);
            puts("PASS wide expert declined 2 MiB before scatter");
            continue;
        }
        if (m>QX_PREFILL_MAX_ROWS && grants[t]==grant) {
            unsigned cut=QX_PREFILL_MAX_ROWS;
            uint64_t start=hexagon_sim_read_pcycles();
            assert(qx_dsp_accumulate_expert(ctx,cut,rows,weights,types)==1 && !pending);
            assert(qx_dsp_accumulate_expert(ctx,m-cut,rows+cut,weights,types)==1 && !pending);
            uint64_t elapsed=hexagon_sim_read_pcycles()-start;
            assert(!memcmp(want,actual,m*STRIDE*sizeof(float)));
            printf("PASS split expert type=%u m=%u serial=%llu\n",
                   (unsigned)types[0],m,(unsigned long long)elapsed);
            fflush(stdout);
            for (unsigned i=0;i<m*STRIDE;++i) actual[i]=((int)(i%211)-97)*0x1.0p-8f;
        }
        watch_tiles=ctx;
        idle_dispatches=0;uncovered_cycles=0;
        unsigned jobs=sim_worker_runs;
        uint64_t longest=async_longest,callbacks=worker_cycles,start=hexagon_sim_read_pcycles();
        assert(qx_dsp_accumulate_expert(ctx,m,rows,weights,types)==1 && !pending);
        uint64_t elapsed=hexagon_sim_read_pcycles()-start;
        watch_tiles=NULL;
        assert(!memcmp(want,actual,m*STRIDE*sizeof(float)) && !ctx->expert_heap_peak);
        for (unsigned i=grants[t];i<grant;++i) assert(ctx->vtcm[i]==0xa5);
        printf("PASS direct expert type=%u m=%u workers=%u serial=%llu callbacks=%llu "
               "grant=%u launches=%u idle=%u uncovered=%llu longest=%llu\n",(unsigned)types[0],m,worker_count,
               (unsigned long long)elapsed,(unsigned long long)(worker_cycles-callbacks),
               grants[t],sim_worker_runs-jobs,idle_dispatches,(unsigned long long)uncovered_cycles,
               (unsigned long long)(async_longest-longest));
        fflush(stdout);
        if (worker_count && grants[t]==VTCM_BYTES) {
            assert(idle_dispatches==1);
            assert(sim_worker_runs-jobs<=7);
        }
    }
    ctx->vtcm_bytes=grant;
    free(want);free(actual);
}

/* Independent unfused oracle. Keep the full FP32 projections and round
   SwiGLU once to FP16, even on the 7-row boundary and an odd panel tail.
   The fused path must not write past m rows or request a heap intermediate. */
static void check_middle(qx_dsp_context *ctx,unsigned m,unsigned shared,const uint32_t types[3],
                         const uint16_t *x,const uint8_t *weights,float *want,float *out) {
    enum { H=2048,F=512 };
    uint16_t *middle=memalign(128,m*F*2);
    assert(middle);
    unsigned at=2*F*qx_dsp_row_bytes(types[0],H);
    assert(qx_dsp_tiled_prefill(ctx,types[0],m,2*F,H,x,weights,out)==1);
    for (unsigned j=0;j<m;++j)
        qx_swiglu_half(out+j*2*F,out+j*2*F+F,F,middle+j*F);
    assert(qx_dsp_tiled_prefill(ctx,types[2],m,H,F,middle,weights+at,want)==1);
    free(middle);
    ctx->expert_heap_peak=0;
    memset(out,0x5a,m*H*4+128);
    uint32_t tiles;
    uint64_t start=hexagon_sim_read_pcycles();
    assert(!qx_dsp_slab_expert(ctx,m,shared,x,weights,types,out,NULL,&tiles));
    uint64_t cycles=hexagon_sim_read_pcycles()-start;
    printf("SwiGLU rows=%u shared=%u workers=%u heap=%u cycles=%llu\n",
           m,shared,worker_count,(unsigned)ctx->expert_heap_peak,(unsigned long long)cycles);
    assert(!memcmp(out,want,m*H*4) && !pending);
    for (unsigned i=0;i<128;++i) assert(((uint8_t *)(out+m*H))[i]==0x5a);
    assert(!ctx->expert_heap_peak);
    check_accumulation(ctx,m,types,x,weights,want);
}

static void expert(qx_dsp_context *ctx,unsigned m,unsigned shared) {
    enum { H=2048,F=512 };
    const unsigned bases[]={shared?8:10,shared?8:10,shared?8:11};
    uint32_t types[3];
    uint8_t *weights=memalign(128,4u<<20),*gguf=memalign(128,2u<<20);
    uint16_t *x=memalign(128,m*H*2);
    float *want=memalign(128,m*H*4),*out=memalign(128,m*H*4+128);
    assert(weights && gguf && x && want && out);
    size_t offset=0;
    for (unsigned j=0;j<3;++j) {
        unsigned n=j==2?H:F,k=j==2?F:H,base=bases[j];
        unsigned bytes=n*qx_dsp_row_bytes(base,k),block=base==8?34:qx_k_block_bytes(base);
        for (unsigned b=0;b<bytes;b+=block) {
            for (unsigned i=0;i<block;++i) gguf[b+i]=random_byte();
            unsigned scale=base==8?0:base==10?80:108;
            write_half(gguf+b+scale,((int)random_byte()-127)*0.000003f);
            if (base==10) write_half(gguf+b+82,random_byte()*0.000002f);
        }
        qx_k_tile_rows(base,n,k,weights+offset,gguf,1);
        offset+=bytes;
        types[j]=qx_k_tile_type(base);
    }
    for (unsigned i=0;i<m*H;++i) write_half(x+i,((int)random_byte()-127)*0.001f);
    if (m>QX_PREFILL_MAX_ROWS) {
        /* Separate, materialized experts are the oracle for wide scatter. */
        worker_count=8;
        for (unsigned i=0;i<m;i+=QX_PREFILL_MAX_ROWS) {
            unsigned n=m-i<QX_PREFILL_MAX_ROWS?m-i:QX_PREFILL_MAX_ROWS;
            uint32_t wide;
            assert(!qx_dsp_slab_expert(ctx,n,shared,x+i*H,weights,types,want+i*H,NULL,&wide));
        }
        assert(!qx_dsp_tiled_prefill(ctx,types[0],m,2*F,H,x,weights,out));
        check_accumulation(ctx,m,types,x,weights,want);
        free(x); free(weights); free(gguf); free(out); free(want);
        return;
    }
    if (!shared) {
        worker_count=0;
        check_middle(ctx,7,shared,types,x,weights,want,out);
        worker_count=3;
        check_middle(ctx,33,shared,types,x,weights,want,out);
    }
    worker_count=8;
    check_middle(ctx,m,shared,types,x,weights,want,out);
    hexagon_sim_clear_timer();
    hexagon_sim_start_timer();
    for (unsigned i=0;i<m;i+=64) {
        unsigned n=m-i<64?m-i:64;
        uint32_t wide;
        assert(!qx_dsp_slab_expert(ctx,n,shared,x+i*H,weights,types,want+i*H,NULL,&wide));
    }
    hexagon_sim_end_timer();
    printf("expert 64-row batches m=%u shared=%u ",m,shared);
    hexagon_sim_show_timer(stdout);
    unsigned nonzero=0;
    for (unsigned i=0;i<m*H;++i) nonzero+=want[i]!=0;
    assert(nonzero>m*H/2);
    unsigned grant=ctx->vtcm_bytes;
    for (unsigned small=0;small<2;++small) {
        if (small) ctx->vtcm_bytes=640u<<10;
        memset(out,0xa5,m*H*4+128);
        uint32_t wide;
        qx_expert_dma_counts counts={1,1};
        hexagon_sim_clear_timer();
        hexagon_sim_start_timer();
        int rc=qx_dsp_slab_expert(ctx,m,shared,x,weights,types,out,&counts,&wide);
        hexagon_sim_end_timer();
        printf("expert m=%u shared=%u small=%u rc=%d tiles=%u ",m,shared,small,rc,(unsigned)wide);
        hexagon_sim_show_timer(stdout);
        assert(!rc && !pending && !counts.panels && !counts.handoffs);
        if (!small) assert(wide==3*H*F/(32*32));
        assert(!memcmp(out,want,m*H*4));
        for (unsigned i=0;i<128;++i) assert(((uint8_t *)(out+m*H))[i]==0xa5);
    }
    ctx->vtcm_bytes=grant;
    if (!shared) {
        qx_dma dma={0};
        ctx->expert_dma=&dma;
        sim_expert=weights; sim_bytes=offset;
        memset(out,0xa5,m*H*4);
        assert(!qx_dsp_extended_expert(ctx,m,x,SIM_EXPERT_VA,offset,types,out));
        assert(memcmp(out,want,m*H*4)==0 && ctx->vtcm_bytes==grant);
        assert(sim_read==offset && sim_transfers==1 && !dma.active);
        assert(qx_dsp_extended_expert(ctx,m,x,SIM_EXPERT_VA,offset-128,types,out)==AEE_EBADPARM);
        assert(sim_transfers==1);
        sim_start_fail=1;
        assert(qx_dsp_extended_expert(ctx,m,x,SIM_EXPERT_VA,offset,types,out)==AEE_EFAILED);
        assert(!dma.active && ctx->vtcm_bytes==grant);
        sim_start_fail=0; sim_wait_fail=1;
        assert(qx_dsp_extended_expert(ctx,m,x,SIM_EXPERT_VA,offset,types,out)==AEE_EEXPIRED);
        assert(dma.active && ctx->vtcm_bytes==grant && qx_dsp_release(ctx)==AEE_EBADSTATE);
        sim_wait_fail=0;
        assert(!qx_dma_wait(&dma,100000) && !dma.active);
        ctx->expert_dma=NULL;
        sim_expert=NULL;
        puts("PASS complete routed expert with one 40-bit transfer and delayed DMA failures");
    }
    free(x); free(weights); free(gguf); free(out); free(want);
    puts("PASS complete wide expert, exact output and constrained workspace");
    fflush(stdout);
}

int main(void) {
    sim_enable_hmx();
    qx_dsp_context ctx={0};
    int enabled;
    assert(!qx_dsp_dense64_workspace(&ctx,2048,&enabled) && enabled && ctx.vtcm==vtcm);
    /* At a 16 KiB offset a 32-crouton burst for this shape crosses
       a simulator page. Exercise both the verified and old grant paths. */
    assert(ctx.vtcm_page>=65536);
    projection(&ctx,10,128,256,2048,8);
    unsigned page=ctx.vtcm_page;
    ctx.vtcm_page=0;
    projection(&ctx,10,128,256,2048,8);
    ctx.vtcm_page=page;
    seed=27;
    /* Multiple full banks, a final four-channel tail, an odd last row,
       a partial bank and a grant too small for extra output tiles. */
    projection(&ctx,8,65,1060,256,8);
    projection(&ctx,11,133,1568,512,4);
    projection(&ctx,30,64,1056,256,0);
    projection(&ctx,30,64,260,8192,8);
    projection(&ctx,30,64,8192,256,8);
    projection(&ctx,30,32,512,2048,4);
    projection(&ctx,30,31,96,512,4);
    for (unsigned n=33;n<64;++n) projection(&ctx,30,7,n,256,0);
    const unsigned types[]={10,11,12,8};
    for (unsigned i=0;i<4;++i) {
        unsigned base=types[i];
        projection(&ctx,base,7,32,256,0);
        projection(&ctx,base,31,96,512,4);
        projection(&ctx,base,32,32,2048,8);
        projection(&ctx,base,33,544,256,8);
        projection(&ctx,base,63,1056,256,4);
        projection(&ctx,base,64,32,8192,8);
    }
    /* The Q8_0 hyperconnection down projection has a four-channel tail.
       It has no padding in the pack. Exercise a tail with every active width. */
    projection(&ctx,8,64,260,8192,8);
    for (unsigned n=33;n<64;++n) projection(&ctx,8,7,n,256,0);
    projection(&ctx,10,96,64,2048,4);
    projection(&ctx,11,129,32,512,8);
    projection(&ctx,8,256,32,2048,8);
    projection(&ctx,11,128,256,2048,8);
    projection(&ctx,11,256,256,2048,8);
    projection(&ctx,11,256,256,4096,8);
    projection(&ctx,11,512,256,2048,8);
    projection(&ctx,11,512,64,4096,8);
    projection(&ctx,8,512,96,2048,8);
    projection(&ctx,8,256,260,8192,8);
    projection(&ctx,30,256,260,8192,8);
    projection(&ctx,30,256,8192,256,8);
    expert(&ctx,137,0);
    expert(&ctx,256,1);
    expert(&ctx,393,0);
    expert(&ctx,512,0);
    expert(&ctx,512,1);
    /* All possible 256-wide tails of a 32-crouton reduction. The
       reference uses a separate ordinary activation for each 32 values. */
    for (unsigned k=256;k<2048;k+=256) projection(&ctx,11,35,64,k,8);
    projection(&ctx,30,63,32,8192,8);
    assert(!qx_dsp_release(&ctx));
    puts("PASS HMX prefill projections");
    return 0;
}
