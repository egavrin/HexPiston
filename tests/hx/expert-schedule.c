/* Replay one layer of reference-backed expert requests on v81. A missing
   record must be requested exactly once in expert order. Cached records,
   duplicates across tokens and the shared expert never enter those requests.
   Exercise the last resident slot, an empty cache and partial final groups. */
#define QX_SIM_HMX
#include "standalone.inc"
#include "../../model/graph_dsp.c"

static graph g;
static prefill_slab slab;
static token_row rows[QX_INT_MAX_ROWS];
static routed_batch batch;
static uint8_t bytes;
enum { LAYER=39 };

static void check(unsigned op,unsigned m,unsigned cached) {
    g.running=op;g.count=m;g.batch=&batch;g.slab=&slab;g.rows=rows;
    memset(&batch,0,sizeof(batch));
    g.bank_bytes[1]=0;
    memset(g.bank,0,sizeof(g.bank));
    memset(slab.counts,0,sizeof(slab.counts));
    unsigned n=0;
    uint32_t expected[QG_EXPERTS];
    unsigned char present[QG_EXPERTS]={0};
    if (op==QG_SLAB_START)
        for (unsigned e=0;e<QG_EXPERTS;++e) slab.counts[e]=1;
    else
        for (unsigned j=0;j<m;++j) for (unsigned k=0;k<QG_TOP;++k) {
            unsigned e=k ? ((k*37+j*53+m*17)%251) : 255;
            rows[j].experts[k]=e;
            ++slab.counts[e];
        }
    for (unsigned e=0;e<QG_EXPERTS;++e) if (slab.counts[e]) {
        if (cached && e%3==0) {
            present[e]=1;
            unsigned slot=QG_BANKS-1-g.bank_bytes[1]++;
            g.bank[slot]=(compact_bank){.data=&bytes,.bytes=1,.spec={.key=qg_expert_key(LAYER,e)}};
        } else expected[n++]=qg_expert_key(LAYER,e);
    }
    assert(n);
    uint64_t before=hexagon_sim_read_pcycles();
    unsigned visited=0,groups=0;
    for (unsigned e=0;e<QG_EXPERTS;) {
        if (!resident_expert_selected(&g,e)) { ++e; continue; }
        unsigned found=resident_slot(&g,qg_expert_key(LAYER,e),QG_BANKS)!=QG_BANKS;
        assert(found==present[e]);
        if (found) { ++e; continue; }
        g.expert_cursor=e;
        qg_reply r;
        assert(!suspend_expert_group(&g,LAYER,&r));
        assert(r.kind==QG_NEED_EXPERTS && r.count && r.count<=QG_TOP);
        assert(visited+r.count<=n);
        for (unsigned i=0;i<r.count;++i) assert(r.value[i]==expected[visited++]);
        if (op==QG_SLAB_START) {
            uint32_t hints[QG_TOP];
            unsigned count=prefetch_expert_group(&g,LAYER,hints);
            assert((visited==n)==(count==0) && count<=n-visited);
            for (unsigned i=0;i<count;++i) assert(hints[i]==expected[visited+i]);
        } else {
            unsigned count=r.value[QG_REPLY_PREDICT];
            const uint8_t *hints=(const uint8_t *)(r.value+QG_REPLY_PREDICT+1);
            assert((visited==n)==(count==0) && count<=n-visited);
            for (unsigned i=0;i<count;++i)
                assert(qg_expert_key(LAYER,hints[i])==expected[visited+i]);
        }
        assert(batch.group_end>=e && batch.group_end<QG_EXPERTS);
        e=batch.group_end+1;
        ++groups;
    }
    uint64_t elapsed=hexagon_sim_read_pcycles()-before;
    assert(visited==n);
    printf("op=%u rows=%u cached=%u requests=%u groups=%u pcycles=%llu\n",
           op,m,cached,n,groups,(unsigned long long)elapsed);
}
/* PLE requests scan 512 keys for each 32-token panel. Exercise cold
   misses and insertions, warm hits, duplicate keys, FIFO replacement
   through several wraps, and unequal IDs that share low bits. */
static void check_ple(void) {
    uint8_t raw[136]={0};
    enum { N=QG_PLE_CACHE };
    uint32_t keys[N];
    /* The optimized PIC module must never address beyond ple_bucket.
       Exercise actual prompt IDs as well as the upper embedding limit. */
    const uint32_t prompt[]={9857,220,16,11,7803,220,16,13,7261};
    for (unsigned j=2;j<sizeof(prompt)/sizeof(*prompt);++j) {
        uint32_t ids[16];
        qg_ple_keys(prompt[j],prompt[j-1],prompt[j-2],ids);
        for (unsigned k=0;k<16;++k) assert(ple_hash(ids[k])<2*N);
    }
    uint64_t lookup=0,insert=0,hits=0;
    for (unsigned panel=0;panel<4;++panel) {
        for (unsigned i=0;i<N;++i)
            keys[i]=panel==3 ? 160003583-i*1024 : (panel*N+i)*7919;
        uint64_t start=hexagon_sim_read_pcycles();
        for (unsigned i=0;i<N;++i) assert(!cached_ple(&g,keys[i]));
        lookup+=hexagon_sim_read_pcycles()-start;
        start=hexagon_sim_read_pcycles();
        for (unsigned i=0;i<N;++i) {
            memcpy(raw,keys+i,4);
            raw[135]=(uint8_t)i;
            remember_ple(&g,keys[i],raw);
        }
        insert+=hexagon_sim_read_pcycles()-start;
        start=hexagon_sim_read_pcycles();
        for (unsigned i=0;i<N;++i) {
            const uint8_t *hit=cached_ple(&g,keys[i]);
            assert(hit && !memcmp(hit,keys+i,4) && hit[135]==(uint8_t)i);
        }
        hits+=hexagon_sim_read_pcycles()-start;
        for (unsigned i=N;i--;) remember_ple(&g,keys[i],raw);
        assert(g.ple_next==(panel+1)*N);
    }
    for (unsigned i=0;i<N;++i) {
        remember_ple(&g,i,raw);
        assert(!cached_ple(&g,keys[i]) && cached_ple(&g,i));
        if (i+1<N) assert(cached_ple(&g,keys[i+1]));
    }
    printf("PLE rows=%u miss=%llu insert=%llu hit=%llu pcycles=%llu\n",
           4*N,lookup,insert,hits,lookup+insert+hits);
}

int main(void) {
    sim_enable_hmx();
    check_ple();
    for (unsigned cached=0;cached<2;++cached) {
        check(QG_SLAB_START,32,cached);
        for (unsigned m=1;m<=QX_INT_MAX_ROWS;++m)
            check(m==1?QG_REPLAY_START:QG_VERIFY_START,m,cached);
        check(QG_REPLAY_START,1,cached);
    }
    puts("PASS routed IDs, resident skips, distinct requests and ordered lookahead");
    return 0;
}
