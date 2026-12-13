/* Exercise the reader pool and the slab RPC boundary without a FastRPC device. */
#include "../../model/graph_host.c"
#include <assert.h>
#include "slab-ple.inc"

static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed=PTHREAD_COND_INITIALIZER;
static unsigned reading, rpc_entered, finished, reads;
static int rpc_status,read_status;
static uint8_t lease[128];
static size_t record_size=sizeof(lease);

int qx_pack_get(const qx_pack *pack,unsigned layer,unsigned expert,qx_pack_record *out) {
    (void)pack; (void)layer; (void)expert;
    *out=(qx_pack_record){.bytes=record_size};
    return 0;
}
const qx_tensor *qx_weights_find(const qx_weights *weights,const char *name) {
    (void)weights; (void)name;
    abort();
}
static void start_read(void) {
    pthread_mutex_lock(&lock);
    reading=1;
    ++reads;
    pthread_cond_broadcast(&changed);
    while (!rpc_entered) pthread_cond_wait(&changed,&lock);
    pthread_mutex_unlock(&lock);
}
static int finish_read(void) {
    pthread_mutex_lock(&lock);
    ++finished;
    pthread_mutex_unlock(&lock);
    return read_status;
}
int qx_pack_read(const qx_pack *pack,unsigned layer,unsigned expert,void *out,size_t bytes) {
    (void)pack; (void)layer; (void)expert; (void)out; (void)bytes;
    abort();
}
/* Byte i of a record holds the expert plus its 4 KiB page number. */
static uint8_t record_byte(unsigned expert,size_t i) { return (uint8_t)(expert+i/4096); }
int qx_pack_read_range(const qx_pack *pack,unsigned layer,unsigned expert,uint64_t offset,void *out,size_t bytes) {
    (void)pack;
    assert(layer==2 && (expert==11 || expert==12 || expert==19) && offset%4096==0 && bytes && offset+bytes<=record_size && out!=lease);
    start_read();
    for (size_t i=0;i<bytes;++i) ((uint8_t *)out)[i]=record_byte(expert,offset+i);
    return finish_read();
}
int qx_hmx_command(qx_hmx *hmx,uint32_t op,const void *in,size_t ni,void *out,size_t no) {
    (void)hmx; (void)in; (void)ni; (void)out; (void)no;
    assert(op==QG_SLAB_RESUME);
    pthread_mutex_lock(&lock);
    while (!reading) pthread_cond_wait(&changed,&lock);
    for (unsigned i=0;i<sizeof(lease);++i) assert(lease[i]==0xa5);
    rpc_entered=1;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    return rpc_status;
}

// Two slots force a distinction between chronological and frequency rank.
// Verify pins and generation survive, misses cannot create phantom hits,
// and ordinary decode immediately restores the usual recency policy.
static void keep_hot(void) {
    routed_cache c={.budget=40*16384,.batch=13};
    c.arena[4]=aligned_alloc(4096,16384);
    assert(c.arena[4]);
    uint64_t floor=c.batch;
    unsigned extent=11*11;
    c.batch+=extent;
    int hit;
    routed_slot *hot=routed_cache_slot(&c,4,2,128,&hit);
    assert(hot && !hit);
    routed_slot *cold=routed_cache_slot(&c,4,3,128,&hit);
    assert(cold && !hit);
    hot->valid=cold->valid=1;
    hot->pins=1;
    uint32_t generation=hot->generation;
    qg_slab_reply r={.step={.kind=QG_NEED_EXPERTS,.count=3,
                            .value={qg_expert_key(4,2),qg_expert_key(4,3),qg_expert_key(4,77)}},
                      .layer=4,.priority={111,21,12}};
    slab_rank_slots(&c,&r,floor,extent);
    assert(hot->batch==floor+111 && cold->batch==floor+21);
    assert(!routed_cache_unpin(hot,generation) && !hot->pins && !routed_cache_find(&c,4,77));
    r.priority[0]=UINT32_MAX;r.priority[1]=0;
    slab_rank_slots(&c,&r,floor,extent);
    assert(hot->batch==floor+111 && cold->batch==floor+21);
    ++c.batch;
    assert(routed_cache_slot(&c,4,45,128,&hit)==cold && !hit);
    cold->valid=1;
    ++c.batch;
    assert(routed_cache_slot(&c,4,45,128,&hit)==cold && hit);
    assert(routed_cache_slot(&c,4,8,128,&hit)==hot && !hit);
    free(c.arena[4]);
}
int main(void) {
    keep_hot();
    check_slab_ple();
    uint8_t packet[sizeof(qg_request)];
    qx_model *m=calloc(1,sizeof(*m));
    assert(m);
    m->packet=packet;
    m->layer=2;
    m->cache.budget=40*2*32768;
    uint8_t *block=aligned_alloc(ROUTED_SLOT_ALIGN,m->cache.budget);
    for (unsigned l=0;l<40;++l) m->cache.arena[l]=block+l*2*32768;
    assert(block && open_routed_pool(m));
    m->route_stage_pending=1;
    memset(lease,0xa5,sizeof(lease));

    qg_slab_reply reply;
    qg_request p={.dst=2,.src=QG_NEED_EXPERTS};
    const uint32_t first[]={qg_expert_key(2,11),qg_expert_key(2,19)};
    routed_io usage={0};
    assert(slab_rpc(m,QG_SLAB_RESUME,p,0,&reply,first,2,&usage)==0);
    assert(reads==2 && finished==2 && m->route_stage_pending && !m->readers->pending);
    assert(m->cache.read_bytes==2*sizeof(lease));
    assert(usage.pack_ranges==2 && usage.pack_bytes==2*sizeof(lease));
    ++m->cache.batch;
    for (unsigned i=0;i<2;++i) {
        unsigned expert=first[i]-qg_expert_key(2,0);
        int hit;
        routed_slot *slot=routed_cache_slot(&m->cache,2,expert,sizeof(lease),&hit);
        assert(slot && hit && routed_cache_data(slot)[0]==expert);
    }

    m->cache.record_bytes[2]=0;
    reading=rpc_entered=0;
    rpc_status=-9;
    read_status=-8;
    assert(slab_rpc(m,QG_SLAB_RESUME,p,0,&reply,first,2,&usage)==-9);
    assert(reads==4 && finished==4 && m->route_stage_pending && !m->readers->pending);
    assert(usage.pack_ranges==2 && usage.pack_bytes==2*sizeof(lease));
    ++m->cache.batch;
    int hit;
    assert(routed_cache_slot(&m->cache,2,11,sizeof(lease),&hit) && !hit);
    for (unsigned i=0;i<sizeof(lease);++i) assert(lease[i]==0xa5);

    /* A record of three pages and 128 bytes splits into ROUTED_CHUNKS ranges: 3 pages and the remainder. */
    const uint32_t adjacent[]={qg_expert_key(2,11),qg_expert_key(2,12)};
    record_size=3*4096+128;
    m->cache.record_bytes[2]=0;
    reading=rpc_entered=reads=finished=0;
    rpc_status=read_status=0;
    usage=(routed_io){0};
    assert(slab_rpc(m,QG_SLAB_RESUME,p,0,&reply,adjacent,2,&usage)==0);
    assert(reads==2*ROUTED_CHUNKS && finished==reads && !m->readers->pending);
    assert(usage.pack_ranges==reads && usage.pack_bytes==2*record_size);
    ++m->cache.batch;
    for (unsigned expert=11;expert<=12;++expert) {
        routed_slot *slot=routed_cache_slot(&m->cache,2,expert,record_size,&hit);
        assert(slot && hit);
        for (size_t i=0;i<record_size;++i) assert(routed_cache_data(slot)[i]==record_byte(expert,i));
    }
    /* Four pages and 3 bytes: the aligned chunk rounds up, so a miss still takes at most ROUTED_CHUNKS ranges. */
    record_size=4*4096+3;
    m->cache.record_bytes[2]=0;
    reading=rpc_entered=reads=finished=0;
    usage=(routed_io){0};
    ++m->cache.batch;
    assert(slab_rpc(m,QG_SLAB_RESUME,p,0,&reply,adjacent,2,&usage)==0);
    assert(reads<=2*ROUTED_CHUNKS && finished==reads && usage.pack_bytes==2*record_size);
    ++m->cache.batch;
    for (unsigned expert=11;expert<=12;++expert) {
        routed_slot *slot=routed_cache_slot(&m->cache,2,expert,record_size,&hit);
        assert(slot && hit);
        for (size_t i=0;i<record_size;++i) assert(routed_cache_data(slot)[i]==record_byte(expert,i));
    }

    close_routed_pool(m);
    free(block);
    free(m);
    puts("PASS slab prefetch overlaps RPC, splits a record into ranges, preserves lease bytes, and drains on failure");
    return 0;
}
