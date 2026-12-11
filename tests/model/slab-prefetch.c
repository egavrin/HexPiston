/* Exercise the reader pool and the slab RPC boundary without a FastRPC device. */
#include "../../model/graph_host.c"
#include <assert.h>

static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed=PTHREAD_COND_INITIALIZER;
static unsigned reading, rpc_entered, finished, reads;
static int rpc_status,read_status,split_extent;
static uint8_t lease[128];

int qx_pack_get(const qx_pack *pack,unsigned layer,unsigned expert,qx_pack_record *out) {
    (void)pack; (void)layer; (void)expert;
    *out=(qx_pack_record){.bytes=sizeof(lease)};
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
    (void)pack;
    assert(layer==2 && (expert==11 || expert==12 || expert==19) && bytes==sizeof(lease) && out!=lease);
    start_read();
    memset(out,expert,bytes);
    return finish_read();
}
int qx_pack_read_adjacent(const qx_pack *pack,unsigned layer,unsigned first,unsigned count,
                          void *const out[],size_t capacity) {
    (void)pack;
    assert(layer==2 && first==11 && count==2 && capacity==sizeof(lease));
    if (split_extent) return 1;
    start_read();
    for (unsigned i=0;i<count;++i) {
        assert(out[i]!=lease);
        memset(out[i],first+i,capacity);
    }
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

int main(void) {
    uint8_t packet[sizeof(qg_request)];
    qx_model *m=calloc(1,sizeof(*m));
    assert(m);
    m->packet=packet;
    m->layer=2;
    m->cache.budget=40*2*8192;
    m->cache.arena=aligned_alloc(ROUTED_SLOT_ALIGN,m->cache.budget);
    assert(m->cache.arena && open_routed_pool(m));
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

    const uint32_t adjacent[]={qg_expert_key(2,11),qg_expert_key(2,12)};
    for (split_extent=0;split_extent<2;++split_extent) {
        m->cache.record_bytes[2]=0;
        reading=rpc_entered=reads=finished=0;
        rpc_status=read_status=0;
        usage=(routed_io){0};
        assert(slab_rpc(m,QG_SLAB_RESUME,p,0,&reply,adjacent,2,&usage)==0);
        assert(reads==1u+(unsigned)split_extent && finished==reads && !m->readers->pending);
        assert(usage.pack_ranges==reads && usage.pack_bytes==2*sizeof(lease));
        ++m->cache.batch;
        for (unsigned expert=11;expert<=12;++expert) {
            routed_slot *slot=routed_cache_slot(&m->cache,2,expert,sizeof(lease),&hit);
            assert(slot && hit && routed_cache_data(slot)[sizeof(lease)-1]==expert);
        }
    }

    close_routed_pool(m);
    free(m->cache.arena);
    free(m);
    puts("PASS slab prefetch overlaps RPC, coalesces adjacent reads, preserves lease bytes, and drains on failure");
    return 0;
}
