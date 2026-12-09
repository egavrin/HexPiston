#include "../../../build/mtp/observe.c"

uint64_t draft_cache_hash(const void *state) {
    const graph *g=state;
    unsigned rows=g->indexed[40];
    const attention_cache *draft=&g->attn[40];
    uint64_t h=hash_bytes(1,&rows,sizeof(rows));
    h=hash_bytes(h,draft->kv,rows*1024*sizeof(*draft->kv));
    h=hash_bytes(h,draft->index,(rows/4)*128*sizeof(*draft->index));
    return hash_bytes(h,draft->tail,sizeof(draft->tail));
}
