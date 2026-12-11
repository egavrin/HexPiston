#ifndef QX_ROUTED_CACHE_H
#define QX_ROUTED_CACHE_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Each of the 40 layers owns an equal share of the host cache. */
typedef struct {
    uint64_t batch;
    unsigned expert,valid;
} routed_slot;
typedef struct {
    uint8_t *arena;
    size_t budget;
    unsigned record_bytes[40];
    uint64_t batch,hits,misses,hit_bytes,read_bytes;
} routed_cache;

/* Slot data starts on a 4 KiB boundary of a 4 KiB-aligned arena, so the pack can read it directly. */
enum { ROUTED_SLOT_ALIGN=4096 };
static uint8_t *routed_cache_data(routed_slot *s) { return (uint8_t *)s+ROUTED_SLOT_ALIGN; }

/* Slot states besides empty (0) and valid (1). A slot that a prefetch reads is neither a hit nor a victim.
   A finished prefetch stays valid but unused until a layer asks for it. */
enum { ROUTED_PREFETCHING=3, ROUTED_PREFETCHED=4 };
static uint8_t *routed_cache_layer(const routed_cache *c,unsigned layer,unsigned bytes,size_t *stride,unsigned *slots) {
    size_t share=c->budget/40/ROUTED_SLOT_ALIGN*ROUTED_SLOT_ALIGN;
    *stride=((size_t)ROUTED_SLOT_ALIGN+bytes+ROUTED_SLOT_ALIGN-1)/ROUTED_SLOT_ALIGN*ROUTED_SLOT_ALIGN;
    *slots=(unsigned)(share/ *stride);
    if (*slots>256) *slots=256;
    return c->arena+layer*share;
}

/* Reserve once on the host before reader launch. A reader marks its own slot
   valid only after all source bytes arrive. A batch never reuses a reservation. */
static routed_slot *routed_cache_slot(routed_cache *c,unsigned layer,unsigned expert,unsigned bytes,int *hit) {
    *hit=0;
    if (!c->arena || layer>=40 || expert>=256 || !bytes) return NULL;
    size_t stride;unsigned slots;
    uint8_t *base=routed_cache_layer(c,layer,bytes,&stride,&slots);
    if (!slots || (c->record_bytes[layer] && c->record_bytes[layer]!=bytes)) return NULL;
    routed_slot *oldest=NULL;
    for (unsigned i=0;i<slots;++i) {
        routed_slot *s=(routed_slot *)(base+i*stride);
        if (!c->record_bytes[layer]) *s=(routed_slot){0};
        if (s->valid==ROUTED_PREFETCHING) continue;
        if (s->valid && s->expert==expert) {
            s->batch=c->batch;*hit=1;return s;
        }
        if (s->batch!=c->batch && (!oldest || s->batch<oldest->batch)) oldest=s;
    }
    c->record_bytes[layer]=bytes;
    if (oldest) *oldest=(routed_slot){.batch=c->batch,.expert=expert};
    return oldest;
}
/* The slot that holds or reads expert in any state, without a change. */
static routed_slot *routed_cache_find(const routed_cache *c,unsigned layer,unsigned expert) {
    if (!c->arena || layer>=40 || !c->record_bytes[layer]) return NULL;
    size_t stride;unsigned slots;
    uint8_t *base=routed_cache_layer(c,layer,c->record_bytes[layer],&stride,&slots);
    for (unsigned i=0;i<slots;++i) {
        routed_slot *s=(routed_slot *)(base+i*stride);
        if (s->valid && s->expert==expert) return s;
    }
    return NULL;
}
/* Unused prefetched records of a layer become the first victims. Returns their count. */
static unsigned routed_cache_demote(routed_cache *c,unsigned layer) {
    if (!c->arena || layer>=40 || !c->record_bytes[layer]) return 0;
    size_t stride;unsigned slots,n=0;
    uint8_t *base=routed_cache_layer(c,layer,c->record_bytes[layer],&stride,&slots);
    for (unsigned i=0;i<slots;++i) {
        routed_slot *s=(routed_slot *)(base+i*stride);
        if (s->valid==ROUTED_PREFETCHED) { s->valid=1;s->batch=0;++n; }
    }
    return n;
}
#endif
