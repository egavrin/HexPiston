#ifndef QX_ROUTED_CACHE_H
#define QX_ROUTED_CACHE_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Each of the 40 layers owns a fixed extent of the host cache, in its own arena.
   A slot changes its generation each time it takes a new expert. pins counts DSP references in flight. */
typedef struct {
    uint64_t batch;
    unsigned expert,valid,pins;
    uint32_t generation;
} routed_slot;
typedef struct {
    uint8_t *arena[40];
    int32_t fd[40];     /* The FD of each arena, which the DSP maps in its extended address space. */
    size_t budget;
    uint32_t extent[40];
    unsigned record_bytes[40];
    uint64_t batch,hits,misses,hit_bytes,read_bytes;
} routed_cache;

/* Slot data starts on a 4 KiB boundary of a 4 KiB-aligned arena, so the pack can read it directly. */
enum { ROUTED_SLOT_ALIGN=4096 };
static uint8_t *routed_cache_data(routed_slot *s) { return (uint8_t *)s+ROUTED_SLOT_ALIGN; }

/* Slot states besides empty (0) and valid (1). A slot that a prefetch reads is neither a hit nor a victim.
   A finished prefetch stays valid but unused until a layer asks for it. */
enum { ROUTED_PREFETCHING=3, ROUTED_PREFETCHED=4 };
/* A zero extent denotes the equal split, including independently supplied arenas. */
static size_t routed_cache_share(const routed_cache *c) { return c->budget/40/ROUTED_SLOT_ALIGN*ROUTED_SLOT_ALIGN; }
static uint32_t routed_cache_extent(const routed_cache *c,unsigned layer) {
    return c->extent[layer]?c->extent[layer]:(uint32_t)routed_cache_share(c);
}
static uint8_t *routed_cache_layer(const routed_cache *c,unsigned layer,unsigned bytes,size_t *stride,unsigned *slots) {
    size_t share=routed_cache_extent(c,layer);
    *stride=((size_t)ROUTED_SLOT_ALIGN+bytes+ROUTED_SLOT_ALIGN-1)/ROUTED_SLOT_ALIGN*ROUTED_SLOT_ALIGN;
    *slots=(unsigned)(share/ *stride);
    if (*slots>256) *slots=256;
    return c->arena[layer];
}

/* Reserve once on the host before reader launch. A reader marks its own slot
   valid only after all source bytes arrive. A batch never reuses a reservation. */
static routed_slot *routed_cache_slot(routed_cache *c,unsigned layer,unsigned expert,unsigned bytes,int *hit) {
    *hit=0;
    if (layer>=40 || expert>=256 || !bytes) return NULL;
    size_t stride;unsigned slots;
    uint8_t *base=routed_cache_layer(c,layer,bytes,&stride,&slots);
    if (!base || !slots || (c->record_bytes[layer] && c->record_bytes[layer]!=bytes)) return NULL;
    routed_slot *oldest=NULL;
    for (unsigned i=0;i<slots;++i) {
        routed_slot *s=(routed_slot *)(base+i*stride);
        if (!c->record_bytes[layer]) *s=(routed_slot){0};
        if (s->valid==ROUTED_PREFETCHING) continue;
        if (s->valid && s->expert==expert) {
            s->batch=c->batch;*hit=1;return s;
        }
        if (s->batch!=c->batch && !s->pins && (!oldest || s->batch<oldest->batch)) oldest=s;
    }
    c->record_bytes[layer]=bytes;
    if (oldest) *oldest=(routed_slot){.batch=c->batch,.expert=expert,.generation=oldest->generation+1};
    return oldest;
}
/* The slot that holds or reads expert in any state, without a change. */
static routed_slot *routed_cache_find(const routed_cache *c,unsigned layer,unsigned expert) {
    if (layer>=40 || !c->arena[layer] || !c->record_bytes[layer]) return NULL;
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
    if (layer>=40 || !c->arena[layer] || !c->record_bytes[layer]) return 0;
    size_t stride;unsigned slots,n=0;
    uint8_t *base=routed_cache_layer(c,layer,c->record_bytes[layer],&stride,&slots);
    for (unsigned i=0;i<slots;++i) {
        routed_slot *s=(routed_slot *)(base+i*stride);
        if (s->valid==ROUTED_PREFETCHED) { s->valid=1;s->batch=0;++n; }
    }
    return n;
}
/* The offset of the slot data in the arena of its layer. */
static size_t routed_cache_offset(const routed_cache *c,unsigned layer,routed_slot *s) {
    return (size_t)(routed_cache_data(s)-c->arena[layer]);
}
/* Pin a valid slot for one DSP reference. The caller keeps *generation for the release. */
static int routed_cache_pin(routed_slot *s,uint32_t *generation) {
    if (!s->valid || s->valid==ROUTED_PREFETCHING) return -1;
    ++s->pins; *generation=s->generation;
    return 0;
}
/* Release one reference when the DSP reply arrives. A changed slot means the DSP may have read other bytes. */
static int routed_cache_unpin(routed_slot *s,uint32_t generation) {
    if (s->pins) --s->pins;
    return s->generation==generation && s->valid && s->valid!=ROUTED_PREFETCHING ? 0 : -1;
}
#endif
