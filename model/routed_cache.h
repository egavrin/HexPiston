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

/* Reserve once on the host before reader launch. A reader marks its own slot
   valid only after all source bytes arrive. A batch never reuses a reservation. */
static routed_slot *routed_cache_slot(routed_cache *c,unsigned layer,unsigned expert,unsigned bytes,int *hit) {
    *hit=0;
    if (!c->arena || layer>=40 || expert>=256 || !bytes) return NULL;
    size_t share=c->budget/40/ROUTED_SLOT_ALIGN*ROUTED_SLOT_ALIGN;
    size_t stride=((size_t)ROUTED_SLOT_ALIGN+bytes+ROUTED_SLOT_ALIGN-1)/ROUTED_SLOT_ALIGN*ROUTED_SLOT_ALIGN;
    unsigned slots=(unsigned)(share/stride);
    if (!slots || (c->record_bytes[layer] && c->record_bytes[layer]!=bytes)) return NULL;
    if (slots>256) slots=256;
    uint8_t *base=c->arena+layer*share;
    routed_slot *oldest=NULL;
    for (unsigned i=0;i<slots;++i) {
        routed_slot *s=(routed_slot *)(base+i*stride);
        if (!c->record_bytes[layer]) *s=(routed_slot){0};
        if (s->valid && s->expert==expert) {
            s->batch=c->batch;*hit=1;return s;
        }
        if (s->batch!=c->batch && (!oldest || s->batch<oldest->batch)) oldest=s;
    }
    c->record_bytes[layer]=bytes;
    if (oldest) *oldest=(routed_slot){.batch=c->batch,.expert=expert};
    return oldest;
}
#endif
