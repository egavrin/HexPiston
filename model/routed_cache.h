#ifndef QX_ROUTED_CACHE_H
#define QX_ROUTED_CACHE_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* QX_EXPERT_CACHE_MIB controls the host cache for batched resident decode.
   Default 0 disables it. Each of the 40 layers owns an equal share. */
typedef struct {
    uint64_t batch;
    unsigned expert,valid;
} routed_slot;
typedef struct {
    uint8_t *arena;
    size_t budget;
    unsigned record_bytes[40];
    uint64_t batch,hits,misses,hit_bytes,read_bytes;
    int report;
} routed_cache;

static int routed_cache_configure(routed_cache *c,const char *value) {
    if (!value) return 0;
    c->report=1;
    unsigned mib=0;
    if (!*value) return -1;
    for (;*value;++value) {
        if (*value<'0' || *value>'9') return -1;
        mib=10*mib+(unsigned)(*value-'0');
        if (mib>1536) return -1;
    }
    c->budget=(size_t)mib<<20;
    if (mib && !(c->arena=malloc(c->budget))) return -2;
    return 0;
}
static uint8_t *routed_cache_data(routed_slot *s) { return (uint8_t *)(s+1); }

/* Reserve once on the host before reader launch. A reader marks its own slot
   valid only after all source bytes arrive. A batch never reuses a reservation. */
static routed_slot *routed_cache_slot(routed_cache *c,unsigned layer,unsigned expert,unsigned bytes,int *hit) {
    *hit=0;
    if (!c->arena || layer>=40 || expert>=256 || !bytes) return NULL;
    size_t alignment=_Alignof(routed_slot);
    size_t share=c->budget/40/alignment*alignment;
    size_t stride=(sizeof(routed_slot)+(size_t)bytes+alignment-1)/alignment*alignment;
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
