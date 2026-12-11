#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../../model/routed_cache.h"

int main(void) {
    /* Two slots of an 11,000-byte record fit in each layer share. */
    routed_cache c={.budget=40*32768};
    uint8_t *block=aligned_alloc(4096,c.budget);
    assert(block);
    for (unsigned l=0;l<40;++l) c.arena[l]=block+l*32768;
    uint8_t expected[11000];
    memset(expected,0xa5,sizeof(expected));
    int hit;
    ++c.batch;
    routed_slot *a=routed_cache_slot(&c,0,9,sizeof(expected),&hit);
    assert(a && !hit);
    /* Direct reads need 4 KiB-aligned slot data. */
    assert((uintptr_t)routed_cache_data(a)%4096==0);
    memcpy(routed_cache_data(a),expected,sizeof(expected));
    a->valid=1;
    routed_slot *b=routed_cache_slot(&c,0,10,sizeof(expected),&hit);
    assert(b && b!=a && !hit && (uintptr_t)routed_cache_data(b)%4096==0);
    /* A short read leaves b invalid. Both reservations belong to this batch. */
    assert(!routed_cache_slot(&c,0,11,sizeof(expected),&hit) && !hit);
    ++c.batch;
    assert(a==routed_cache_slot(&c,0,9,sizeof(expected),&hit) && hit);
    assert(!memcmp(expected,routed_cache_data(a),sizeof(expected)));
    assert(b==routed_cache_slot(&c,0,10,sizeof(expected),&hit) && !hit);
    b->valid=1;
    ++c.batch;
    assert(b==routed_cache_slot(&c,0,10,sizeof(expected),&hit) && hit);
    assert(a==routed_cache_slot(&c,0,12,sizeof(expected),&hit) && !hit && !a->valid);
    assert(!routed_cache_slot(&c,0,12,sizeof(expected)-1,&hit) && !hit);
    routed_slot *other=routed_cache_slot(&c,39,9,sizeof(expected),&hit);
    assert(other && other!=a && !hit);
    assert(routed_cache_data(other)+sizeof(expected)<=block+c.budget);
    assert(routed_cache_offset(&c,39,other)==4096 && routed_cache_offset(&c,0,b)==4096+16384);
    assert(!routed_cache_slot(&c,1,1,40000,&hit) && !hit);

    /* A slot with a prefetch read in flight is neither a hit nor a victim. */
    ++c.batch;
    routed_slot *p=routed_cache_slot(&c,3,20,sizeof(expected),&hit);
    assert(p && !hit && !routed_cache_find(&c,3,20));
    p->valid=ROUTED_PREFETCHING;
    assert(routed_cache_find(&c,3,20)==p);
    ++c.batch;
    routed_slot *q=routed_cache_slot(&c,3,20,sizeof(expected),&hit);
    assert(q && q!=p && !hit);
    q->valid=1;
    ++c.batch;
    assert(routed_cache_slot(&c,3,21,sizeof(expected),&hit)==q && !hit);
    assert(p->valid==ROUTED_PREFETCHING && p->expert==20);
    assert(!routed_cache_find(&c,3,99) && !routed_cache_find(&c,4,20));

    /* An unused prefetched record stays valid but becomes the first victim. */
    ++c.batch;
    routed_slot *u=routed_cache_slot(&c,5,30,sizeof(expected),&hit);
    u->valid=1;
    routed_slot *v=routed_cache_slot(&c,5,31,sizeof(expected),&hit);
    v->valid=ROUTED_PREFETCHED;
    ++c.batch;
    assert(routed_cache_slot(&c,5,30,sizeof(expected),&hit)==u && hit);
    assert(routed_cache_demote(&c,5)==1 && v->valid==1 && !v->batch && u->valid==1);
    ++c.batch;
    assert(routed_cache_slot(&c,5,32,sizeof(expected),&hit)==v && !hit);

    /* An in-flight reference pins a valid slot. Eviction never takes it, even in a later batch. */
    routed_cache pn={.budget=40*32768};
    for (unsigned l=0;l<40;++l) pn.arena[l]=block+l*32768;
    ++pn.batch;
    routed_slot *x=routed_cache_slot(&pn,2,1,sizeof(expected),&hit);
    assert(x && !hit);
    uint32_t stale;
    assert(routed_cache_pin(x,&stale));          /* A slot without its bytes cannot be referenced. */
    x->valid=1;
    uint32_t gx;
    assert(!routed_cache_pin(x,&gx) && x->pins==1);
    ++pn.batch;
    routed_slot *y=routed_cache_slot(&pn,2,2,sizeof(expected),&hit);
    assert(y && y!=x && !hit);
    y->valid=1;
    ++pn.batch;
    /* x is pinned and y belongs to this batch: no victim, and x keeps its expert and bytes. */
    assert(routed_cache_slot(&pn,2,2,sizeof(expected),&hit)==y && hit);
    assert(!routed_cache_slot(&pn,2,3,sizeof(expected),&hit) && !hit);
    assert(x->valid && x->expert==1 && x->generation==gx);
    /* The reply releases the pin. The generation is unchanged, so the bytes were stable while in flight. */
    assert(!routed_cache_unpin(x,gx) && !x->pins);
    ++pn.batch;
    routed_slot *z=routed_cache_slot(&pn,2,3,sizeof(expected),&hit);
    assert(z==x && !hit && !z->valid && z->generation!=gx);
    /* A reference to a slot that changed experts fails at the reply. */
    z->valid=1;
    uint32_t gz;
    assert(!routed_cache_pin(z,&gz));
    z->generation++;
    assert(routed_cache_unpin(z,gz)==-1 && !z->pins);
    /* Two in-flight references hold a slot until both replies arrive. */
    assert(!routed_cache_pin(y,&stale) && !routed_cache_pin(y,&stale) && y->pins==2);
    assert(!routed_cache_unpin(y,stale) && y->pins==1);
    ++pn.batch;
    routed_slot *w=routed_cache_slot(&pn,2,4,sizeof(expected),&hit);
    assert(w && w!=y && !hit);
    assert(!routed_cache_unpin(y,stale) && !y->pins);
    free(block);
}
