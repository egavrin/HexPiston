#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../../model/routed_cache.h"

int main(void) {
    /* Two slots of an 11,000-byte record fit in each layer share. */
    routed_cache c={.budget=40*32768};
    c.arena=aligned_alloc(4096,c.budget);
    assert(c.arena);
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
    assert(routed_cache_data(other)+sizeof(expected)<=c.arena+c.budget);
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
    free(c.arena);
}
