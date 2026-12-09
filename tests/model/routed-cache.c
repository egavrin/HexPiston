#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../../model/routed_cache.h"

int main(void) {
    routed_cache c={0};
    uint8_t expected[11000];
    memset(expected,0xa5,sizeof(expected));
    assert(!routed_cache_configure(&c,NULL) && !c.arena);
    assert(!routed_cache_configure(&c,"0") && !c.arena);
    assert(routed_cache_configure(&c,"-1") && routed_cache_configure(&c,"1537"));
    assert(routed_cache_configure(&c,"12junk"));
    assert(!routed_cache_configure(&c,"1") && c.budget==(1u<<20));
    int hit;
    ++c.batch;
    routed_slot *a=routed_cache_slot(&c,0,9,sizeof(expected),&hit);
    assert(a && !hit);
    memcpy(routed_cache_data(a),expected,sizeof(expected));
    a->valid=1;
    routed_slot *b=routed_cache_slot(&c,0,10,sizeof(expected),&hit);
    assert(b && b!=a && !hit);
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
    free(c.arena);
}
