#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "../../include/qx_dense_layout.h"
namespace {
#include "../../hx/compact_decode.hpp"
#include "../../hx/dense_tile.hpp"
}

static void check(unsigned type,unsigned n,unsigned k) {
    unsigned width=qx_dense_block_width(type),block=qx_dense_block_bytes(type);
    size_t bytes=qx_dense_bytes(QX_DENSE_V1,type,n,k);
    assert(bytes==(size_t)n*(k/width)*block);
    std::vector<uint8_t> raw(bytes),encoded(bytes),decoded(bytes);
    unsigned seed=13;
    for (auto &v:raw) { seed=1664525u*seed+1013904223u; v=seed>>24; }
    const uint16_t scales[]={0,0x8000,1,0x807f,0x83ff,0x0400,0x3400,0xbc00,0x7bff};
    for (size_t i=0;i<bytes/block;++i) memcpy(raw.data()+i*block,&scales[i%9],2);
    assert(qx_dense_finite(type,raw.data(),bytes));
    unsigned checked=0;
    for (unsigned j=0;j<n;j+=32) {
        unsigned lanes=n-j<32?n-j:32;
        size_t off=(size_t)j*k/width*block;
        qx_dense_reorder_panel(type,lanes,k,raw.data()+off,encoded.data()+off,0);
        qx_dense_reorder_panel(type,lanes,k,encoded.data()+off,decoded.data()+off,1);
        std::vector<float> oracle(lanes*k);
        for (unsigned c=0;c<lanes;++c)
            format(type).decode(raw.data()+off+(size_t)c*k/width*block,oracle.data()+c*k,k);
        for (unsigned d=0;d<k;d+=32) {
            alignas(128) uint16_t tile[1024];
            dense_tile(type,encoded.data()+off+(size_t)(d/width)*block*lanes,lanes,(d%width)/32,tile);
            for (unsigned x=0;x<32;++x) for (unsigned c=0;c<32;++c) {
                uint16_t word=c<lanes?qz_f2h(oracle[c*k+d+x]):0;
                if(tile[(x/2)*64+2*c+(x%2)]!=word) fprintf(stderr,"type=%u j=%u d=%u x=%u c=%u exp=%x got=%x val=%g\n",type,j,d,x,c,word,tile[(x/2)*64+2*c+(x%2)],c<lanes?oracle[c*k+d+x]:0);
                assert(tile[(x/2)*64+2*c+(x%2)]==word);
                ++checked;
            }
        }
    }
    assert(raw==decoded);
    raw[bytes-block+1]=0x7c;
    assert(!qx_dense_finite(type,raw.data(),bytes));
    printf("dense_tile type=%u n=%u k=%u words=%u round_trip=pass\n",type,n,k,checked);
}
int main() {
    assert(!qx_dense_bytes(2,8,32,2048) && !qx_dense_bytes(1,13,32,2048));
    assert(!qx_dense_bytes(1,23,0,2048) && !qx_dense_bytes(1,8,1,31));
    for (unsigned type:{8u,23u}) {
        check(type,260,8192);
        check(type,64,2048);
        check(type,1,256);
    }
}
