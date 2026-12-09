#ifndef QX_DENSE_LAYOUT_H
#define QX_DENSE_LAYOUT_H
#include <stddef.h>
#include <stdint.h>

enum { QX_DENSE_V1=1, QX_DENSE_PANEL=32 };
static inline unsigned qx_dense_block_width(unsigned type) {
    return type==8 ? 32 : type==23 ? 256 : 0;
}
static inline unsigned qx_dense_block_bytes(unsigned type) {
    return type==8 ? 34 : type==23 ? 136 : 0;
}
static inline size_t qx_dense_bytes(unsigned version,unsigned type,unsigned n,unsigned k) {
    unsigned width=qx_dense_block_width(type);
    if (version!=QX_DENSE_V1 || !width || !n || n>248320 || !k || k>8192 || k%256) return 0;
    uint64_t bytes=(uint64_t)n*(k/width)*qx_dense_block_bytes(type);
    return bytes<=SIZE_MAX ? (size_t)bytes : 0;
}
static inline int qx_dense_finite(unsigned type,const uint8_t *raw,size_t bytes) {
    unsigned block=qx_dense_block_bytes(type);
    if (!raw || !block || !bytes || bytes%block) return 0;
    for (size_t i=0;i<bytes;i+=block) if ((raw[i+1]&0x7c)==0x7c) return 0;
    return 1;
}
/* Transpose source bytes across up to 32 channels. The final panel has no padding.
   Caller supplies separate, validated buffers of rows * blocks * block_bytes. */
static inline void qx_dense_reorder_panel(unsigned type,unsigned rows,unsigned k,
                                         const uint8_t *src,uint8_t *dst,int inverse) {
    unsigned block=qx_dense_block_bytes(type),blocks=k/qx_dense_block_width(type);
    for (unsigned b=0;b<blocks;++b) for (unsigned c=0;c<rows;++c) for (unsigned i=0;i<block;++i) {
        size_t raw=((size_t)c*blocks+b)*block+i, plane=((size_t)b*block+i)*rows+c;
        if (inverse) dst[raw]=src[plane];
        else dst[plane]=src[raw];
    }
}
#endif
