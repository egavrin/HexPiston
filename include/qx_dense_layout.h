#ifndef QX_DENSE_LAYOUT_H
#define QX_DENSE_LAYOUT_H
#include <stddef.h>
#include <stdint.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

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
#if defined(__aarch64__) && defined(__ARM_NEON)
static inline void qx_dense_transpose8(const uint8_t *src,size_t stride,uint8_t *dst) {
    uint8x8x2_t pairs[4];
    for (unsigned c=0;c<4;++c)
        pairs[c]=vzip_u8(vld1_u8(src+2*c*stride),vld1_u8(src+(2*c+1)*stride));
    for (unsigned i=0;i<2;++i) {
        uint16x4x2_t low=vzip_u16(vreinterpret_u16_u8(pairs[0].val[i]),vreinterpret_u16_u8(pairs[1].val[i]));
        uint16x4x2_t high=vzip_u16(vreinterpret_u16_u8(pairs[2].val[i]),vreinterpret_u16_u8(pairs[3].val[i]));
        for (unsigned j=0;j<2;++j) {
            uint32x2x2_t planes=vzip_u32(vreinterpret_u32_u16(low.val[j]),vreinterpret_u32_u16(high.val[j]));
            vst1_u8(dst+(4*i+2*j)*QX_DENSE_PANEL,vreinterpret_u8_u32(planes.val[0]));
            vst1_u8(dst+(4*i+2*j+1)*QX_DENSE_PANEL,vreinterpret_u8_u32(planes.val[1]));
        }
    }
}
#endif
/* Transpose source bytes across up to 32 channels. The final panel has no padding.
   Caller supplies separate, validated buffers of rows * blocks * block_bytes. */
static inline void qx_dense_reorder_panel(unsigned type,unsigned rows,unsigned k,
                                         const uint8_t *src,uint8_t *dst,int inverse) {
    unsigned block=qx_dense_block_bytes(type),blocks=k/qx_dense_block_width(type);
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (!inverse && rows==QX_DENSE_PANEL) {
        size_t stride=(size_t)blocks*block;
        for (unsigned b=0;b<blocks;++b) {
            const uint8_t *raw=src+(size_t)b*block;
            uint8_t *plane=dst+(size_t)b*block*QX_DENSE_PANEL;
            unsigned i=0;
            for (;i+8<=block;i+=8) for (unsigned c=0;c<QX_DENSE_PANEL;c+=8)
                qx_dense_transpose8(raw+c*stride+i,stride,plane+i*QX_DENSE_PANEL+c);
            for (;i<block;++i) for (unsigned c=0;c<QX_DENSE_PANEL;++c)
                plane[i*QX_DENSE_PANEL+c]=raw[c*stride+i];
        }
        return;
    }
#endif
    for (unsigned b=0;b<blocks;++b) for (unsigned c=0;c<rows;++c) for (unsigned i=0;i<block;++i) {
        size_t raw=((size_t)c*blocks+b)*block+i, plane=((size_t)b*block+i)*rows+c;
        if (inverse) dst[raw]=src[plane];
        else dst[plane]=src[raw];
    }
}
#endif
