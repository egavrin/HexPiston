#ifndef QX_K_PANEL_H
#define QX_K_PANEL_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "qx_dense_layout.h"

/* Tiled Q2_K, Q3_K and Q4_K. A tile holds one 256-value block of 32 weight rows.
   It holds the same bytes as the 32 GGUF blocks, so the relayout is lossless and keeps the matrix size.
   The tiles of rows 32p to 32p+31 (a panel) are consecutive in block order, then the next 32 rows follow.

   Word w of a 128-byte vector belongs to row w. Each GGUF field moves as whole bytes:
   - Q2_K and Q4_K: bytes 0 to 63 hold the 32 binary16 d values, bytes 64 to 127 the 32 dmin values.
   - Q2_K: 4 scale vectors. Byte j of word r in vector t is scales[4t+j] of row r (scale | minimum << 4).
     16 code vectors. Byte b of word r in vector v is qs[4v+b] of row r.
     Bit pair s of that byte holds the value at depth 128(v/8) + 32s + 4(v%8) + b.
   - Q4_K: 3 scale vectors. Byte j of word r in vector t is scales[4t+j] of row r (the 12 packed bytes).
     32 code vectors. Byte b of word r in vector v is qs[4v+b] of row r.
     Its low nibble holds the value at depth 64(v/8) + 4(v%8) + b, its high nibble that depth plus 32.
   - Q3_K: a panel starts with the d values of all its blocks: halfword r of 64 bytes for each block.
     Then each tile has 3 scale vectors (the 12 packed bytes, as Q4_K), 16 low-bit vectors (qs, as the Q2_K codes)
     and 8 high-bit vectors (hmask): bit t of byte b of word r in vector v is the high bit at depth 32t + 4v + b.
     The value is d * (scale - 32) * (code - 4). A panel of an even block count keeps its tiles 128-byte aligned.
   A final panel of R < 32 rows has the same layout with 4R-byte vectors and 2R-byte d (and dmin) fields,
   so a matrix of n rows holds n * row_bytes bytes.
   Tiled Q8_0 (108) holds each 32-row panel in the plane order of qx_dense_reorder_panel (QX_DENSE_V1).
   The integer Q8_0 kernel (dense_int.h) reads it. A final panel of fewer rows has no padding. */
enum {
    QX_TYPE_Q8_0_TILED = 108, QX_TYPE_Q2_K_TILED = 110, QX_TYPE_Q3_K_TILED = 111, QX_TYPE_Q4_K_TILED = 112,
    QX_K_TILE_ROWS = 32,
    QX_Q2_K_TILE_BYTES = 32*84, QX_Q3_K_TILE_BYTES = 32*108, QX_Q4_K_TILE_BYTES = 32*144,
    QX_Q2_K_TILE_SCALES = 128, QX_Q2_K_TILE_CODES = 128+4*128,
    QX_Q4_K_TILE_SCALES = 128, QX_Q4_K_TILE_CODES = 128+3*128,
    /* Q3_K offsets within a tile (after the d values of the panel). */
    QX_Q3_K_TILE_LOW = 3*128, QX_Q3_K_TILE_HIGH = 19*128
};

/* The GGUF type with the same block bytes, or 0 for a type that is not tiled. */
static inline unsigned qx_k_tile_base(unsigned type) {
    return type == QX_TYPE_Q2_K_TILED ? 10 : type == QX_TYPE_Q3_K_TILED ? 11 : type == QX_TYPE_Q4_K_TILED ? 12 :
           type == QX_TYPE_Q8_0_TILED ? 8 : 0;
}
static inline unsigned qx_k_tile_type(unsigned base) {
    return base == 10 ? QX_TYPE_Q2_K_TILED : base == 11 ? QX_TYPE_Q3_K_TILED : base == 12 ? QX_TYPE_Q4_K_TILED :
           base == 8 ? QX_TYPE_Q8_0_TILED : 0;
}
static inline unsigned qx_k_block_bytes(unsigned base) { return base == 10 ? 84 : base == 11 ? 110 : 144; }

static inline void qx_k_tile_move(uint8_t *tile, uint8_t *gguf, unsigned bytes, int to_tile) {
    if (to_tile) memcpy(tile, gguf, bytes); else memcpy(gguf, tile, bytes);
}

/* Move the rows of one panel (R rows of blocks 256-value blocks, base 10, 11 or 12) to or from its tiles. */
static inline void qx_k_tile_panel(unsigned base, unsigned R, unsigned blocks, uint8_t *panel, uint8_t *gguf, int to_tile) {
    const unsigned bytes = qx_k_block_bytes(base), V = 4*R;
    /* GGUF offsets and tile vector offsets of the fields moved in 4-byte words: {gguf, tile vector, words}. */
    static const unsigned q2[2][3] = {{0, 1, 4}, {16, 5, 16}}, q4[2][3] = {{4, 1, 3}, {16, 4, 32}},
                          q3[3][3] = {{96, 0, 3}, {32, 3, 16}, {0, 19, 8}};
    const unsigned (*fields)[3] = base == 10 ? q2 : base == 11 ? q3 : q4, count = base == 11 ? 3 : 2;
    for (unsigned r = 0; r < R; ++r) for (unsigned b = 0; b < blocks; ++b) {
        uint8_t *g = gguf + ((size_t)r*blocks + b)*bytes, *tile;
        if (base == 11) {
            qx_k_tile_move(panel + 2*R*b + 2*r, g + 108, 2, to_tile);
            tile = panel + 2*R*blocks + (size_t)b*108*R;
        } else {
            tile = panel + (size_t)b*bytes*R;
            const unsigned d_at = base == 10 ? 80 : 0;
            qx_k_tile_move(tile + 2*r, g + d_at, 2, to_tile);
            qx_k_tile_move(tile + 2*R + 2*r, g + d_at + 2, 2, to_tile);
        }
        for (unsigned f = 0; f < count; ++f) for (unsigned w = 0; w < fields[f][2]; ++w)
            qx_k_tile_move(tile + V*(fields[f][1] + w) + 4*r, g + fields[f][0] + 4*w, 4, to_tile);
    }
}

/* Convert rows of k values between GGUF rows and tiles. base is 10, 11 or 12, or 8. */
static inline void qx_k_tile_rows(unsigned base, unsigned rows, unsigned k, uint8_t *tiles, uint8_t *gguf, int to_tile) {
    if (base == 8) {
        const size_t panel = (size_t)QX_DENSE_PANEL*(k/32)*34;
        for (unsigned r = 0; r < rows; r += QX_DENSE_PANEL) {
            unsigned n = rows-r < QX_DENSE_PANEL ? rows-r : QX_DENSE_PANEL;
            if (to_tile) qx_dense_reorder_panel(8, n, k, gguf + r/QX_DENSE_PANEL*panel, tiles + r/QX_DENSE_PANEL*panel, 0);
            else qx_dense_reorder_panel(8, n, k, tiles + r/QX_DENSE_PANEL*panel, gguf + r/QX_DENSE_PANEL*panel, 1);
        }
        return;
    }
    const size_t row_bytes = (size_t)k/256*qx_k_block_bytes(base);
    for (unsigned r = 0; r < rows; r += 32) {
        unsigned R = rows-r < 32 ? rows-r : 32;
        qx_k_tile_panel(base, R, k/256, tiles + r*row_bytes, gguf + r*row_bytes, to_tile);
    }
}

/* GGUF Q3_K rows to floats (the layout that q3_k of weights/k_quant.h writes). */
static inline void qx_q3_k_decode(const void *src, float *out, int64_t count) {
    const uint8_t *block = (const uint8_t *)src;
    for (int64_t at = 0; at < count; at += 256, block += 110) {
        uint16_t bits;
        memcpy(&bits, block + 108, 2);
#if defined(__x86_64__) || defined(__i386__)
        _Float16 half;
#else
        __fp16 half;
#endif
        memcpy(&half, &bits, 2);
        const float d = (float)half;
        for (unsigned i = 0; i < 256; ++i) {
            const unsigned j = i/16, l = i%32, high = i/128, pair = i%128/32;
            const int s = ((block[96 + j%8] >> (j < 8 ? 0 : 4)) & 15) | (((block[104 + j%4] >> (2*(j/4))) & 3) << 4);
            const int c = ((block[32 + 32*high + l] >> (2*pair)) & 3) | (((block[l] >> (4*high + pair)) & 1) << 2);
            out[at + i] = d*(float)(s - 32)*(float)(c - 4);
        }
    }
}

/* The 2-bit or 4-bit code of row r at depth i (0 to 255) of a tile, read from the tile directly. */
static inline unsigned qx_k_tile_code(unsigned base, const uint8_t *tile, unsigned r, unsigned i) {
    if (base == 10) {
        unsigned v = 8*(i/128) + (i%32)/4, s = i%128/32;
        return (tile[QX_Q2_K_TILE_CODES + 128*v + 4*r + i%4] >> (2*s)) & 3;
    }
    unsigned v = 8*(i/64) + (i%32)/4;
    return (tile[QX_Q4_K_TILE_CODES + 128*v + 4*r + i%4] >> (i%64 >= 32 ? 4 : 0)) & 15;
}
#endif
