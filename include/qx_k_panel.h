#ifndef QX_K_PANEL_H
#define QX_K_PANEL_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "qx_dense_layout.h"

/* Tiled Q2_K and Q4_K for the routed experts of pack v3. A tile holds one 256-value block of 32 weight rows.
   It holds the same bytes as the 32 GGUF blocks, so the relayout is lossless and keeps the matrix size.
   The tiles of rows 32p to 32p+31 are consecutive in block order, then the next 32 rows follow.

   Word w of a 128-byte vector belongs to row w. Each GGUF field moves as whole bytes:
   - Bytes 0 to 63 hold the 32 binary16 d values, bytes 64 to 127 the 32 dmin values.
   - Q2_K: 4 scale vectors. Byte j of word r in vector t is scales[4t+j] of row r (scale | minimum << 4).
     16 code vectors. Byte b of word r in vector v is qs[4v+b] of row r.
     Bit pair s of that byte holds the value at depth 128(v/8) + 32s + 4(v%8) + b.
   - Q4_K: 3 scale vectors. Byte j of word r in vector t is scales[4t+j] of row r (the 12 packed bytes).
     32 code vectors. Byte b of word r in vector v is qs[4v+b] of row r.
     Its low nibble holds the value at depth 64(v/8) + 4(v%8) + b, its high nibble that depth plus 32.
   Tiled Q8_0 (108) holds each 32-row panel in the plane order of qx_dense_reorder_panel (QX_DENSE_V1).
   The integer Q8_0 kernel (dense_int.h) reads it. A final panel of fewer rows has no padding. */
enum {
    QX_TYPE_Q8_0_TILED = 108, QX_TYPE_Q2_K_TILED = 110, QX_TYPE_Q4_K_TILED = 112, QX_K_TILE_ROWS = 32,
    QX_Q2_K_TILE_BYTES = 32*84, QX_Q4_K_TILE_BYTES = 32*144,
    QX_Q2_K_TILE_SCALES = 128, QX_Q2_K_TILE_CODES = 128+4*128,
    QX_Q4_K_TILE_SCALES = 128, QX_Q4_K_TILE_CODES = 128+3*128
};

/* The GGUF type with the same block bytes, or 0 for a type that is not tiled. */
static inline unsigned qx_k_tile_base(unsigned type) {
    return type == QX_TYPE_Q2_K_TILED ? 10 : type == QX_TYPE_Q4_K_TILED ? 12 : type == QX_TYPE_Q8_0_TILED ? 8 : 0;
}
static inline unsigned qx_k_tile_type(unsigned base) {
    return base == 10 ? QX_TYPE_Q2_K_TILED : base == 12 ? QX_TYPE_Q4_K_TILED : base == 8 ? QX_TYPE_Q8_0_TILED : 0;
}

/* Move one GGUF block (block_bytes long, at gguf) of row r to or from its tile. */
static inline void qx_k_tile_block(unsigned base, uint8_t *tile, unsigned r, uint8_t *gguf, int to_tile) {
    const unsigned q2 = base == 10, scale_bytes = q2 ? 16 : 12, code_bytes = q2 ? 64 : 128;
    const unsigned scale_at = q2 ? 0 : 4, code_at = 16, d_at = q2 ? 80 : 0;
    const unsigned tile_codes = q2 ? QX_Q2_K_TILE_CODES : QX_Q4_K_TILE_CODES;
    struct { uint8_t *tile, *gguf; unsigned bytes; } moves[2] = {
        {tile + 2*r, gguf + d_at, 2}, {tile + 64 + 2*r, gguf + d_at + 2, 2}};
    for (unsigned i = 0; i < 2; ++i)
        if (to_tile) memcpy(moves[i].tile, moves[i].gguf, 2); else memcpy(moves[i].gguf, moves[i].tile, 2);
    for (unsigned w = 0; w < scale_bytes/4; ++w) {
        uint8_t *t = tile + 128 + 128*w + 4*r, *g = gguf + scale_at + 4*w;
        if (to_tile) memcpy(t, g, 4); else memcpy(g, t, 4);
    }
    for (unsigned v = 0; v < code_bytes/4; ++v) {
        uint8_t *t = tile + tile_codes + 128*v + 4*r, *g = gguf + code_at + 4*v;
        if (to_tile) memcpy(t, g, 4); else memcpy(g, t, 4);
    }
}

/* Convert rows of k values between GGUF rows and tiles. base is 10 or 12 (rows a multiple of 32), or 8. */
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
    const unsigned block_bytes = base == 10 ? 84 : 144, blocks = k/256;
    for (unsigned r = 0; r < rows; ++r) for (unsigned b = 0; b < blocks; ++b)
        qx_k_tile_block(base, tiles + ((size_t)(r/32)*blocks + b)*32*block_bytes, r%32,
                        gguf + ((size_t)r*blocks + b)*block_bytes, to_tile);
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
