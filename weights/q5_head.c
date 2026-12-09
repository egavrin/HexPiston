#include "qx_q5_head.h"
#include <errno.h>
#include <string.h>

static int valid_buffers(const qx_q5_head_window *window, const void *a, size_t a_bytes,
                         const void *b, size_t b_bytes) {
    size_t bytes = qx_q5_head_bytes(window);
    uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return bytes && a && b && a_bytes == bytes && b_bytes == bytes &&
           (x < y ? y - x : x - y) >= bytes;
}

static size_t tile_offset(unsigned row, unsigned block) {
    return ((row / 32) * (QX_Q5_HEAD_K / 256) + block) * (32 * QX_Q5_HEAD_BLOCK_BYTES);
}

int qx_q5_head_encode(const qx_q5_head_window *window, const void *raw, size_t raw_bytes,
                      void *encoded, size_t encoded_bytes) {
    if (!valid_buffers(window, raw, raw_bytes, encoded, encoded_bytes)) return EINVAL;
    for (unsigned panel = 0; panel < window->rows; panel += 32) {
        for (unsigned b = 0; b < QX_Q5_HEAD_K / 256; ++b) {
            uint8_t *tile = (uint8_t *)encoded + tile_offset(panel, b);
            for (unsigned c = 0; c < 32; ++c) {
                const uint8_t *block = (const uint8_t *)raw + (panel+c) * QX_Q5_HEAD_ROW_BYTES +
                                       b * QX_Q5_HEAD_BLOCK_BYTES;
                if ((block[1] & 0x7c) == 0x7c || (block[3] & 0x7c) == 0x7c) return ENOTSUP;
                memcpy(tile + 2*c, block, 2);
                memcpy(tile + 64 + 2*c, block+2, 2);
                for (unsigned f = 4; f < QX_Q5_HEAD_BLOCK_BYTES; ++f) tile[32*f+c] = block[f];
            }
        }
    }
    return 0;
}

int qx_q5_head_decode(const qx_q5_head_window *window, const void *encoded, size_t encoded_bytes,
                      void *raw, size_t raw_bytes) {
    if (!valid_buffers(window, encoded, encoded_bytes, raw, raw_bytes)) return EINVAL;
    for (unsigned r = 0; r < window->rows; ++r) {
        unsigned c = r % 32;
        for (unsigned b = 0; b < QX_Q5_HEAD_K / 256; ++b) {
            uint8_t *block = (uint8_t *)raw + r * QX_Q5_HEAD_ROW_BYTES + b * QX_Q5_HEAD_BLOCK_BYTES;
            const uint8_t *tile = (const uint8_t *)encoded + tile_offset(r, b);
            memcpy(block, tile + 2*c, 2);
            memcpy(block+2, tile + 64 + 2*c, 2);
            for (unsigned f = 4; f < QX_Q5_HEAD_BLOCK_BYTES; ++f) block[f] = tile[32*f+c];
        }
    }
    return 0;
}
