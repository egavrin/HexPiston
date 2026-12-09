#ifndef QX_Q5_HEAD_H
#define QX_Q5_HEAD_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum {
    QX_Q5_HEAD_V1 = 1, QX_Q5_HEAD_K = 2048, QX_Q5_HEAD_ROWS = 248320,
    QX_Q5_HEAD_WINDOW = 1024, QX_Q5_HEAD_BLOCK_BYTES = 176,
    QX_Q5_HEAD_ROW_BYTES = (QX_Q5_HEAD_K / 256) * QX_Q5_HEAD_BLOCK_BYTES
};

/* Metadata for output.weight (GGUF Q5_K, type 13). Store the descriptor separately
   from the payload. Each 32-channel x 256-depth block preserves its source bytes. */
typedef struct { uint32_t version, first_row, rows; } qx_q5_head_window;

static inline size_t qx_q5_head_bytes(const qx_q5_head_window *window) {
    if (!window || window->version != QX_Q5_HEAD_V1 || window->first_row >= QX_Q5_HEAD_ROWS ||
        window->first_row % QX_Q5_HEAD_WINDOW) return 0;
    unsigned remaining = QX_Q5_HEAD_ROWS - window->first_row;
    unsigned rows = remaining < QX_Q5_HEAD_WINDOW ? remaining : QX_Q5_HEAD_WINDOW;
    return window->rows == rows ? (size_t)rows * QX_Q5_HEAD_ROW_BYTES : 0;
}

/* Source and destination must be disjoint, with exactly qx_q5_head_bytes(window)
   bytes each. A nonzero return leaves the destination unsuitable for use.
   Encode admits finite source scales. Use raw GGUF for unsupported source data. */
int qx_q5_head_encode(const qx_q5_head_window *window, const void *raw, size_t raw_bytes,
                      void *encoded, size_t encoded_bytes);
int qx_q5_head_decode(const qx_q5_head_window *window, const void *encoded, size_t encoded_bytes,
                      void *raw, size_t raw_bytes);
#ifdef __cplusplus
}
#endif
#endif
