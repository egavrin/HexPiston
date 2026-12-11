#ifndef QX_ROW_CACHE_H
#define QX_ROW_CACHE_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Prepared activation rows of the integer kernels, keyed by format, shape and the full FP16 input.
   Consecutive matrices with one input (the head windows, Q/K/V, the gate and up of each expert)
   prepare their rows once. The session owns the cache. A null cache allocates for each call. */
enum { QX_ROW_CACHE_ENTRIES = 4 };
typedef struct {
    unsigned format, m, k, ready;
    size_t bytes;
    uint16_t *input;
    void *rows;
    uint64_t used;
} qx_row_entry;
typedef struct {
    qx_row_entry entry[QX_ROW_CACHE_ENTRIES];
    uint64_t clock, hits, misses;
} qx_row_cache;

static inline void qx_row_entry_clear(qx_row_entry *e) {
    free(e->input);
    free(e->rows);
    memset(e, 0, sizeof(*e));
}

static inline void qx_row_cache_free(qx_row_cache *cache) {
    for (unsigned i = 0; i < QX_ROW_CACHE_ENTRIES; ++i) qx_row_entry_clear(cache->entry + i);
    cache->clock = cache->hits = cache->misses = 0;
}

/* Returns a 128-byte aligned buffer of bytes for the rows of input, or NULL. *ready is 1 when the buffer
   already holds the prepared rows. Otherwise fill it and call qx_rows_release with the result. */
static inline void *qx_rows_acquire(qx_row_cache *cache, unsigned format, unsigned m, unsigned k,
                                    const uint16_t *input, size_t bytes, int *ready) {
    *ready = 0;
    if (!cache) return memalign(128, bytes);
    size_t input_bytes = (size_t)m*k*sizeof(*input);
    qx_row_entry *victim = cache->entry;
    for (unsigned i = 0; i < QX_ROW_CACHE_ENTRIES; ++i) {
        qx_row_entry *e = cache->entry + i;
        if (e->ready && e->format == format && e->m == m && e->k == k && !memcmp(e->input, input, input_bytes)) {
            e->used = ++cache->clock;
            ++cache->hits;
            *ready = 1;
            return e->rows;
        }
        if (e->used < victim->used) victim = e;
    }
    ++cache->misses;
    if (victim->bytes < bytes || victim->m*victim->k < m*k) qx_row_entry_clear(victim);
    if (!victim->rows) {
        victim->input = (uint16_t *)malloc(input_bytes);
        victim->rows = memalign(128, bytes);
        victim->bytes = bytes;
        if (!victim->input || !victim->rows) {
            qx_row_entry_clear(victim);
            return NULL;
        }
    }
    memcpy(victim->input, input, input_bytes);
    victim->format = format; victim->m = m; victim->k = k; victim->ready = 0;
    victim->used = ++cache->clock;
    return victim->rows;
}

/* valid is 1 when the caller filled rows. A null cache frees them. */
static inline void qx_rows_release(qx_row_cache *cache, void *rows, int valid) {
    if (!cache) { free(rows); return; }
    for (unsigned i = 0; i < QX_ROW_CACHE_ENTRIES; ++i)
        if (cache->entry[i].rows == rows) cache->entry[i].ready = valid;
}
#endif
