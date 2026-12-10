#ifndef QX_WEIGHTS_H
#define QX_WEIGHTS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qx_weights qx_weights;
/* QX_ROUTED_1..3 are the build-B Q2_K shards that supply routed experts to the expert pack. */
typedef enum { QX_TRUNK = 0, QX_PLE = 1, QX_ROUTED_1 = 2, QX_ROUTED_2 = 3, QX_ROUTED_3 = 4 } qx_weight_role;
typedef struct {
    uint64_t io_bytes, io_us, decode_us;
} qx_weight_stats;
typedef struct {
    const char *name;
    uint32_t type, rank;
    uint64_t dims[4], offset, bytes, row_bytes;
    size_t ordinal;
} qx_tensor;

/* Open validates little-endian GGUFv3 structure. Verify checks the pinned size and SHA-256.
   Descriptors and names remain valid until close. Concurrent reads use independent offsets.
   Keep the file immutable for the lifetime of the handle. Status functions return 0 on success. */
int qx_weights_open(const char *path, qx_weights **out, char *error, size_t error_capacity);
int qx_weights_verify(const qx_weights *file, qx_weight_role role, char *error, size_t error_capacity);
/* Apply best-effort random access advice to the Q8_0 PLE inference handle after verification. */
void qx_weights_advise_ple_random(const qx_weights *file);
void qx_weights_close(qx_weights *file);
/* Row decode calls sample the enable flag at entry. Counters start disabled.
   Times sum wall time across threads for successful batches, including FP16 conversion.
   Toggle preserves totals. Read after workers finish for a consistent phase snapshot. */
void qx_weights_enable_stats(qx_weights *file, int enabled);
void qx_weights_stats(const qx_weights *file, qx_weight_stats *stats);
size_t qx_weights_count(const qx_weights *file);
const qx_tensor *qx_weights_at(const qx_weights *file, size_t ordinal);
const qx_tensor *qx_weights_find(const qx_weights *file, const char *name);
/* Open a GGUF split set in shard order. Each shard must carry split.no, split.count and
   split.tensors.count, and the shards must hold that many distinct tensors in total. */
int qx_weights_open_split(const char *const paths[], size_t count, qx_weights *out[], char *error, size_t error_capacity);
/* Search the shards in order. On success, owner receives the shard that holds the tensor. */
const qx_tensor *qx_weights_find_split(const qx_weights *const shards[], size_t count, const char *name,
                                       const qx_weights **owner);

/* Byte ranges are relative to the tensor. Metadata ranges contain the GGUF-encoded value,
   including length fields for strings and element type/count fields for arrays. */
int qx_weights_raw(const qx_weights *file, const qx_tensor *tensor, uint64_t offset, void *out, size_t bytes);
/* Read at most 16 Q8_0 rows of width 128. Capacity counts bytes.
   Output preserves request order and duplicates. Optional I/O totals count successful
   batch ranges and bytes, including any gaps between rows in the same physical page. */
typedef struct { uint32_t ranges, bytes; } qx_row_io;
int qx_weights_ple_rows(const qx_weights *file, const qx_tensor *tensor, const uint32_t *rows,
                        size_t count, void *out, size_t capacity, qx_row_io *io);
/* Apply the same row contract to a panel of up to 512 requests. Merge contiguous rows
   and duplicates. I/O bytes count only the requested rows. */
int qx_weights_ple_panel(const qx_weights *file, const qx_tensor *tensor, const uint32_t *rows,
                         size_t count, void *out, size_t capacity, qx_row_io *io);
int qx_weights_meta(const qx_weights *file, const char *key, uint32_t *type, uint64_t *bytes);
int qx_weights_meta_read(const qx_weights *file, const char *key, uint64_t offset, void *out, size_t bytes);

/* Missing dimensions equal one. Expert = dim2 index + dim2 length * dim3 index.
   Each call stays within one expert. Capacity counts output elements. */
int qx_weights_f32(const qx_weights *file, const qx_tensor *tensor, uint64_t expert,
                   uint64_t first_row, uint64_t row_count, float *out, size_t capacity);
int qx_weights_f16(const qx_weights *file, const qx_tensor *tensor, uint64_t expert,
                   uint64_t first_row, uint64_t row_count, uint16_t *out, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
