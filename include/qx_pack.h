#ifndef QX_PACK_H
#define QX_PACK_H
#include "qx_weights.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct qx_pack qx_pack;
typedef struct {
    uint32_t offset, bytes, type, rows, cols, row_bytes;
} qx_pack_projection;
typedef struct {
    uint64_t offset, bytes;
    qx_pack_projection projection[3]; /* Gate, up, down. Offsets are relative to the record. */
} qx_pack_record;

/* Open verifies the pinned model set (qx_weights_open_set), the format header and the exact pack length.
   Keep the set handle and the immutable files alive until close.
   The reader takes the shared layout from the set's shared expert descriptors and the routed
   layout from the Q2_K formats that the header pins. Open reads no tensor data.
   The runtime reads routed records only. The offline check command compares them against the shards. */
int qx_pack_open(const char *path, const qx_weights *trunk, qx_pack **out, char *error, size_t capacity);
void qx_pack_close(qx_pack *pack);
/* Layers 0..39. Experts 0..255 are routed, 256 is shared.
   Record starts are 4096-byte aligned. bytes excludes trailing alignment padding. */
int qx_pack_get(const qx_pack *pack, unsigned layer, unsigned expert, qx_pack_record *out);
int qx_pack_read(const qx_pack *pack, unsigned layer, unsigned expert, void *out, size_t capacity);
enum { QX_PACK_RUN_MAX = 4 };
/* Read consecutive routed records into separate buffers of at least capacity bytes.
   Return 1 without reading if padding separates the records, or -1 on error. */
int qx_pack_read_adjacent(const qx_pack *pack, unsigned layer, unsigned first, unsigned count,
                          void *const out[], size_t capacity);
#ifdef __cplusplus
}
#endif
#endif
