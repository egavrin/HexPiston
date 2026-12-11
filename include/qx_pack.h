#ifndef QX_PACK_H
#define QX_PACK_H
#include "qx_weights.h"
#include "qx_k_panel.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Pack version 5 is the one device file of the model. qx-pack writes it from the pinned Q2_K split set
   and its MTP file. It holds every tensor of that set in set order (912 tensors), so tensor ordinals,
   names and shapes stay those of the set:
   - The routed experts of layers 0 to 39 are 32-row tiles (qx_k_panel.h) in routed records. Their table
     entries have no bytes. Read them with qx_pack_get, qx_pack_read and qx_pack_read_range.
     The dense pack requantizes the Q4_K down projection to Q3_K, so its records are smaller.
   - A matrix of the projection kernels holds a kernel layout (the types below). The lossless pack keeps the
     source values. The dense pack holds Q3_K tiles (attention and GDN projections) and Q4_K tiles (the other
     matrices) in place of Q8_0 matrices, and a Q5_K head.
   - Each other tensor holds its source bytes. Q4_0 and IQ4_NL serve as Q8_0 rows, as in qx_weights.
   Byte 0 holds the header, then the routed records, the tensors and the table, each 4096-byte aligned.
   The integrity record is the SHA-256 of the header (with a zero record) and the table.
   Open checks it, the version, the file size and every extent. It reads no tensor data. */
enum {
    QX_PACK_VERSION = 5,
    /* Matrices also use QX_TYPE_Q8_0_TILED, QX_TYPE_Q3_K_TILED and QX_TYPE_Q4_K_TILED (qx_k_panel.h). */
    /* Q5_K rows of the vocabulary head in the window layout of qx_q5_head_encode. */
    QX_TYPE_Q5_K_HEAD = 113
};
typedef struct {
    char name[64];
    uint32_t type, rank;
    uint64_t dims[4], offset, bytes;
} qx_pack_entry;
typedef struct {
    char magic[16];
    uint32_t version, tensors;
    uint64_t file_bytes, routed_offset, routed_stride, table_offset;
    char variant[32];
    uint8_t record[32];
} qx_pack_header;

typedef struct qx_pack qx_pack;
typedef struct {
    uint32_t offset, bytes, type, rows, cols, row_bytes;
} qx_pack_projection;
typedef struct {
    uint64_t offset, bytes;
    qx_pack_projection projection[3]; /* Gate, up, down. Offsets are relative to the record. */
} qx_pack_record;

int qx_pack_open(const char *path, qx_pack **out, char *error, size_t capacity);
void qx_pack_close(qx_pack *pack);
/* The tensor handle of the pack. It stays valid until close. Do not close it. */
qx_weights *qx_pack_weights(const qx_pack *pack);
/* The variant text of the header: "lossless" or "dense-q3k". */
const char *qx_pack_variant(const qx_pack *pack);
/* Layers 0..39, routed experts 0..255. Record starts are 4096-byte aligned. */
int qx_pack_get(const qx_pack *pack, unsigned layer, unsigned expert, qx_pack_record *out);
int qx_pack_read(const qx_pack *pack, unsigned layer, unsigned expert, void *out, size_t capacity);
enum { QX_PACK_RUN_MAX = 4 };
/* Read bytes from offset of a routed record. An offset, a length and an out of 4096-byte multiples read directly. */
int qx_pack_read_range(const qx_pack *pack, unsigned layer, unsigned expert, uint64_t offset, void *out, size_t bytes);
#ifdef __cplusplus
}
#endif
#endif
