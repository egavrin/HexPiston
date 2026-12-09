#ifndef QX_GRAPH_WIRE_H
#define QX_GRAPH_WIRE_H
#include "qx_hmx.h"
#include "qx_q5_head.h"
#include "qx_dense_layout.h"

enum { QG_H = 2048, QG_X = 8192, QG_VOCAB = 248320, QG_CONTEXT = 4096,
       QG_CHUNK = 32, QG_SLAB_MAX=2048, QG_EXPERTS = 256, QG_TOP = 8, QG_EOS = 248044 };
enum qg_opcode {
    QG_INIT = QX_HMX_GRAPH_BASE, QG_BEGIN, QG_MATRIX, QG_HC_NORM, QG_HC_DOWN,
    QG_HC_MIX, QG_INJECT, QG_GDN, QG_QSA, QG_ROUTER, QG_EXPERT, QG_PLE_ROWS,
    QG_PLE_EMBED, QG_PLE, QG_READ, QG_END, QG_DIAGNOSTIC, QG_EXPERT_ACTIVATION, QG_MEMORY,
    QG_COMPACT_UPLOAD, QG_COMPACT_MATRIX, QG_COMPACT_EXPERT, QG_COMPACT_DROP, QG_COMPACT_PARAM, QG_ARGMAX,
    QG_COMPACT_MAP, QG_INSTALL_PLAN, QG_DECODE_START, QG_DECODE_RESUME,
    QG_SLAB_OPEN, QG_SLAB_FILL, QG_SLAB_PANEL, QG_SLAB_SAVE, QG_SLAB_GROUPS, QG_SLAB_EXPERT,
    QG_SLAB_ADVANCE, QG_SLAB_OUTPUT, QG_SLAB_CLOSE,
    QG_MTP_ENABLE, QG_MTP_CELL, QG_MTP_NORM, QG_MTP_MERGE, QG_MTP_END, QG_MTP_MARK,
    QG_MTP_REWIND, QG_VERIFY_MARK, QG_VERIFY_COMMIT, QG_VERIFY_REWIND, QG_FIXED_WINDOW, QG_ROUTED_READY, QG_ROUTED_PUBLISH, QG_DENSE_PROFILE
};
enum { QG_HEAD_ROWS=1024, QG_DENSE_KEYS=911*256, QG_FIXED_SLOTS=2048, QG_ROUTED_SLOTS=512,
       QG_BANKS=QG_FIXED_SLOTS+QG_ROUTED_SLOTS, QG_FIXED_LIMIT=1800u<<20, QG_ROUTED_LIMIT=512u<<20 };
enum { QG_BANK_MATRIX, QG_BANK_EXPERT, QG_BANK_PARAM, QG_BANK_HEAD };
typedef struct {
    uint32_t key,kind,type[3],rows,cols;
} qg_bank_spec;
enum { QG_STAGE_UNAVAILABLE=2 };
enum { QG_WINDOWS=28, QG_WINDOW_ALIGN=128, QG_ROUTED_STAGE=12u<<20 };
/* The record kind selects its layout descriptor. Version zero preserves raw GGUF bytes. */
typedef struct { uint32_t version,type,rows; } qg_dense_window;
typedef struct {
    qg_bank_spec spec;
    uint32_t offset,bytes;
    union { qx_q5_head_window head; qg_dense_window dense; };
} qg_fixed_entry;
static inline unsigned qg_expert_key(unsigned layer,unsigned expert) { return QG_DENSE_KEYS+layer*257+expert; }
/* Keep DSP heap reservations below the measured unsigned-PD allocator limit. Mapped bytes use no model heap. */
enum { QG_COPY_HEAD, QG_COPY_FIXED, QG_COPY_ROUTED, QG_COPY_GROUPS };
enum { QG_COPY_HEAD_LIMIT=336u<<20, QG_COPY_FIXED_LIMIT=48u<<20, QG_COPY_ROUTED_LIMIT=32u<<20 };
static inline unsigned qg_copy_group(const qg_bank_spec *s) {
    if (s->kind==QG_BANK_HEAD) return QG_COPY_HEAD;
    return s->kind==QG_BANK_EXPERT && (s->key-QG_DENSE_KEYS)%257!=QG_EXPERTS ? QG_COPY_ROUTED : QG_COPY_FIXED;
}
static inline unsigned qg_copy_limit(unsigned group) {
    return group==QG_COPY_HEAD?QG_COPY_HEAD_LIMIT:group==QG_COPY_FIXED?QG_COPY_FIXED_LIMIT:QG_COPY_ROUTED_LIMIT;
}
/* Each class has a lifetime registration budget. Closing a weight map does not replenish it. */
static inline unsigned qg_map_limit(unsigned group) {
    return group==QG_COPY_FIXED?16:4;
}
enum qg_diagnostic { QG_VECTOR, QG_SCORES, QG_RECURRENT, QG_CONV, QG_LEXICAL_CONV,
                     QG_SELECTION, QG_KEYS, QG_VALUES, QG_COMPRESSED };
enum qg_register { HYPER, NORMAL, DOWN, MIX_UP, MIXED, QKV, BETA_ALPHA, KEY, VALUE,
                   INDEX_Q, INDEX_K, CORE, RESULT, REGISTER_COUNT };
/* All fields and payloads are native little-endian. Payload starts at byte 32. */
typedef struct { uint32_t src, dst, start, rows, cols, layer, id, flag; } qg_request;
/* A plan contains only bounded, synchronous graph operations. Weight keys survive slot replacement. */
enum { QG_PLAN_LIMIT=4096, QG_TOKEN_CACHE=64, QG_PLE_CACHE=512 };
typedef struct { uint32_t op; qg_request p; } qg_instruction;
/* Successful decode replies carry these 64-bit microsecond totals after the greedy ID. */
enum { QG_TIME_HEAD,QG_TIME_DENSE,QG_TIME_MOE,QG_TIME_GDN,QG_TIME_QSA,QG_TIME_COUNT };
enum { QG_DONE, QG_NEED_TOKEN, QG_NEED_PLE, QG_NEED_BANK, QG_YIELD, QG_NEED_EXPERTS };
typedef struct {
    uint32_t kind, ticket, count, pc, value[16];
} qg_reply;
/* A publish packet holds repeated [uint32 bytes, qg_bank_spec, raw bytes]. */
typedef struct {
    uint32_t dropped,count,slot[QG_TOP];
    struct { uint32_t slot,key; } drop[QG_ROUTED_SLOTS];
} qg_layer_ack;
/* QG_BEGIN carries token IDs, then FP32 embedding rows or FP32 hyper-stream rows.
   QG_MATRIX returns one final-token logit tile when flag is 1. */
#endif
