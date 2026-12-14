#ifndef QX_GRAPH_WIRE_H
#define QX_GRAPH_WIRE_H
#include "qx_hmx.h"
#include "qx_q5_head.h"
#include "qx_dense_layout.h"
#include "qx_dflash.h"

enum { QG_H = 2048, QG_X = 8192, QG_VOCAB = 248320, QG_CONTEXT = 4096,
       QG_CHUNK = 32, QG_SLAB_MAX=QG_CONTEXT, QG_SLAB_FALLBACK=2048, QG_EXPERTS = 256, QG_TOP = 8, QG_EOS = 248044 };
enum { QG_ROUTER_VALUES=(QG_EXPERTS+1)*QG_H };
/* The pinned GGUF stores these three multipliers and 16 prime head sizes
   as uint64 arrays. Host read-ahead and DSP demand use the same keys. */
static inline void qg_ple_keys(uint32_t token,uint32_t prev,uint32_t older,uint32_t *ids) {
    static const uint32_t sizes[]={10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,
                                   10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339};
    uint64_t bigram=(token*UINT64_C(23703573157769))^(prev*UINT64_C(20109073645365));
    uint64_t trigram=bigram^(older*UINT64_C(8052911324071));
    uint32_t offset=0;
    for (unsigned h=0;h<16;++h) {
        ids[h]=offset+(h<8?bigram:trigram)%sizes[h];
        offset+=sizes[h];
    }
}
/* Inline QG_ROUTER selects the weight format in qg_request.dst. */
enum { QG_ROUTER_FP32=0, QG_ROUTER_BF16=1 };
/* Keep the request numbers of supported operations stable. */
enum qg_opcode {
    QG_INIT = QX_HMX_GRAPH_BASE, QG_BEGIN, QG_RESERVED_MATRIX, QG_HC_NORM, QG_HC_DOWN,
    QG_HC_MIX, QG_INJECT, QG_GDN, QG_QSA, QG_ROUTER, QG_RESERVED_EXPERT, QG_PLE_ROWS,
    QG_PLE_EMBED, QG_PLE, QG_RESERVED_READ, QG_END, QG_RESERVED_DIAGNOSTIC, QG_EXPERT_ACTIVATION, QG_MEMORY,
    QG_COMPACT_UPLOAD, QG_COMPACT_MATRIX, QG_COMPACT_EXPERT, QG_COMPACT_DROP, QG_COMPACT_PARAM, QG_ARGMAX,
    QG_RESERVED_COMPACT_MAP, QG_INSTALL_PLAN, QG_DECODE_START, QG_DECODE_RESUME,
    QG_SLAB_OPEN, QG_SLAB_FILL, QG_SLAB_PANEL, QG_SLAB_SAVE, QG_SLAB_GROUPS, QG_SLAB_EXPERT,
    QG_SLAB_ADVANCE, QG_SLAB_OUTPUT, QG_SLAB_CLOSE,
    QG_MTP_ENABLE, QG_MTP_CELL, QG_MTP_NORM, QG_MTP_MERGE, QG_MTP_END, QG_MTP_MARK,
    QG_MTP_REWIND, QG_VERIFY_MARK, QG_VERIFY_COMMIT, QG_VERIFY_REWIND, QG_FIXED_WINDOW, QG_ROUTED_READY, QG_ROUTED_PUBLISH,
    QG_VERIFY_START, QG_VERIFY_RESUME, QG_REPLAY_START, QG_REPLAY_RESUME,
    QG_DRAFT_HEAD_BATCH=314, QG_VERIFY_PREFIX_COMMIT=315,
    QG_SLAB_START=316, QG_SLAB_RESUME=317,
    QG_DF_WINDOW=319, QG_DF_PROJECT=320, QG_DF_DRAFT=321,
#ifdef QX_PREFILL_PROFILE
    QG_PREFILL_CAPTURE=318,
#endif
};
/* The model set holds 882 shard tensors and 30 MTP layer tensors. Dense keys are ordinal*256+window. */
enum { QG_TENSORS=912, QG_EMBED_BYTES=2*QG_H };
enum { QG_HEAD_ROWS=1024, QG_DENSE_KEYS=QG_TENSORS*256, QG_FIXED_SLOTS=2048, QG_ROUTED_SLOTS=512,
       QG_BANKS=QG_FIXED_SLOTS+QG_ROUTED_SLOTS, QG_ROUTED_LIMIT=512u<<20 };
enum { QG_BANK_MATRIX, QG_BANK_EXPERT, QG_BANK_PARAM, QG_BANK_HEAD };
typedef struct {
    uint32_t key,kind,type[3],rows,cols;
} qg_bank_spec;
/* A router with zero FP32 values keeps its BF16 payload in the bank. */
static inline int qg_router_bf16(const qg_bank_spec *s) {
    return s->kind==QG_BANK_PARAM && s->type[0]==QG_ROUTER && s->cols==0;
}
static inline int qg_param_expands(const qg_bank_spec *s) {
    return s->kind==QG_BANK_PARAM && s->cols!=s->rows && !qg_router_bf16(s);
}
enum { QG_STAGE_UNAVAILABLE=2 };
/* 64 windows of at most 64 MiB span the 32-bit DSP address space. A failed map stops publication. */
/* Unaligned HVX loads of a record can touch up to 127 bytes after it. The tail keeps them mapped. */
enum { QG_WINDOWS=64, QG_WINDOW_ALIGN=128, QG_WINDOW_TAIL=128, QG_ROUTED_STAGE=12u<<20 };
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
/* Append uses rows for the expected block 40 cache cursor. */
enum { QG_QSA_APPEND=2 };
enum qg_register { HYPER, NORMAL, DOWN, MIX_UP, MIXED, QKV, BETA_ALPHA, KEY, VALUE,
                   INDEX_Q, INDEX_K, CORE, RESULT, REGISTER_COUNT };
/* All fields and payloads are native little-endian. Payload starts at byte 32. */
typedef struct { uint32_t src, dst, start, rows, cols, layer, id, flag; } qg_request;
/* A draft head batch carries rows fixed slot IDs in weight key order.
   Start is the first logit row. Layer is the first weight key.
   All other request fields are zero. */
enum { QG_DRAFT_HEAD_WINDOWS=16 };
/* A plan contains only bounded, synchronous graph operations. Weight keys survive slot replacement. */
enum { QG_PLAN_LIMIT=4096, QG_TOKEN_CACHE=64, QG_PLE_CACHE=512 };
typedef struct { uint32_t op; qg_request p; } qg_instruction;
/* A completion reply carries count greedy IDs followed by these 64-bit microsecond totals.
   Verify and replay append the expert execution count. Replay returns zero IDs.
   A DFlash verifier can return fewer picks than input rows only when
   its last pick differs from the following proposed ID. The last two
   words record target logits evaluated and prefix commit capability. */
enum { QG_TIME_HEAD,QG_TIME_DENSE,QG_TIME_MOE,QG_TIME_GDN,QG_TIME_QSA,QG_TIME_COUNT };
enum { QG_VERIFY_LOGITS=QX_DF_VERIFY+2*QG_TIME_COUNT+1,
       QG_VERIFY_CAPABILITIES=QG_VERIFY_LOGITS+1, QG_VERIFY_CAN_COMMIT_PREFIX=1 };
/* A resident PLE panel carries the two preceding tokens in value[0..1]
   and a 16-bit mask of missing heads per input in value[2..]. The reply
   count is the total number of missing heads. Resume supplies their Q8
   rows in token order, then ascending head order within each token.
   Slab waits still carry their explicit flat list of PLE IDs. */
enum { QG_DONE, QG_NEED_TOKEN, QG_NEED_PLE, QG_NEED_BANK, QG_YIELD, QG_NEED_EXPERTS, QG_NEED_PLE_PANEL };
/* A reply PC carries the held bit while the DSP holds the routed stage lease.
   It carries the refused bit when a resume could not map its shared span.
   READY counts resident experts available for overlap. Verify and replay
   can offer just the shared expert, once per layer. */
enum { QG_REPLY_READY=QG_TOP, QG_REPLY_STAGE_REFUSED=1u<<14, QG_REPLY_STAGE_HELD=1u<<15 };
enum { QG_PUBLISH_INLINE=0, QG_PUBLISH_SHARED=2 };
/* An expert wait carries optional read-ahead IDs, one byte each after
   value[QG_REPLY_PREDICT]. An ordinary decode predicts the next layer.
   A wide verifier announces up to 104 missing IDs in execution order.
   The resume still carries at most 44 live references. Slabs use four
   words for two future groups and keep QG_SLAB_CAN_REF independent.
   Verify result counters in the last words are only present on QG_DONE. */
enum { QG_REPLY_WORDS=QG_VERIFY_CAPABILITIES+1, QG_REPLY_PREDICT=QG_REPLY_READY+1, QG_PREDICT_MAX=36,
       QG_PREDICT_TOP=12, QG_REPLY_SAME_LAYER=QG_REPLY_WORDS-1,
       QG_VERIFY_AHEAD=4*(QG_REPLY_SAME_LAYER-QG_REPLY_PREDICT-1) };
/* A decode, verify, replay or negotiated slab resume of an expert wait
   carries one qg_expert_ref for each key of the wait, in order.
   Verify and replay may append a contiguous prefix of the advertised same-layer
   IDs. The mandatory wait count and ticket never change. No extra IDs are
   permitted for slabs or ordinary (speculative next-layer) predictions.
   The host cache keeps each record at offset in an FD of extent bytes, which the DSP maps once in its extended
   address space and reads only by DMA. The host keeps each slot pinned through yields until the first successful non-yield reply. */
enum { QG_EXTENDED_BUFFERS=64, QG_RESUME_REFS=QG_TOP+QG_PREDICT_MAX };
typedef struct {
    qg_bank_spec spec;
    int32_t fd;
    uint32_t extent,offset,length;
} qg_expert_ref;
typedef struct {
    uint32_t kind, ticket, count, pc, value[QG_REPLY_WORDS];
} qg_reply;
/* DFlash2 uses separate read-only bank leases. Each WINDOW carries a span.
   PROJECT consumes a consecutive range of verified target taps. DRAFT
   takes BF16 anchor and mask embeddings, and returns zero candidates if
   the shared target head is not completely resident. DRAFT.flag can select
   groups of eight vocabulary windows, zero requests the full draft head.
   The target head always visits all rows. */
enum { QG_DF_BAND=8*QG_HEAD_ROWS, QG_DF_BANDS=(QG_VOCAB+QG_DF_BAND-1)/QG_DF_BAND };
static inline int qg_df_head_selected(uint32_t mask,unsigned start) {
    return start<QG_VOCAB && (!mask || ((mask>>(start/QG_DF_BAND))&1));
}
static inline unsigned qg_df_head_rows(uint32_t mask) {
    if (!mask) return QG_VOCAB;
    unsigned rows=0;
    for (unsigned i=0;i<QG_VOCAB;i+=QG_DF_BAND)
        if (qg_df_head_selected(mask,i)) rows+=QG_VOCAB-i<QG_DF_BAND?QG_VOCAB-i:(unsigned)QG_DF_BAND;
    return rows;
}
typedef struct {
    uint32_t count;
    qx_df_candidates row[QX_DF_PROPOSE-1];
} qg_df_reply;
/* In an expert wait only, this otherwise unused word permits FD references
   immediately after the zero generation in a slab resume. No bit means use
   the original publication protocol. */
enum { QG_SLAB_CAN_REF=15, QG_SLAB_AHEAD=2*QG_TOP };
/* QG_SLAB_OPEN returns the allocated bytes. A zero on success requests a
   retry with QG_SLAB_FALLBACK rows and leaves the graph untouched.
   Start supplies the plan epoch, slab base, extent, and a head flag.
   Resume also supplies kind in src, slab layer in dst, cursor in cols, ticket
   in id, PC in flag, and a uint64_t lease generation before any PLE bytes.
   An expert wait can include keys for the next selected group in this layer.
   Completion returns a token, panel count, expert count, timing totals, HMX GDN chunks,
   DMA panels consumed by HMX, and DMA submissions ahead of HMX consumption of an earlier panel. */
enum { QG_SLAB_GDN_CHUNKS=3+2*QG_TIME_COUNT, QG_SLAB_DMA_PANELS, QG_SLAB_DMA_HANDOFFS };
typedef struct {
    qg_reply step;
    uint32_t layer, cursor;
    uint64_t generation;
    uint32_t prefetch_count,prefetch[QG_TOP];
    union {
        uint32_t ple_ids[QG_CHUNK*16]; /* QG_NEED_PLE */
        uint32_t priority[QG_TOP];     /* QG_NEED_EXPERTS, one rank per requested key */
    };
} qg_slab_reply;
#ifdef QX_PREFILL_PROFILE
/* QG_DONE uses this prefetch array entry when prefetch_count is zero. */
enum { QG_SLAB_DENSE_STAGED=0, QG_SLAB_WIDE_EXPERT_TILES=1 };
enum { QG_PREFILL_CAPTURE_MAGIC=0x31435051, QG_PREFILL_CAPTURE_ROWS=128 };
/* QPC1 stores one prefill in native little-endian order.
   Group index QG_EXPERTS and scale index QG_TOP refer to the shared expert.
   The inputs contain FP16 bits. */
typedef struct {
    uint32_t magic,layer,rows,vocab;
    uint16_t groups[40][QG_EXPERTS+1];
    uint32_t tokens[QG_PREFILL_CAPTURE_ROWS];
    uint8_t experts[QG_PREFILL_CAPTURE_ROWS][QG_TOP];
    float scales[QG_PREFILL_CAPTURE_ROWS][QG_TOP+1];
    uint16_t inputs[QG_PREFILL_CAPTURE_ROWS][QG_H];
    float logits[QG_VOCAB];
} qg_prefill_capture;
#ifdef __cplusplus
extern "C" {
#endif
struct qx_model;
/* Pass NULL to select a layer before prefill. Pass layer zero to read the result. */
int qx_model_prefill_capture(struct qx_model *model,unsigned layer,qg_prefill_capture *out);
#ifdef __cplusplus
}
#endif
#endif
/* Inline publish packets and shared spans contain repeated [uint32 bytes, qg_bank_spec, raw bytes].
   A shared acknowledgment uses QG_BANKS for each accepted record. */
typedef struct {
    uint32_t dropped,count,slot[QG_TOP];
    struct { uint32_t slot,key; } drop[QG_ROUTED_SLOTS];
} qg_layer_ack;
/* QG_BEGIN and verify/replay start carry token IDs followed by raw BF16 embedding rows.
   Verify and replay start also supply the plan epoch and target position.
   Prefix commit supplies the plan epoch in layer, the mark position in start, and the retained row count in rows. */
#endif
