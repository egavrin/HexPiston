#include "graph_wire.h"
#include "qx_model.h"
#include "qx_dsp.h"
#include "bank_dsp.h"
#include "activation.h"
#include "hyper_rows.h"
#include "int_row.h"
#include "dflash_core.h"
#include "vocab_scan.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef __hexagon__
#include "kernel.h"
#include "qx_k_panel.h"
#include "compact_workers.h"
#include <qurt_memory.h>
#pragma weak qurt_mem_cache_clean
#else
#define QX_PROFILE_START(ctx, name) ((void)(ctx))
#define QX_PROFILE_END(ctx, name, field) ((void)(ctx))
#define QX_PROFILE_COMPUTE_BEGIN(ctx, enabled, name) ((void)(ctx))
#define QX_PROFILE_COMPUTE_END(ctx, name, elapsed) ((void)(ctx))
#endif

#ifndef QG_CLOCK_US
#ifdef __hexagon__
#include <HAP_perf.h>
#define QG_CLOCK_US() HAP_perf_get_time_us()
#else
#include <time.h>
static uint64_t graph_time_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return (uint64_t)ts.tv_sec*1000000+ts.tv_nsec/1000;
}
#define QG_CLOCK_US() graph_time_us()
#endif
#endif

#include "qsa_index.h"

/* The loopback can exercise the identical scheduler with reference dots
   and sequential GDN updates when the target HMX intrinsics are absent. */
#if defined(QG_GDN_CHUNK) || (__HVX_LENGTH__ == 128 && __HEXAGON_ARCH__ >= 81)
#define QG_WIDE_PREFILL 1
#endif

/* These dimensions use stored GGUF order. GDN value head h shares Q/K head h % 16. */
typedef struct {
#ifdef __hexagon__
    _Alignas(128)
#endif
    float hyper[QG_X];
    float norm[QG_X], up[QG_X], mixed[QG_H];
    float qkv[12288], ba[64], key[512], value[2048], iq[512], ik[128], core[4096], result[QG_H];
    /* Only this projection has a partial vector. Keep its four injection
       channels from displacing every following activation by 16 bytes. */
    float down[260];
    uint32_t token, experts[QG_TOP];
    float route[QG_TOP], shared;
} token_row;

typedef struct { float conv[4][8192], memory[32][128][128]; } delta_cache;
typedef struct { float cosine[32], sine[32]; } qsa_rotation;
typedef struct {
    uint16_t *kv; /* [context,2,512] */
    float *index; /* One key per four tokens, tiled by 32 groups on HVX. */
    float tail[128];
} attention_cache;

typedef struct {
    qg_bank_spec spec;
    uint8_t *data;
    unsigned bytes,window;
    qx_q5_head_window head;
    unsigned dense_version;
    uint64_t used;
} compact_bank;

typedef struct {
    float hyper[QG_X], result[QG_H];
    uint16_t input[QG_H];
    float inject[4], route[QG_TOP], shared;
    uint8_t expert[QG_TOP];
    uint32_t token;
#ifdef __hexagon__
    /* Preserve vector alignment across the entire page. */
    uint8_t padding[64];
#endif
} slab_row;
enum { SLAB_FILL, SLAB_PANELS, SLAB_PANEL_ACTIVE, SLAB_ROUTED, SLAB_GROUPED, SLAB_COMPLETE, SLAB_OUTPUT };
enum { SLAB_SINGLE, SLAB_PREFIX, SLAB_SUFFIX, SLAB_ROUTING };
enum { SLAB_EXPERT_ROWS=2*QG_CHUNK };
typedef struct {
    slab_row *pages[QG_SLAB_MAX/QG_CHUNK];
    unsigned base,count,cursor,layer,stage,expert,previous[2];
    unsigned layer_pc,panels,want_head,expert_offset;
    /* Dense projections share weight expansions and QSA shares packed KV.
       Each cache append and routed reduction still follows token order. */
    unsigned phase,group_capacity,group_panels,panel,ple_panel,route_pc,gdn_hmx_chunks;
    int group_done,direct_rows,mix_done;
#ifdef __HVX__
    unsigned mixed_next_pc;
#endif
#ifdef QX_PREFILL_PROFILE
    unsigned dense_staged,wide_expert_tiles;
#endif
    qx_expert_dma_counts dma;
    token_row *extra_rows;
    unsigned partial_rows; /* Token capacity in extra_rows during reduction, followed by wide. */
    void *gdn_scratch;
    unsigned head_next_pc;
    qx_activation_panel head_panel;
    uint16_t head_input[QG_H];
    uint64_t bytes;
    uint16_t counts[QG_EXPERTS+1],last[QG_EXPERTS];
    qx_expert_row members[QG_SLAB_MAX*(QG_TOP+1)];
    uint16_t ple_slots[QG_CHUNK*16];
    uint32_t ple_keys[QG_CHUNK*16];
    unsigned starts[QG_EXPERTS+1];
    uint16_t split[QG_EXPERTS]; /* Preserve integer activation tails of the fallback slabs. */
    uint16_t input[SLAB_EXPERT_ROWS*QG_H];
    float output[SLAB_EXPERT_ROWS*QG_H];
    uint16_t *wide; /* Optional shared FP16 input + FP32 output for projections and experts. */
    unsigned wide_bytes;
} prefill_slab;

enum { QG_MTP_RESIDENT_ROWS=QX_DF_VERIFY, MTP_PREFIX_ROWS=QG_MTP_RESIDENT_ROWS-1 };
_Static_assert(QG_MTP_RESIDENT_ROWS+2*QG_TIME_COUNT<QG_VERIFY_LOGITS,"Verify reply fields overlap");
/* A verified row updates S as decay*S + key*delta. Keep those exact
   operands, so accepting a prefix needs neither a second dot product
   nor a live reference to an evictable GDN weight bank. */
typedef struct {
    float key[16][128],delta[32][128],decay[32];
} gdn_transition;
typedef struct {
    gdn_transition step[MTP_PREFIX_ROWS];
    /* The verified ring still contains the final four raw QKV rows. */
    float overwritten[QG_MTP_RESIDENT_ROWS-4][8192];
} mtp_gdn_prefix;
typedef struct {
    mtp_gdn_prefix gdn[30];
    float overwritten_ple[QG_MTP_RESIDENT_ROWS-9][QG_X];
    float qsa_tail[10][MTP_PREFIX_ROWS][128];
    uint64_t layers;
} mtp_prefix;

static inline unsigned mtp_gdn_index(unsigned layer) { return layer-layer/4; }

/* Draft and target share immutable weights only. Speculative target writes append to KV.
   Restoring each layer's cursor and compression tail hides its uncommitted suffix. */
typedef struct {
    float *anchor[QG_CONTEXT/QG_CHUNK];
    delta_cache *saved[40];
    mtp_prefix *prefix;
    float ple[9][QG_X], tails[40][128], draft_tail[128], chain[QG_X];
    unsigned mark_pos,previous[2],draft_mark,anchor_pages;
    unsigned drafting,marked,verifying,resident_verified,replay_limit;
    unsigned head_rows,head_logits;
    uint32_t picks[QG_MTP_RESIDENT_ROWS]; float best[QG_MTP_RESIDENT_ROWS];
} mtp_state;
typedef struct {
    qx_df_state state;
    qx_bank_lease lease[QX_DF_SECTIONS];
    unsigned windows,pages,disabled;
    uint16_t *tap[QX_DF_LAYERS][QG_CONTEXT/QG_CHUNK];
    uint32_t valid[QX_DF_LAYERS][QG_CONTEXT/QG_CHUNK];
} df_session;
/* A record of the mapped stage at data, or of an extended mapping at source. */
typedef struct {
    qg_bank_spec spec;
    const uint8_t *data;
    uint64_t source;
    uint32_t length;
} routed_stage_record;
typedef struct {
    /* Ordinary READY holds one output per expert. Verification uses a
       gather area for rows that selected the same expert. Both layouts
       retain the converted input until the next router resets prepared. */
    union {
        /* The final head runs after every routed group has finished. */
        /* Fit the head into the same bytes as converted + gathered + output. */
        struct { uint16_t head_input[QG_MTP_RESIDENT_ROWS*QG_H]; float logits[3*QG_MTP_RESIDENT_ROWS*QG_HEAD_ROWS]; };
        struct { float ready[QG_TOP+1][QG_H],single[QG_H]; uint16_t input[QG_H]; };
        struct {
            uint16_t converted[QG_MTP_RESIDENT_ROWS*QG_H],gathered[QG_MTP_RESIDENT_ROWS*QG_H];
            float output[QG_MTP_RESIDENT_ROWS*QG_H];
        };
    };
    unsigned prepared,checked,ready_called,ready_mask,filled,group_end,head_next_pc;
    /* The shared projection can finish while the host reads the first
       routed records. It must survive every gather until the final add. */
    float shared_output[QG_MTP_RESIDENT_ROWS*QG_H];
    unsigned shared_ready,indexed;
#ifdef __hexagon__
    qx_int_row *gate_rows;
    int gate_state;
    unsigned dense_next_pc;
#endif
    uint8_t selected[QG_EXPERTS];
    routed_stage_record stage[QG_RESUME_REFS];
    unsigned stage_remaining;
} routed_batch;
typedef struct {
    uint32_t limit, pos, count, previous[2], first, last;
    int active;
    uint64_t peak, peak_vtcm;
    unsigned logit_rows; uint32_t next_token;
    float best_logit;
    compact_bank bank[QG_BANKS];
    qx_bank_lease window[QG_WINDOWS],stage_lease;
    uint64_t stage_id,stage_generation;
    /* Extended mappings of host cache FDs. They stay until the graph closes. */
    struct { int32_t fd; uint32_t extent; uint64_t va; } extended[QG_EXTENDED_BUFFERS];
    unsigned nwindow,window_records,window_expanded;
    uint64_t bank_bytes[2], mapped_bytes, bank_clock, copy_bytes[QG_COPY_GROUPS];
    unsigned row_capacity;
    qg_instruction *plan;
    unsigned plan_count, trunk_count, epoch, pc, expert_cursor, ticket, token;
    unsigned running, resident_experts;
    int poisoned;
    /* An uploaded bank may differ from DDR, so the integer kernels read weights only from DDR. */
    int unflushed;
    qg_reply wait;
    uint32_t ple_ids[QG_MTP_RESIDENT_ROWS*16];
    struct { uint32_t key; uint8_t raw[2*QG_H]; } tokens[QG_TOKEN_CACHE];
    struct { uint32_t key; uint8_t raw[136]; } ple_cache[QG_PLE_CACHE];
    uint16_t ple_bucket[2*QG_PLE_CACHE],ple_link[QG_PLE_CACHE];
    unsigned ple_next;

    prefill_slab *slab;
    token_row *rows;
    delta_cache *delta[40];
    attention_cache attn[41];
    qsa_rotation *rotations;
    uint32_t rotated[QG_CONTEXT/32];
    mtp_state *mtp;
    df_session *df;
    routed_batch *batch;
    uint64_t service_us[QG_TIME_COUNT];
    float (*ple_history)[8192]; /* Nine preceding values for dilation three. */
    uint32_t indexed[41];
#ifdef QX_PREFILL_PROFILE
    qg_prefill_capture *capture;
#endif
} graph;

static token_row *slab_group_rows(graph *g,unsigned panel) {
    return panel?g->slab->extra_rows+(panel-1)*QG_CHUNK:g->rows;
}

/* A resident panel is aligned to a page. During routing the cursor
   itself has already advanced to the panel being saved. */
static slab_row *active_residuals(const graph *g) {
    prefill_slab *s=g->slab;
    if (!s || !s->direct_rows || s->stage!=SLAB_PANEL_ACTIVE) return NULL;
    unsigned panel=s->phase==SLAB_ROUTING?0:s->panel;
    return s->pages[s->cursor/QG_CHUNK+panel];
}

static int mtp_release_prefix(void *state) {
    graph *g=state;
    if (!g->mtp || !g->mtp->prefix) return 0;
    free(g->mtp->prefix);
    g->mtp->prefix=NULL;
    return 1;
}

static void *graph_malloc(graph *g,size_t bytes) {
    void *allocation=malloc(bytes);
    if (!allocation && mtp_release_prefix(g)) allocation=malloc(bytes);
    return allocation;
}

/* Count live allocation requests. Exclude allocator overhead, stack, RPC mappings, and VTCM. */
static uint64_t retained(const graph *g) {
    uint64_t bytes=(uint64_t)g->plan_count*sizeof(qg_instruction)+g->bank_bytes[0]+g->bank_bytes[1]-g->mapped_bytes+sizeof(*g)+(uint64_t)g->row_capacity*sizeof(token_row);
    if (g->slab) bytes+=g->slab->bytes;
    if (g->batch) {
        bytes+=sizeof(*g->batch);
#ifdef __hexagon__
        if (g->batch->gate_rows) bytes+=2*QG_MTP_RESIDENT_ROWS*sizeof(qx_int_row);
#endif
    }
    if (g->df) {
        bytes+=sizeof(*g->df)+(uint64_t)g->df->pages*QG_CHUNK*QG_H*2;
        if (g->df->state.work) bytes+=sizeof(qx_df_work);
        for (unsigned i=0;i<QX_DF_LAYERS;++i) if (g->df->state.kv[i])
            bytes+=(uint64_t)g->limit*2*QX_DF_KV*2;
    }
#ifdef QX_PREFILL_PROFILE
    if (g->capture) bytes+=sizeof(*g->capture);
#endif
    if (g->mtp) {
        bytes+=sizeof(*g->mtp)+(uint64_t)g->mtp->anchor_pages*QG_CHUNK*QG_X*4;
        if (g->mtp->prefix) bytes+=sizeof(*g->mtp->prefix);
        for (unsigned l=0;l<40;++l) if (g->mtp->saved[l]) bytes+=sizeof(delta_cache);
        if (g->attn[40].kv) bytes+=(uint64_t)g->limit*1024*2;
        if (g->attn[40].index) bytes+=qx_qsa_index_floats(g->limit)*4;
    }
    if (g->ple_history) bytes+=9*sizeof(*g->ple_history);
    if (g->rotations) bytes+=(uint64_t)g->limit*sizeof(qsa_rotation);
    for (unsigned i=g->first; i<=g->last; ++i) {
        if (g->delta[i]) bytes+=sizeof(delta_cache);
        if (g->attn[i].kv) bytes+=(uint64_t)g->limit*1024*sizeof(uint16_t);
        if (g->attn[i].index) bytes+=qx_qsa_index_floats(g->limit)*sizeof(float);
    }
    return bytes;
}
static void record_peak(graph *g,uint64_t scratch) {
    uint64_t live=retained(g)+scratch;
    if (live>g->peak) g->peak=live;
}

static unsigned reg_width(unsigned id) {
    static const unsigned width[] = {8192,8192,260,8192,2048,12288,64,512,2048,512,128,4096,2048};
    return id < REGISTER_COUNT ? width[id] : 0;
}
static float *reg(token_row *t, unsigned id) {
    float *v[] = {t->hyper,t->norm,t->down,t->up,t->mixed,t->qkv,t->ba,t->key,t->value,t->iq,t->ik,t->core,t->result};
    return v[id];
}
static float dot(const float *a,const float *b,unsigned n) {
    return hyper_dot(a,b,n);
}
static void rms(const float *in,float *out,const float *weight,unsigned n) {
    hyper_rms_finish(in,out,weight,n,hyper_squares(in,n));
}

static void release_bank(compact_bank *b) {
    if (!b->window || qg_param_expands(&b->spec)) free(b->data);
    *b=(compact_bank){0};
}
static void free_slab(prefill_slab *slab) {
    if (!slab) return;
    for (unsigned i=0;i<QG_SLAB_MAX/QG_CHUNK;++i) free(slab->pages[i]);
    free(slab->wide); free(slab->extra_rows); free(slab->gdn_scratch); free(slab);
}
#ifdef __hexagon__
#include <HAP_mem.h>
static int extended_request(int32_t fd,uint32_t extent,uint64_t *va,int map) {
    HAP_mem_req_payload_t p;
    memset(&p,0,sizeof(p));
    if (map) {
        p.request_id=HAP_MEM_MAP;
        p.mmap.len=extent; p.mmap.fd=fd; p.mmap.flags=HAP_MEM_FLAGS_EXTENDED_MAP;
        p.mmap.prot=HAP_MEM_CACHE_NON_SHARED|HAP_PROT_READ|HAP_PROT_WRITE;
    } else {
        p.request_id=HAP_MEM_UNMAP;
        p.munmap.dsp_va=*va; p.munmap.len=extent;
    }
    int rc=HAP_mem_request(&p);
    if (!rc && map) *va=p.mmap.dsp_va;
    return rc;
}
#else
/* Host tests: a fake address above 4 GiB. */
static int extended_request(int32_t fd,uint32_t extent,uint64_t *va,int map) {
    (void)extent;
    if (map) *va=(1ull<<36)+((uint64_t)fd<<32);
    return 0;
}
#endif
/* The DSP address of a reference, after its first use maps the FD. The address is above 4 GiB and 128-byte aligned. */
static int extended_source(graph *g,const qg_expert_ref *r,uint64_t *source) {
    unsigned free_slot=QG_EXTENDED_BUFFERS;
    if (r->fd<0 || !r->extent || r->offset>r->extent || r->length>r->extent-r->offset || ((r->offset|r->length)&127))
        return -1;
    for (unsigned i=0;i<QG_EXTENDED_BUFFERS;++i) {
        if (!g->extended[i].va) { if (free_slot==QG_EXTENDED_BUFFERS) free_slot=i; continue; }
        if (g->extended[i].fd!=r->fd) continue;
        if (g->extended[i].extent!=r->extent) return -1;
        *source=g->extended[i].va+r->offset;
        return 0;
    }
    uint64_t va=0;
    if (free_slot==QG_EXTENDED_BUFFERS || extended_request(r->fd,r->extent,&va,1)) return -1;
    if ((va>>32)==0 || (va&127)) { extended_request(r->fd,r->extent,&va,0); return -1; }
    g->extended[free_slot].fd=r->fd; g->extended[free_slot].extent=r->extent; g->extended[free_slot].va=va;
    *source=va+r->offset;
    return 0;
}

int qx_dsp_graph_close(void *state) {
    graph *g=state;
    if (!g) return 0;
    g->poisoned=1;
    for (unsigned i=0;i<QG_EXTENDED_BUFFERS;++i) if (g->extended[i].va) {
        int rc=extended_request(g->extended[i].fd,g->extended[i].extent,&g->extended[i].va,0);
        if (rc) return rc;
        g->extended[i].va=0;
    }
    for (unsigned i=0;i<QG_BANKS;++i) release_bank(&g->bank[i]);
    if (g->stage_lease.held) { int rc=qx_bank_release(&g->stage_lease);if (rc) return rc; }
    for (unsigned i=0;i<QG_WINDOWS;++i) if (g->window[i].held) {
        int rc=qx_bank_release(&g->window[i]); if (rc) return rc;
    }
    if (g->df) {
        for (unsigned i=0;i<QX_DF_SECTIONS;++i) if (g->df->lease[i].held) {
            int rc=qx_bank_release(&g->df->lease[i]); if (rc) return rc;
        }
        for (unsigned l=0;l<QX_DF_LAYERS;++l) {
            free(g->df->state.kv[l]);
            for (unsigned i=0;i<QG_CONTEXT/QG_CHUNK;++i) free(g->df->tap[l][i]);
        }
        free(g->df->state.work);free(g->df);
    }
    for (unsigned i=0; i<40; ++i) {
        free(g->delta[i]); free(g->attn[i].kv); free(g->attn[i].index);
    }
    if (g->mtp) {
        for (unsigned i=0;i<40;++i) free(g->mtp->saved[i]);
        for (unsigned i=0;i<QG_CONTEXT/QG_CHUNK;++i) free(g->mtp->anchor[i]);
        mtp_release_prefix(g);
        free(g->attn[40].kv); free(g->attn[40].index); free(g->mtp);
    }
#ifdef __hexagon__
    if (g->batch) free(g->batch->gate_rows);
#endif
    free_slab(g->slab); free(g->plan); free(g->batch);
#ifdef QX_PREFILL_PROFILE
    free(g->capture);
#endif
    free(g->rotations); free(g->rows); free(g->ple_history); free(g); return 0;
}

static int validate_record(const graph *g,qg_bank_spec s,unsigned slot,unsigned bytes,unsigned *allocation) {
    unsigned size=bytes;
    int routed=0;
    if (s.kind==QG_BANK_EXPERT) {
        if (s.key<QG_DENSE_KEYS || s.key>=qg_expert_key(g->mtp?41:40,0)) return -1;
        routed=(s.key-QG_DENSE_KEYS)%257!=QG_EXPERTS;
        unsigned total=0;
        for (unsigned i=0;i<3;++i) {
            unsigned stride=qx_dsp_row_bytes(s.type[i],i==2?512:QG_H);
            if (!stride) return -1;
            total+=stride*(i==2?QG_H:512);
        }
        if (total!=bytes) return -1;
    } else {
        if (s.key>=QG_DENSE_KEYS) return -1;
        if (s.kind==QG_BANK_MATRIX || s.kind==QG_BANK_HEAD) {
            if (s.kind==QG_BANK_HEAD && (s.rows>QG_HEAD_ROWS || s.cols!=QG_H || (s.type[0]!=13 && s.type[0]!=8))) return -1;
            unsigned stride=qx_dsp_row_bytes(s.type[0],s.cols);
            if (!stride || !s.rows || s.cols%256 || (uint64_t)stride*s.rows!=bytes) return -1;
        } else if (s.kind==QG_BANK_PARAM) {
            if (!s.rows || s.cols>s.rows || s.rows>QX_HMX_SLOT_BYTES/4 ||
                (uint64_t)s.cols*4+(s.rows-s.cols)*2!=bytes ||
                (s.type[0]!=QG_HC_NORM && s.type[0]!=QG_ROUTER && s.type[0]!=QG_PLE &&
                 s.type[0]!=QG_MTP_NORM && s.type[0]!=QG_GDN && s.type[0]!=QG_QSA)) return -1;
            if (s.type[0]==QG_ROUTER && s.rows!=QG_ROUTER_VALUES) return -1;
            if (qg_param_expands(&s)) size=s.rows*4;
        } else return -1;
    }
    if (routed!=(slot>=QG_FIXED_SLOTS)) return -1;
    *allocation=size; return 0;
}

static void copy_record(qg_bank_spec s,uint8_t *buffer,const uint8_t *data,unsigned bytes) {
    if (qg_param_expands(&s)) {
        memcpy(buffer,data,s.cols*4);
        const uint8_t *src=data+s.cols*4;
        for (unsigned i=s.cols;i<s.rows;++i,src+=2) {
            uint16_t bf; memcpy(&bf,src,2);
            uint32_t bits=(uint32_t)bf<<16; memcpy(buffer+i*4,&bits,4);
        }
    } else memcpy(buffer,data,bytes);
}

#include "fixed_dsp.inc"

/* Upload copies transient FastRPC input. Only this graph owns the retained bytes. */
static int upload(graph *g,unsigned slot,const uint8_t *data,size_t bytes,uint32_t *accepted) {
    if (slot>=QG_BANKS || g->bank[slot].data || bytes<=sizeof(qg_bank_spec)) return -1;
    qg_bank_spec s; memcpy(&s,data,sizeof(s)); data+=sizeof(s); bytes-=sizeof(s);
    unsigned size;
    if (validate_record(g,s,slot,bytes,&size)) return -1;
    int routed=slot>=QG_FIXED_SLOTS;
    if (routed && g->bank_bytes[1]+size>QG_ROUTED_LIMIT) return -1;
    *accepted=0;
    unsigned group=qg_copy_group(&s);
    if (g->copy_bytes[group]+size>qg_copy_limit(group)) return -1;
    uint8_t *buffer=graph_malloc(g,size);
    if (!buffer) return 0;
    void *reserve=graph_malloc(g,QX_HMX_SLOT_BYTES);
    if (!reserve) { free(buffer); return 0; }
    record_peak(g,(uint64_t)size+QX_HMX_SLOT_BYTES);
    free(reserve);
    copy_record(s,buffer,data,bytes);
#ifdef __hexagon__
    /* The integer kernels can move these bytes to VTCM by DMA, which does not read the data cache. */
    if (!qurt_mem_cache_clean || qurt_mem_cache_clean((qurt_addr_t)buffer,size,QURT_MEM_CACHE_FLUSH,QURT_MEM_DCACHE))
        g->unflushed=1;
#endif
    g->bank[slot]=(compact_bank){.spec=s,.data=buffer,.bytes=size,.used=++g->bank_clock};
    g->bank_bytes[routed]+=size; g->copy_bytes[group]+=size;
    *accepted=1;
    return 0;
}

static int acquire_stage(qx_dsp_context *ctx,graph *g,const uint8_t *wire,size_t bytes) {
    qx_bank_span span;
    if (bytes!=sizeof(span) || g->stage_lease.held) return -1;
    memcpy(&span,wire,sizeof(span));
    if (span.offset || !span.length || span.length>QG_ROUTED_STAGE || !span.identity || !span.generation ||
        (g->stage_id && (span.identity!=g->stage_id || span.generation<=g->stage_generation))) return -1;
    QX_PROFILE_START(ctx,start);
    int rc=qx_bank_acquire(&span,&g->stage_lease);
    QX_PROFILE_END(ctx,start,QX_DSP_BANK_SYNC);
    if (rc) {
        if (g->stage_lease.held) { g->poisoned=1;return rc; }
        return 0;
    }
    g->stage_id=span.identity;g->stage_generation=span.generation;
    return 0;
}
static int finish_stage(qx_dsp_context *ctx,graph *g,int result) {
    QX_PROFILE_START(ctx,start);
    int rc=qx_bank_release(&g->stage_lease);
    QX_PROFILE_END(ctx,start,QX_DSP_BANK_SYNC);
    if (rc) { g->poisoned=1;return rc; }
    return result;
}
static int staged_upload(qx_dsp_context *ctx,graph *g,unsigned slot,const uint8_t *data,size_t bytes,uint32_t *accepted) {
    qx_bank_span span;
    if (!g->mtp || slot<QG_FIXED_SLOTS || slot>=QG_BANKS || bytes!=sizeof(qg_bank_spec)+sizeof(span)) return -1;
    memcpy(&span,data+sizeof(qg_bank_spec),sizeof(span));
    if (span.length<=sizeof(qg_bank_spec) || span.length>QX_HMX_SLOT_BYTES-sizeof(qg_request)) return -1;
    int rc=acquire_stage(ctx,g,data+sizeof(qg_bank_spec),sizeof(span));
    if (rc) return rc;
    if (!g->stage_lease.held) { *accepted=QG_STAGE_UNAVAILABLE;return 0; }
    const uint8_t *record=g->stage_lease.data;
    rc=memcmp(data,record,sizeof(qg_bank_spec))?-1:upload(g,slot,record,span.length,accepted);
    return finish_stage(ctx,g,rc);
}

static int prepare_rows(graph *g,unsigned count) {
    if (count<=g->row_capacity) return 0;
#ifdef __hexagon__
    token_row *rows=memalign(_Alignof(token_row),count*sizeof(*rows));
    if (!rows) return -2;
    if (g->rows) {
        memcpy(rows,g->rows,g->row_capacity*sizeof(*rows));
        free(g->rows);
    }
#else
    token_row *rows=realloc(g->rows,count*sizeof(*rows));
    if (!rows) return -2;
#endif
    g->rows=rows; g->row_capacity=count;
    return 0;
}

/* On v81 every 512-byte row of the recurrent state is read as four
   aligned HVX vectors, including the shadow used during verification. */
static delta_cache *new_delta_cache(int clear) {
#ifdef __hexagon__
    _Static_assert(offsetof(delta_cache,memory)%128==0,"unaligned state offset");
    delta_cache *cache=memalign(128,sizeof(delta_cache));
    if (cache && clear) memset(cache,0,sizeof(*cache));
    return cache;
#else
    return clear?calloc(1,sizeof(delta_cache)):malloc(sizeof(delta_cache));
#endif
}

static int prepare_cache(graph *g,unsigned layer) {
    if (layer==1 && !g->ple_history && !(g->ple_history=calloc(9,sizeof(*g->ple_history)))) return -2;
    if (layer<40 && layer%4!=3) {
        if (!g->delta[layer]) g->delta[layer]=new_delta_cache(1);
        return g->delta[layer] ? 0 : -2;
    }
    attention_cache *c=g->attn+layer;
    /* QSA layers use the same position angles. The table is optional on
       a small heap and consumes at most 1 MiB for the full context. */
    if (layer==3 && !c->kv && !g->rotations && g->limit<=QG_CONTEXT)
        g->rotations=malloc((size_t)g->limit*sizeof(qsa_rotation));
    if (!c->kv) c->kv=calloc((size_t)g->limit*1024,sizeof(*c->kv));
    if (!c->index) c->index=calloc(qx_qsa_index_floats(g->limit),sizeof(*c->index));
    return c->kv && c->index ? 0 : -2;
}

static void remember_token(graph *g,unsigned token,const uint8_t *raw) {
    unsigned i=token%QG_TOKEN_CACHE;
    memcpy(g->tokens[i].raw,raw,2*QG_H); g->tokens[i].key=token+1;
}
/* One-based links leave zero as the empty value in a fresh graph. The
   index only speeds up lookup. Cache contents still follow FIFO order. */
_Static_assert(QG_PLE_CACHE>0 && !(QG_PLE_CACHE&(QG_PLE_CACHE-1)) &&
               QG_PLE_CACHE<=UINT16_MAX,"PLE index needs a power of two and 16-bit links");
static unsigned ple_hash(uint32_t id) {
    /* Keep the final mask explicit. In the v81 PIC build a multiply
       followed by a right shift used the full 64-bit product, indexing
       outside ple_bucket on the first prompt. Fold all 28 ID bits. */
    return (id^(id>>10)^(id>>20))&(2u*QG_PLE_CACHE-1);
}
static const uint8_t *cached_ple(graph *g,uint32_t id) {
    for (unsigned p=g->ple_bucket[ple_hash(id)];p;p=g->ple_link[p-1])
        if (g->ple_cache[p-1].key==id+1) return g->ple_cache[p-1].raw;
    return NULL;
}
static void remember_ple(graph *g,uint32_t id,const uint8_t *raw) {
    if (cached_ple(g,id)) return;
    unsigned i=g->ple_next++%QG_PLE_CACHE;
    if (g->ple_cache[i].key) {
        uint16_t *p=g->ple_bucket+ple_hash(g->ple_cache[i].key-1);
        while (*p!=i+1) p=g->ple_link+(*p-1);
        *p=g->ple_link[i];
    }
    unsigned h=ple_hash(id);
    g->ple_link[i]=g->ple_bucket[h];g->ple_bucket[h]=i+1;
    memcpy(g->ple_cache[i].raw,raw,136); g->ple_cache[i].key=id+1;
}

static int begin(graph *g,const qg_request *p,const uint8_t *data,size_t bytes) {
    if (p->flag!=2) return -1;
    unsigned m=p->rows,k=QG_H,row_bytes=2*QG_H;
    if ((g->mtp && (g->mtp->marked || (g->mtp->verifying && m!=g->mtp->verifying))) ||
        g->active || !m || m>QG_CHUNK || m>g->limit-g->pos ||
        bytes!=m*(4+row_bytes)) return -1;
    if (prepare_rows(g,m)) return -2;
    token_row *rows=g->rows;
    memset(rows,0,m*sizeof(*rows));
    for (unsigned j=0; j<m; ++j) {
        token_row *r=rows+j;
        memcpy(&r->token,data+4*j,4);
        if (r->token>=QG_VOCAB) return -1;
        const void *input=data+4*m+j*row_bytes;
        if (qx_dsp_decode_f32(30,input,k,r->hyper)) return -1;
        remember_token(g,r->token,input);
        for (unsigned i=k;i<QG_X;i+=k) memcpy(r->hyper+i,r->hyper,k*4);
    }
    g->count=m; g->active=1; g->logit_rows=0; record_peak(g,0);
    return 0;
}

/* Each job writes disjoint rows or channels and joins before the graph advances.
   Fewer than four work items stay on the queue thread. */
static inline void graph_rows_run(qx_dsp_context *ctx,unsigned count,qx_worker_job job,void *args) {
#if defined(__hexagon__) || defined(QG_ROW_WORKERS)
    if (ctx && count>=4) { qx_workers_run(ctx,job,args); return; }
#else
    (void)ctx; (void)count;
#endif
    job(args,0,1);
}

typedef struct {
    token_row *rows;
    unsigned count,src,k;
    uint16_t *a;
    const float *y;
    const qg_request *p;
} projection_io;
static void projection_rows(void *arg,unsigned index,unsigned workers) {
    const projection_io *j=arg;
    const qg_request *p=j->p;
    unsigned first=j->count*index/workers,end=j->count*(index+1)/workers;
    for (unsigned i=first;i<end;++i) {
        if (p) qx_copy_bytes(reg(j->rows+i,p->dst)+p->start,j->y+i*p->rows,p->rows*sizeof(float));
        else qx_half_rows(reg(j->rows+i,j->src),j->k,j->a+i*j->k);
    }
}
static void matrix_input(qx_dsp_context *ctx,token_row *rows,unsigned src,unsigned m,unsigned k,uint16_t *a) {
    QX_PROFILE_START(ctx,input_start);
    projection_io job={.rows=rows,.count=m,.src=src,.k=k,.a=a};
    graph_rows_run(ctx,m,projection_rows,&job);
    QX_PROFILE_END(ctx,input_start,QX_DSP_PROJECTION_IO);
}

static void matrix_output(qx_dsp_context *ctx,token_row *rows,const qg_request *p,unsigned m,const float *y) {
    QX_PROFILE_START(ctx,output_start);
    projection_io job={.rows=rows,.count=m,.y=y,.p=p};
    graph_rows_run(ctx,m,projection_rows,&job);
    QX_PROFILE_END(ctx,output_start,QX_DSP_PROJECTION_IO);
}

#ifdef QG_WIDE_PREFILL
#ifdef __HVX__
/* Only fold the immediately following mixer. Preserve MIX_UP if a later
   read could observe it before the next full projection or layer end. */
static int slab_mix_only(const graph *g,unsigned at,const qg_request *p) {
    if (!g->slab->direct_rows || p->src!=DOWN || p->dst!=MIX_UP || p->start ||
        p->cols!=256 || p->rows!=QG_X || at+1>=g->plan_count ||
        g->plan[at+1].op!=QG_HC_MIX) return 0;
    for (unsigned pc=at+2;pc<g->plan_count;++pc) {
        const qg_instruction *ins=g->plan+pc;
        const qg_request *q=&ins->p;
        if (ins->op==QG_COMPACT_MATRIX) {
            if (q->src==MIX_UP) return 0;
            if (q->dst==MIX_UP && !q->start && q->rows==QG_X) return 1;
        } else if (ins->op==QG_HC_MIX) return 0;
        else if (ins->op==QG_COMPACT_PARAM) {
            if (q->src==QG_ROUTER) return 1;
            if (q->src==QG_PLE) return 0;
        }
    }
    return 0;
}
#endif
static int matrix_dense_group(qx_dsp_context *ctx,graph *g,const qg_request *p,const void *weights,
                              size_t bytes,unsigned type,unsigned dense_version) {
    prefill_slab *s=g->slab;
    unsigned k=p->cols,n=p->rows,m=s->group_panels*QG_CHUNK;
    int enabled=0,rc=qx_dsp_dense64_workspace(ctx,k,&enabled);
    if (rc || !enabled) return rc;
#if defined(__HVX__)
    /* The graph panels need not be adjacent. Only a complete projection
       may publish directly. A short grant leaves all rows untouched. */
    if (m<=QX_GRAPH_MAX_ROWS && (!dense_version || (dense_version==QX_DENSE_V1 && type==8))) {
        const float *input[QX_GRAPH_MAX_ROWS];
        float *output[QX_GRAPH_MAX_ROWS];
        for (unsigned i=0;i<s->group_panels;++i) {
            token_row *rows=slab_group_rows(g,i);
            for (unsigned j=0;j<QG_CHUNK;++j) {
                input[i*QG_CHUNK+j]=reg(rows+j,p->src);
                output[i*QG_CHUNK+j]=reg(rows+j,p->dst)+p->start;
            }
        }
        unsigned layout=dense_version?QX_TYPE_Q8_0_TILED:type;
        int handled=0;
        if (slab_mix_only(g,g->pc,p)) {
            /* HC_NORM has stored the normalized rows. */
            qx_hyper_row norm[QX_GRAPH_MAX_ROWS];
            float *mixed[QX_GRAPH_MAX_ROWS];
            for (unsigned i=0;i<s->group_panels;++i) {
                token_row *rows=slab_group_rows(g,i);
                for (unsigned j=0;j<QG_CHUNK;++j) {
                    norm[i*QG_CHUNK+j]=(qx_hyper_row){.hyper=rows[j].norm};
                    mixed[i*QG_CHUNK+j]=rows[j].mixed;
                }
            }
            handled=qx_dsp_tiled_mix(ctx,layout,m,input,weights,norm,NULL,mixed);
            if (handled>0) s->mix_done=1;
        }
        if (!handled) {
            /* A full 512x8192 input alone would fill 8 MiB. Split just
               this projection. The bank and grant stay locked, and the
               disjoint second group never needs more space than the first. */
            unsigned block=k>4096 && m>QX_PREFILL_MAX_ROWS?QX_PREFILL_MAX_ROWS:m;
            /* QKV and beta/alpha, or Q/K/V/index, read the same mixed
               rows. A whole projection leaves the activation bank intact.
               A split projection only leaves its second part there. */
            int mixed=p->src==MIXED && k==QG_H && block==m;
            int packed=mixed && g->pc && s->mixed_next_pc==g->pc;
            handled=qx_dsp_tiled_rows(ctx,layout,block,n,k,input,weights,output,packed);
            if (handled>0 && mixed && p->dst!=MIXED) s->mixed_next_pc=g->pc+1;
            if (handled>0 && block<m) {
                handled=qx_dsp_tiled_rows(ctx,layout,m-block,n,k,input+block,weights,output+block,0);
                if (!handled) return -2;
            }
        }
        if (handled<0) return handled;
        if (handled) {
#ifdef QX_PREFILL_PROFILE
            ++s->dense_staged;
#endif
            s->group_done=1;
            return 0;
        }
    }
#endif
    size_t size=m*(k*sizeof(uint16_t)+n*sizeof(float));
    uint16_t *a=size<=s->wide_bytes?s->wide:malloc(size);
    if (!a) return 0; /* The ordinary 32-row path uses smaller buffers. */
    if (a!=s->wide) record_peak(g,size);
    float *y=(float *)(a+m*k);
    for (unsigned i=0;i<s->group_panels;++i)
        matrix_input(ctx,slab_group_rows(g,i),p->src,QG_CHUNK,k,a+i*QG_CHUNK*k);
    unsigned limit=m<QX_PREFILL_MAX_ROWS?m:QX_PREFILL_MAX_ROWS;
    if (dense_version && type!=8) limit=2*QG_CHUNK;
    for (unsigned first=0;first<m;) {
        unsigned count=m-first<limit?m-first:limit;
        uint32_t prepared=0;
        int handled=0;
        if (!dense_version || (dense_version==QX_DENSE_V1 && type==8)) {
            unsigned layout=dense_version?QX_TYPE_Q8_0_TILED:type;
            handled=qx_dsp_tiled_prefill(ctx,layout,count,n,k,a+first*k,weights,y+first*n);
            if (handled<0) { rc=handled; break; }
            if (handled) prepared=((n+QG_CHUNK-1)/QG_CHUNK)*(k/QG_CHUNK);
        }
        if (!handled && count>2*QG_CHUNK) {
            /* The grant can be smaller than requested. Retain full pairs,
               even when only one or two fit in the activation bank. */
            limit=count-2*QG_CHUNK;
            continue;
        }
        if (!handled) {
            if (!dense_version) break;
            rc=qx_dsp_dense_matmul64(ctx,dense_version,type,count,n,k,a+first*k,
                                     weights,bytes,y+first*n,1,&prepared);
            if (rc) break;
        }
#ifdef QX_PREFILL_PROFILE
        unsigned tiles=(1+(n-1)/QG_CHUNK)*(k/QG_CHUNK);
        s->dense_staged+=prepared==tiles;
#endif
        first+=count;
        if (first==m) {
            /* Delay all writes until the whole projection has succeeded. */
            for (unsigned i=0;i<s->group_panels;++i)
                matrix_output(ctx,slab_group_rows(g,i),p,QG_CHUNK,y+i*QG_CHUNK*n);
            s->group_done=1;
        }
    }
    if (a!=s->wide) free(a);
    return rc;
}
#endif

typedef struct {
    uint16_t *input;
    qx_activation_panel panel;
} qsa_input;

static int matrix(qx_dsp_context *ctx,graph *g,const qg_request *p,const void *weights,size_t bytes,unsigned type,const qx_q5_head_window *head,unsigned dense_version,qsa_input *qsa) {
    if (p->flag!=0 && p->flag!=2) return -1;
    int batch=p->flag==2 && g->mtp && g->mtp->verifying;
    unsigned k=p->cols, n=p->rows, m=p->flag && !batch ? 1 : g->count;
    if (batch && m>QG_MTP_RESIDENT_ROWS) return -1;
    if (!k || !n || k>reg_width(p->src) || n>QG_VOCAB ||
        (uint64_t)n*qx_dsp_row_bytes(type,k)!=bytes ||
        (!p->flag && (p->start>reg_width(p->dst) || n>reg_width(p->dst)-p->start)) ||
        ((p->flag&2) && p->start!=g->logit_rows)) return -1;
    /* Through 512 complete groups every key is visible. INDEX_K still
       feeds the cache. The last panel determines visibility for the group. */
    if (!p->flag && p->src==MIXED && p->dst==INDEX_Q && g->running &&
        !(g->mtp && g->mtp->drafting)) {
        unsigned end=g->pos+m;
        if (g->running==QG_SLAB_START && g->slab->phase==SLAB_PREFIX)
            end+=m*(g->slab->group_panels-1);
        if (end/4<=512) return 0;
    }
#ifdef QG_WIDE_PREFILL
    if ((dense_version || type==30 || qx_k_tile_base(type)) && !p->flag && m==QG_CHUNK && g->running==QG_SLAB_START &&
        (g->slab->phase==SLAB_PREFIX || g->slab->phase==SLAB_SUFFIX) && !g->slab->panel) {
        int rc=matrix_dense_group(ctx,g,p,weights,bytes,type,dense_version);
        if (rc || g->slab->group_done) {
            unsigned workspace=qx_dsp_workspace_bytes(ctx);
            if (workspace>g->peak_vtcm) g->peak_vtcm=workspace;
            return rc;
        }
    }
#endif
    prefill_slab *slab=head && p->flag && !batch && g->running==QG_SLAB_START &&
                        g->slab->stage==SLAB_OUTPUT ? g->slab : NULL;
    int verify=batch && g->df && g->running==QG_VERIFY_START;
    if (verify && g->mtp->head_rows) m=g->mtp->head_rows;
    routed_batch *scratch=head && p->flag && p->src==MIXED && k==QG_H &&
                         m*n<=sizeof(g->batch->logits)/sizeof(float) &&
                         (g->running==QG_DECODE_START || g->running==QG_VERIFY_START)?g->batch:NULL;
    int reuse_input=(slab && slab->head_next_pc && slab->head_next_pc==g->pc) ||
                    (scratch && p->start && scratch->head_next_pc==g->pc);
    int reduce_head=head && head->version!=QX_DSP_Q5_RUN && p->flag==2 && !batch && !(g->mtp && g->mtp->drafting);
#ifdef QX_PREFILL_PROFILE
    if (g->capture && slab) reduce_head=0;
#endif
    qx_q5_head_pick pick;
    uint16_t *dense_input=NULL;
    float *dense_output=NULL;
#ifdef __hexagon__
    /* A resident expert always follows its router directly. Between layers
       the optional gate allocation is idle. Borrow it for a complete matrix,
       leaving QSA panels and head windows with their own lifetimes. */
    routed_batch *b=g->batch;
    if (!p->flag && !qsa && b && b->gate_rows && !b->stage_remaining &&
        m<=QG_MTP_RESIDENT_ROWS && g->plan && g->pc<g->plan_count &&
        (g->running==QG_DECODE_START || g->running==QG_VERIFY_START || g->running==QG_REPLAY_START)) {
        unsigned offset=(2*m*k+127u)&~127u;
        if (offset+4*m*n<=2*QG_MTP_RESIDENT_ROWS*sizeof(qx_int_row)) {
            dense_input=(uint16_t *)b->gate_rows;
            dense_output=(float *)((uint8_t *)b->gate_rows+offset);
            b->gate_state=0;
            if (g->pc && b->dense_next_pc==g->pc) {
                const qg_request *prev=&g->plan[g->pc-1].p;
                reuse_input=prev->src==p->src && prev->cols==k;
            }
        }
    }
#endif
    unsigned input_bytes=slab || scratch || dense_input || (qsa && qsa->input) ? 0 : 2*m*k;
    uint16_t *a=slab?slab->head_input:scratch?scratch->head_input:dense_input?dense_input:
                qsa && qsa->input?qsa->input:graph_malloc(g,input_bytes);
    float *y=reduce_head?NULL:scratch?scratch->logits:dense_output?dense_output:graph_malloc(g,4*m*n);
    int rc=-2;
    if (a && (y || reduce_head)) {
        record_peak(g,input_bytes+(reduce_head || scratch || dense_output?0:m*n*4u)+(!head && !dense_version ? 32*k*2 : 0));
        rc=0;
        if (!reuse_input && (!qsa || !qsa->input)) {
            if (slab) slab->head_panel.input=NULL;
            token_row *rows=g->rows+(p->flag && !batch ? g->count-1 : 0);
            matrix_input(ctx,rows,p->src,m,k,a);
            if (qsa) {
                rc=qx_dsp_prepare_dense_panel(ctx,m,k,a,&qsa->panel);
                if (!rc) qsa->input=a;
            }
        }
        if (!rc) {
            if (qsa) {
                if (dense_version) rc=qx_dsp_dense_panel_matmul(ctx,&qsa->panel,dense_version,type,n,weights,bytes,y);
                else rc=qx_dsp_compact_panel_matmul(ctx,&qsa->panel,type,n,weights,y);
            } else if (head) {
                rc=qx_dsp_q5_head_matmul(ctx,head,m,a,weights,bytes,y,y?(size_t)m*n:0,
                                          slab?&slab->head_panel:NULL,reduce_head?&pick:NULL);
                if (!rc && slab) slab->head_next_pc=g->pc+1;
                if (!rc && scratch) scratch->head_next_pc=g->pc+1;
            } else if (dense_version) rc=qx_dsp_dense_matmul(ctx,dense_version,type,m,n,k,a,weights,bytes,y);
            else rc=qx_dsp_compact_matmul(ctx,type,m,n,k,a,weights,y);
        }
        unsigned workspace=qx_dsp_workspace_bytes(ctx);
        if (workspace>g->peak_vtcm) g->peak_vtcm=workspace;
        if (!rc && (p->flag&2)) {
            if (reduce_head) {
                if (!p->start || pick.logit>g->best_logit) {
                    g->best_logit=pick.logit;
                    g->next_token=pick.token;
                }
            } else for (unsigned r=0;r<m && !rc;++r) {
                float *best=batch?&g->mtp->best[r]:&g->best_logit;
                uint32_t *pick=batch?&g->mtp->picks[r]:&g->next_token;
                for (unsigned i=0;i<n && !rc;i+=QG_HEAD_ROWS) {
                    unsigned size=n-i<QG_HEAD_ROWS?n-i:QG_HEAD_ROWS;
                    rc=qx_vocab_argmax(best,pick,p->start+i,y+r*n+i,size);
                }
            }
            if (!rc) {
#ifdef QX_PREFILL_PROFILE
                if (g->capture && g->running==QG_SLAB_START && g->slab->stage==SLAB_OUTPUT)
                    memcpy(g->capture->logits+p->start,y,n*sizeof(*y));
#endif
                g->logit_rows+=n;
                if (verify) {
                    mtp_state *s=g->mtp;
                    s->head_rows=m;
                    s->head_logits+=m*n;
                    /* Once a proposal's own window has been scored and
                       another token wins, it can never regain the lead.
                       Complete this row and every earlier one, but no
                       subsequent row can contribute a committed token. */
                    for (unsigned r=0;r+1<m;++r) {
                        uint32_t proposal=g->rows[r+1].token;
                        if (proposal<g->logit_rows && s->picks[r]!=proposal) {
                            s->head_rows=r+1;
                            break;
                        }
                    }
                }
            }
        }
        if (!rc && !p->flag) matrix_output(ctx,g->rows,p,m,y);
    }
#ifdef __hexagon__
    if (dense_input && !rc && p->src!=p->dst) b->dense_next_pc=g->pc+1;
#endif
    if (!slab && !scratch && !dense_input && (!qsa || !qsa->input)) free(a);
    if (!scratch && !dense_output) free(y);
    return rc;
}

static void inject(float *hyper,const float *scales,const float *result) {
    for (unsigned h=0;h<4;++h) hyper_inject(hyper+h*QG_H,scales[h],result,QG_H);
}
typedef struct { token_row *rows; unsigned count,op; const float *w; slab_row *page; } hyper_job;
/* Each of the four residual channels owns a separate normalization sum. */
static void inject_norm(void *arg,unsigned index,unsigned workers) {
    const hyper_job *job=arg;
    for (unsigned i=index;i<4*job->count;i+=workers) {
        token_row *r=job->rows+i/4;
        unsigned h=i%4,offset=h*QG_H;
        float sum=hyper_inject(r->hyper+offset,r->down[256+h],r->result,QG_H);
        hyper_rms_finish(r->hyper+offset,r->norm+offset,job->w+offset,QG_H,sum);
    }
}
static void hyper_rows(void *arg,unsigned index,unsigned workers) {
    const hyper_job *job=arg;
    unsigned op=job->op;
    const float *w=job->w;
    /* Split short batches along independent columns. Each lane still
       visits all four residual channels in their original order. */
    if (op==QG_HC_MIX && job->count<QX_WORKER_MAX) {
        enum { STRIPE=QG_H/QX_WORKER_MAX };
        _Static_assert(QG_H%QX_WORKER_MAX==0,"complete mixer stripes");
        for (unsigned i=index;i<job->count*QX_WORKER_MAX;i+=workers) {
            token_row *r=job->rows+i/QX_WORKER_MAX;
            unsigned start=(i%QX_WORKER_MAX)*STRIPE;
            hyper_mix_range(r->up,r->norm,r->mixed,QG_H,start,start+STRIPE);
        }
        return;
    }
    for (unsigned j=index; j<job->count; j+=workers) {
        token_row *r=job->rows+j;
        float *hyper=job->page?job->page[j].hyper:r->hyper;
        if (op==QG_HC_DOWN) {
            hyper_silu_quarter(r->down,256);
            for (unsigned i=256; i<260; ++i) r->down[i]=2*qx_sigmoid(r->down[i]*0.25f);
        } else if (op==QG_HC_NORM) {
            for (unsigned i=0; i<QG_X; i+=QG_H) hyper_rms_finish(hyper+i,r->norm+i,w+i,QG_H,hyper_squares(hyper+i,QG_H));
        } else if (op==QG_INJECT) inject(hyper,r->down+256,r->result);
        else hyper_mix(r->up,r->norm,r->mixed,QG_H);
    }
}

#if __HVX_LENGTH__ == 128 && __HEXAGON_ARCH__ >= 81
#include "gdn_recurrence.h"
#define QG_GDN_HVX 1
#define QG_GDN_CHUNK 1
#endif

#if defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ >= 81
#include "gdn_conv.h"
#endif

#ifdef QG_GDN_HVX
enum { GDN_BLOCK=8 };
_Static_assert(QG_CHUNK%GDN_BLOCK==0 && GDN_BLOCK%4==0,"GDN blocks cover whole rings within one panel");

/* Keep the four causal taps in registers across a block. Each worker owns
   its Q/K group and both value heads, including their convolution rings. */
static void gdn_convolve_block(delta_cache *restrict cache,const float *restrict w,
                               unsigned pos,token_row *restrict rows,unsigned g) {
    for (unsigned base=g*128;base<8192;base+=2048) for (unsigned c=base;c<base+128;c+=32) {
        HVX_Vector h0=qx_hvx_load(cache->conv[(pos+1)%4]+c);
        HVX_Vector h1=qx_hvx_load(cache->conv[(pos+2)%4]+c);
        HVX_Vector h2=qx_hvx_load(cache->conv[(pos+3)%4]+c),h3;
        /* QuIC 19.0.02 otherwise reorders the live history on v81.
           The serial comparison in gdn-chunk catches the changed state. */
#pragma clang loop unroll(disable) pipeline(disable)
        for (unsigned i=0;i<GDN_BLOCK;++i) {
            HVX_Vector *data=(HVX_Vector *)(rows[i].qkv+c);
            HVX_Vector current=*data;
            HVX_Vector x=conv4_channels(w+4*c,h0,h1,h2,current);
            *data=Q6_Vsf_vmpy_VsfVsf(x,gdn_sigmoid(x));
            h3=h0; h0=h1; h1=h2; h2=current;
        }
        qx_hvx_store(cache->conv[pos%4]+c,h3);
        qx_hvx_store(cache->conv[(pos+1)%4]+c,h0);
        qx_hvx_store(cache->conv[(pos+2)%4]+c,h1);
        qx_hvx_store(cache->conv[(pos+3)%4]+c,h2);
    }
}
#endif

/* Value heads g and g+16 share Q/K head g. Convolve and normalize the 512 channels of that group, in causal row order. */
static void gdn_prepare_group(delta_cache *cache,const float *w,unsigned pos,unsigned count,token_row *rows,unsigned g) {
    static const unsigned spans[4]={0,2048,4096,6144};
#ifdef QG_GDN_HVX
    if (count==GDN_BLOCK) gdn_convolve_block(cache,w,pos,rows,g);
#endif
    for (unsigned j=0; j<count; ++j) {
        token_row *r=rows+j;
        unsigned p=(pos+j)%4;
#ifdef QG_GDN_HVX
        if (count!=GDN_BLOCK)
#endif
        for (unsigned s=0; s<4; ++s) {
            unsigned first=spans[s]+g*128;
#if defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ >= 81
            gdn_conv_block(r->qkv,cache->conv,p,w,first,first+128);
#else
            for (unsigned c=first; c<first+128; ++c) {
                float current=r->qkv[c];
                r->qkv[c]=qx_silu(w[c*4]*cache->conv[(p+1)%4][c]+w[c*4+1]*cache->conv[(p+2)%4][c]+
                               w[c*4+2]*cache->conv[(p+3)%4][c]+w[c*4+3]*current);
                cache->conv[p][c]=current;
            }
#endif
        }
        float *q=r->qkv+g*128, *k=q+2048;
        float qs=1.0f/sqrtf((dot(q,q,128)+1e-6f)*128), ks=1.0f/sqrtf(dot(k,k,128)+1e-6f);
        row_scale(q,q,qs,128);
        row_scale(k,k,ks,128);
    }
}

static float gdn_decay(float a,float alpha) {
    return expf(a*(fmaxf(alpha,0)+log1pf(expf(-fabsf(alpha)))));
}

/* Keep a call boundary after recurrence stores. The v81 compiler otherwise
   reuses stale lanes in the third HVX vector of the in-place RMS and gate.
   tests/hx/gdn-chunk.sh compares every channel to the chunked schedule. */
static __attribute__((noinline)) void gdn_gate(float *out,const float *norm,const float *z) {
    rms(out,out,norm,128);
#if defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ >= 81
    gdn_sigmoid_mul(out,z,128);
#else
    for (unsigned d=0;d<128;++d) out[d]*=qx_sigmoid(z[d]);
#endif
}

typedef struct {
    delta_cache *cache;
    const float *w;
    unsigned pos,count;
    token_row *rows;
    const delta_cache *first;
    mtp_gdn_prefix *prefix;
#ifdef QG_GDN_HVX
    /* The first panel belongs to the graph, the rest to the slab. */
    token_row *extra;
    float (*local)[128][128];
#endif
} gdn_job;

static inline token_row *gdn_row(const gdn_job *job,unsigned j) {
#ifdef QG_GDN_HVX
    if (job->extra && j>=QG_CHUNK) return job->extra+(j-QG_CHUNK);
#endif
    return job->rows+j;
}

/* Each Q/K group owns its channels and two independent 64 KiB head states, so the groups run on any worker. */
static void gdn_update_job(void *arg,unsigned index,unsigned workers) {
    const gdn_job *job=arg;
    const float *a=job->w+8192*4, *dt=a+32, *norm=dt+32;
    unsigned block=job->count;
#ifdef QG_GDN_HVX
    if (job->extra) block=GDN_BLOCK;
#endif
    for (unsigned g=index;g<16;g+=workers) for (unsigned start=0;start<job->count;start+=block) {
        unsigned end=start+block;
#ifdef QG_GDN_HVX
        HVX_Vector carry[4];
#endif
        gdn_prepare_group(job->cache,job->w,job->pos+start,block,gdn_row(job,start),g);
        for (unsigned h=g;h<32;h+=16) for (unsigned j=start;j<end;++j) {
#ifdef QG_GDN_HVX
            /* While finishing the second head, fetch next block's Q, K,
               both values and both gates. Panels can be discontiguous. */
            if (h>=16 && j+block<job->count)
                Q6_l2fetch_AP(gdn_row(job,j+block)->qkv+128*g,
                              Q6_P_combine_RR(8192,Q6_R_combine_RlRl(512,6)));
#endif
            token_row *r=gdn_row(job,j);
            float *q=r->qkv+g*128, *k=q+2048, *v=r->qkv+4096+h*128;
            float *z=v+4096, *out=r->core+h*128;
            float alpha=r->ba[32+h]+dt[h], beta=qx_sigmoid(r->ba[h]);
            float decay=gdn_decay(a[h],alpha);
            const delta_cache *input=j==0 && job->first?job->first:job->cache;
            gdn_transition *step=job->prefix && j+1<job->count?&job->prefix->step[j]:NULL;
            if (step) {
                if (h==g) memcpy(step->key[g],k,sizeof(step->key[g]));
                step->decay[h]=decay;
            }
#ifdef QG_GDN_HVX
            /* The next key is ready only within this block. Keep the two
               head states live across blocks, then publish each exactly once. */
            const float *next_k=j+1<end?gdn_row(job,j+1)->qkv+2048+g*128:NULL;
            unsigned slot=index+(job->extra && h>=16?workers:0);
            const float (*old)[128]=j && job->local?job->local[slot]:input->memory[h];
            float (*next)[128]=j+1<job->count && job->local?job->local[slot]:job->cache->memory[h];
            gdn_recurrence_from_hvx(next,old,q,k,v,beta,decay,out,
                                    step?step->delta[h]:NULL,next_k,carry,j!=start,1);
#else
            float delta[128]={0};
            for (unsigned i=0; i<128; ++i) for (unsigned d=0; d<128; ++d) {
                float *s=&job->cache->memory[h][i][d];
                *s=input->memory[h][i][d]*decay;
                delta[d]+=k[i]*(*s);
            }
            for (unsigned d=0; d<128; ++d) { delta[d]=(v[d]-delta[d])*beta; out[d]=0; }
            if (step) memcpy(step->delta[h],delta,sizeof(delta));
            for (unsigned i=0; i<128; ++i) for (unsigned d=0; d<128; ++d) {
                float *s=&job->cache->memory[h][i][d]; *s+=k[i]*delta[d]; out[d]+=q[i]*(*s);
            }
#endif
            gdn_gate(out,norm,z);
        }
    }
}

#ifdef QG_GDN_HVX
/* A verification batch completes one head at a time. Grouped prefill
   alternates between the two heads sharing the same eight Q/K rows. */
static int gdn_try_vtcm(qx_dsp_context *ctx,gdn_job job) {
    unsigned slots=job.extra?2*QX_WORKER_MAX:QX_WORKER_MAX;
    if (job.count<=1 || !ctx || !ctx->locked || !ctx->vtcm ||
        ctx->vtcm_bytes<QX_GDN_HMX_WORKSPACE+slots*sizeof(*job.local)) return 0;
    job.local=(void *)(ctx->vtcm+QX_GDN_HMX_WORKSPACE);
    qx_workers_run(ctx,gdn_update_job,&job);
    return 1;
}
#endif

/* Without a context (host fixtures), the step runs on the calling thread. */
static void gdn_run(qx_dsp_context *ctx,gdn_job job) {
#ifdef QG_GDN_HVX
    if (gdn_try_vtcm(ctx,job)) return;
#endif
#ifdef __hexagon__
    if (ctx) { qx_workers_run(ctx,gdn_update_job,&job); return; }
#else
    (void)ctx;
#endif
    gdn_update_job(&job,0,1);
}

static void gdn_update(qx_dsp_context *ctx,delta_cache *cache,const float *w,unsigned pos,unsigned count,token_row *rows) {
    gdn_run(ctx,(gdn_job){.cache=cache,.w=w,.pos=pos,.count=count,.rows=rows});
}

#ifdef QG_GDN_CHUNK
#include "gdn_chunk.inc"
#endif

#ifdef QG_GDN_HVX
#include "gdn_panel.inc"
#endif

#ifdef QG_WIDE_PREFILL
static int gdn_group(qx_dsp_context *ctx,graph *g,unsigned layer,const float *w) {
    if (prepare_cache(g,layer)) return -2;
    prefill_slab *s=g->slab;
#ifdef QG_GDN_CHUNK
    int enabled;
    int rc=qx_dsp_gdn_workspace(ctx,&enabled);
    if (rc) return rc;
    if (enabled) {
#ifdef QG_GDN_HVX
        gdn_job job={g->delta[layer],w,g->pos,s->group_panels*QG_CHUNK,g->rows,.extra=s->extra_rows};
        if (gdn_try_panels(ctx,&job)) s->gdn_hmx_chunks+=s->group_panels/2;
        else if (!gdn_try_vtcm(ctx,job))
#endif
        for (unsigned i=0;i<s->group_panels;i+=2) {
            gdn_update_chunk(g->delta[layer],w,g->pos+i*QG_CHUNK,slab_group_rows(g,i),
                             slab_group_rows(g,i+1),s->gdn_scratch,ctx);
            ++s->gdn_hmx_chunks;
        }
        unsigned workspace=qx_dsp_workspace_bytes(ctx);
        if (workspace>g->peak_vtcm) g->peak_vtcm=workspace;
    } else
#endif
    {
        for (unsigned i=0;i<s->group_panels;++i)
            gdn_update(ctx,g->delta[layer],w,g->pos+i*QG_CHUNK,QG_CHUNK,slab_group_rows(g,i));
    }
    record_peak(g,0);
    return 0;
}
#endif

static int gdn(qx_dsp_context *ctx,graph *g,unsigned layer,const float *w) {
    if (prepare_cache(g,layer)) return -2;
    record_peak(g,0);
    const delta_cache *first=g->mtp && g->mtp->verifying?g->mtp->saved[layer]:NULL;
    mtp_prefix *prefix=g->running==QG_VERIFY_START?g->mtp->prefix:NULL;
    mtp_gdn_prefix *log=NULL;
    if (prefix) {
        log=prefix->gdn+mtp_gdn_index(layer);
        for (unsigned j=0;j+4<g->count;++j)
            qx_copy_bytes(log->overwritten[j],g->rows[j].qkv,sizeof(log->overwritten[j]));
    }
    gdn_run(ctx,(gdn_job){.cache=g->delta[layer],.w=w,.pos=g->pos,.count=g->count,.rows=g->rows,
                          .first=first,.prefix=log});
    if (prefix) prefix->layers|=UINT64_C(1)<<layer;
    return 0;
}

static void qsa_rotation_at(qsa_rotation *rotation,unsigned pos) {
    for (unsigned i=0; i<32; ++i) {
        float phase=(float)pos*powf(1.0e7f,-(float)i/32.0f);
        rotation->cosine[i]=cosf(phase);
        rotation->sine[i]=sinf(phase);
    }
}

/* A rotation depends only on position and survives a rewind. */
static inline void qsa_cache_angle(graph *g,unsigned pos) {
    uint32_t bit=UINT32_C(1)<<(pos%32);
    if (!(g->rotated[pos/32]&bit)) {
        qsa_rotation_at(g->rotations+pos,pos);
        g->rotated[pos/32]|=bit;
    }
}
static inline void qsa_angles(graph *g,qsa_rotation *out,unsigned pos) {
    if (!g->rotations || pos>=g->limit) { qsa_rotation_at(out,pos);return; }
    qsa_cache_angle(g,pos);
    *out=g->rotations[pos];
}

static inline void rotate(float *v,const qsa_rotation *rotation) {
    row_rotate(v,rotation->cosine,rotation->sine,32);
}

#if defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ >= 81 && defined(__HVX__)
#include "qsa_hvx.h"
#define QG_QSA_HVX 1
#define QG_QSA_BATCH 1
#else
static float from_half(uint16_t bits) { __fp16 h; memcpy(&h,&bits,2); return h; }
static inline void qsa_decode_kv(float *out,const uint16_t *in,unsigned count) {
    for (unsigned i=0;i<count;++i) out[i]=from_half(in[i]);
}
static inline void qsa_decode_tile(float decoded[256],const uint16_t *packed) { qsa_decode_kv(decoded,packed,256); }
#endif

static void qsa_write_cache(graph *g,attention_cache *c,token_row *r,unsigned pos,
                            const float *w,const qsa_rotation *rotation) {
    unsigned total=pos+1, full=total/4;
    uint16_t *kv=c->kv+pos*1024;
    for (unsigned h=0;h<2;++h) {
        float *k=r->key+h*256; rms(k,k,w+256,256); rotate(k,rotation);
        qx_half_rows(k,256,kv+h*256); qx_half_rows(r->value+h*256,256,kv+512+h*256);
    }
    for (unsigned d=0;d<128;++d) c->tail[d]+=r->ik[d]*0.25f;
    if (total%4==0) {
        float key[128];
        qsa_rotation index_rotation;
        qsa_angles(g,&index_rotation,pos-3);
        rms(c->tail,key,w+640,128); rotate(key,&index_rotation);
        qx_qsa_index_store(c->index,full-1,key);
        memset(c->tail,0,sizeof(c->tail));
    }
}

static void qsa_index_query(token_row *r,unsigned pos,const float *w,const qsa_rotation *rotation) {
    if ((pos+1)/4<=512) return;
    for (unsigned h=0;h<4;++h) { float *q=r->iq+h*128; rms(q,q,w+512,128); rotate(q,rotation); }
}

static void qsa_append_row(graph *g,attention_cache *c,token_row *r,unsigned layer,
                            unsigned j,unsigned pos,const float *w,const qsa_rotation *rotation) {
    qsa_write_cache(g,c,r,pos,w,rotation);
    if (g->running==QG_VERIFY_START && g->mtp->prefix && j+1<g->count) {
        mtp_prefix *prefix=g->mtp->prefix;
        memcpy(prefix->qsa_tail[layer/4][j],c->tail,sizeof(c->tail));
        prefix->layers|=UINT64_C(1)<<layer;
    }
}

typedef struct {
    token_row *row;
    unsigned pos;
    uint8_t *keep;
    float *scores;
    qsa_rotation rotation;
} qsa_query;

static inline unsigned qsa_visible(const qsa_query *q,unsigned t) {
    return t<=q->pos && (t/4>=(q->pos+1)/4 || q->keep[t/4]);
}

typedef struct { const attention_cache *c; const qsa_query *queries; unsigned rows; const float *w; } qsa_job;

/* Query h (0..15) reads KV head h/8. Assign complete heads to workers.
   HVX reduces the 256 channels in parallel, preserving softmax token order. */
static void qsa_head(const qsa_job *job,unsigned h) {
    const attention_cache *c=job->c;
    const qsa_query *queries=job->queries;
    const unsigned rows=job->rows,offset=(h/8)*256,total=queries[rows-1].pos+1;
    float maxima[2], denominators[2]={0};
#ifndef QG_QSA_HVX
    float decoded[256];
#endif
    for (unsigned j=0;j<rows;++j) {
        token_row *r=queries[j].row;
        float *q=r->qkv+h*512;
        if (job->w) { rms(q,q,job->w,256); rotate(q,&queries[j].rotation); }
        maxima[j]=-INFINITY;
        memset(r->core+h*256,0,256*sizeof(float));
    }
    for (unsigned t=0;t<total;) {
        unsigned active=qsa_visible(queries,t)+2*(rows==2 && qsa_visible(queries+1,t));
        if (!active) { t=(t/4+1)*4; continue; }
#ifndef QG_QSA_HVX
        qsa_decode_tile(decoded,c->kv+t*1024+offset);
#endif
        for (unsigned j=0;j<rows;++j) {
            if (!(active & (1u<<j))) continue;
            const float *q=queries[j].row->qkv+h*512;
#ifdef QG_QSA_HVX
            float sum=qx_qsa_dot(q,c->kv+t*1024+offset);
#else
            float sum=0;
            for (unsigned d=0;d<256;++d) sum+=q[d]*decoded[d];
#endif
            float *score=queries[j].scores+t*16+h;
            *score=sum*(1.0f/16);
            maxima[j]=fmaxf(maxima[j],*score);
        }
        ++t;
    }
    for (unsigned t=0;t<total;) {
        unsigned active=qsa_visible(queries,t)+2*(rows==2 && qsa_visible(queries+1,t));
        if (!active) { t=(t/4+1)*4; continue; }
#ifndef QG_QSA_HVX
        qsa_decode_tile(decoded,c->kv+t*1024+512+offset);
#endif
        for (unsigned j=0;j<rows;++j) {
            if (!(active & (1u<<j))) continue;
            float score=queries[j].scores[t*16+h];
            if (score==-INFINITY) continue;
            float probability=expf(score-maxima[j]);
            denominators[j]+=probability;
            float *out=queries[j].row->core+h*256;
#ifdef QG_QSA_HVX
            qx_qsa_add(out,c->kv+t*1024+512+offset,probability);
#else
            for (unsigned d=0;d<256;++d) out[d]+=probability*decoded[d];
#endif
        }
        ++t;
    }
    for (unsigned j=0;j<rows;++j) {
        token_row *r=queries[j].row;
        float *out=r->core+h*256,*gate=r->qkv+h*512+256;
#ifdef QG_QSA_HVX
        qx_qsa_gate(out,gate,denominators[j]);
#else
        for (unsigned d=0;d<256;++d) out[d]=out[d]/denominators[j]*qx_sigmoid(gate[d]);
#endif
    }
}

static void qsa_heads_job(void *arg,unsigned index,unsigned workers) {
    for (unsigned h=index;h<16;h+=workers) qsa_head(arg,h);
}

/* Without a context (host fixtures), the heads run on the calling thread. */
static void qsa_reduce(qx_dsp_context *ctx,const attention_cache *c,const qsa_query *queries,unsigned rows,const float *w) {
    qsa_job job={c,queries,rows,w};
#ifdef __hexagon__
    if (ctx) { qx_workers_run(ctx,qsa_heads_job,&job); return; }
#else
    (void)ctx;
#endif
    qsa_heads_job(&job,0,1);
}

#ifdef QG_QSA_BATCH
#include "compact_workers.h"
/* Each worker owns whole bitmap words, including the partial words
   at either end. All ten attention layers share these rotations. */
static void qsa_slab_angles(void *arg,unsigned index,unsigned workers) {
    graph *g=arg;
    unsigned first=g->slab->base,end=first+g->slab->count;
    for (unsigned w=first/32+index;w*32<end;w+=workers)
        for (unsigned p=w*32;p<(w+1)*32 && p<end;++p)
            if (p>=first) qsa_cache_angle(g,p);
}

typedef struct {
    token_row *rows;
    unsigned count,pos,stride;
    const float *index,*w;
    const qsa_rotation *rotation;
    float *groups;
    uint8_t *masks;
} qsa_prepare_job;
static void qsa_prepare_queries(void *arg,unsigned worker,unsigned workers) {
    const qsa_prepare_job *job=arg;
    for (unsigned i=worker;i<job->count;i+=workers) {
        token_row *r=job->rows+i;
        qsa_index_query(r,job->pos+i,job->w,job->rotation+i);
        qsa_keep_groups(r->iq,job->index,(job->pos+i+1)/4,
                        job->groups+worker*job->stride,job->masks+i*job->stride);
    }
    /* Split heads as well as rows. A one-token query still uses all workers. */
    for (unsigned i=worker;i<16*job->count;i+=workers) {
        float *q=job->rows[i/16].qkv+(i%16)*512;
        rms(q,q,job->w,256);
        rotate(q,job->rotation+i/16);
    }
}

/* Write each cache entry exactly once, in order. A later matrix fallback
   must only re-reduce the prepared queries, even after partial output. */
static void qsa_prepare_panel(qx_dsp_context *ctx,graph *g,unsigned layer,const float *w,float *scores,
                              float *groups,uint8_t *keep,unsigned stride,
                              token_row *panel,unsigned base,qx_qsa_row *rows) {
    attention_cache *c=g->attn+layer;
    /* Before a possible reduction fallback, its score allocation is free.
       Use it for one rotation per row and one independent rank buffer per
       worker. A tiny context can still use the original serial workspace. */
    size_t needed=g->count*sizeof(qsa_rotation)+QX_WORKER_MAX*stride*sizeof(*groups);
    qsa_rotation *rotations=needed<=16*g->limit*sizeof(float)?(void *)scores:NULL;
    for (unsigned i=0;i<g->count;++i) {
        token_row *r=panel+i;
        unsigned pos=base+i;
        qsa_rotation local,*rotation=rotations?rotations+i:&local;
        qsa_angles(g,rotation,pos);
        qsa_append_row(g,c,r,layer,i,pos,w,rotation);
        rows[i]=(qx_qsa_row){r->qkv,r->core,keep+i*stride,pos};
        if (!rotations) {
            qsa_prepare_job job={r,1,pos,stride,c->index,w,rotation,groups,keep+i*stride};
            qsa_prepare_queries(&job,0,1);
        }
    }
    if (rotations) {
        /* A query only visits groups complete at its own position. Later KV
           writes cannot alter any earlier complete group. */
        float *scratch=(void *)(rotations+g->count);
        qsa_prepare_job job={panel,g->count,base,stride,c->index,w,rotations,scratch,keep};
        qx_workers_run(ctx,qsa_prepare_queries,&job);
    }
}

/* The wide scratch is no longer live between the last query projection
   and the attention output projection. Save one mask per query there.
   A declined wide reduction retries each panel without appending again. */
static int qsa_panels(qx_dsp_context *ctx,graph *g,unsigned layer,const float *w,float *scores,
                      float *groups,unsigned stride,qx_qsa_row *rows,uint8_t *masks,unsigned panels) {
    attention_cache *c=g->attn+layer;
    for (unsigned i=0;i<panels;++i) {
        unsigned first=i*g->count;
        qsa_prepare_panel(ctx,g,layer,w,scores,groups,masks+first*stride,stride,
                          slab_group_rows(g,i),g->pos+first,rows+first);
    }
    if (panels>1) {
        int rc=qx_dsp_qsa_prefill(ctx,c->kv,rows,panels*g->count);
        if (rc) return rc<0 ? -2 : 0;
    }
    for (unsigned i=0;i<panels;++i) {
        unsigned first=i*g->count;
        int rc=qx_dsp_qsa_prefill(ctx,c->kv,rows+first,g->count);
        if (rc<0) return -2;
        if (rc) continue;
        token_row *panel=slab_group_rows(g,i);
        for (unsigned j=0;j<g->count;++j) {
            qsa_query query={.row=panel+j,.pos=rows[first+j].pos,.keep=masks+(first+j)*stride,.scores=scores};
            qsa_reduce(ctx,c,&query,1,NULL);
        }
    }
    return 0;
}
#endif

static int qsa(qx_dsp_context *ctx,graph *g,unsigned layer,const float *w) {
    if (prepare_cache(g,layer)) return -2;
    attention_cache *c=g->attn+layer;
    /* One score for each query head and position, so that the heads run in parallel. */
    size_t score_bytes=16*(size_t)g->limit*sizeof(float);
    unsigned group_count=(g->limit+3)/4;
    float *scores=graph_malloc(g,score_bytes);
    float *groups=graph_malloc(g,group_count*sizeof(*groups));
    uint8_t *keep=graph_malloc(g,group_count);
    if (!c->kv || !c->index || !scores || !groups || !keep) { free(scores); free(groups); free(keep); return -2; }
#ifdef QG_QSA_BATCH
    /* Ordinary, verified and replay rows must take the same numerical path.
       Append in token order to save the compression tail for every prefix. */
    int target=g->running==QG_DECODE_START || g->running==QG_VERIFY_START || g->running==QG_REPLAY_START;
    if (ctx && layer<40 && g->count && g->count<=QG_CHUNK &&
        (target || (g->running==QG_SLAB_START && g->count>=4))) {
        prefill_slab *slab=target?NULL:g->slab;
        if (slab && layer==3 && g->pos==slab->base && g->rotations)
            qx_workers_run(ctx,qsa_slab_angles,g);
        unsigned panels=slab && slab->phase==SLAB_PREFIX && !slab->panel ? slab->group_panels : 1;
        unsigned count=panels*g->count;
        if (panels>1 && slab->wide && slab->wide_bytes>=count*(sizeof(qx_qsa_row)+group_count)) {
            qx_qsa_row *rows=(void *)slab->wide;
            uint8_t *masks=(void *)(rows+count);
            record_peak(g,score_bytes+group_count*(sizeof(*groups)+1));
            int rc=qsa_panels(ctx,g,layer,w,scores,groups,group_count,rows,masks,panels);
            if (!rc) slab->group_done=1;
            free(scores); free(groups); free(keep);
            return rc;
        }
        uint8_t *masks=malloc(group_count*g->count);
        if (masks) {
            qx_qsa_row rows[QG_CHUNK];
            record_peak(g,score_bytes+group_count*(sizeof(*groups)+1+g->count));
            int rc=qsa_panels(ctx,g,layer,w,scores,groups,group_count,rows,masks,1);
            free(masks); free(scores); free(groups); free(keep);
            return rc;
        }
    }
#endif
    size_t extra_bytes=score_bytes+group_count;
    float *extra=NULL;
    if (g->running==QG_SLAB_START && g->count>1) {
        /* An optional allocation must preserve MTP replay state. */
        extra=malloc(extra_bytes);
    }
    record_peak(g,score_bytes+group_count*(sizeof(*groups)+sizeof(*keep))+(extra ? extra_bytes : 0));
    unsigned start=layer==40 ? g->indexed[40] : g->pos;
    for (unsigned j=0;j<g->count;) {
        unsigned rows=extra && j+1<g->count ? 2 : 1;
        qsa_query queries[2]={{.row=g->rows+j,.pos=start+j,.keep=keep,.scores=scores}};
        if (rows==2) queries[1]=(qsa_query){.row=g->rows+j+1,.pos=start+j+1,
                                            .keep=(uint8_t *)extra+score_bytes,.scores=extra};
        for (unsigned i=0;i<rows;++i) {
            qsa_query *query=queries+i;
            qsa_angles(g,&query->rotation,query->pos);
            qsa_append_row(g,c,query->row,layer,j+i,query->pos,w,&query->rotation);
            qsa_index_query(query->row,query->pos,w,&query->rotation);
            qsa_keep_groups(query->row->iq,c->index,(query->pos+1)/4,groups,query->keep);
        }
        qsa_reduce(ctx,c,queries,rows,w);
        j+=rows;
    }
    free(extra); free(scores); free(groups); free(keep);
    return 0;
}

static void ple_rows(graph *g,uint32_t *ids) {
    uint32_t prev=g->previous[0], older=g->previous[1];
    for (unsigned j=0; j<g->count; ++j) {
        uint32_t token=g->rows[j].token;
        qg_ple_keys(token,prev,older,ids+j*16);
        older=token==QG_EOS ? QG_EOS : prev; prev=token;
    }
}
static int ple(graph *g,const float *w) {
    if (!g->ple_history && !(g->ple_history=calloc(9,sizeof(*g->ple_history)))) return -2;
    record_peak(g,0);
    const float *conv=w+3*QG_X;
    slab_row *page=active_residuals(g);
    for (unsigned j=0; j<g->count; ++j) {
        token_row *r=g->rows+j; unsigned p=(g->pos+j)%9;
        /* A later proposal can overwrite an earlier, accepted PLE key.
           Keep that key until the verified prefix length is known. */
        if (j>=9 && g->running==QG_VERIFY_START && g->mtp->prefix)
            qx_copy_bytes(g->mtp->prefix->overwritten_ple[j-9],g->ple_history[p],sizeof(*g->ple_history));
        float *hyper=page?page[j].hyper:r->hyper;
        for (unsigned h=0; h<4; ++h) {
            unsigned start=h*QG_H;
            float *key=r->up+start,*query=r->norm+start;
            rms(key,key,w+start,QG_H); rms(hyper+start,query,w+QG_X+start,QG_H);
            float score=dot(key,query,QG_H)/sqrtf(QG_H);
            float gate=qx_sigmoid(score==0 ? 0 : copysignf(sqrtf(fmaxf(fabsf(score),1e-6f)),score));
            row_scale(query,r->value,gate,QG_H);
            rms(query,key,w+2*QG_X+start,QG_H);
#if defined(__HVX__) && __HEXAGON_ARCH__ >= 81
            float *oldest=g->ple_history[p]+start;
            const float *h1=g->ple_history[(p+3)%9]+start,*h2=g->ple_history[(p+6)%9]+start;
            for (unsigned i=0;i<QG_H;i+=32) {
                HVX_Vector current=qx_hvx_load(key+i);
                HVX_Vector cv=conv4_channels(conv+4*(start+i),qx_hvx_load(oldest+i),
                                             qx_hvx_load(h1+i),qx_hvx_load(h2+i),current);
                HVX_Vector delta=Q6_Vsf_vadd_VsfVsf(qx_hvx_load(query+i),qx_silu_hvx(cv));
                float *out=hyper+start+i;
                qx_hvx_store(out,Q6_Vsf_vadd_VsfVsf(qx_hvx_load(out),delta));
                qx_hvx_store(oldest+i,current);
            }
#else
            for (unsigned i=0; i<QG_H; ++i) {
                unsigned at=start+i;
                float cv=conv[at*4]*g->ple_history[p][at]+conv[at*4+1]*g->ple_history[(p+3)%9][at]+
                         conv[at*4+2]*g->ple_history[(p+6)%9][at]+conv[at*4+3]*key[i];
                hyper[at]+=query[i]+qx_silu(cv); g->ple_history[p][at]=key[i];
            }
#endif
        }
    }
    return 0;
}

#if !(defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ >= 81)
static inline float router_bf16_at(const uint16_t *w,unsigned i) {
    uint32_t bits=(uint32_t)w[i]<<16;
    float value;
    memcpy(&value,&bits,4);
    return value;
}

static float route_dot(const float *row,const void *weights,unsigned expert,int bf16) {
    if (!bf16) return dot(row,(const float *)weights+expert*QG_H,QG_H);
    const uint16_t *w=(const uint16_t *)weights+expert*QG_H;
    float sum=0;
    for (unsigned i=0;i<QG_H;++i) {
        sum+=row[i]*router_bf16_at(w,i);
    }
    return sum;
}
#endif
#if defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ >= 81
#include "float_dot.h"
/* A lookahead needs only the routed scores. Each worker owns complete
   dots, retaining the v81 reduction order and all ties at the cutoff. */
static void route_scores(qx_dsp_context *ctx,float *scores,const float *x,const void *w,int bf16) {
    float row[QG_H] __attribute__((aligned(128)));
    memcpy(row,x,sizeof(row));
    qx_float_batch job={w,row,scores,bf16?30:0,1,QG_EXPERTS,QG_H,QG_EXPERTS};
    if (ctx) qx_workers_run(ctx,qx_float_batch_run,&job);
    else qx_float_batch_run(&job,0,1);
}
#endif

static void rank_routes(token_row *r,const float *scores) {
    for (unsigned k=0;k<QG_TOP;++k) r->route[k]=-INFINITY;
    for (unsigned e=0;e<QG_EXPERTS;++e) {
        float score=scores[e];
        if (score<=r->route[QG_TOP-1]) continue;
        for (unsigned k=0;k<QG_TOP;++k) if (score>r->route[k]) {
            for (unsigned t=QG_TOP-1;t>k;--t) { r->route[t]=r->route[t-1]; r->experts[t]=r->experts[t-1]; }
            r->route[k]=score; r->experts[k]=e; break;
        }
    }
}

static void select_experts(token_row *r,const float *scores,uint32_t *ids) {
    rank_routes(r,scores);
    float max=r->route[0],sum=0;
    for (unsigned k=0;k<QG_TOP;++k) {
        sum+=(r->route[k]=expf(r->route[k]-max));
        if (ids) ids[k]=r->experts[k];
    }
    for (unsigned k=0;k<QG_TOP;++k) r->route[k]/=sum;
    r->shared=qx_sigmoid(scores[QG_EXPERTS]);
}

#if defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ >= 81
typedef struct {
    graph *g;
    const uint8_t *raw;
    uint8_t *weight;
    unsigned rows;
    float max_norm2[QX_WORKER_MAX],bound;
} router_block;

/* Cache the BF16 rows for exact rescoring. Accumulate their squared
   norms while loading them, so the screening bound follows the model. */
static void copy_router(void *arg,unsigned index,unsigned workers) {
    router_block *j=arg;
    float peak=0;
    for (unsigned e=index;e<=QG_EXPERTS;e+=workers) {
        size_t off=e*(2*QG_H);
        const HVX_UVector *src=(const void *)(j->raw+off);
        HVX_Vector *dst=(void *)(j->weight+off);
        HVX_Vector total=Q6_V_vzero();
        for (unsigned i=0;i<QG_H/64;++i) {
            HVX_Vector v=src[i];
            dst[i]=v;
            HVX_VectorPair p=Q6_W_vshuff_VVR(v,Q6_V_vzero(),-2);
            total=Q6_Vsf_vadd_VsfVsf(total,Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p),Q6_V_lo_W(p)));
            total=Q6_Vsf_vadd_VsfVsf(total,Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p),Q6_V_hi_W(p)));
        }
        float norm=hyper_total(total);
        if (!(norm<=0x1p24f)) peak=INFINITY;
        if (peak<norm) peak=norm;
    }
    j->max_norm2[index]=peak;
}

static void refine_router(void *arg,unsigned index,unsigned workers) {
    router_block *j=arg;
    float *input=(void *)(j->weight+QG_ROUTER_VALUES*2+index*QG_H*sizeof(float));
    for (unsigned row=index;row<j->rows;row+=workers) {
        token_row *r=slab_group_rows(j->g,row/QG_CHUNK)+row%QG_CHUNK;
        qx_copy_bytes(input,r->mixed,QG_H*sizeof(float));
        float norm=sqrtf(hyper_squares(input,QG_H));
        /* Allow 1/512 of ||x||*max||w|| per score for FP16 operands,
           FP32 accumulation and FP16 output. Double it for a pair.
           1.5/256 covers sqrt(2048)*2^-14 twice if subnormals flush.
           At large magnitudes bypass the screen to avoid FP16 overflow. */
        float gap=(norm+1.5f)*j->bound+0x1p-13f;
        float scores[QG_EXPERTS+1] __attribute__((aligned(128)));
        qx_copy_bytes(scores,r->core,QG_EXPERTS*sizeof(float));
        rank_routes(r,scores);
        float limit=norm<4096 && gap<128?r->route[QG_TOP-1]-gap:-INFINITY;
        for (unsigned e=0;e<QG_EXPERTS;++e) {
            if (scores[e]<limit) { scores[e]=-INFINITY; continue; }
            qx_float_dots(30,1,QG_H,j->weight+2*e*QG_H,input,1,scores+e,1);
        }
        qx_float_dots(30,1,QG_H,j->weight+2*QG_EXPERTS*QG_H,input,1,scores+QG_EXPERTS,1);
        select_experts(r,scores,NULL);
        if (!active_residuals(j->g)) memset(r->result,0,sizeof(r->result));
    }
}

/* The attention cores are dead after the output projection. Use them
   for approximate logits only. The final ranking, ties, softmax and
   shared gate use the same FP32 dots as the single-panel path. */
static int route_group(qx_dsp_context *ctx,graph *g,const uint8_t *w) {
    prefill_slab *s=g->slab;
    if (!s || s->phase!=SLAB_ROUTING || s->panel || g->pc!=s->route_pc || !ctx) return 0;
    unsigned count=s->group_panels*QG_CHUNK;
    const float *input[QX_GRAPH_MAX_ROWS];
    float *output[QX_GRAPH_MAX_ROWS];
    for (unsigned p=0;p<s->group_panels;++p) {
        token_row *r=slab_group_rows(g,p);
        for (unsigned i=0;i<QG_CHUNK;++i) {
            input[p*QG_CHUNK+i]=r[i].mixed;
            output[p*QG_CHUNK+i]=r[i].core;
        }
    }
    if (qx_dsp_tiled_rows(ctx,30,count,QG_EXPERTS,QG_H,input,w,output,0)!=1) return 0;
    size_t bytes=QX_GDN_HMX_WORKSPACE+2*QG_ROUTER_VALUES+QX_WORKER_MAX*QG_H*sizeof(float);
    if (ctx->vtcm_bytes<bytes) return 0;
    router_block j={.g=g,.raw=w,.weight=ctx->vtcm+QX_GDN_HMX_WORKSPACE,.rows=count};
    qx_workers_run(ctx,copy_router,&j);
    float peak=0;
    for (unsigned h=0;h<QX_WORKER_MAX;++h) peak=fmaxf(peak,j.max_norm2[h]);
    j.bound=(sqrtf(peak)+1.5f)*(1.0f/256);
    qx_workers_run(ctx,refine_router,&j);
    return 1;
}
#endif

static __attribute__((noinline)) void route(qx_dsp_context *ctx,graph *g,const void *w,int bf16,uint32_t *ids) {
    if (g->batch) {
        g->batch->indexed=g->batch->prepared=g->batch->shared_ready=0;
#ifdef __hexagon__
        g->batch->gate_state=0;
#endif
    }
#if defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ >= 81
    if (bf16 && !ids && g->count==QG_CHUNK && route_group(ctx,g,w)) {
        g->slab->group_done=1;
        return;
    }
    float input[QX_INT_MAX_ROWS][QG_H] __attribute__((aligned(128)));
    float tile[QX_INT_MAX_ROWS][QG_EXPERTS+1];
#else
    (void)ctx;
#endif
    for (unsigned j=0; j<g->count; ++j) {
        token_row *r=g->rows+j;
#if defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ >= 81
        unsigned at=j%QX_INT_MAX_ROWS;
        if (!at) {
            unsigned m=g->count-j<QX_INT_MAX_ROWS?g->count-j:QX_INT_MAX_ROWS;
            for (unsigned i=0;i<m;++i) memcpy(input[i],g->rows[j+i].mixed,sizeof(input[i]));
            qx_float_batch job={w,input[0],tile[0],bf16?30:0,m,QG_EXPERTS+1,QG_H,QG_EXPERTS+1};
            if (ctx) qx_workers_run(ctx,qx_float_batch_run,&job);
            else qx_float_batch_run(&job,0,1);
        }
        const float *scores=tile[at];
#else
        float scores[QG_EXPERTS+1];
        for (unsigned e=0;e<=QG_EXPERTS;++e) scores[e]=route_dot(r->mixed,w,e,bf16);
#endif
        select_experts(r,scores,ids?ids+j*QG_TOP:NULL);
        /* Direct slab routing initializes the permanent accumulator at save. */
        if (!active_residuals(g)) memset(r->result,0,sizeof(r->result));
    }
}
#ifdef __hexagon__
/* Verification repeatedly selects subsets of the same router inputs.
   Prepare each token once per layer, independently of expert order. */
typedef struct {
    routed_batch *batch;
    unsigned count;
    int failed[QG_MTP_RESIDENT_ROWS];
} gate_job;
static void prepare_gate_rows(void *arg,unsigned index,unsigned workers) {
    gate_job *job=arg;
    routed_batch *b=job->batch;
    const uint16_t *in=job->count==1?b->input:b->converted;
    for (unsigned j=index;j<job->count;j+=workers)
        job->failed[j]=qx_int_quantize(in+j*QG_H,QG_H,b->gate_rows+j);
}
static const qx_int_row *prepared_gate(qx_dsp_context *ctx,routed_batch *b,unsigned count,
                                       const unsigned *picked,unsigned m) {
    if (!b->gate_rows || b->gate_state<0) return NULL;
    if (!b->gate_state) {
        gate_job job={.batch=b,.count=count};
        if (count>1) qx_workers_run(ctx,prepare_gate_rows,&job);
        else prepare_gate_rows(&job,0,1);
        for (unsigned j=0;j<count;++j) if (job.failed[j]) {
            b->gate_state=-1;
            return NULL;
        }
        b->gate_state=1;
    }
    if (picked[m-1]-picked[0]+1==m) return b->gate_rows+picked[0];

    /* A Q2_K panel uses natural word order, per-block scales and half
       sums. Leave the other representations and quantizer scratch alone. */
    qx_int_row *out=b->gate_rows+QG_MTP_RESIDENT_ROWS;
    for (unsigned j=0;j<m;++j) {
        const qx_int_row *in=b->gate_rows+picked[j];
        qx_copy_bytes(out[j].q,in->q,QG_H);
        qx_copy_bytes(out[j].uhalf,in->uhalf,QG_H/32*sizeof(*in->uhalf));
        memcpy(out[j].scale,in->scale,QG_H/256*sizeof(float));
    }
    return out;
}
#endif

static uint16_t *prepare_expert_inputs(graph *g) {
    routed_batch *b=g->batch;
    uint16_t *rows=g->count==1?b->input:b->converted;
    if (!b->prepared) {
        for (unsigned j=0;j<g->count;++j) qx_half_rows(g->rows[j].mixed,QG_H,rows+j*QG_H);
        b->prepared=1;
    }
    return rows;
}

/* With a nonzero source, the record is extended: length bytes at that DSP address, and w is unused. */
static int expert(qx_dsp_context *ctx,graph *g,unsigned id,const uint8_t *w,const uint32_t *types,
                  uint64_t source,uint32_t length) {
    unsigned picked[QG_CHUNK], m=0;
    float scales[QG_CHUNK];
    for (unsigned j=0; j<g->count; ++j) {
        token_row *r=g->rows+j;
        if (id==256) { picked[m]=j; scales[m++]=r->shared; }
        else for (unsigned k=0; k<QG_TOP; ++k) if (r->experts[k]==id) { picked[m]=j; scales[m++]=r->route[k]; break; }
    }
    if (!m) return -1;
    routed_batch *b=g->batch;
    int resident=b && g->count<=QG_MTP_RESIDENT_ROWS &&
        (g->running==QG_DECODE_START || g->running==QG_VERIFY_START || g->running==QG_REPLAY_START);
    uint16_t *a;float *y;
    if (resident) {
        uint16_t *rows=prepare_expert_inputs(g);
        y=g->count==1?b->single:b->output;
        /* The picks are strictly increasing. Single-row and contiguous
           runs (including the shared expert) need no gather or copy. */
        if (picked[m-1]-picked[0]+1==m) a=rows+picked[0]*QG_H;
        else {
            a=b->gathered;
            for (unsigned j=0;j<m;++j) memcpy(a+j*QG_H,rows+picked[j]*QG_H,2*QG_H);
        }
    } else {
        a=graph_malloc(g,2*m*QG_H);y=graph_malloc(g,4*m*QG_H);
        if (!a || !y) { free(a);free(y);return -2; }
        for (unsigned j=0;j<m;++j) qx_half_rows(g->rows[picked[j]].mixed,QG_H,a+j*QG_H);
    }
#ifdef __hexagon__
    if (resident && types[0]==QX_TYPE_Q2_K_TILED && types[1]==types[0]) {
        uint64_t start=qx_dsp_ticks();
        ctx->expert_gate_rows=prepared_gate(ctx,b,g->count,picked,m);
        qx_dsp_count_total(ctx,QX_KERNEL_EXPERT,start);
    }
#endif
    int rc=source ? qx_dsp_extended_expert(ctx,m,a,source,length,types,y) : qx_dsp_compact_expert(ctx,m,a,w,types,y);
#ifdef __hexagon__
    ctx->expert_gate_rows=NULL;
#endif
    unsigned workspace=qx_dsp_workspace_bytes(ctx);
    if (workspace>g->peak_vtcm) g->peak_vtcm=workspace;
    if (!rc) {
        record_peak(g,(resident?0:m*6u*QG_H)+qx_dsp_expert_heap_bytes(ctx));
        for (unsigned j=0;j<m;++j)
            hyper_inject(g->rows[picked[j]].result,scales[j],y+j*QG_H,QG_H);
    }
    if (!resident) { free(a);free(y); }
    return rc;
}


static void advance_previous(uint32_t previous[2],uint32_t token) {
    previous[1]=token==QG_EOS?QG_EOS:previous[0];
    previous[0]=token;
}

#include "mtp_dsp.inc"
/* A run stays inside one immutable mapped bank. Only complete adjacent
   windows with consecutive token IDs can share a job. A missing mapping,
   masked band, upload, short tail or incompatible plan ends the run. */
static unsigned head_run(const graph *g,unsigned pc,unsigned limit,uint32_t mask) {
    if (!g->plan || pc>=g->plan_count) return 1;
    unsigned n=0,first=g->plan[pc].p.start;
    const compact_bank *previous=NULL;
    while (n<limit && n<QX_DSP_Q5_WINDOWS && pc+n<g->plan_count) {
        const qg_instruction *ins=g->plan+pc+n;
        const qg_request *p=&ins->p;
        if (ins->op!=QG_COMPACT_MATRIX || p->flag!=2 || p->id>=QG_FIXED_SLOTS ||
            p->src!=MIXED || p->cols!=QG_H || p->rows!=QG_HEAD_ROWS ||
            p->start!=first+n*QG_HEAD_ROWS || !qg_df_head_selected(mask,p->start)) break;
        const compact_bank *b=g->bank+p->id;
        if (!b->window || !b->data || b->spec.kind!=QG_BANK_HEAD || b->spec.key!=p->layer ||
            b->spec.type[0]!=13 || b->spec.cols!=QG_H || b->spec.rows!=QG_HEAD_ROWS ||
            b->head.first_row!=p->start || b->head.rows!=QG_HEAD_ROWS ||
            !b->bytes || b->bytes!=qx_q5_head_bytes(&b->head) ||
            (previous && (b->window!=previous->window || b->data!=previous->data+previous->bytes))) break;
        previous=b;
        ++n;
    }
    return n?n:1;
}

#include "dflash_dsp.inc"

#ifdef QX_PREFILL_PROFILE
_Static_assert(sizeof(qg_prefill_capture)==1544288 && sizeof(qg_prefill_capture)<=QX_HMX_SLOT_BYTES,
               "Prefill capture must fit the QPC1 layout and RPC slot");

static int prefill_capture(graph *g,const qg_request *p,size_t bytes,void *output,size_t no) {
    if (g->active || bytes || p->src || p->dst || p->start || p->rows || p->cols || p->id || p->flag) return -1;
    if (no) {
        if (p->layer || no!=sizeof(*g->capture) || !g->capture || !g->capture->magic) return -1;
        memcpy(output,g->capture,no);
        free(g->capture);
        g->capture=NULL;
        return 0;
    }
    if (g->pos || g->capture || p->layer>g->last) return -1;
    g->capture=calloc(1,sizeof(*g->capture));
    if (!g->capture) return -2;
    g->capture->layer=p->layer;
    g->capture->rows=QG_PREFILL_CAPTURE_ROWS;
    g->capture->vocab=QG_VOCAB;
    record_peak(g,0);
    return 0;
}
#endif

static int command_impl(qx_dsp_context *ctx,void **state,uint32_t op,const void *input,size_t ni,void *output,size_t no,qsa_input *shared_input) {
    if (!state || !input || ni<sizeof(qg_request) || (no && !output)) return -1;
    qg_request p; memcpy(&p,input,sizeof(p));
    if (op==QG_ROUTER && (p.dst>QG_ROUTER_BF16 || p.src || p.start || p.rows || p.cols || p.id || p.flag>1)) return -1;
    const uint8_t *data=(const uint8_t *)input+sizeof(p);
    size_t bytes=ni-sizeof(p);
    const float *w=(const float *)data;
    graph *g=*state;
    if (op==QG_INIT) {
        if (g || bytes || no || p.flag!=1 || p.rows!=QG_CONTEXT || p.layer || p.id!=39) return -1;
        g=calloc(1,sizeof(*g)); if (!g) return -2;
        g->limit=p.rows; g->first=p.layer; g->last=p.id; g->previous[0]=g->previous[1]=QG_EOS;
        /* Claim graph memory before optional resident banks compete for the PD heap. */
        int rc=prepare_rows(g,QG_CHUNK);
        for (unsigned layer=g->first;!rc && layer<=g->last;++layer) rc=prepare_cache(g,layer);
        if (rc) { qx_dsp_graph_close(g); return rc; }
        record_peak(g,0);
        *state=g;
        return 0;
    }
    if (!g) return -1;
#ifdef QX_PREFILL_PROFILE
    if (op==QG_PREFILL_CAPTURE) return prefill_capture(g,&p,bytes,output,no);
#endif
    if (op==QG_MEMORY) {
        if (!bytes && no==sizeof(g->peak_vtcm)) {
            memcpy(output,&g->peak_vtcm,no); return 0;
        }
        if (bytes || no!=2*sizeof(uint64_t)) return -1;
        record_peak(g,0);
        uint64_t memory[]={retained(g),g->peak}; memcpy(output,memory,sizeof(memory)); return 0;
    }
    if (op>=QG_DF_WINDOW && op<=QG_DF_DRAFT)
        return df_command(ctx,g,op,p,data,bytes,output,no);
    if (g->df && op>=QG_MTP_ENABLE && op<QG_VERIFY_MARK) return -1;
    if ((op>=QG_MTP_ENABLE && op<=QG_VERIFY_REWIND) || op==QG_VERIFY_PREFIX_COMMIT)
        return mtp_command(ctx,g,op,&p,data,bytes,no);
    if (op==QG_FIXED_WINDOW) return no==sizeof(uint32_t)?fixed_window(ctx,g,p,data,bytes,output):-1;
    if (op==QG_BEGIN) return no ? -1 : begin(g,&p,data,bytes);
    if (!g->active && op!=QG_COMPACT_DROP && op!=QG_COMPACT_UPLOAD) return -1;
    if (op==QG_DRAFT_HEAD_BATCH) return draft_head_batch(ctx,g,&p,data,bytes,no);
    if (op==QG_COMPACT_UPLOAD) {
        if (no!=sizeof(uint32_t) || p.flag>1) return -1;
        if (p.flag) return staged_upload(ctx,g,p.id,data,bytes,output);
        return upload(g,p.id,data,bytes,output);
    }
    if (op==QG_COMPACT_DROP && p.id==QG_BANKS) {
        if (p.flag>=2+QG_COPY_GROUPS || no!=2*sizeof(uint32_t) || bytes) return -1;
        unsigned routed=p.flag==1 || p.flag==2+QG_COPY_ROUTED;
        unsigned first=routed?QG_FIXED_SLOTS:0,end=routed?QG_BANKS:QG_FIXED_SLOTS;
        for (unsigned i=first;i<end;++i) {
            compact_bank *b=&g->bank[i];
            if (!b->data || b->window || (p.flag>=2 && qg_copy_group(&b->spec)!=p.flag-2)) continue;
            if (p.id==QG_BANKS || b->used<g->bank[p.id].used) p.id=i;
        }
        if (p.id==QG_BANKS) return -2;
        uint32_t dropped[]={p.id,g->bank[p.id].spec.key};
        memcpy(output,dropped,sizeof(dropped)); p.start=dropped[1]; no=0;
    }
    if (op==QG_COMPACT_MATRIX || op==QG_COMPACT_EXPERT || op==QG_COMPACT_PARAM || op==QG_COMPACT_DROP) {
        if (bytes || p.id>=QG_BANKS || !g->bank[p.id].data) return -1;
        compact_bank *b=&g->bank[p.id];
        if (op==QG_COMPACT_DROP) {
            if (no || b->window || p.start!=b->spec.key) return -1;
            unsigned released=b->bytes;
            unsigned group=qg_copy_group(&b->spec);
            release_bank(b);
            g->copy_bytes[group]-=released;
            g->bank_bytes[p.id>=QG_FIXED_SLOTS]-=released;
            return 0;
        }
        b->used=++g->bank_clock;
        if (op==QG_COMPACT_MATRIX) {
            if (no || b->spec.kind!=(p.flag?QG_BANK_HEAD:QG_BANK_MATRIX) || b->spec.key!=p.layer || b->spec.rows!=p.rows ||
                b->spec.cols!=p.cols || (p.flag && (p.src!=MIXED || p.cols!=QG_H ||
                p.start>QG_VOCAB || p.rows>QG_VOCAB-p.start))) return -1;
            if (b->head.version && (!p.flag || p.start!=b->head.first_row)) return -1;
            if (b->head.version && g->batch && g->plan && p.flag==2 &&
                (g->running==QG_DECODE_START || (g->running==QG_VERIFY_START && g->mtp)) &&
                g->pc<g->plan_count && p.id==g->plan[g->pc].p.id && p.start==g->plan[g->pc].p.start) {
                unsigned m=g->running==QG_DECODE_START?1:g->count;
                if (g->df && g->running==QG_VERIFY_START && g->mtp->head_rows) m=g->mtp->head_rows;
                if (!m || m>QG_MTP_RESIDENT_ROWS) return -1;
                unsigned limit=sizeof(g->batch->logits)/sizeof(float)/(m*QG_HEAD_ROWS);
                unsigned run=head_run(g,g->pc,limit,0);
                if (run>1) {
                    p.rows*=run;
                    qx_q5_head_window span={QX_DSP_Q5_RUN,p.start,p.rows};
                    int rc=matrix(ctx,g,&p,b->data,b->bytes*run,13,&span,0,NULL);
                    if (!rc) {
                        /* The interpreter advances past the last entry.
                           Count the whole run even on early rejection. */
                        g->pc+=run-1;
                        g->batch->head_next_pc=g->pc+1;
                    }
                    return rc;
                }
            }
            return matrix(ctx,g,&p,b->data,b->bytes,b->spec.type[0],b->head.version?&b->head:NULL,b->dense_version,shared_input);
        }
        if (op==QG_COMPACT_EXPERT) {
            if (b->spec.kind!=QG_BANK_EXPERT || no || p.layer<g->first || (p.layer>g->last && !(p.layer==40 && g->mtp && g->mtp->drafting==4)) ||
                p.src>QG_EXPERTS || b->spec.key!=qg_expert_key(p.layer,p.src)) return -1;
            return expert(ctx,g,p.src,b->data,b->spec.type,0,0);
        }
        if (b->spec.kind!=QG_BANK_PARAM || b->spec.key!=p.start || b->spec.type[0]!=p.src) return -1;
        op=p.src; bytes=b->bytes; w=(const float *)b->data;
        if (op==QG_ROUTER) p.dst=qg_router_bf16(&b->spec)?QG_ROUTER_BF16:QG_ROUTER_FP32;
    }
    switch (op) {
    case QG_MTP_NORM:
        if (!g->mtp || g->mtp->drafting!=1 || bytes!=(QG_H+QG_X)*4 || no || g->count!=1) return -1;
        rms(g->rows[0].mixed,g->rows[0].mixed,w,QG_H);
        rms(g->rows[0].hyper,g->rows[0].norm,w+QG_H,QG_X);
        for (unsigned c=0;c<4;++c) {
            memcpy(g->rows[c].qkv,g->rows[0].mixed,QG_H*4);
            memcpy(g->rows[c].qkv+QG_H,g->rows[0].norm+c*QG_H,QG_H*4);
        }
        g->count=4;g->mtp->drafting=2;return 0;
    case QG_HC_NORM: case QG_HC_DOWN: case QG_HC_MIX: case QG_INJECT: {
        if (no || bytes!=(op==QG_HC_NORM ? QG_X*4 : 0)) return -1;
        QX_PROFILE_START(ctx,start);
        hyper_job job={g->rows,g->count,op,w,active_residuals(g)};
        /* The plan still visits every tap at the original absolute position. */
        if (op!=QG_HC_MIX || !g->slab || !g->slab->mix_done) {
            unsigned tasks=g->count;
            if (op==QG_HC_MIX && tasks<QX_WORKER_MAX) tasks*=QX_WORKER_MAX;
            graph_rows_run(ctx,tasks,hyper_rows,&job);
        }
        QX_PROFILE_END(ctx,start,QX_DSP_HYPER);
        if (op==QG_HC_MIX && p.flag) return df_capture(g,p.layer,p.flag-1);
        return 0;
    }
    case QG_GDN: case QG_QSA:
        if (op==QG_QSA && p.layer==40) return mtp_draft_attention(ctx,g,&p,w,bytes,no);
        if (no || p.layer<g->first || p.layer>g->last || g->indexed[p.layer]!=g->pos ||
            (op==QG_QSA && p.flag) || (op==QG_QSA)!=(p.layer%4==3) || bytes!=(op==QG_QSA ? 768u : (8192*4+32+32+128))*4u) return -1;
#ifdef QG_WIDE_PREFILL
        if (op==QG_GDN && g->running==QG_SLAB_START && g->slab->phase==SLAB_PREFIX) {
            int rc=gdn_group(ctx,g,p.layer,w);
            if (!rc) g->indexed[p.layer]+=g->slab->group_panels*QG_CHUNK;
            return rc;
        }
#endif
        {
            int rc=op==QG_QSA ? qsa(ctx,g,p.layer,w) : gdn(ctx,g,p.layer,w);
            unsigned panels=op==QG_QSA && g->running==QG_SLAB_START && g->slab->group_done
                            ? g->slab->group_panels : 1;
            if (!rc) g->indexed[p.layer]+=g->count*panels;
            return rc;
        }
    case QG_PLE_ROWS:
        if (bytes || no!=g->count*16*4) return -1;
        ple_rows(g,output); return 0;
    case QG_PLE_EMBED: {
        uint32_t ids[QG_CHUNK*16];
        if (no || p.flag!=1 || bytes!=g->count*16*136) return -1;
        ple_rows(g,ids);
        for (unsigned j=0;j<g->count;++j) {
            if (qx_dsp_decode_f32(8,data+j*16*136,QG_H,g->rows[j].mixed)) return -1;
            for (unsigned h=0;h<16;++h) remember_ple(g,ids[j*16+h],data+(j*16+h)*136);
        }
        return 0;
    }
    case QG_PLE:
        if (no || bytes!=(3+4)*QG_X*4) return -1;
        return ple(g,w);
    case QG_ROUTER: {
        int bf16=p.dst==QG_ROUTER_BF16;
        if (bytes!=QG_ROUTER_VALUES*(bf16?2:4) || no!=(g->slab?0:QG_TOP*g->count*4)) return -1;
        if (g->slab && (g->slab->stage!=SLAB_PANEL_ACTIVE || p.layer!=g->slab->layer)) return -1;
        route(ctx,g,w,bf16,no?output:NULL);
        if (g->slab) g->slab->stage=SLAB_ROUTED;
        return 0;
    }
    case QG_ARGMAX:
        if (g->mtp && g->mtp->verifying) {
            if (bytes || no!=4*g->count || g->count>QG_MTP_RESIDENT_ROWS || g->logit_rows!=QG_VOCAB) return -1;
            memcpy(output,g->mtp->picks,no);return 0;
        }
        if (bytes || no!=sizeof(uint32_t) || g->logit_rows!=QG_VOCAB) return -1;
        memcpy(output,&g->next_token,no); return 0;
    case QG_END:
        if (bytes || no) return -1;
        for (unsigned layer=g->first; layer<=g->last; ++layer) if (g->indexed[layer]!=g->pos+g->count) return -1;
        if (g->mtp) for (unsigned j=0;j<g->count;++j)
            if (mtp_save_anchor(g,g->pos+j,g->rows[j].hyper)) return -2;
        for (unsigned j=0; j<g->count; ++j) advance_previous(g->previous,g->rows[j].token);
        g->pos+=g->count; g->active=0; return 0;
    default: return -1;
    }
}

#include "slab_dsp.inc"
#include "resident_dsp.inc"
