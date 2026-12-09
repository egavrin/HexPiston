#include "graph_wire.h"
#include "qx_model.h"
#include "qx_dsp.h"
#include "bank_dsp.h"
#include "activation.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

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

/* These dimensions use stored GGUF order. GDN value head h shares Q/K head h % 16. */
typedef struct {
    float hyper[QG_X], norm[QG_X], down[260], up[QG_X], mixed[QG_H];
    float qkv[12288], ba[64], key[512], value[2048], iq[512], ik[128], core[4096], result[QG_H];
    uint32_t token, experts[QG_TOP];
    float route[QG_TOP], shared;
#ifndef QX_OPPO_PRODUCTION
    uint16_t ranked[512];
#endif
} token_row;

typedef struct { float conv[4][8192], memory[32][128][128]; } delta_cache;
typedef struct {
    uint16_t *kv; /* [context,2,512] */
    float *index; /* [context / 4,128] */
    float tail[128];
} attention_cache;

typedef struct {
    qg_bank_spec spec;
    uint8_t *data;
    unsigned bytes,window;
    qx_q5_head_window head;
    unsigned dense_version;
    qx_bank_lease lease;
    uint64_t used;
} compact_bank;

typedef struct {
    float hyper[QG_X], result[QG_H], inject[4], route[QG_TOP], shared;
    uint16_t input[QG_H];
    uint8_t expert[QG_TOP];
    uint32_t token;
} slab_row;
enum { SLAB_FILL, SLAB_PANELS, SLAB_PANEL_ACTIVE, SLAB_ROUTED, SLAB_GROUPED, SLAB_COMPLETE, SLAB_OUTPUT };
typedef struct {
    slab_row *pages[QG_SLAB_MAX/QG_CHUNK];
    unsigned base,count,cursor,layer,stage,expert,previous[2];
    uint64_t bytes;
    uint16_t counts[QG_EXPERTS+1],members[QG_SLAB_MAX*QG_TOP];
    unsigned starts[QG_EXPERTS+1];
    uint16_t input[QG_CHUNK*QG_H];
    float output[QG_CHUNK*QG_H];
} prefill_slab;

/* Draft and target share immutable weights only. Speculative target writes append to KV.
   Restoring each layer's cursor and compression tail hides its uncommitted suffix. */
typedef struct {
    float *anchor[QG_CONTEXT/QG_CHUNK];
    delta_cache *saved[40];
    float ple[9][QG_X], tails[40][128], draft_tail[128], chain[QG_X];
    unsigned mark_pos,previous[2],draft_mark,anchor_pages;
    unsigned drafting,marked,verifying;
    uint32_t picks[5]; float best[5];
} mtp_state;
typedef struct {
    float ready[QG_TOP+1][QG_H];
    uint16_t input[QG_H];
    unsigned checked,ready_called,ready_mask,filled;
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
    unsigned nwindow,window_records,window_expanded;
    uint64_t bank_bytes[2], mapped_bytes, bank_clock, copy_bytes[QG_COPY_GROUPS];
    unsigned row_capacity, map_attempts[QG_COPY_GROUPS];
    qg_instruction *plan;
    unsigned plan_count, epoch, pc, expert_cursor, ticket, token;
    int running, poisoned;
    qg_reply wait;
    uint32_t ple_ids[16], ple_missing[16];
    struct { uint32_t key; uint8_t raw[2*QG_H]; } tokens[QG_TOKEN_CACHE];
    struct { uint32_t key; uint8_t raw[136]; } ple_cache[QG_PLE_CACHE];
    unsigned ple_next;

    prefill_slab *slab;
    token_row *rows;
    delta_cache *delta[40];
    attention_cache attn[41];
    mtp_state *mtp;
    routed_batch *batch;
#ifndef QX_OPPO_PRODUCTION
    int profile_dense;
    qx_dense_profile dense;
#endif
    uint64_t service_us[QG_TIME_COUNT];
    float (*ple_history)[8192]; /* Nine preceding values for dilation three. */
    uint32_t indexed[41];
} graph;

/* Count live allocation requests. Exclude allocator overhead, stack, RPC mappings, and VTCM. */
static uint64_t retained(const graph *g) {
    uint64_t bytes=(uint64_t)g->plan_count*sizeof(qg_instruction)+g->bank_bytes[0]+g->bank_bytes[1]-g->mapped_bytes+sizeof(*g)+(uint64_t)g->row_capacity*sizeof(token_row);
    if (g->slab) bytes+=g->slab->bytes;
    if (g->batch) bytes+=sizeof(*g->batch);
    if (g->mtp) {
        bytes+=sizeof(*g->mtp)+(uint64_t)g->mtp->anchor_pages*QG_CHUNK*QG_X*4;
        for (unsigned l=0;l<40;++l) if (g->mtp->saved[l]) bytes+=sizeof(delta_cache);
        if (g->attn[40].kv) bytes+=(uint64_t)g->limit*1024*2;
        if (g->attn[40].index) bytes+=((g->limit+3)/4)*128*4;
    }
    if (g->ple_history) bytes+=9*sizeof(*g->ple_history);
    for (unsigned i=g->first; i<=g->last; ++i) {
        if (g->delta[i]) bytes+=sizeof(delta_cache);
        if (g->attn[i].kv) bytes+=(uint64_t)g->limit*1024*sizeof(uint16_t);
        if (g->attn[i].index) bytes+=((g->limit+3)/4)*128*sizeof(float);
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
static uint16_t half_bits(float v) { __fp16 h = v; uint16_t bits; memcpy(&bits,&h,2); return bits; }
static float from_half(uint16_t bits) { __fp16 h; memcpy(&h,&bits,2); return h; }
static float dot(const float *a, const float *b, unsigned n) {
    float sum = 0;
    for (unsigned i=0; i<n; ++i) sum += a[i]*b[i];
    return sum;
}
static void rms(const float *in, float *out, const float *weight, unsigned n) {
    float scale = 1.0f / sqrtf(dot(in,in,n)/n + 1e-6f);
    for (unsigned i=0; i<n; ++i) out[i] = in[i]*scale*weight[i];
}

static int release_bank(compact_bank *b) {
    if (b->lease.held) {
        int rc=qx_bank_release(&b->lease);
        if (rc) return rc;
    } else if (!b->window || (b->spec.kind==QG_BANK_PARAM && b->spec.rows!=b->spec.cols)) free(b->data);
    *b=(compact_bank){0};
    return 0;
}
static void free_slab(prefill_slab *slab) {
    if (!slab) return;
    for (unsigned i=0;i<QG_SLAB_MAX/QG_CHUNK;++i) free(slab->pages[i]);
    free(slab);
}
int qx_dsp_graph_close(void *state) {
    graph *g=state;
    if (!g) return 0;
    g->poisoned=1;
    for (unsigned i=0;i<QG_BANKS;++i) {
        int rc=release_bank(&g->bank[i]); if (rc) return rc;
    }
    if (g->stage_lease.held) { int rc=qx_bank_release(&g->stage_lease);if (rc) return rc; }
    for (unsigned i=0;i<QG_WINDOWS;++i) if (g->window[i].held) {
        int rc=qx_bank_release(&g->window[i]); if (rc) return rc;
    }
    for (unsigned i=0; i<40; ++i) {
        free(g->delta[i]); free(g->attn[i].kv); free(g->attn[i].index);
    }
    if (g->mtp) {
        for (unsigned i=0;i<40;++i) free(g->mtp->saved[i]);
        for (unsigned i=0;i<QG_CONTEXT/QG_CHUNK;++i) free(g->mtp->anchor[i]);
        free(g->attn[40].kv); free(g->attn[40].index); free(g->mtp);
    }
    free_slab(g->slab); free(g->plan); free(g->batch);
    free(g->rows); free(g->ple_history); free(g); return 0;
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
            if (s.kind==QG_BANK_HEAD && (s.rows>QG_HEAD_ROWS || s.cols!=QG_H || s.type[0]!=13)) return -1;
            unsigned stride=qx_dsp_row_bytes(s.type[0],s.cols);
            if (!stride || !s.rows || s.cols%256 || (uint64_t)stride*s.rows!=bytes) return -1;
        } else if (s.kind==QG_BANK_PARAM) {
            if (!s.rows || s.cols>s.rows || s.rows>QX_HMX_SLOT_BYTES/4 ||
                (uint64_t)s.cols*4+(s.rows-s.cols)*2!=bytes ||
                (s.type[0]!=QG_HC_NORM && s.type[0]!=QG_ROUTER && s.type[0]!=QG_PLE &&
                 s.type[0]!=QG_MTP_NORM && s.type[0]!=QG_GDN && s.type[0]!=QG_QSA)) return -1;
            size=s.rows*4;
        } else return -1;
    }
    if (routed!=(slot>=QG_FIXED_SLOTS)) return -1;
    *allocation=size; return 0;
}

static void copy_record(qg_bank_spec s,uint8_t *buffer,const uint8_t *data,unsigned bytes) {
    if (s.kind==QG_BANK_PARAM && s.cols<s.rows) {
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
static int upload(graph *g,unsigned slot,const uint8_t *data,size_t bytes,uint32_t *accepted,int mapped) {
    if (slot>=QG_BANKS || g->bank[slot].lease.held || g->bank[slot].data || bytes<=sizeof(qg_bank_spec)) return -1;
    qg_bank_spec s; memcpy(&s,data,sizeof(s)); data+=sizeof(s); bytes-=sizeof(s);
    qx_bank_span span={0};
    if (mapped) {
        if (bytes!=sizeof(span)) return -1;
        memcpy(&span,data,sizeof(span)); bytes=span.length;
        /* Each model bank owns one payload at its page-aligned base. */
        if (span.offset || !bytes || bytes>QX_HMX_SLOT_BYTES-sizeof(qg_request)-sizeof(s)) return -1;
    }
    unsigned size;
    if (validate_record(g,s,slot,bytes,&size)) return -1;
    int routed=slot>=QG_FIXED_SLOTS;
    if (g->bank_bytes[routed]+size>(routed?QG_ROUTED_LIMIT:QG_FIXED_LIMIT)) return -1;
    *accepted=0;
    unsigned group=qg_copy_group(&s);
    if (mapped) {
        if (size!=bytes) return -1;
        if (g->map_attempts[group]>=qg_map_limit(group)) return 0;
        ++g->map_attempts[group];
        compact_bank *b=&g->bank[slot];
        int rc=qx_bank_acquire(&span,&b->lease);
        if (rc) return b->lease.held ? rc : 0;
        b->spec=s; b->bytes=size; b->data=(uint8_t *)b->lease.data;
        g->bank_bytes[routed]+=size; g->mapped_bytes+=size; b->used=++g->bank_clock; record_peak(g,0); *accepted=1;
        return 0;
    }
    if (g->copy_bytes[group]+size>qg_copy_limit(group)) return -1;
    uint8_t *buffer=malloc(size);
    if (!buffer) return 0;
    void *reserve=malloc(QX_HMX_SLOT_BYTES);
    if (!reserve) { free(buffer); return 0; }
    record_peak(g,(uint64_t)size+QX_HMX_SLOT_BYTES);
    free(reserve);
    copy_record(s,buffer,data,bytes);
    g->bank[slot]=(compact_bank){.spec=s,.data=buffer,.bytes=size,.used=++g->bank_clock};
    g->bank_bytes[routed]+=size; g->copy_bytes[group]+=size;
    *accepted=1;
    return 0;
}

static int acquire_stage(graph *g,const uint8_t *wire,size_t bytes) {
    qx_bank_span span;
    if (bytes!=sizeof(span) || g->stage_lease.held) return -1;
    memcpy(&span,wire,sizeof(span));
    if (span.offset || !span.length || span.length>QG_ROUTED_STAGE || !span.identity || !span.generation ||
        (g->stage_id && (span.identity!=g->stage_id || span.generation<=g->stage_generation))) return -1;
    int rc=qx_bank_acquire(&span,&g->stage_lease);
    if (rc) {
        if (g->stage_lease.held) { g->poisoned=1;return rc; }
        return 0;
    }
    g->stage_id=span.identity;g->stage_generation=span.generation;
    return 0;
}
static int finish_stage(graph *g,int result) {
    int rc=qx_bank_release(&g->stage_lease);
    if (rc) { g->poisoned=1;return rc; }
    return result;
}
static int staged_upload(graph *g,unsigned slot,const uint8_t *data,size_t bytes,uint32_t *accepted) {
    qx_bank_span span;
    if (!g->mtp || slot<QG_FIXED_SLOTS || slot>=QG_BANKS || bytes!=sizeof(qg_bank_spec)+sizeof(span)) return -1;
    memcpy(&span,data+sizeof(qg_bank_spec),sizeof(span));
    if (span.length<=sizeof(qg_bank_spec) || span.length>QX_HMX_SLOT_BYTES-sizeof(qg_request)) return -1;
    int rc=acquire_stage(g,data+sizeof(qg_bank_spec),sizeof(span));
    if (rc) return rc;
    if (!g->stage_lease.held) { *accepted=QG_STAGE_UNAVAILABLE;return 0; }
    const uint8_t *record=g->stage_lease.data;
    rc=memcmp(data,record,sizeof(qg_bank_spec))?-1:upload(g,slot,record,span.length,accepted,0);
    return finish_stage(g,rc);
}

static int prepare_rows(graph *g,unsigned count) {
    if (count<=g->row_capacity) return 0;
    token_row *rows=realloc(g->rows,count*sizeof(*rows));
    if (!rows) return -2;
    g->rows=rows; g->row_capacity=count;
    return 0;
}

static int prepare_cache(graph *g,unsigned layer) {
    if (layer==1 && !g->ple_history && !(g->ple_history=calloc(9,sizeof(*g->ple_history)))) return -2;
    if (layer<40 && layer%4!=3) {
        if (!g->delta[layer]) g->delta[layer]=calloc(1,sizeof(delta_cache));
        return g->delta[layer] ? 0 : -2;
    }
    attention_cache *c=g->attn+layer;
    if (!c->kv) c->kv=calloc((size_t)g->limit*1024,sizeof(*c->kv));
    if (!c->index) c->index=calloc(((g->limit+3)/4)*128,sizeof(*c->index));
    return c->kv && c->index ? 0 : -2;
}

static void remember_token(graph *g,unsigned token,const uint8_t *raw) {
    unsigned i=token%QG_TOKEN_CACHE;
    memcpy(g->tokens[i].raw,raw,2*QG_H); g->tokens[i].key=token+1;
}
static const uint8_t *cached_ple(graph *g,uint32_t id) {
    for (unsigned i=0;i<QG_PLE_CACHE;++i)
        if (g->ple_cache[i].key==id+1) return g->ple_cache[i].raw;
    return NULL;
}
static void remember_ple(graph *g,uint32_t id,const uint8_t *raw) {
    if (cached_ple(g,id)) return;
    unsigned i=g->ple_next++%QG_PLE_CACHE;
    memcpy(g->ple_cache[i].raw,raw,136); g->ple_cache[i].key=id+1;
}

static int begin(graph *g,const qg_request *p,const uint8_t *data,size_t bytes) {
#ifdef QX_OPPO_PRODUCTION
    if (p->flag!=2) return -1;
    unsigned m=p->rows,k=QG_H,row_bytes=2*QG_H;
#else
    unsigned m=p->rows,k=p->flag==1 ? QG_X : QG_H, row_bytes=k*(p->flag==2?2:4);
#endif
    if ((g->mtp && (g->mtp->marked || (g->mtp->verifying && m!=g->mtp->verifying))) ||
        g->active || !m || m>QG_CHUNK || m>g->limit-g->pos || p->flag>2 ||
        bytes!=m*(4+row_bytes)) return -1;
    if (prepare_rows(g,m)) return -2;
    token_row *rows=g->rows;
    memset(rows,0,m*sizeof(*rows));
    for (unsigned j=0; j<m; ++j) {
        token_row *r=rows+j;
        memcpy(&r->token,data+4*j,4);
        if (r->token>=QG_VOCAB) return -1;
        const void *input=data+4*m+j*row_bytes;
#ifndef QX_OPPO_PRODUCTION
        if (p->flag!=2) memcpy(r->hyper,input,k*4);
        else
#endif
        {
            if (qx_dsp_decode_f32(30,input,k,r->hyper)) return -1;
            remember_token(g,r->token,input);
        }
        for (unsigned i=k;i<QG_X;i+=k) memcpy(r->hyper+i,r->hyper,k*4);
    }
    g->count=m; g->active=1; g->logit_rows=0; record_peak(g,0);
    return 0;
}

static int matrix(qx_dsp_context *ctx,graph *g,const qg_request *p,const void *weights,size_t bytes,void *output,size_t no,int compact,const qx_q5_head_window *head,unsigned dense_version) {
#ifdef QX_OPPO_PRODUCTION
    if (p->flag&1) return -1;
#endif
    int batch=p->flag==2 && g->mtp && g->mtp->verifying;
    unsigned k=p->cols, n=p->rows, m=p->flag && !batch ? 1 : g->count;
    if (batch && m>5) return -1;
    if (!k || !n || k>reg_width(p->src) || n>QG_VOCAB || p->flag>(compact>=0?3u:1u) ||
        (compact>=0 ? (uint64_t)n*qx_dsp_row_bytes(compact,k) : (uint64_t)n*k*2)!=bytes ||
        no!=((p->flag&1)?n*4:0) || (!p->flag && (p->start>reg_width(p->dst) || n>reg_width(p->dst)-p->start)) ||
        ((p->flag&2) && p->start!=g->logit_rows)) return -1;
#ifndef QX_OPPO_PRODUCTION
    int profile=g->profile_dense && !p->flag;
    uint64_t start=profile?QG_CLOCK_US():0;
#endif
    uint16_t *a=malloc(2*m*k);
    float *y=(p->flag&1) ? output : malloc(4*m*n);
    int rc=-2;
    if (a && y) {
        record_peak(g,m*k*2u+((p->flag&1) ? 0u : m*n*4u)+(compact>=0 && !head && !dense_version ? 32*k*2 : 0));
        for (unsigned j=0; j<m; ++j) {
            float *x=reg(g->rows+(p->flag && !batch ? g->count-1 : j),p->src);
            for (unsigned i=0; i<k; ++i) a[j*k+i]=half_bits(x[i]);
        }
        if (head) rc=qx_dsp_q5_head_matmul(ctx,head,m,a,weights,bytes,y,(size_t)m*n);
        else if (dense_version) rc=qx_dsp_dense_matmul(ctx,dense_version,compact,m,n,k,a,weights,bytes,y);
        else rc=compact>=0 ? qx_dsp_compact_matmul(ctx,compact,m,n,k,a,weights,y) : qx_dsp_matmul(ctx,m,n,k,a,weights,y);
        unsigned workspace=qx_dsp_workspace_bytes(ctx);
        if (workspace>g->peak_vtcm) g->peak_vtcm=workspace;
        if (!rc && (p->flag&2)) {
            for (unsigned r=0;r<m && !rc;++r) {
                float *best=batch?&g->mtp->best[r]:&g->best_logit;
                uint32_t *pick=batch?&g->mtp->picks[r]:&g->next_token;
                for (unsigned j=0;j<n;++j) {
                    float v=y[r*n+j]; if (!isfinite(v)) { rc=-1; break; }
                    if ((!p->start && !j) || v>*best) { *best=v; *pick=p->start+j; }
                }
            }
            if (!rc) g->logit_rows+=n;
        }
        if (!rc && !p->flag) for (unsigned j=0; j<m; ++j) memcpy(reg(g->rows+j,p->dst)+p->start,y+j*n,n*4);
    }
    free(a); if (!(p->flag&1)) free(y);
#ifndef QX_OPPO_PRODUCTION
    if (!rc && profile) {
        qx_dense_counter *counter=g->dense.by_type+(compact<0?32:compact);
        ++counter->calls;
        counter->direct_calls+=(dense_version!=0);
        counter->us+=QG_CLOCK_US()-start;
        counter->input_rows+=m;
        counter->output_channels+=n;
        counter->weight_bytes+=bytes;
    }
#endif
    return rc;
}

static void inject(float *hyper,const float *scales,const float *result) {
    for (unsigned h=0;h<4;++h) for (unsigned i=0;i<QG_H;++i) hyper[h*QG_H+i]+=scales[h]*result[i];
}
static void hyper(graph *g,unsigned op,const float *w) {
    for (unsigned j=0; j<g->count; ++j) {
        token_row *r=g->rows+j;
        if (op==QG_HC_DOWN) {
            for (unsigned i=0; i<256; ++i) r->down[i]=qx_silu(r->down[i]*0.25f);
            for (unsigned i=256; i<260; ++i) r->down[i]=2*qx_sigmoid(r->down[i]*0.25f);
        } else if (op==QG_HC_NORM) {
            for (unsigned i=0; i<QG_X; i+=QG_H) rms(r->hyper+i,r->norm+i,w+i,QG_H);
        } else {
            if (op==QG_INJECT) inject(r->hyper,r->down+256,r->result);
            else {
                memset(r->mixed,0,sizeof(r->mixed));
                for (unsigned h=0;h<4;++h) for (unsigned i=0;i<QG_H;++i) {
                    unsigned at=h*QG_H+i;
                    r->mixed[i]+=0.25f*qx_sigmoid(r->up[at])*r->norm[at];
                }
            }
        }
    }
}

#ifndef QX_GDN_HVX_ENABLE
#define QX_GDN_HVX_ENABLE 0
#endif
#if QX_GDN_HVX_ENABLE && __HVX_LENGTH__ == 128 && __HEXAGON_ARCH__ >= 81
#include "gdn_recurrence.h"
#define QG_GDN_HVX 1
#endif

static int gdn(graph *g,unsigned layer,const float *w) {
    if (prepare_cache(g,layer)) return -2;
    delta_cache *cache=g->delta[layer];
    record_peak(g,0);
    const float *a=w+8192*4, *dt=a+32, *norm=dt+32;
    for (unsigned j=0; j<g->count; ++j) {
        token_row *r=g->rows+j;
        unsigned p=(g->pos+j)%4;
        for (unsigned c=0; c<8192; ++c) {
            float current=r->qkv[c];
            r->qkv[c]=qx_silu(w[c*4]*cache->conv[(p+1)%4][c]+w[c*4+1]*cache->conv[(p+2)%4][c]+
                           w[c*4+2]*cache->conv[(p+3)%4][c]+w[c*4+3]*current);
            cache->conv[p][c]=current;
        }
        for (unsigned h=0; h<16; ++h) {
            float *q=r->qkv+h*128, *k=q+2048;
            float qs=1.0f/sqrtf((dot(q,q,128)+1e-6f)*128), ks=1.0f/sqrtf(dot(k,k,128)+1e-6f);
            for (unsigned d=0; d<128; ++d) { q[d]*=qs; k[d]*=ks; }
        }
    }
    /* Each head owns an independent 64 KiB state. Advance its tokens in causal order. */
    for (unsigned h=0; h<32; ++h) {
        for (unsigned j=0; j<g->count; ++j) {
            token_row *r=g->rows+j;
            float *q=r->qkv+(h%16)*128, *k=q+2048, *v=r->qkv+4096+h*128;
            float *z=v+4096, *out=r->core+h*128;
            float alpha=r->ba[32+h]+dt[h], beta=qx_sigmoid(r->ba[h]);
            float decay=expf(a[h]*(fmaxf(alpha,0)+log1pf(expf(-fabsf(alpha)))));
#ifdef QG_GDN_HVX
            gdn_recurrence_hvx(cache->memory[h],q,k,v,beta,decay,out);
#else
            float delta[128]={0};
            for (unsigned i=0; i<128; ++i) for (unsigned d=0; d<128; ++d) {
                float *s=&cache->memory[h][i][d]; *s*=decay; delta[d]+=k[i]*(*s);
            }
            for (unsigned d=0; d<128; ++d) { delta[d]=(v[d]-delta[d])*beta; out[d]=0; }
            for (unsigned i=0; i<128; ++i) for (unsigned d=0; d<128; ++d) {
                float *s=&cache->memory[h][i][d]; *s+=k[i]*delta[d]; out[d]+=q[i]*(*s);
            }
#endif
            rms(out,out,norm,128);
            for (unsigned d=0; d<128; ++d) out[d]*=qx_sigmoid(z[d]);
        }
    }
    return 0;
}

static void rotate(float *v,unsigned pos) {
    for (unsigned i=0; i<32; ++i) {
        float phase=(float)pos*powf(1.0e7f,-(float)i/32.0f);
        float c=cosf(phase), s=sinf(phase), x=v[i], y=v[i+32];
        v[i]=c*x-s*y; v[i+32]=s*x+c*y;
    }
}

typedef struct { float score; unsigned group; } ranked_group;
static int rank_group(const void *av,const void *bv) {
    const ranked_group *a=av,*b=bv;
    if (a->score != b->score) return a->score>b->score ? -1 : 1;
    return (a->group>b->group)-(a->group<b->group);
}
static int qsa(graph *g,unsigned layer,const float *w,int trace) {
#ifdef QX_OPPO_PRODUCTION
    (void)trace;
#endif
    if (prepare_cache(g,layer)) return -2;
    attention_cache *c=g->attn+layer;
    float *scores=malloc(8*g->limit*sizeof(*scores));
    ranked_group *groups=malloc(((g->limit+3)/4)*sizeof(*groups));
    uint8_t *keep=malloc((g->limit+3)/4);
    if (!c->kv || !c->index || !scores || !groups || !keep) { free(scores); free(groups); free(keep); return -2; }
    record_peak(g,8*g->limit*sizeof(*scores)+((g->limit+3)/4)*(sizeof(*groups)+sizeof(*keep)));
    for (unsigned j=0; j<g->count; ++j) {
        token_row *r=g->rows+j;
        unsigned pos=(layer==40?g->indexed[40]:g->pos)+j, total=pos+1, full=total/4;
        uint16_t *kv=c->kv+pos*1024;
        for (unsigned h=0; h<2; ++h) {
            float *k=r->key+h*256; rms(k,k,w+256,256); rotate(k,pos);
            for (unsigned i=0; i<256; ++i) { kv[h*256+i]=half_bits(k[i]); kv[512+h*256+i]=half_bits(r->value[h*256+i]); }
        }
        for (unsigned h=0; h<4; ++h) { float *q=r->iq+h*128; rms(q,q,w+512,128); rotate(q,pos); }
        for (unsigned d=0; d<128; ++d) c->tail[d]+=r->ik[d]*0.25f;
        if (total%4==0) {
            float *key=c->index+(full-1)*128;
            rms(c->tail,key,w+640,128); rotate(key,pos-3); memset(c->tail,0,sizeof(c->tail));
        }
        memset(keep,1,full);
#ifdef QX_OPPO_PRODUCTION
        if (full>512) {
#else
        if (full>512 || trace) {
#endif
            for (unsigned b=0; b<full; ++b) {
                float sum=0;
                for (unsigned h=0; h<4; ++h) sum+=fmaxf(0,dot(r->iq+h*128,c->index+b*128,128));
                groups[b].score=sum; groups[b].group=b;
            }
            qsort(groups,full,sizeof(*groups),rank_group);
            for (unsigned b=512; b<full; ++b) keep[groups[b].group]=0;
#ifndef QX_OPPO_PRODUCTION
            if (trace) for (unsigned b=0;b<full && b<512;++b) r->ranked[b]=(uint16_t)groups[b].group;
#endif
        }
        for (unsigned base=0;base<16;base+=8) {
            float maxima[8], denominators[8]={0}, decoded[256];
            for (unsigned lane=0;lane<8;++lane) {
                unsigned h=base+lane;
                float *q=r->qkv+h*512;
                rms(q,q,w,256); rotate(q,pos);
                maxima[lane]=-INFINITY;
                memset(r->core+h*256,0,256*sizeof(float));
            }
            for (unsigned t=0;t<total;++t) {
                if (t/4<full && !keep[t/4]) continue;
                const uint16_t *key=c->kv+t*1024+(base/8)*256;
                for (unsigned d=0;d<256;++d) decoded[d]=from_half(key[d]);
                for (unsigned lane=0;lane<8;++lane) {
                    const float *q=r->qkv+(base+lane)*512;
                    float sum=0;
                    for (unsigned d=0;d<256;++d) sum+=q[d]*decoded[d];
                    scores[t*8+lane]=sum*(1.0f/16);
                    maxima[lane]=fmaxf(maxima[lane],scores[t*8+lane]);
                }
            }
            for (unsigned t=0;t<total;++t) {
                if (t/4<full && !keep[t/4]) continue;
                const uint16_t *value=c->kv+t*1024+512+(base/8)*256;
                for (unsigned d=0;d<256;++d) decoded[d]=from_half(value[d]);
                for (unsigned lane=0;lane<8;++lane) {
                    float score=scores[t*8+lane];
                    if (score==-INFINITY) continue;
                    float probability=expf(score-maxima[lane]);
                    denominators[lane]+=probability;
                    float *out=r->core+(base+lane)*256;
                    for (unsigned d=0;d<256;++d) out[d]+=probability*decoded[d];
                }
            }
            for (unsigned lane=0;lane<8;++lane) {
                unsigned h=base+lane;
                float *out=r->core+h*256,*gate=r->qkv+h*512+256;
                for (unsigned d=0;d<256;++d) out[d]=out[d]/denominators[lane]*qx_sigmoid(gate[d]);
            }
        }
    }
    free(scores); free(groups); free(keep);
    return 0;
}

/* The pinned GGUF stores these three multipliers and 16 prime head sizes as uint64 arrays. */
static void ple_rows(graph *g,uint32_t *ids) {
    static const uint32_t sizes[]={10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,
                                   10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339};
    uint32_t prev=g->previous[0], older=g->previous[1];
    for (unsigned j=0; j<g->count; ++j) {
        uint32_t token=g->rows[j].token;
        uint64_t bigram=(token*UINT64_C(23703573157769))^(prev*UINT64_C(20109073645365));
        uint64_t trigram=bigram^(older*UINT64_C(8052911324071));
        uint32_t offset=0;
        for (unsigned h=0; h<16; ++h) { ids[j*16+h]=offset+(h<8 ? bigram : trigram)%sizes[h]; offset+=sizes[h]; }
        older=token==QG_EOS ? QG_EOS : prev; prev=token;
    }
}
static int ple(graph *g,const float *w) {
    if (!g->ple_history && !(g->ple_history=calloc(9,sizeof(*g->ple_history)))) return -2;
    record_peak(g,0);
    const float *conv=w+3*QG_X;
    for (unsigned j=0; j<g->count; ++j) {
        token_row *r=g->rows+j; unsigned p=(g->pos+j)%9;
        for (unsigned h=0; h<4; ++h) {
            unsigned start=h*QG_H;
            float *key=r->up+start,*query=r->norm+start;
            rms(key,key,w+start,QG_H); rms(r->hyper+start,query,w+QG_X+start,QG_H);
            float score=dot(key,query,QG_H)/sqrtf(QG_H);
            float gate=qx_sigmoid(score==0 ? 0 : copysignf(sqrtf(fmaxf(fabsf(score),1e-6f)),score));
            for (unsigned i=0; i<QG_H; ++i) query[i]=gate*r->value[i];
            rms(query,key,w+2*QG_X+start,QG_H);
            for (unsigned i=0; i<QG_H; ++i) {
                unsigned at=start+i;
                float cv=conv[at*4]*g->ple_history[p][at]+conv[at*4+1]*g->ple_history[(p+3)%9][at]+
                         conv[at*4+2]*g->ple_history[(p+6)%9][at]+conv[at*4+3]*key[i];
                r->hyper[at]+=query[i]+qx_silu(cv); g->ple_history[p][at]=key[i];
            }
        }
    }
    return 0;
}

static void route(graph *g,const float *w,uint32_t *ids) {
    for (unsigned j=0; j<g->count; ++j) {
        token_row *r=g->rows+j;
        for (unsigned k=0; k<QG_TOP; ++k) r->route[k]=-INFINITY;
        for (unsigned e=0; e<QG_EXPERTS; ++e) {
            float score=dot(r->mixed,w+e*QG_H,QG_H);
            for (unsigned k=0; k<QG_TOP; ++k) if (score>r->route[k]) {
                for (unsigned t=QG_TOP-1; t>k; --t) { r->route[t]=r->route[t-1]; r->experts[t]=r->experts[t-1]; }
                r->route[k]=score; r->experts[k]=e; break;
            }
        }
        float max=r->route[0],sum=0;
        for (unsigned k=0; k<QG_TOP; ++k) { sum+=(r->route[k]=expf(r->route[k]-max)); if (ids) ids[j*QG_TOP+k]=r->experts[k]; }
        for (unsigned k=0; k<QG_TOP; ++k) r->route[k]/=sum;
        r->shared=qx_sigmoid(dot(r->mixed,w+QG_EXPERTS*QG_H,QG_H));
        memset(r->result,0,sizeof(r->result));
    }
}
static int expert(qx_dsp_context *ctx,graph *g,unsigned id,const uint16_t *w,const uint32_t *types) {
    unsigned picked[QG_CHUNK], m=0;
    float scales[QG_CHUNK];
    for (unsigned j=0; j<g->count; ++j) {
        token_row *r=g->rows+j;
        if (id==256) { picked[m]=j; scales[m++]=r->shared; }
        else for (unsigned k=0; k<QG_TOP; ++k) if (r->experts[k]==id) { picked[m]=j; scales[m++]=r->route[k]; break; }
    }
    if (!m) return -1;
    uint16_t *a=malloc(2*m*QG_H); float *y=malloc(4*m*QG_H);
    int rc=-2;
    if (a && y) {
        for (unsigned j=0; j<m; ++j) for (unsigned i=0; i<QG_H; ++i) a[j*QG_H+i]=half_bits(g->rows[picked[j]].mixed[i]);
        rc=types ? qx_dsp_compact_expert(ctx,m,a,(const uint8_t *)w,types,y) : qx_dsp_expert(ctx,m,QG_H,512,a,w,w+512*QG_H,w+1024*QG_H,y);
        unsigned workspace=qx_dsp_workspace_bytes(ctx);
        if (workspace>g->peak_vtcm) g->peak_vtcm=workspace;
        if (!rc) record_peak(g,m*6u*QG_H+qx_dsp_expert_heap_bytes(ctx));
        if (!rc) for (unsigned j=0; j<m; ++j) for (unsigned i=0; i<QG_H; ++i) g->rows[picked[j]].result[i]+=scales[j]*y[j*QG_H+i];
    }
    free(a); free(y); return rc;
}

#ifndef QX_OPPO_PRODUCTION
static int diagnostic(graph *g,const qg_request *p,void *output,size_t no) {
    if (p->layer<g->first || p->layer>g->last) return -1;
    unsigned total=g->pos+g->count;
    float *out=output;
    delta_cache *dc=g->delta[p->layer]; attention_cache *ac=g->attn+p->layer;
    switch (p->id) {
    case QG_VECTOR:
        if (!p->cols || p->start>reg_width(p->src) || p->cols>reg_width(p->src)-p->start || no!=g->count*p->cols*4) return -1;
        for (unsigned j=0; j<g->count; ++j) memcpy(out+j*p->cols,reg(g->rows+j,p->src)+p->start,p->cols*4);
        return 0;
    case QG_SCORES:
        if (no!=g->count*QG_TOP*4) return -1;
        for (unsigned j=0; j<g->count; ++j) memcpy(out+j*QG_TOP,g->rows[j].route,QG_TOP*4);
        return 0;
    case QG_RECURRENT:
        if (!dc || no!=sizeof(dc->memory)) return -1;
        for (unsigned h=0; h<32; ++h) memcpy(out+h*128*128,dc->memory[h/2+16*(h%2)],128*128*4);
        return 0;
    case QG_CONV:
        if (!dc || no!=sizeof(dc->conv)) return -1;
        for (unsigned c=0; c<8192; ++c) {
            unsigned h=(c%4096)/128, source=c<4096 ? c : 4096+(h/2+16*(h%2))*128+c%128;
            for (unsigned k=0; k<4; ++k) out[c*4+k]=dc->conv[(total+k)%4][source];
        }
        return 0;
    case QG_LEXICAL_CONV:
        if (p->layer!=1 || !g->ple_history || no!=9*8192*4) return -1;
        for (unsigned c=0; c<8192; ++c) for (unsigned k=0; k<9; ++k) out[c*9+k]=g->ple_history[(total+k)%9][c];
        return 0;
    case QG_SELECTION:
        if (!ac->kv || no!=g->count*2051*4) return -1;
        for (unsigned j=0; j<g->count; ++j) {
            int32_t *ids=(int32_t *)out+j*2051;
            unsigned visible=g->pos+j+1, full=visible/4;
            for (unsigned i=0;i<2048;++i) ids[i]=i/4<full ? (int32_t)(4*g->rows[j].ranked[i/4]+i%4) : -1;
            for (unsigned i=0;i<3;++i) ids[2048+i]=i<visible%4 ? (int32_t)(4*full+i) : -1;
        }
        return 0;
    case QG_KEYS: case QG_VALUES:
        if (!ac->kv || no!=total*512*4) return -1;
        for (unsigned h=0; h<2; ++h) for (unsigned t=0; t<total; ++t) for (unsigned d=0; d<256; ++d)
            out[(h*total+t)*256+d]=from_half(ac->kv[t*1024+(p->id==QG_VALUES ? 512 : 0)+h*256+d]);
        return 0;
    case QG_COMPRESSED:
        if (!ac->index || no!=total/4*128*4) return -1;
        if (no) memcpy(out,ac->index,no);
        return 0;
    default: return -1;
    }
}
#endif

#include "mtp_dsp.inc"

static int command_impl(qx_dsp_context *ctx,void **state,uint32_t op,const void *input,size_t ni,void *output,size_t no) {
    if (!state || !input || ni<sizeof(qg_request) || (no && !output)) return -1;
    qg_request p; memcpy(&p,input,sizeof(p));
    const uint8_t *data=(const uint8_t *)input+sizeof(p);
    size_t bytes=ni-sizeof(p);
    const float *w=(const float *)data;
    graph *g=*state;
#ifndef QX_OPPO_PRODUCTION
    if (op==QG_EXPERT_ACTIVATION) {
        if (!p.rows || p.rows>QG_CHUNK || bytes!=p.rows*512*8 || no!=p.rows*512*4) return -1;
        unsigned n=p.rows*512;
        for (unsigned i=0; i<n; ++i) ((float *)output)[i]=qx_silu(w[i])*w[n+i];
        return 0;
    }
#endif
    if (op==QG_INIT) {
#ifdef QX_OPPO_PRODUCTION
        if (g || bytes || no || p.flag!=1 || p.rows!=QG_CONTEXT || p.layer || p.id!=39) return -1;
#else
        if (g || bytes || no || p.flag>1 || !p.rows || p.rows>QG_CONTEXT || p.layer>p.id || p.id>=40) return -1;
#endif
        g=calloc(1,sizeof(*g)); if (!g) return -2;
        g->limit=p.rows; g->first=p.layer; g->last=p.id; g->previous[0]=g->previous[1]=QG_EOS;
        /* Claim graph memory before optional resident banks compete for the PD heap. */
        if (p.flag) {
            int rc=prepare_rows(g,g->limit<QG_CHUNK ? g->limit : QG_CHUNK);
            for (unsigned layer=g->first;!rc && layer<=g->last;++layer) rc=prepare_cache(g,layer);
            if (rc) { qx_dsp_graph_close(g); return rc; }
            record_peak(g,0);
        }
        *state=g;
        return 0;
    }
    if (!g) return -1;
#ifndef QX_OPPO_PRODUCTION
    if (op==QG_DENSE_PROFILE) {
        if (bytes || no!=sizeof(g->dense)) return -1;
        g->profile_dense=1;
        memcpy(output,&g->dense,no);
        return 0;
    }
#endif
    if (op==QG_MEMORY) {
        if (!bytes && no==sizeof(g->peak_vtcm)) {
            memcpy(output,&g->peak_vtcm,no); return 0;
        }
        if (bytes || no!=2*sizeof(uint64_t)) return -1;
        record_peak(g,0);
        uint64_t memory[]={retained(g),g->peak}; memcpy(output,memory,sizeof(memory)); return 0;
    }
    if (op>=QG_MTP_ENABLE && op<=QG_VERIFY_REWIND) return mtp_command(g,op,&p,data,bytes,no);
    if (op==QG_FIXED_WINDOW) return no==sizeof(uint32_t)?fixed_window(g,p,data,bytes,output):-1;
    if (op==QG_BEGIN) return no ? -1 : begin(g,&p,data,bytes);
    if (!g->active && op!=QG_COMPACT_DROP && op!=QG_COMPACT_UPLOAD && op!=QG_COMPACT_MAP) return -1;
    if (op==QG_COMPACT_UPLOAD || op==QG_COMPACT_MAP) {
        if (no!=sizeof(uint32_t) || p.flag>1 || (op==QG_COMPACT_MAP && p.flag)) return -1;
        if (p.flag) return staged_upload(g,p.id,data,bytes,output);
        return upload(g,p.id,data,bytes,output,op==QG_COMPACT_MAP);
    }
    if (op==QG_COMPACT_DROP && p.id==QG_BANKS) {
        if (p.flag>=2+QG_COPY_GROUPS || no!=2*sizeof(uint32_t) || bytes) return -1;
        unsigned routed=p.flag==1 || p.flag==2+QG_COPY_ROUTED;
        unsigned first=routed?QG_FIXED_SLOTS:0,end=routed?QG_BANKS:QG_FIXED_SLOTS;
        for (unsigned i=first;i<end;++i) {
            compact_bank *b=&g->bank[i];
            if (!b->data || b->window || (p.flag>=2 && (b->lease.held || qg_copy_group(&b->spec)!=p.flag-2))) continue;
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
            int mapped=b->lease.held;
            unsigned group=qg_copy_group(&b->spec);
            int rc=release_bank(b); if (rc) { g->poisoned=1; return rc; }
            if (mapped) g->mapped_bytes-=released;
            else g->copy_bytes[group]-=released;
            g->bank_bytes[p.id>=QG_FIXED_SLOTS]-=released;
            return 0;
        }
        b->used=++g->bank_clock;
        if (op==QG_COMPACT_MATRIX) {
            if (b->spec.kind!=(p.flag?QG_BANK_HEAD:QG_BANK_MATRIX) || b->spec.key!=p.layer || b->spec.rows!=p.rows ||
                b->spec.cols!=p.cols || (p.flag && (p.src!=MIXED || p.cols!=QG_H ||
                p.start>QG_VOCAB || p.rows>QG_VOCAB-p.start))) return -1;
            if (b->head.version && (!p.flag || p.start!=b->head.first_row)) return -1;
            return matrix(ctx,g,&p,b->data,b->bytes,output,no,b->spec.type[0],b->head.version?&b->head:NULL,b->dense_version);
        }
        if (op==QG_COMPACT_EXPERT) {
            if (b->spec.kind!=QG_BANK_EXPERT || no || p.layer<g->first || (p.layer>g->last && !(p.layer==40 && g->mtp && g->mtp->drafting==4)) ||
                p.src>QG_EXPERTS || b->spec.key!=qg_expert_key(p.layer,p.src)) return -1;
            return expert(ctx,g,p.src,(const uint16_t *)b->data,b->spec.type);
        }
        if (b->spec.kind!=QG_BANK_PARAM || b->spec.key!=p.start || b->spec.type[0]!=p.src) return -1;
        op=p.src; bytes=b->bytes; w=(const float *)b->data;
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
#ifndef QX_OPPO_PRODUCTION
    case QG_MATRIX: return matrix(ctx,g,&p,data,bytes,output,no,-1,NULL,0);
#endif
    case QG_HC_NORM: case QG_HC_DOWN: case QG_HC_MIX: case QG_INJECT:
        if (no || bytes!=(op==QG_HC_NORM ? QG_X*4 : 0)) return -1;
        hyper(g,op,w); return 0;
    case QG_GDN: case QG_QSA:
        if (p.layer==40 && g->mtp && g->mtp->drafting==3) {
            if (op!=QG_QSA || no || bytes!=768*4 || g->indexed[40]>=g->limit) return -1;
            int rc=qsa(g,40,w,0); if (!rc) { ++g->indexed[40];g->mtp->drafting=4; } return rc;
        }
        if (no || p.layer<g->first || p.layer>g->last || g->indexed[p.layer]!=g->pos ||
            (op==QG_QSA)!=(p.layer%4==3) || bytes!=(op==QG_QSA ? 768u : (8192*4+32+32+128))*4u) return -1;
        { int rc=op==QG_QSA ? qsa(g,p.layer,w,p.flag!=0) : gdn(g,p.layer,w); if (!rc) g->indexed[p.layer]+=g->count; return rc; }
    case QG_PLE_ROWS:
        if (bytes || no!=g->count*16*4) return -1;
        ple_rows(g,output); return 0;
    case QG_PLE_EMBED: {
        uint32_t ids[QG_CHUNK*16];
#ifdef QX_OPPO_PRODUCTION
        if (no || p.flag!=1 || bytes!=g->count*16*136) return -1;
#else
        if (no || p.flag>1 || bytes!=g->count*(p.flag?16*136:QG_H*4)) return -1;
#endif
        if (p.flag) ple_rows(g,ids);
        for (unsigned j=0;j<g->count;++j) {
            if (p.flag) {
                if (qx_dsp_decode_f32(8,data+j*16*136,QG_H,g->rows[j].mixed)) return -1;
                for (unsigned h=0;h<16;++h) remember_ple(g,ids[j*16+h],data+(j*16+h)*136);
            } else memcpy(g->rows[j].mixed,w+j*QG_H,QG_H*4);
        }
        return 0;
    }
    case QG_PLE:
        if (no || bytes!=(3+4)*QG_X*4) return -1;
        return ple(g,w);
    case QG_ROUTER:
        if (bytes!=(QG_EXPERTS+1)*QG_H*4 || no!=(g->slab?0:QG_TOP*g->count*4)) return -1;
        if (g->slab && (g->slab->stage!=SLAB_PANEL_ACTIVE || p.layer!=g->slab->layer)) return -1;
        route(g,w,no?output:NULL);
        if (g->slab) g->slab->stage=SLAB_ROUTED;
        return 0;
#ifndef QX_OPPO_PRODUCTION
    case QG_EXPERT:
        if (no || p.id>256 || bytes!=3u*2*512*QG_H) return -1;
        return expert(ctx,g,p.id,(const uint16_t *)data,0);
    case QG_DIAGNOSTIC: return bytes ? -1 : diagnostic(g,&p,output,no);
#endif
    case QG_ARGMAX:
        if (g->mtp && g->mtp->verifying) {
            if (bytes || no!=4*g->count || g->count>5 || g->logit_rows!=QG_VOCAB) return -1;
            memcpy(output,g->mtp->picks,no);return 0;
        }
        if (bytes || no!=sizeof(uint32_t) || g->logit_rows!=QG_VOCAB) return -1;
        memcpy(output,&g->next_token,no); return 0;
#ifndef QX_OPPO_PRODUCTION
    case QG_READ:
        if (bytes || no!=g->count*QG_X*4) return -1;
        for (unsigned j=0; j<g->count; ++j) memcpy((float *)output+j*QG_X,g->rows[j].hyper,QG_X*4);
        return 0;
#endif
    case QG_END:
        if (bytes || no) return -1;
        for (unsigned layer=g->first; layer<=g->last; ++layer) if (g->indexed[layer]!=g->pos+g->count) return -1;
        if (g->mtp) for (unsigned j=0;j<g->count;++j)
            if (mtp_save_anchor(g,g->pos+j,g->rows[j].hyper)) return -2;
        for (unsigned j=0; j<g->count; ++j) { unsigned t=g->rows[j].token; g->previous[1]=t==QG_EOS ? QG_EOS : g->previous[0]; g->previous[0]=t; }
        g->pos+=g->count; g->active=0; return 0;
    default: return -1;
    }
}

#include "slab_dsp.inc"
#include "resident_dsp.inc"
