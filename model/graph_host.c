#define _POSIX_C_SOURCE 200809L
#include "qx_k_panel.h"
#include "qx_model.h"
#include "qx_pack.h"
#include "routed_cache.h"
#include "graph_wire.h"
#include <stdio.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef QX_PREFILL_PROFILE
#include "prefill_profile.h"
#endif

typedef struct { unsigned key, bytes, group; } host_bank;
typedef struct routed_pool routed_pool;
static void close_routed_pool(qx_model *m);
static void clean_slot(const uint8_t *p,unsigned bytes);
typedef struct { const qx_tensor *tensor; uint64_t offset; unsigned bytes; } fixed_source;
typedef struct {
    qg_bank_spec spec;
    fixed_source source[4];
    unsigned bytes,parts,window,offset;
} fixed_record;
typedef struct {
    fixed_record pending,records[QG_FIXED_SLOTS];
    unsigned count,target_count;
} fixed_catalog;
static _Atomic unsigned next_epoch=1;
struct qx_model {
    qx_weights *trunk;
    const qx_tensor *embedding,*ple_table;
    qx_hmx *hmx;
    uint8_t *packet;
    unsigned context, first, last, layer, count, position;
    int failed, recording;
    unsigned plan_count, epoch, mtp, draft_pos, verifying;
    unsigned mtp_target_only_at;
    const qx_df_pack *df;
    qx_hmx_bank *df_windows[QX_DF_SECTIONS];
    unsigned df_pos,df_disabled,df_fixed,df_full_head,df_target_logits;
    unsigned fixed_prepared;
    fixed_catalog *catalog;
    struct fixed_load *loading;
    qx_hmx_bank *windows[QG_WINDOWS], *route_stage;
    int stage_disabled,mtp_map_staging,route_stage_pending;
    routed_pool *readers;
    int readers_disabled;
    uint32_t draft_ids[QG_CONTEXT];
    qg_instruction *plan;
    unsigned param_ordinals[QG_TENSORS][4];
    uint32_t *next;
    qx_pack *pack;
    routed_cache cache;
    /* Cache slots that the DSP may read until the reply to the last resume. */
    struct { routed_slot *slot; uint32_t generation; } pins[QG_RESUME_REFS];
    unsigned pin_count;
    host_bank bank[QG_BANKS];
    uint64_t bank_bytes[2], copy_bytes[QG_COPY_GROUPS];
    uint64_t rpc_count,matrix_rpc_count;
    qx_model_stats stats;
#ifdef QX_PREFILL_PROFILE
    qx_prefill_profile *profile;
#endif
};

#ifdef QX_PREFILL_PROFILE
void qx_model_set_prefill_profile(qx_model *model,qx_prefill_profile *profile) {
    model->profile=profile;
    qx_hmx_set_prefill_profile(model->hmx,profile);
}
#endif

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec+1e-9*t.tv_nsec;
}
static void *payload(qx_model *m) { return m->packet+sizeof(qg_request); }
static int free_cache(qx_model *m) {
    int failed=0;
    for (unsigned l=0;l<40;++l) if (m->cache.arena[l]) {
        int rc=qx_hmx_extended_free(m->cache.arena[l],m->cache.fd[l],routed_cache_extent(&m->cache,l));
        if (rc) { if (!failed) failed=rc; }
        else m->cache.arena[l]=NULL;
    }
    return failed;
}
/* One extent per layer, fixed for the lifetime of the DSP graph. Reserve
   4 GiB for fixed windows, the optional draft, state, slabs and Android.
   The default ceiling holds about 102 v5 records per layer on average. */
static unsigned cache_layer_mib(void) {
    const char *setting=getenv("QX_EXPERT_CACHE_MIB");
    if (setting && *setting) {
        size_t len=strlen(setting);
        if (len>4 || strspn(setting,"0123456789")!=len) return 0;
        unsigned mib=(unsigned)strtoul(setting,NULL,10);
        return mib>=720 && mib<=5760 && !(mib%40)?mib/40:0;
    }
    FILE *f=fopen("/proc/meminfo","r");
    if (!f) return 51;
    char line[160];
    unsigned long long kib=0;
    int found=0;
    while (fgets(line,sizeof(line),f))
        if (sscanf(line,"MemAvailable: %llu kB",&kib)==1) { found=1;break; }
    fclose(f);
    if (!found) return 51;
    unsigned long long available=kib/1024;
    if (available<=4096+720) return 18;
    if (available>=4096+4480) return 112;
    return (unsigned)(available-4096)/40;
}
/* A larger working set benefits more from an extra slot at some layers
   than at others. tests/model/loopback/cache-profile.py generates these
   two v5 allocations from target-only reuse distances. Interpolate between
   them and the equal splits at 26 and 144 MiB. Carry the remainder so
   every intermediate budget sums to exactly 40*mean MiB. */
static void size_cache_extents(routed_cache *c,unsigned mean,int balanced) {
    static const uint8_t medium[40]={
        118,94,94,70,94,78,58,70,82,70,70,70,70,82,106,58,58,70,94,58,
        58,70,66,70,46,70,82,70,58,70,70,66,58,66,58,70,58,58,70,82};
    static const uint8_t large[40]={
        144,130,130,106,126,114,94,102,110,102,90,102,114,118,144,94,94,106,142,78,
        82,106,106,106,82,106,130,102,110,118,118,106,94,118,122,130,118,112,130,144};
    c->budget=(size_t)40*mean<<20;
    memset(c->extent,0,sizeof(c->extent));
    if (!balanced) return;
    unsigned lo=mean<=72?26:mean<=112?72:112;
    unsigned hi=mean<=72?72:mean<=112?112:144;
    unsigned carry=0;
    for (unsigned l=0;l<40;++l) {
        unsigned a=lo==26?26:lo==72?medium[l]:large[l];
        unsigned b=hi==144?144:hi==112?large[l]:medium[l];
        carry+=(hi-mean)*a+(mean-lo)*b;
        c->extent[l]=(carry/(hi-lo))<<20;
        carry%=hi-lo;
    }
}
static int open_cache(qx_model *m) {
    unsigned share=cache_layer_mib();
    if (!share) {
        fprintf(stderr,"QX_EXPERT_CACHE_MIB must be a multiple of 40 from 720 to 5760\n");
        return -1;
    }
    int balanced=share>26 && share<144 && !strcmp(qx_pack_variant(m->pack),"dense-q3k");
    for (;;) {
        size_cache_extents(&m->cache,share,balanced);
        unsigned layer=0;
        int rc=0;
        for (;layer<40;++layer) {
            void *arena=NULL;
            rc=qx_hmx_extended_alloc(m->hmx,routed_cache_extent(&m->cache,layer),&arena,&m->cache.fd[layer]);
            if (rc) break;
            m->cache.arena[layer]=arena;
        }
        if (!rc) {
            fprintf(stderr,"expert_cache_mib=%u mean_layer_mib=%u split=%s\n",
                    40*share,share,balanced?"profiled":"equal");
            return 0;
        }
        fprintf(stderr,"expert_cache_map_failed layer=%u layer_mib=%u rc=0x%x\n",
                layer,routed_cache_extent(&m->cache,layer)>>20,rc);
        /* No reference has been sent to the DSP yet. A later retry must
           unmap every partial extent at its original size first. */
        if (free_cache(m) || share==18) return -2;
        /* A per-FD limit may allow the same budget with equal extents. */
        if (balanced) { balanced=0;continue; }
        static const unsigned fallback[]={112,80,64,51,26,18};
        for (unsigned i=0;i<sizeof(fallback)/sizeof(*fallback);++i)
            if (fallback[i]<share) { share=fallback[i];break; }
    }
}
static int send_rpc(qx_model *m,unsigned op,const void *in,size_t bytes,void *out,size_t size) {
    double start=now();
    ++m->rpc_count;
    if (op==QG_COMPACT_MATRIX) ++m->matrix_rpc_count;
    int rc=qx_hmx_command(m->hmx,op,in,bytes,out,size);
    m->stats.rpc_seconds+=now()-start;
    if (rc) fprintf(stderr,"graph op=%u layer=%u pos=%u rc=%d\n",op,m->layer,m->position,rc);
    return rc;
}
static int rpc(qx_model *m,unsigned op,qg_request p,size_t bytes,void *out,size_t size) {
    if (!m->catalog) {
        memcpy(m->packet,&p,sizeof(p));
        return send_rpc(m,op,m->packet,sizeof(p)+bytes,out,size);
    }
    if (!m->recording) return 0;
    switch (op) {
    case QG_COMPACT_MATRIX:
        if (p.flag) p.flag=2;
        break;
    case QG_COMPACT_PARAM: p.flag=0; break;
    case QG_COMPACT_EXPERT: p=(qg_request){.layer=p.layer}; break;
    case QG_PLE_ROWS: case QG_HC_DOWN: case QG_HC_MIX: case QG_INJECT: break;
    default: return 0;
    }
    if (m->plan_count>=QG_PLAN_LIMIT) return -1;
    m->plan[m->plan_count++]=(qg_instruction){op,p};
    return 0;
}
#ifdef QX_PREFILL_PROFILE
int qx_model_prefill_capture(qx_model *m,unsigned layer,qg_prefill_capture *out) {
    if (!m || m->failed) return -1;
    return rpc(m,QG_PREFILL_CAPTURE,(qg_request){.layer=layer},0,out,out?sizeof(*out):0);
}
#endif
#define TRY(expr) do { int rc_=(expr); if (rc_) return rc_; } while (0)

static const qx_tensor *tensor(qx_model *m,const char *suffix,int global) {
    char name[96];
    if (global) snprintf(name,sizeof(name),"%s",suffix);
    else snprintf(name,sizeof(name),"blk.%u.%s",m->layer,suffix);
    const qx_tensor *t=qx_weights_find(m->trunk,name);
    if (!t) fprintf(stderr,"missing tensor %s\n",name);
    return t;
}
/* The GGUF type that the DSP receives for a matrix of a pack layout. */
static unsigned matrix_type(const qx_tensor *t) {
    return t->type==QX_TYPE_Q8_0_TILED ? 8 : t->type==QX_TYPE_Q5_K_HEAD ? 13 : t->type;
}
/* Only a fixed window takes tiled Q8_0 and Q5_K head windows of a matrix as they are in the pack.
   An uploaded matrix record gets GGUF rows. Rows start at first, a multiple of 32 (1024 for the head). */
static int upload_rows(const qx_tensor *t,unsigned first,unsigned rows,uint8_t *data) {
    if (t->type!=QX_TYPE_Q8_0_TILED && t->type!=QX_TYPE_Q5_K_HEAD) return 0;
    size_t bytes=(size_t)rows*t->row_bytes;
    uint8_t *gguf=malloc(bytes);
    if (!gguf) return -2;
    int rc=0;
    if (t->type==QX_TYPE_Q8_0_TILED) qx_k_tile_rows(8,rows,t->dims[0],data,gguf,0);
    else for (unsigned r=0;r<rows && !rc;r+=QX_Q5_HEAD_WINDOW) {
        qx_q5_head_window w={QX_Q5_HEAD_V1,first+r,rows-r<QX_Q5_HEAD_WINDOW?rows-r:QX_Q5_HEAD_WINDOW};
        size_t n=qx_q5_head_bytes(&w);
        rc=!n || qx_q5_head_decode(&w,data+(size_t)r*t->row_bytes,n,gguf+(size_t)r*t->row_bytes,n);
    }
    if (!rc) memcpy(data,gguf,bytes);
    free(gguf);
    return rc?-1:0;
}
static int read_compact_source(const qx_model *m,qx_model_stats *stats,const qx_weights *file,
                               const qx_tensor *t,uint64_t offset,unsigned layer,unsigned expert,
                               void *out,size_t bytes) {
    double start=now();
    int rc=t ? qx_weights_raw(file,t,offset,out,bytes) : qx_pack_read(m->pack,layer,expert,out,bytes);
    if (!rc) {
        stats->compact_read_seconds+=now()-start;
        stats->compact_read_bytes+=bytes;
        if (t?(file==m->trunk && t->rank!=3 && t!=m->embedding):expert==QG_EXPERTS)
            stats->fixed_read_bytes+=bytes;
    }
    return rc;
}

static int compact_read(qx_model *m,qx_weights *file,const qx_tensor *t,uint64_t offset,unsigned expert,void *out,size_t bytes) {
    if (m->catalog) {
        fixed_record *r=&m->catalog->pending;
        if (r->parts>=4 || bytes>QX_HMX_SLOT_BYTES-r->bytes) return -1;
        r->source[r->parts++]=(fixed_source){t,offset,(unsigned)bytes};r->bytes+=bytes;return 0;
    }
#ifdef QX_PREFILL_PROFILE
    double before=m->stats.compact_read_seconds;
#endif
    int rc=read_compact_source(m,&m->stats,file,t,offset,m->layer,expert,out,bytes);
#ifdef QX_PREFILL_PROFILE
    if (m->profile) m->profile->storage_s+=m->stats.compact_read_seconds-before;
#endif
    return rc;
}

/* Parameter records put F32 values first and BF16 values last. */
static unsigned pack_router(qg_bank_spec *spec,uint8_t *raw,unsigned bytes) {
    if (spec->kind!=QG_BANK_PARAM || spec->type[0]!=QG_ROUTER || !spec->cols) return bytes;
    for (unsigned i=0;i<spec->cols;++i) {
        uint32_t bits;
        memcpy(&bits,raw+4*i,4);
        if (bits&0xffffu) return bytes;
    }
    for (unsigned i=0;i<spec->cols;++i) {
        uint32_t bits;
        memcpy(&bits,raw+4*i,4);
        uint16_t high=bits>>16;
        memcpy(raw+2*i,&high,2);
    }
    memmove(raw+2*spec->cols,raw+4*spec->cols,2*(spec->rows-spec->cols));
    spec->cols=0;
    return 2*spec->rows;
}

static int read_ple(qx_model *m,const qx_tensor *t,const uint32_t *ids,unsigned n,void *out) {
    qx_row_io io; double start=now();
    int rc=n<=16 ? qx_weights_ple_rows(m->trunk,t,ids,n,out,136*n,&io) :
                   qx_weights_ple_panel(m->trunk,t,ids,n,out,136*n,&io);
    double elapsed=now()-start;
    m->stats.compact_read_seconds+=elapsed;m->stats.compact_read_bytes+=io.bytes;
#ifdef QX_PREFILL_PROFILE
    if (m->profile) m->profile->storage_s+=elapsed;
#endif
    m->stats.ple_read_ranges+=io.ranges;
    return rc;
}
static uint8_t *bank_data(qx_model *m) { return (uint8_t *)payload(m)+sizeof(qg_bank_spec); }
static int routed_key(unsigned key) { return key>=QG_DENSE_KEYS && (key-QG_DENSE_KEYS)%257!=256; }
static unsigned find_bank(qx_model *m,unsigned key) {
    unsigned first=routed_key(key)?QG_FIXED_SLOTS:0, end=first?QG_BANKS:QG_FIXED_SLOTS;
    for (unsigned i=first;i<end;++i) if (m->bank[i].bytes && m->bank[i].key==key) return i;
    return QG_BANKS;
}
static int evict(qx_model *m,unsigned scope) {
    uint32_t dropped[2];
    TRY(rpc(m,QG_COMPACT_DROP,(qg_request){.id=QG_BANKS,.flag=scope},0,dropped,sizeof(dropped)));
    if (dropped[0]>=QG_BANKS) return -1;
    unsigned routed=dropped[0]>=QG_FIXED_SLOTS;
    if (scope<2 && scope!=routed) return -1;
    host_bank *b=&m->bank[dropped[0]];
    if (!b->bytes || b->key!=dropped[1] || (scope>=2 && b->group!=scope-2)) return -1;
    m->copy_bytes[b->group]-=b->bytes;
    m->bank_bytes[routed]-=b->bytes;
    m->stats.compact_evicted_bytes+=b->bytes;
    if (!routed) ++m->stats.compact_fixed_evictions;
    b->bytes=0;
    ++m->stats.compact_evictions;
    return 0;
}
static int stage_fits(qx_model *m,unsigned bytes) {
    return !m->route_stage_pending && m->stats.fixed_windows && m->stats.fixed_windows<QG_WINDOWS &&
        bytes<=QG_ROUTED_STAGE;
}
static int begin_stage(qx_model *m,void **base) {
    if (!m->route_stage) {
        ++m->stats.weight_map_attempts;
        if (qx_hmx_bank_open(m->hmx,QG_ROUTED_STAGE,&m->route_stage)) return -1;
        if (++m->stats.weight_maps_live>m->stats.weight_maps_peak) m->stats.weight_maps_peak=m->stats.weight_maps_live;
        m->stats.mapped_live_bytes+=QG_ROUTED_STAGE+4096;
        if (m->stats.mapped_live_bytes>m->stats.mapped_peak_bytes) m->stats.mapped_peak_bytes=m->stats.mapped_live_bytes;
    }
    return qx_hmx_bank_begin(m->route_stage,base);
}
static int disable_stage(qx_model *m) {
    if (m->route_stage_pending) return -1;
    if (m->route_stage) {
        TRY(qx_hmx_bank_close(&m->route_stage));
        --m->stats.weight_maps_live;m->stats.mapped_live_bytes-=QG_ROUTED_STAGE+4096;
    }
    ++m->stats.routed_map_fallbacks;m->stage_disabled=1;
    return 0;
}
static int stage_upload(qx_model *m,unsigned slot,qg_bank_spec spec,unsigned raw_bytes,uint32_t *accepted) {
    qg_request p={.id=slot,.flag=1};
    qx_bank_span span;
    uint8_t cmd[sizeof(p)+sizeof(spec)+sizeof(span)];
    unsigned bytes=sizeof(spec)+raw_bytes;
    void *base=NULL;
    if (!begin_stage(m,&base)) {
        memcpy(base,payload(m),bytes);
        if (!qx_hmx_bank_publish(m->route_stage,bytes) && !qx_hmx_bank_slice(m->route_stage,0,bytes,&span)) {
            memcpy(cmd,&p,sizeof(p));memcpy(cmd+sizeof(p),&spec,sizeof(spec));
            memcpy(cmd+sizeof(p)+sizeof(spec),&span,sizeof(span));
            TRY(send_rpc(m,QG_COMPACT_UPLOAD,cmd,sizeof(cmd),accepted,sizeof(*accepted)));
            if (*accepted!=QG_STAGE_UNAVAILABLE) {
                if (*accepted==1) m->stats.routed_staged_bytes+=raw_bytes;
                return 0;
            }
        }
    }
    *accepted=QG_STAGE_UNAVAILABLE;
    return disable_stage(m);
}
static int upload(qx_model *m,qg_bank_spec spec,unsigned raw_bytes,unsigned *slot) {
    if (m->catalog) {
        fixed_catalog *c=m->catalog;fixed_record *pending=&c->pending;
        if (!pending->parts || pending->bytes!=raw_bytes || routed_key(spec.key) || c->count==QG_FIXED_SLOTS) return -1;
        pending->spec=spec;c->records[c->count++]=*pending;*pending=(fixed_record){0};*slot=0;return 0;
    }
    int routed=routed_key(spec.key);
    raw_bytes=pack_router(&spec,bank_data(m),raw_bytes);
    unsigned allocation=qg_param_expands(&spec)?spec.rows*4:raw_bytes;
    unsigned first=routed?QG_FIXED_SLOTS:0,end=routed?QG_BANKS:QG_FIXED_SLOTS;
    if (!raw_bytes || raw_bytes>QX_HMX_SLOT_BYTES-sizeof(qg_request)-sizeof(spec)) return -1;
    while (routed && m->bank_bytes[1]+allocation>QG_ROUTED_LIMIT) TRY(evict(m,1));
    unsigned i=first;
    while (i<end && m->bank[i].bytes) ++i;
    if (i==end) {
        TRY(evict(m,routed));
        for (i=first;m->bank[i].bytes;++i) {}
    }
    unsigned group=qg_copy_group(&spec);
    if (allocation>qg_copy_limit(group)) return -2;
    while (m->copy_bytes[group]+allocation>qg_copy_limit(group)) TRY(evict(m,2+group));
    memcpy(payload(m),&spec,sizeof(spec));
    for (;;) {
        uint32_t accepted=QG_STAGE_UNAVAILABLE;
        if (routed && m->mtp_map_staging && !m->stage_disabled && stage_fits(m,sizeof(spec)+raw_bytes))
            TRY(stage_upload(m,i,spec,raw_bytes,&accepted));
        if (accepted==QG_STAGE_UNAVAILABLE) {
            TRY(rpc(m,QG_COMPACT_UPLOAD,(qg_request){.id=i},sizeof(spec)+raw_bytes,&accepted,sizeof(accepted)));
            m->stats.compact_upload_bytes+=raw_bytes;
            if (routed) m->stats.routed_rpc_bytes+=raw_bytes;
            else m->stats.fixed_upload_bytes+=raw_bytes;
        }
        if (accepted==1) break;
        ++m->stats.compact_pressure_retries;
        if (accepted) return -1;
        /* DSP heap pressure takes routed bytes first. Every retry frees an occupied slot. */
        unsigned victim=m->copy_bytes[QG_COPY_ROUTED]?QG_COPY_ROUTED:
                        m->copy_bytes[QG_COPY_FIXED]?QG_COPY_FIXED:QG_COPY_HEAD;
        if (!m->copy_bytes[victim]) return -2;
        TRY(evict(m,2+victim));
    }
    m->bank[i].key=spec.key; m->bank[i].bytes=allocation; m->bank[i].group=group;
    m->copy_bytes[group]+=allocation;
    uint64_t total=m->copy_bytes[0]+m->copy_bytes[1]+m->copy_bytes[2];
    if (total>m->stats.copy_peak_bytes) m->stats.copy_peak_bytes=total;
    m->bank_bytes[routed]+=allocation;
    ++m->stats.compact_uploads;
    *slot=i;
    return 0;
}

static int compact_matrix(qx_model *m,const qx_tensor *t,unsigned src,unsigned dst,unsigned rows,unsigned cols,
                          int head,int draft_head) {
    if (!t->row_bytes || t->ordinal>=QG_TENSORS) return -1;
    unsigned cap=((QX_HMX_SLOT_BYTES-sizeof(qg_request)-sizeof(qg_bank_spec))/t->row_bytes)/32*32;
    if (head && cap>QG_HEAD_ROWS) cap=QG_HEAD_ROWS;
    if (!cap || (rows-1)/cap>=256) return -1;
    unsigned batch_end=0;
    for (unsigned start=0;start<rows;) {
        unsigned n=rows-start<cap?rows-start:cap, key=t->ordinal*256+start/cap;
        if (draft_head && matrix_type(t)==13 && t->row_bytes==QX_Q5_HEAD_ROW_BYTES &&
            cap==QG_HEAD_ROWS && m->stats.fixed_records && start==batch_end) {
            unsigned count=(rows-1-start)/cap+1;
            if (count>QG_DRAFT_HEAD_WINDOWS) count=QG_DRAFT_HEAD_WINDOWS;
            /* A missing mapping sends this full group through the legacy path. */
            batch_end=start+count*cap;
            uint32_t *slots=payload(m);
            unsigned i=0;
            for (;i<count;++i) {
                unsigned slot=find_bank(m,key+i),remaining=rows-start-i*cap;
                unsigned bytes=(remaining<cap?remaining:cap)*t->row_bytes;
                if (slot>=m->stats.fixed_records || m->bank[slot].bytes!=bytes) break;
                slots[i]=slot;
            }
            if (i==count) {
                TRY(rpc(m,QG_DRAFT_HEAD_BATCH,(qg_request){.layer=key,.start=start,.rows=count},
                        count*sizeof(*slots),NULL,0));
                m->stats.compact_head_windows+=count;
                start=batch_end;
                continue;
            }
        }
        unsigned bytes=n*t->row_bytes,slot=find_bank(m,key);
        if (slot==QG_BANKS) {
            qg_bank_spec spec={.key=key,.kind=head?QG_BANK_HEAD:QG_BANK_MATRIX,.type={matrix_type(t)},.rows=n,.cols=cols};
            TRY(compact_read(m,m->trunk,t,(uint64_t)start*t->row_bytes,0,bank_data(m),bytes));
            if (!m->catalog) TRY(upload_rows(t,start,n,bank_data(m)));
            TRY(upload(m,spec,bytes,&slot));
        }
        qg_request p={.id=slot,.layer=key,.src=src,.dst=dst,.start=start,.rows=n,.cols=cols,
                      .flag=head && (m->next || draft_head || m->catalog)?2:0};
        TRY(rpc(m,QG_COMPACT_MATRIX,p,0,NULL,0));
        if (head) ++m->stats.compact_head_windows;
        start+=cap;
    }
    return 0;
}

typedef struct {
    qg_bank_spec spec;
    const qx_tensor *tensor[3];
    unsigned bytes[3],total;
} expert_record;
static int describe_expert(qx_model *m,unsigned expert,expert_record *r) {
    *r=(expert_record){.spec={.key=qg_expert_key(m->layer,expert),.kind=QG_BANK_EXPERT}};
    const unsigned limit=QX_HMX_SLOT_BYTES-sizeof(qg_request)-sizeof(r->spec);
    /* The pack supplies routed experts of layers 0..39. The shared expert and layer 40 come from the set. */
    if (m->layer<40 && expert!=QG_EXPERTS) {
        qx_pack_record record;
        TRY(qx_pack_get(m->pack,m->layer,expert,&record));
        if (record.bytes>limit) return -1;
        r->total=record.bytes;
        for (unsigned i=0;i<3;++i) r->spec.type[i]=record.projection[i].type;
        return 0;
    }
    int shared=expert==QG_EXPERTS;
    static const char *names[]={"gate","up","down"};
    for (unsigned i=0;i<3;++i) {
        char name[64];
        snprintf(name,sizeof(name),"ffn_%s_%s.weight",names[i],shared?"shexp":"exps");
        const qx_tensor *t=tensor(m,name,0);
        unsigned rows=i==2?QG_H:512,cols=i==2?512:QG_H;
        if (!t || t->rank!=(shared?2u:3u) || t->dims[0]!=cols || t->dims[1]!=rows ||
            t->dims[2]!=(shared?1u:QG_EXPERTS) || t->row_bytes>(limit-r->total)/rows)
            return -1;
        r->bytes[i]=t->row_bytes*rows;r->tensor[i]=t;r->spec.type[i]=t->type;
        r->total+=r->bytes[i];
    }
    return 0;
}
static int ensure_expert(qx_model *m,unsigned expert,unsigned *result) {
    unsigned slot=find_bank(m,qg_expert_key(m->layer,expert));
    if (slot==QG_BANKS) {
        expert_record r;TRY(describe_expert(m,expert,&r));
        if (m->layer<40 && expert!=QG_EXPERTS) {
            /* Prefill reads seed the routed cache, because decode uses most of the same experts. */
            int hit=0;
            routed_slot *cached=NULL;
            if (!m->catalog) {
                ++m->cache.batch;
                cached=routed_cache_slot(&m->cache,m->layer,expert,r.total,&hit);
            }
            /* O_DIRECT cannot write a DMA-BUF slot, so a miss reaches the slot through the payload. */
            if (!hit) TRY(compact_read(m,NULL,NULL,0,expert,bank_data(m),r.total));
            if (cached && !hit) {
                memcpy(routed_cache_data(cached),bank_data(m),r.total);
                clean_slot(routed_cache_data(cached),r.total);
                cached->valid=1;
            }
            else if (cached) memcpy(bank_data(m),routed_cache_data(cached),r.total);
        } else {
            unsigned offset=0;
            for (unsigned i=0;i<3;++i) {
                uint64_t start=expert==QG_EXPERTS?0:(uint64_t)expert*r.bytes[i];
                TRY(compact_read(m,m->trunk,r.tensor[i],start,expert,bank_data(m)+offset,r.bytes[i]));
                offset+=r.bytes[i];
            }
        }
        TRY(upload(m,r.spec,r.total,&slot));
    }
    *result=slot;return 0;
}
static int compact_expert(qx_model *m,unsigned expert) {
    unsigned slot;
    TRY(ensure_expert(m,expert,&slot));
    TRY(rpc(m,QG_COMPACT_EXPERT,(qg_request){.id=slot,.layer=m->layer,.src=expert},0,NULL,0));
    ++m->stats.compact_experts;
    return 0;
}
static int projection(qx_model *m,const char *name,int global,unsigned src,unsigned dst,
                      unsigned rows,unsigned cols) {
    const qx_tensor *t=tensor(m,name,global);
    if (!t || t->rank!=2 || t->dims[0]!=cols || t->dims[1]!=rows) return -1;
    return compact_matrix(m,t,src,dst,rows,cols,global && rows==QG_VOCAB,0);
}

typedef struct { const char *name; unsigned rows,cols; } part;
static int parameter_request(qx_model *m,unsigned op,const part *parts,unsigned count,int global,
                             qg_request p,void *out,size_t no) {
    const qx_tensor *first=tensor(m,parts[0].name,global);
    if (!first || first->ordinal>=QG_TENSORS) return -1;
    unsigned key=first->ordinal*256,slot=find_bank(m,key);
    if (slot==QG_BANKS) {
        qg_bank_spec spec={.key=key,.kind=QG_BANK_PARAM,.type={op}};
        unsigned bytes=0;
        for (unsigned i=0;i<count;++i) {
            const qx_tensor *t=i?tensor(m,parts[i].name,global):first;
            unsigned rows=parts[i].rows,cols=parts[i].cols;
            if (!t || t->rank>2 || t->dims[0]!=cols || t->dims[1]!=rows ||
                (t->type!=0 && !(t->type==30 && i+1==count)) ||
                t->bytes>QX_HMX_SLOT_BYTES-sizeof(qg_request)-sizeof(spec)-bytes) return -1;
            if (i>=4 || t->ordinal>=QG_TENSORS) return -1;
            m->param_ordinals[first->ordinal][i]=t->ordinal+1;
            TRY(compact_read(m,m->trunk,t,0,0,bank_data(m)+bytes,t->bytes));
            bytes+=t->bytes; spec.rows+=rows*cols;
            if (t->type==0) spec.cols+=rows*cols;
        }
        TRY(upload(m,spec,bytes,&slot));
    }
    p.id=slot;p.src=op;p.start=key;p.layer=m->layer;
    return rpc(m,QG_COMPACT_PARAM,p,0,out,no);
}

static int parameters(qx_model *m,unsigned op,const part *parts,unsigned count,int global,void *out,size_t no) {
    return parameter_request(m,op,parts,count,global,(qg_request){0},out,no);
}
static int mixer(qx_model *m,const char *kind,int final) {
    char norm[64],down[64],up[64];
    snprintf(norm,sizeof(norm),"%s_norm.weight",kind);
    snprintf(down,sizeof(down),"%s_%s.weight",kind,final ? "down" : "down_inject");
    snprintf(up,sizeof(up),"%s_up.weight",kind);
    int global=final && !strcmp(kind,"output_hc");
    part weights={norm,1,QG_X};
    TRY(parameters(m,QG_HC_NORM,&weights,1,global,NULL,0));
    TRY(projection(m,down,global,NORMAL,DOWN,final ? 256 : 260,QG_X));
    TRY(rpc(m,QG_HC_DOWN,(qg_request){0},0,NULL,0));
    TRY(projection(m,up,global,DOWN,MIX_UP,QG_X,256));
    /* The checkpoint names outputs 19,23,...,35. Capture the next layer's
       2048-wide attention input after mixing its four residual streams. */
    qg_request mix={0};
    if (m->df && m->layer>=20 && m->layer<=36 && !(m->layer%4) && !strcmp(kind,"hc_attn")) {
        mix.layer=m->layer;
        mix.flag=1+(m->layer-20)/4;
    }
    return rpc(m,QG_HC_MIX,mix,0,NULL,0);
}
static int linear_attention(qx_model *m) {
    static const part weights[]={ {"ssm_conv1d.weight",8192,4},{"ssm_a",1,32},{"ssm_dt.bias",1,32},{"ssm_norm.weight",1,128} };
    TRY(projection(m,"attn_qkv_gate.weight",0,MIXED,QKV,12288,QG_H));
    TRY(projection(m,"ssm_beta_alpha.weight",0,MIXED,BETA_ALPHA,64,QG_H));
    TRY(parameters(m,QG_GDN,weights,4,0,NULL,0));
    return projection(m,"ssm_out.weight",0,CORE,RESULT,QG_H,4096);
}
static int sparse_attention(qx_model *m,int append) {
    static const part weights[]={ {"attn_q_norm.weight",1,256},{"attn_k_norm.weight",1,256},
                                  {"indexer.q_norm.weight",1,128},{"indexer.k_norm.weight",1,128} };
    if (!append) TRY(projection(m,"attn_q.weight",0,MIXED,QKV,8192,QG_H));
    TRY(projection(m,"attn_k.weight",0,MIXED,KEY,512,QG_H));
    TRY(projection(m,"attn_v.weight",0,MIXED,VALUE,512,QG_H));
    if (!append) TRY(projection(m,"indexer.q_proj.weight",0,MIXED,INDEX_Q,512,QG_H));
    TRY(projection(m,"indexer.k_proj.weight",0,MIXED,INDEX_K,128,QG_H));
    qg_request p={0};
    if (append) { p.flag=QG_QSA_APPEND;p.rows=m->draft_pos; }
    TRY(parameter_request(m,QG_QSA,weights,4,0,p,NULL,0));
    if (append) return 0;
    return projection(m,"attn_output.weight",0,CORE,RESULT,QG_H,4096);
}
static int per_layer_embedding(qx_model *m) {
    static const part weights[]={ {"ple_norm_key.weight",1,QG_X},{"ple_norm_query.weight",1,QG_X},
                                  {"ple_norm_conv.weight",1,QG_X},{"ple_conv1d.weight",QG_X,4} };
    if (m->catalog) TRY(rpc(m,QG_PLE_ROWS,(qg_request){0},0,NULL,0));
    else {
        uint32_t ids[QG_CHUNK*16];
        TRY(rpc(m,QG_PLE_ROWS,(qg_request){0},0,ids,m->count*16*4));
        TRY(read_ple(m,m->ple_table,ids,m->count*16,payload(m)));
        m->stats.ple_rows+=16*m->count;
        TRY(rpc(m,QG_PLE_EMBED,(qg_request){.flag=1},m->count*16*136,NULL,0));
    }
    TRY(projection(m,"ple_key.weight",0,MIXED,MIX_UP,QG_X,QG_H));
    TRY(projection(m,"ple_value.weight",0,MIXED,VALUE,QG_H,QG_H));
    return parameters(m,QG_PLE,weights,4,0,NULL,0);
}
static int route_panel(qx_model *m,uint32_t *ids) {
    static const part router[]={ {"ffn_gate_inp.weight",256,QG_H},{"ffn_gate_inp_shexp.weight",1,QG_H} };
    return parameters(m,QG_ROUTER,router,2,0,ids,ids?m->count*QG_TOP*4:0);
}
static int mixture(qx_model *m) {
    uint32_t ids[QG_CHUNK*QG_TOP];
    uint8_t needed[257]={0};
    TRY(route_panel(m,ids));
    for (unsigned i=0; i<m->count*QG_TOP; ++i) { if (ids[i]>=256) return -1; needed[ids[i]]=1; }
    needed[256]=1;
    for (unsigned e=0; e<257; ++e) if (needed[e]) {
        TRY(compact_expert(m,e));
        ++m->stats.expert_sets;
    }
    return 0;
}

int qx_model_open(qx_model **out,qx_pack *pack,qx_hmx *hmx,unsigned context,unsigned first,unsigned last) {
    if (!out) return -1;
    *out=NULL;
    qx_weights *trunk=qx_pack_weights(pack);
    if (!hmx || !trunk || context!=QG_CONTEXT || first || last!=39) return -1;
    if (qx_weights_count(trunk)!=QG_TENSORS) return -1;
    const qx_tensor *embedding=qx_weights_find(trunk,"token_embd.weight"),
                    *ple_table=qx_weights_find(trunk,"per_layer_token_embd.weight");
    if (!embedding || embedding->rank!=2 || embedding->type!=8 || embedding->dims[0]!=QG_H ||
        embedding->dims[1]!=QG_VOCAB || embedding->row_bytes!=QG_H/32*34 ||
        !ple_table || ple_table->rank!=2 || ple_table->type!=8 || ple_table->dims[0]!=128 ||
        ple_table->dims[1]!=160003584 || ple_table->row_bytes!=136) return -1;
    qx_model *m=calloc(1,sizeof(*m));
    if (!m) return -2;
    m->packet=malloc(QX_HMX_SLOT_BYTES);
    if (!m->packet) { free(m); return -2; }
    m->trunk=trunk; m->hmx=hmx; m->context=context; m->first=first; m->last=last;
    m->embedding=embedding; m->ple_table=ple_table; m->pack=pack;
    fprintf(stderr,"compact_expert_source=pack pack_variant=%s\n",qx_pack_variant(pack));
    int rc=open_cache(m);
    if (rc) { free(m->packet); free(m); return rc; }
    rc=qx_hmx_reset(hmx);
    if (!rc) rc=rpc(m,QG_INIT,(qg_request){.rows=context,.layer=first,.id=last,.flag=1},0,NULL,0);
    if (rc) { free_cache(m); free(m->packet); free(m); return rc; }
    qx_weights_advise_ple_random(trunk);
    *out=m; return 0;
}
int qx_model_close(qx_model *m) {
    if (!m) return 0;
    m->failed=1;
    close_routed_pool(m);
    /* After a failed reset the DSP can still run a command that reads the banks. A queue stop that is not
       busy confirms that it stopped, and releases its bank leases. Without that confirmation the banks stay mapped. */
    int rc=qx_hmx_reset(m->hmx);
    if (rc && qx_hmx_stop(m->hmx) && qx_hmx_stop(m->hmx)) return rc;
    int closed=qx_hmx_bank_close(&m->route_stage);
    if (!rc) rc=closed;
    for (unsigned i=0;i<QG_WINDOWS;++i) {
        closed=qx_hmx_bank_close(&m->windows[i]);
        if (!rc) rc=closed;
    }
    for (unsigned i=0;i<QX_DF_SECTIONS;++i) {
        closed=qx_hmx_bank_close(&m->df_windows[i]);
        if (!rc) rc=closed;
    }
    /* A caller retries a failed close with the same model. */
    if (rc) return rc;
    /* The reset above closed the DSP graph, which unmapped the extended arenas. */
    TRY(free_cache(m));
    free(m->plan); free(m->packet); free(m); return 0;
}
int qx_model_dsp_memory(qx_model *m,uint64_t *retained_bytes,uint64_t *peak_bytes) {
    if (!m || !retained_bytes || !peak_bytes) return -1;
    uint64_t memory[2];
    TRY(rpc(m,QG_MEMORY,(qg_request){0},0,memory,sizeof(memory)));
    *retained_bytes=memory[0]; *peak_bytes=memory[1]; return 0;
}
int qx_model_dsp_vtcm(qx_model *m,uint64_t *peak) {
    if (!m || !peak) return -1;
    return rpc(m,QG_MEMORY,(qg_request){0},0,peak,sizeof(*peak));
}
qx_model_stats qx_model_get_stats(const qx_model *m) {
    if (!m) return (qx_model_stats){0};
    qx_model_stats stats=m->stats;
    stats.routed_source_bytes=m->cache.read_bytes;
    return stats;
}

static int layer_prefix(qx_model *m) {
    if (m->layer==1) TRY(per_layer_embedding(m));
    TRY(mixer(m,"hc_attn",0));
    TRY(m->layer%4==3 ? sparse_attention(m,0) : linear_attention(m));
    TRY(rpc(m,QG_INJECT,(qg_request){0},0,NULL,0));
    return mixer(m,"hc_ffn",0);
}

static int output_head(qx_model *m) {
    TRY(mixer(m,"output_hc",1));
    TRY(projection(m,"output.weight",1,MIXED,RESULT,QG_VOCAB,QG_H));
    if (m->next) TRY(rpc(m,QG_ARGMAX,(qg_request){0},0,m->next,(m->verifying?m->count:1)*sizeof(*m->next)));
    return 0;
}

#include "fixed_host.inc"

/* The DSP takes BF16 embedding rows. Round each Q8_0 value to nearest even. */
static int read_embedding(qx_model *m,uint32_t id,uint8_t *out) {
    const qx_tensor *t=m->embedding;
    uint8_t row[QG_H/32*34];
    float values[QG_H];
    if (id>=t->dims[1] || compact_read(m,m->trunk,t,(uint64_t)id*t->row_bytes,0,row,sizeof(row))) return -1;
    for (unsigned i=0;i<QG_H;++i) {
        const uint8_t *block=row+i/32*34;
        __fp16 d; memcpy(&d,block,2);
        values[i]=(float)d*(float)(int8_t)block[2+i%32];
    }
    for (unsigned i=0;i<QG_H;++i) {
        uint32_t bits; memcpy(&bits,values+i,4);
        uint16_t bf=(uint16_t)((bits+0x7fffu+((bits>>16)&1u))>>16);
        memcpy(out+2*i,&bf,2);
    }
    return 0;
}
static int compact_embeddings(qx_model *m,const uint32_t *ids,unsigned count) {
    uint32_t *words=payload(m); memcpy(words,ids,count*sizeof(*ids));
    uint8_t *inputs=(uint8_t *)(words+count);
    for (unsigned i=0;i<count;++i) TRY(read_embedding(m,ids[i],inputs+i*QG_EMBED_BYTES));
    return 0;
}
static int forward(qx_model *m,const uint32_t *ids) {
    TRY(prepare_fixed(m,0));
    unsigned count=m->count;
    TRY(compact_embeddings(m,ids,count));
    TRY(rpc(m,QG_BEGIN,(qg_request){.rows=count,.flag=2},count*(4+QG_EMBED_BYTES),NULL,0));
    for (m->layer=m->first; m->layer<=m->last; ++m->layer) {
        TRY(layer_prefix(m));
        TRY(mixture(m));
        TRY(rpc(m,QG_INJECT,(qg_request){0},0,NULL,0));
    }
    if (m->next) TRY(output_head(m));
    return rpc(m,QG_END,(qg_request){0},0,NULL,0);
}
int qx_model_forward(qx_model *m,const uint32_t *ids,unsigned count,const float *hyper,float *output,float *logits) {
    if (hyper || output || logits) return -1;
    if (!m || m->failed || !ids || !count || count>QG_CHUNK || count>m->context-m->position) return -1;
    for (unsigned i=0; i<count; ++i) if (ids[i]>=QG_VOCAB) return -1;
    m->count=count;
    if (m->mtp || m->df) memcpy(m->draft_ids+m->position,ids,count*4);
    int rc=forward(m,ids);
    if (rc) m->failed=1; else m->position+=count;
    return rc;
}

#include "resident_host.inc"

static int publish_plan(qx_model *m) {
    if (m->epoch) return 0;
    unsigned epoch=atomic_load(&next_epoch);
    do {
        if (epoch==UINT32_MAX) { m->failed=1; return -1; }
    } while (!atomic_compare_exchange_weak(&next_epoch,&epoch,epoch+1));
    size_t bytes=m->plan_count*sizeof(*m->plan);
    memcpy(payload(m),m->plan,bytes);
    int rc=rpc(m,QG_INSTALL_PLAN,(qg_request){.rows=m->plan_count,.id=epoch,.flag=1},bytes,NULL,0);
    if (!rc) m->epoch=epoch;
    else m->failed=1;
    return rc;
}

int qx_model_predict(qx_model *m,const uint32_t *ids,unsigned count,float *trace_logits,uint32_t *next) {
    if (trace_logits) return -1;
    if (!m || m->failed || !ids || !next || !count ||
        count>QG_CHUNK || count>m->context-m->position) return -1;
    if (m->epoch && count==1) {
        if (*ids>=QG_VOCAB) return -1;
        if (m->mtp || m->df) m->draft_ids[m->position]=*ids;
        uint64_t hits=m->cache.hits,misses=m->cache.misses,hit_bytes=m->cache.hit_bytes,read_bytes=m->cache.read_bytes;
        int rc=resident_plan(m,QG_DECODE_START,ids,1,next,NULL);
        fprintf(stderr,"expert_cache_pos=%u budget_bytes=%zu hits=%llu misses=%llu hit_bytes=%llu source_read_bytes=%llu rc=%d\n",
                    m->position,m->cache.budget,(unsigned long long)(m->cache.hits-hits),
                    (unsigned long long)(m->cache.misses-misses),(unsigned long long)(m->cache.hit_bytes-hit_bytes),
                    (unsigned long long)(m->cache.read_bytes-read_bytes),rc);
        if (rc) m->failed=1;
        else ++m->position;
        return rc;
    }
    m->next=next;
    int rc=qx_model_forward(m,ids,count,NULL,NULL,NULL);
    m->next=NULL;
    return rc?rc:publish_plan(m);
}


static int df_project_committed(qx_model *m);
#include "slab_host.inc"

#include "mtp_host.inc"
#include "dflash_host.inc"
