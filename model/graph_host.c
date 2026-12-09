#define _POSIX_C_SOURCE 200809L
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

typedef struct { unsigned key, bytes, group; qx_hmx_bank *mapped; } host_bank;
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
    qx_weights *trunk, *ple;
    const qx_tensor *embedding,*ple_table;
    qx_hmx *hmx;
    uint8_t *packet;
    unsigned context, first, last, layer, count, position;
    int failed, mapped, recording;
    unsigned plan_count, epoch, mtp, draft_pos, verifying;
    unsigned fixed_prepared;
    fixed_catalog *catalog;
    qx_hmx_bank *windows[QG_WINDOWS], *route_stage;
    int stage_disabled,mtp_map_staging;
    uint32_t mtp_ids[QG_CONTEXT];
    qg_instruction *plan;
    unsigned param_ordinals[911][4];
    uint32_t *next;
    qx_pack *pack;
    routed_cache cache;
    host_bank bank[QG_BANKS];
    uint64_t bank_bytes[2], copy_bytes[QG_COPY_GROUPS];
    unsigned map_attempts[QG_COPY_GROUPS];
#ifndef QX_OPPO_PRODUCTION
    int compact,fixed_enabled,routed_map,routed_batch,stage_requested;
    const char *trace, *prefill_trace;
#endif
    qx_model_stats stats;
};

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec+1e-9*t.tv_nsec;
}
static void *payload(qx_model *m) { return m->packet+sizeof(qg_request); }
static int send_rpc(qx_model *m,unsigned op,const void *in,size_t bytes,void *out,size_t size) {
    double start=now();
    int rc=qx_hmx_command(m->hmx,op,in,bytes,out,size);
    m->stats.rpc_seconds+=now()-start;
    if (rc) fprintf(stderr,"graph op=%u layer=%u pos=%u rc=%d\n",op,m->layer,m->position,rc);
    return rc;
}
static int rpc(qx_model *m,unsigned op,qg_request p,size_t bytes,void *out,size_t size) {
    if (m->catalog) return 0;
    memcpy(m->packet,&p,sizeof(p));
    int rc=send_rpc(m,op,m->packet,sizeof(p)+bytes,out,size);
    if (rc || !m->recording) return rc;
    if (op==QG_SLAB_EXPERT) op=QG_COMPACT_EXPERT;
    if (op==QG_SLAB_ADVANCE) op=QG_INJECT;
    switch (op) {
    case QG_COMPACT_MATRIX:
        if (p.flag) p.flag=2;
        break;
    case QG_COMPACT_PARAM: p.flag=0; break;
    case QG_COMPACT_EXPERT:
        if (m->plan_count && m->plan[m->plan_count-1].op==op) return 0;
        p=(qg_request){.layer=p.layer}; break;
    case QG_PLE_ROWS: case QG_HC_DOWN: case QG_HC_MIX: case QG_INJECT: break;
    default: return 0;
    }
    if (m->plan_count>=QG_PLAN_LIMIT) return -1;
    m->plan[m->plan_count++]=(qg_instruction){op,p};
    return 0;
}
#define TRY(expr) do { int rc_=(expr); if (rc_) return rc_; } while (0)

#ifdef QX_OPPO_PRODUCTION
static int compact_enabled(const qx_model *m) { (void)m; return 1; }
static int windows_enabled(const qx_model *m) { (void)m; return 1; }
static int trace_enabled(const qx_model *m) { (void)m; return 0; }
static int tracing(const qx_model *m) { (void)m; return 0; }
static int save(qx_model *m,const char *label,const void *data,size_t bytes) { return 0; }
static int capture(qx_model *m,const char *name,unsigned kind,unsigned src,unsigned offset,unsigned width,size_t count) { return 0; }
static int last_vector(qx_model *m,const char *name,unsigned src,unsigned width) { return 0; }
static int cache_trace(qx_model *m) { return 0; }
#else
static int compact_enabled(const qx_model *m) { return m->compact; }
static int windows_enabled(const qx_model *m) { return m->fixed_enabled; }
static int trace_enabled(const qx_model *m) { return m->trace!=NULL; }
static int tracing(const qx_model *m) { return m->trace || m->prefill_trace; }
void qx_model_trace(qx_model *m,const char *directory) { if (m) m->trace=directory; }
void qx_model_prefill_trace(qx_model *m,const char *directory) { if (m) m->prefill_trace=directory; }
static int save(qx_model *m,const char *label,const void *data,size_t bytes) {
    const char *directory=m->trace ? m->trace : m->prefill_trace;
    if (!directory) return 0;
    char path[4096];
    int n=snprintf(path,sizeof(path),"%s/pos%u.layer%u.%s",directory,m->position,m->layer,label);
    if (n<0 || (size_t)n>=sizeof(path)) return -1;
    FILE *f=fopen(path,"wb"); if (!f) return -1;
    int rc=bytes && fwrite(data,1,bytes,f)!=bytes;
    if (fclose(f)) rc=1;
    return rc;
}
static int capture(qx_model *m,const char *name,unsigned kind,unsigned src,unsigned offset,unsigned width,size_t count) {
    if (!m->trace) return 0;
    size_t bytes=count*4;
    void *data=bytes ? malloc(bytes) : NULL;
    if (bytes && !data) return -2;
    qg_request p={.id=kind,.layer=m->layer,.src=src,.start=offset,.cols=width};
    int rc=rpc(m,QG_DIAGNOSTIC,p,0,data,bytes);
    if (!rc) rc=save(m,name,data,bytes);
    free(data); return rc;
}
static int last_vector(qx_model *m,const char *name,unsigned src,unsigned width) {
    if (!m->prefill_trace) return 0;
    float *rows=payload(m);
    qg_request p={.id=QG_VECTOR,.layer=m->last,.src=src,.cols=width};
    TRY(rpc(m,QG_DIAGNOSTIC,p,0,rows,(size_t)m->count*width*4));
    return save(m,name,rows+(m->count-1)*width,width*4);
}
static int cache_trace(qx_model *m) {
    if (!m->trace) return 0;
    unsigned total=m->position+m->count;
    if (m->layer%4!=3) {
        TRY(capture(m,"recurrent_states.0.f32",QG_RECURRENT,0,0,0,32*128*128));
        TRY(capture(m,"conv_states.0.f32",QG_CONV,0,0,0,8192*4));
        if (m->layer==1) TRY(capture(m,"conv_states.1.f32",QG_LEXICAL_CONV,0,0,0,8192*9));
    } else {
        TRY(capture(m,"indices.i32",QG_SELECTION,0,0,0,m->count*2051));
        TRY(capture(m,"keys.f32",QG_KEYS,0,0,0,total*512));
        TRY(capture(m,"values.f32",QG_VALUES,0,0,0,total*512));
        TRY(capture(m,"compressed_states.indexer.f32",QG_COMPRESSED,0,0,0,(total/4)*128));
    }
    return 0;
}
#endif
static int vector(qx_model *m,const char *name,unsigned src,unsigned offset,unsigned width) {
    return capture(m,name,QG_VECTOR,src,offset,width,m->count*width);
}

static const qx_tensor *tensor(qx_model *m,const char *suffix,int global) {
    char name[96];
    if (global) snprintf(name,sizeof(name),"%s",suffix);
    else snprintf(name,sizeof(name),"blk.%u.%s",m->layer,suffix);
    const qx_tensor *t=qx_weights_find(m->trunk,name);
    if (!t) fprintf(stderr,"missing tensor %s\n",name);
    return t;
}
static int read_rows(qx_model *m,qx_weights *file,const qx_tensor *t,unsigned expert,
                     unsigned first,unsigned rows,unsigned cols,void *out,int fp16) {
    if (!t || t->dims[0]!=cols || !rows) return -1;
    size_t elements=(size_t)cols*rows;
    double start=now();
    int rc=fp16 ? qx_weights_f16(file,t,expert,first,rows,out,elements) :
                  qx_weights_f32(file,t,expert,first,rows,out,elements);
    m->stats.unpack_seconds+=now()-start;
    if (!rc) m->stats.weight_rows+=rows;
    else fprintf(stderr,"read failed %s expert=%u rows=%u+%u cols=%u rc=%d\n",t->name,expert,first,rows,cols,rc);
    return rc;
}

static int compact_read(qx_model *m,qx_weights *file,const qx_tensor *t,uint64_t offset,unsigned expert,void *out,size_t bytes) {
    if (m->catalog) {
        fixed_record *r=&m->catalog->pending;
        if (r->parts>=4 || bytes>QX_HMX_SLOT_BYTES-r->bytes) return -1;
        r->source[r->parts++]=(fixed_source){t,offset,(unsigned)bytes};r->bytes+=bytes;return 0;
    }
    double start=now();
    int rc=t ? qx_weights_raw(file,t,offset,out,bytes) : qx_pack_read(m->pack,m->layer,expert,out,bytes);
    if (!rc) {
        m->stats.compact_read_seconds+=now()-start;
        m->stats.compact_read_bytes+=bytes;
        if (t?(file==m->trunk && t->rank!=3 && t!=m->embedding):expert==QG_EXPERTS)
            m->stats.fixed_read_bytes+=bytes;
    }
    return rc;
}
static int read_ple(qx_model *m,const qx_tensor *t,const uint32_t *ids,unsigned n,void *out) {
    qx_row_io io; double start=now();
    int rc=qx_weights_ple_rows(m->ple,t,ids,n,out,136*n,&io);
    m->stats.compact_read_seconds+=now()-start;m->stats.compact_read_bytes+=io.bytes;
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
    if (!b->bytes || b->key!=dropped[1] || (scope>=2 && (b->mapped || b->group!=scope-2))) return -1;
    int mapped=b->mapped!=NULL;
    TRY(qx_hmx_bank_close(&b->mapped));
    if (mapped) { m->stats.mapped_live_bytes-=b->bytes; --m->stats.weight_maps_live; }
    else m->copy_bytes[b->group]-=b->bytes;
    m->bank_bytes[routed]-=b->bytes;
    m->stats.compact_evicted_bytes+=b->bytes;
    if (!routed) ++m->stats.compact_fixed_evictions;
    b->bytes=0;
    ++m->stats.compact_evictions;
    return 0;
}
/* Publish immutable bytes, then retain the host mapping until DSP drop or reset succeeds. */
static int map_weight(qx_model *m,unsigned slot,qg_bank_spec spec,unsigned raw_bytes,int *accepted) {
    unsigned group=qg_copy_group(&spec);
    if (m->map_attempts[group]>=qg_map_limit(group) || raw_bytes<(512u<<10)) return 0;
    ++m->map_attempts[group]; ++m->stats.weight_map_attempts;
    qx_hmx_bank **bank=&m->bank[slot].mapped;
    int rc=qx_hmx_bank_open(m->hmx,raw_bytes,bank);
    if (rc) { if (!m->stats.compact_mapped_bytes) m->mapped=0; return 0; }
    void *payload_address=NULL;
    rc=qx_hmx_bank_begin(*bank,&payload_address);
    if (!rc) {
        memcpy(payload_address,bank_data(m),raw_bytes);
        rc=qx_hmx_bank_publish(*bank,raw_bytes);
    }
    qx_bank_span span;
    if (!rc) rc=qx_hmx_bank_slice(*bank,0,raw_bytes,&span);
    if (!rc) {
        qg_request p={.id=slot};
        uint8_t cmd[sizeof(p)+sizeof(spec)+sizeof(span)];
        memcpy(cmd,&p,sizeof(p)); memcpy(cmd+sizeof(p),&spec,sizeof(spec));
        memcpy(cmd+sizeof(p)+sizeof(spec),&span,sizeof(span));
        uint32_t reply=0;
        rc=send_rpc(m,QG_COMPACT_MAP,cmd,sizeof(cmd),&reply,sizeof(reply));
        if (rc || reply>1) return rc?rc:-1; /* Reset the DSP before reclaiming an uncertain lease. */
        if (reply) {
            *accepted=1; m->stats.compact_mapped_bytes+=raw_bytes;
            if (++m->stats.weight_maps_live>m->stats.weight_maps_peak) m->stats.weight_maps_peak=m->stats.weight_maps_live;
            m->stats.mapped_live_bytes+=raw_bytes;
            if (m->stats.mapped_live_bytes>m->stats.mapped_peak_bytes) m->stats.mapped_peak_bytes=m->stats.mapped_live_bytes;
            return 0;
        }
    }
    if (!m->stats.compact_mapped_bytes) m->mapped=0;
    return qx_hmx_bank_close(bank);
}

static int stage_fits(qx_model *m,unsigned bytes) {
    return m->mapped && windows_enabled(m) && m->stats.fixed_windows && m->stats.fixed_windows<QG_WINDOWS &&
        m->stats.fixed_window_extent+4096+QG_ROUTED_STAGE<=UINT64_C(1792)*1024*1024 && bytes<=QG_ROUTED_STAGE;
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
    unsigned allocation=spec.kind==QG_BANK_PARAM ? spec.rows*4 : raw_bytes;
    unsigned first=routed?QG_FIXED_SLOTS:0,end=routed?QG_BANKS:QG_FIXED_SLOTS;
    unsigned limit=routed?QG_ROUTED_LIMIT:QG_FIXED_LIMIT;
    if (!raw_bytes || raw_bytes>QX_HMX_SLOT_BYTES-sizeof(qg_request)-sizeof(spec)) return -1;
    while (m->bank_bytes[routed]+allocation>limit) TRY(evict(m,routed));
    unsigned i=first;
    while (i<end && m->bank[i].bytes) ++i;
    if (i==end) {
        TRY(evict(m,routed));
        for (i=first;m->bank[i].bytes;++i) {}
    }
    int mapped=0;
    if (m->mapped && !windows_enabled(m) && !(spec.kind==QG_BANK_PARAM && spec.rows!=spec.cols))
        TRY(map_weight(m,i,spec,raw_bytes,&mapped));
    unsigned group=qg_copy_group(&spec);
    if (!mapped) {
        if (allocation>qg_copy_limit(group)) return -2;
        while (m->copy_bytes[group]+allocation>qg_copy_limit(group)) TRY(evict(m,2+group));
    }
    memcpy(payload(m),&spec,sizeof(spec));
    while (!mapped) {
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
    if (!mapped) {
        m->copy_bytes[group]+=allocation;
        uint64_t total=m->copy_bytes[0]+m->copy_bytes[1]+m->copy_bytes[2];
        if (total>m->stats.copy_peak_bytes) m->stats.copy_peak_bytes=total;
    }
    m->bank_bytes[routed]+=allocation;
    ++m->stats.compact_uploads;
    *slot=i;
    return 0;
}

static int compact_matrix(qx_model *m,const qx_tensor *t,unsigned src,unsigned dst,unsigned rows,unsigned cols,float *logits,int head) {
    if (!t->row_bytes || t->ordinal>=911) return -1;
    unsigned cap=((QX_HMX_SLOT_BYTES-sizeof(qg_request)-sizeof(qg_bank_spec))/t->row_bytes)/32*32;
    if (head && cap>QG_HEAD_ROWS) cap=QG_HEAD_ROWS;
    if (!cap || (rows-1)/cap>=256) return -1;
    for (unsigned start=0;start<rows;start+=cap) {
        unsigned n=rows-start<cap?rows-start:cap, key=t->ordinal*256+start/cap;
        unsigned bytes=n*t->row_bytes,slot=find_bank(m,key);
        if (slot==QG_BANKS) {
            qg_bank_spec spec={.key=key,.kind=head?QG_BANK_HEAD:QG_BANK_MATRIX,.type={t->type},.rows=n,.cols=cols};
            TRY(compact_read(m,m->trunk,t,(uint64_t)start*t->row_bytes,0,bank_data(m),bytes));
            TRY(upload(m,spec,bytes,&slot));
        }
        qg_request p={.id=slot,.layer=key,.src=src,.dst=dst,.start=start,.rows=n,.cols=cols,.flag=(logits!=NULL)+(head && m->next?2:0)};
        TRY(rpc(m,QG_COMPACT_MATRIX,p,0,logits?logits+start:NULL,logits?n*4:0));
        if (head) ++m->stats.compact_head_windows;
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
    if (m->pack && m->layer<40) {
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
        if (m->pack && m->layer<40) TRY(compact_read(m,NULL,NULL,0,expert,bank_data(m),r.total));
        else {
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
                      unsigned rows,unsigned cols,float *logits) {
    const qx_tensor *t=tensor(m,name,global);
    if (!t || t->rank!=2 || t->dims[0]!=cols || t->dims[1]!=rows) return -1;
    if (compact_enabled(m)) return compact_matrix(m,t,src,dst,rows,cols,logits,global && rows==QG_VOCAB);
    unsigned cap=(QX_HMX_SLOT_BYTES-sizeof(qg_request))/(2*cols);
    /* Keep tile boundaries aligned to a complete HMX row group. */
    cap-=cap%32;
    for (unsigned first=0; first<rows; first+=cap) {
        unsigned n=rows-first < cap ? rows-first : cap;
        qg_request p={.src=src,.dst=dst,.start=first,.rows=n,.cols=cols,.flag=logits!=NULL};
        TRY(read_rows(m,m->trunk,t,0,first,n,cols,payload(m),1));
        TRY(rpc(m,QG_MATRIX,p,(size_t)2*n*cols,logits ? logits+first : NULL,logits ? n*4 : 0));
    }
    return 0;
}

typedef struct { const char *name; unsigned rows,cols; } part;
static int parameters(qx_model *m,unsigned op,const part *parts,unsigned count,int global,void *out,size_t no) {
    if (compact_enabled(m)) {
        const qx_tensor *first=tensor(m,parts[0].name,global);
        if (!first || first->ordinal>=911) return -1;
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
                if (i>=4 || t->ordinal>=911) return -1;
                m->param_ordinals[first->ordinal][i]=t->ordinal+1;
                TRY(compact_read(m,m->trunk,t,0,0,bank_data(m)+bytes,t->bytes));
                bytes+=t->bytes; spec.rows+=rows*cols;
                if (t->type==0) spec.cols+=rows*cols;
            }
            TRY(upload(m,spec,bytes,&slot));
        }
        return rpc(m,QG_COMPACT_PARAM,(qg_request){.id=slot,.src=op,.start=key,.layer=m->layer,.flag=trace_enabled(m)},0,out,no);
    }
    size_t offset=0;
    for (unsigned i=0; i<count; ++i) {
        const part *v=parts+i;
        const qx_tensor *t=tensor(m,v->name,global);
        if (!t || t->dims[1]!=v->rows || t->rank>2 || (offset+(size_t)v->rows*v->cols)*4>QX_HMX_SLOT_BYTES-sizeof(qg_request)) return -1;
        TRY(read_rows(m,m->trunk,t,0,0,v->rows,v->cols,(float *)payload(m)+offset,0));
        offset+=(size_t)v->rows*v->cols;
    }
    return rpc(m,op,(qg_request){.layer=m->layer,.flag=trace_enabled(m)},offset*4,out,no);
}
static int mixer(qx_model *m,const char *kind,int final) {
    char norm[64],down[64],up[64];
    snprintf(norm,sizeof(norm),"%s_norm.weight",kind);
    snprintf(down,sizeof(down),"%s_%s.weight",kind,final ? "down" : "down_inject");
    snprintf(up,sizeof(up),"%s_up.weight",kind);
    int global=final && !strcmp(kind,"output_hc");
    part weights={norm,1,QG_X};
    int trace_first=trace_enabled(m) && m->layer==0 && !strcmp(kind,"hc_attn");
    TRY(parameters(m,QG_HC_NORM,&weights,1,global,NULL,0));
    if (trace_first) TRY(vector(m,"hc_norm.f32",NORMAL,0,QG_X));
    TRY(projection(m,down,global,NORMAL,DOWN,final ? 256 : 260,QG_X,NULL));
    if (trace_first) TRY(vector(m,"hc_down.f32",DOWN,0,256));
    TRY(rpc(m,QG_HC_DOWN,(qg_request){0},0,NULL,0));
    if (trace_first) TRY(vector(m,"hc_activated.f32",DOWN,0,256));
    TRY(projection(m,up,global,DOWN,MIX_UP,QG_X,256,NULL));
    if (trace_first) TRY(vector(m,"hc_up.f32",MIX_UP,0,QG_X));
    return rpc(m,QG_HC_MIX,(qg_request){0},0,NULL,0);
}
static int linear_attention(qx_model *m) {
    static const part weights[]={ {"ssm_conv1d.weight",8192,4},{"ssm_a",1,32},{"ssm_dt.bias",1,32},{"ssm_norm.weight",1,128} };
    TRY(projection(m,"attn_qkv_gate.weight",0,MIXED,QKV,12288,QG_H,NULL));
    TRY(projection(m,"ssm_beta_alpha.weight",0,MIXED,BETA_ALPHA,64,QG_H,NULL));
    TRY(vector(m,"gdn_qkv_z.f32",QKV,0,12288));
    TRY(vector(m,"gdn_beta_alpha.f32",BETA_ALPHA,0,64));
    TRY(parameters(m,QG_GDN,weights,4,0,NULL,0));
    TRY(vector(m,"gdn_core.f32",CORE,0,4096));
    return projection(m,"ssm_out.weight",0,CORE,RESULT,QG_H,4096,NULL);
}
static int sparse_attention(qx_model *m) {
    static const part weights[]={ {"attn_q_norm.weight",1,256},{"attn_k_norm.weight",1,256},
                                  {"indexer.q_norm.weight",1,128},{"indexer.k_norm.weight",1,128} };
    TRY(projection(m,"attn_q.weight",0,MIXED,QKV,8192,QG_H,NULL));
    TRY(projection(m,"attn_k.weight",0,MIXED,KEY,512,QG_H,NULL));
    TRY(projection(m,"attn_v.weight",0,MIXED,VALUE,512,QG_H,NULL));
    TRY(projection(m,"indexer.q_proj.weight",0,MIXED,INDEX_Q,512,QG_H,NULL));
    TRY(projection(m,"indexer.k_proj.weight",0,MIXED,INDEX_K,128,QG_H,NULL));
    TRY(parameters(m,QG_QSA,weights,4,0,NULL,0));
    return projection(m,"attn_output.weight",0,CORE,RESULT,QG_H,4096,NULL);
}
static int per_layer_embedding(qx_model *m) {
    static const part weights[]={ {"ple_norm_key.weight",1,QG_X},{"ple_norm_query.weight",1,QG_X},
                                  {"ple_norm_conv.weight",1,QG_X},{"ple_conv1d.weight",QG_X,4} };
    if (!m->catalog) {
        uint32_t ids[QG_CHUNK*16];
        TRY(rpc(m,QG_PLE_ROWS,(qg_request){0},0,ids,m->count*16*4));
        TRY(save(m,"ple.ple_embedding.ngram_embedding.input.u32",ids,m->count*16*4));
        const qx_tensor *table=m->ple_table;
#ifndef QX_OPPO_PRODUCTION
        if (!table || table->rank!=2 || table->type!=8 || table->row_bytes!=136) return -1;
#endif
        if (compact_enabled(m)) {
            for (unsigned i=0;i<m->count;++i)
                TRY(read_ple(m,table,ids+i*16,16,(uint8_t *)payload(m)+i*16*136));
        } else for (unsigned i=0;i<m->count*16;++i)
            TRY(read_rows(m,m->ple,table,0,ids[i],1,128,(float *)payload(m)+i*128,0));
        m->stats.ple_rows+=16*m->count;
        TRY(rpc(m,QG_PLE_EMBED,(qg_request){.flag=compact_enabled(m)},m->count*(compact_enabled(m) ? 16*136 : QG_H*4),NULL,0));
    }
    TRY(projection(m,"ple_key.weight",0,MIXED,MIX_UP,QG_X,QG_H,NULL));
    TRY(projection(m,"ple_value.weight",0,MIXED,VALUE,QG_H,QG_H,NULL));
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
    TRY(save(m,"mlp.gate.2.u32",ids,m->count*QG_TOP*4));
    TRY(capture(m,"mlp.gate.1.f32",QG_SCORES,0,0,0,m->count*QG_TOP));
    for (unsigned i=0; i<m->count*QG_TOP; ++i) { if (ids[i]>=256) return -1; needed[ids[i]]=1; }
    needed[256]=1;
    const char *names[]={"gate","up","down"};
    for (unsigned e=0; e<257; ++e) if (needed[e]) {
        if (compact_enabled(m)) {
            TRY(compact_expert(m,e));
            ++m->stats.expert_sets;
            continue;
        }
        for (unsigned i=0; i<3; ++i) {
            char name[64]; snprintf(name,sizeof(name),"ffn_%s_%s.weight",names[i],e==256 ? "shexp" : "exps");
            unsigned rows=i==2 ? QG_H : 512, cols=i==2 ? 512 : QG_H;
            const qx_tensor *t=tensor(m,name,0);
            if (!t || t->rank!=(e==256 ? 2u : 3u) || t->dims[1]!=rows || t->dims[2]!=(e==256 ? 1u : 256u)) return -1;
            TRY(read_rows(m,m->trunk,t,e==256 ? 0 : e,0,rows,cols,(uint16_t *)payload(m)+i*512*QG_H,1));
        }
        TRY(rpc(m,QG_EXPERT,(qg_request){.id=e},3*2*512*QG_H,NULL,0));
        ++m->stats.expert_sets;
    }
    return 0;
}

int qx_model_open(qx_model **out,qx_weights *trunk,qx_weights *ple,qx_hmx *hmx,unsigned context,unsigned first,unsigned last) {
    if (!out) return -1;
    *out=NULL;
#ifdef QX_OPPO_PRODUCTION
    if (!hmx || !trunk || !ple || context!=QG_CONTEXT || first || last!=39) return -1;
#else
    if (!hmx || !trunk || !ple || context==0 || context>QG_CONTEXT || first>last || last>=40) return -1;
#endif
    if (qx_weights_count(trunk)!=911 || qx_weights_count(ple)!=1) return -1;
    const qx_tensor *embedding=qx_weights_find(trunk,"token_embd.weight"),*ple_table=qx_weights_at(ple,0);
    const char *path=getenv("QX_EXPERT_PACK");
#ifdef QX_OPPO_PRODUCTION
    if (!path || !*path) { fprintf(stderr,"set QX_EXPERT_PACK to the verified expert pack path\n"); return -1; }
    if (!embedding || embedding->rank!=2 || embedding->type!=30 || embedding->dims[0]!=QG_H ||
        embedding->dims[1]!=QG_VOCAB || embedding->row_bytes!=2*QG_H ||
        !ple_table || ple_table->rank!=2 || ple_table->type!=8 || ple_table->dims[0]!=128 ||
        ple_table->dims[1]!=160003584 || ple_table->row_bytes!=136) return -1;
#endif
    qx_model *m=calloc(1,sizeof(*m));
    if (!m) return -2;
    m->packet=malloc(QX_HMX_SLOT_BYTES);
    if (!m->packet) { free(m); return -2; }
    m->trunk=trunk; m->ple=ple; m->hmx=hmx; m->context=context; m->first=first; m->last=last;
    m->embedding=embedding; m->ple_table=ple_table;
#ifdef QX_OPPO_PRODUCTION
    m->mapped=1;
    const char *cache_mib="1024";
#else
    const char *mode=getenv("QX_COMPACT");
    m->compact=!mode || strcmp(mode,"0");
    const char *map_mode=getenv("QX_MAP_WEIGHTS");
    m->mapped=m->compact && (!map_mode || strcmp(map_mode,"0"));
    const char *windows=getenv("QX_FIXED_WINDOWS");
    m->fixed_enabled=m->mapped && !first && last==39 && (!windows || strcmp(windows,"0"));
    const char *routed_map=getenv("QX_ROUTED_MAP"),*batch=getenv("QX_ROUTED_BATCH"),*stage=getenv("QX_MTP_MAP_STAGING");
    m->routed_map=!routed_map || strcmp(routed_map,"0");
    m->routed_batch=!batch || strcmp(batch,"0");
    m->stage_requested=stage && !strcmp(stage,"1") && m->routed_map;
    const char *cache_mib=getenv("QX_EXPERT_CACHE_MIB");
#endif
    if (compact_enabled(m) && path && *path) {
        char error[256]={0};
        if (qx_pack_open(path,trunk,&m->pack,error,sizeof(error))) {
            fprintf(stderr,"expert pack open failed: %s\n",error);
            free(m->packet); free(m); return -1;
        }
    }
    fprintf(stderr,"compact_expert_source=%s\n",!compact_enabled(m) ? "disabled" : m->pack ? "pack" : "gguf");
    int rc=routed_cache_configure(&m->cache,cache_mib);
    if (rc) {
#ifdef QX_OPPO_PRODUCTION
        fprintf(stderr,"cannot allocate the 1024 MiB expert cache (rc=%d)\n",rc);
#else
        fprintf(stderr,"QX_EXPERT_CACHE_MIB requires 0..1536 MiB of available host memory (rc=%d)\n",rc);
#endif
        qx_pack_close(m->pack);free(m->packet);free(m);return rc;
    }
    rc=qx_hmx_reset(hmx);
    if (!rc) rc=rpc(m,QG_INIT,(qg_request){.rows=context,.layer=first,.id=last,.flag=compact_enabled(m)},0,NULL,0);
    if (rc) { free(m->cache.arena); qx_pack_close(m->pack); free(m->packet); free(m); return rc; }
    *out=m; return 0;
}
int qx_model_close(qx_model *m) {
    if (!m) return 0;
    m->failed=1;
    TRY(qx_hmx_reset(m->hmx));
    TRY(qx_hmx_bank_close(&m->route_stage));
    for (unsigned i=0;i<QG_WINDOWS;++i) TRY(qx_hmx_bank_close(&m->windows[i]));
    for (unsigned i=0;i<QG_BANKS;++i) TRY(qx_hmx_bank_close(&m->bank[i].mapped));
    free(m->cache.arena); qx_pack_close(m->pack); free(m->plan); free(m->packet); free(m); return 0;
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
#ifndef QX_OPPO_PRODUCTION
int qx_model_dense_profile(qx_model *m,qx_dense_profile *profile) {
    return m && profile ? rpc(m,QG_DENSE_PROFILE,(qg_request){0},0,profile,sizeof(*profile)) : -1;
}
#endif
qx_model_stats qx_model_get_stats(const qx_model *m) { return m ? m->stats : (qx_model_stats){0}; }

static int layer_prefix(qx_model *m) {
    TRY(vector(m,"input.f32",HYPER,0,QG_X));
    if (m->layer==1) TRY(per_layer_embedding(m));
    TRY(mixer(m,"hc_attn",0));
    TRY(vector(m,"attn_hyper_connection.0.f32",MIXED,0,QG_H));
    TRY(vector(m,"attn_hyper_connection.2.f32",DOWN,256,4));
    TRY(m->layer%4==3 ? sparse_attention(m) : linear_attention(m));
    TRY(rpc(m,QG_INJECT,(qg_request){0},0,NULL,0));
    TRY(vector(m,m->layer%4==3 ? "self_attn.0.f32" : "linear_attn.0.f32",RESULT,0,QG_H));
    TRY(mixer(m,"hc_ffn",0));
    TRY(vector(m,"mlp_hyper_connection.0.f32",MIXED,0,QG_H));
    return 0;
}

static int output_head(qx_model *m,float *logits) {
    TRY(mixer(m,"output_hc",1));
    TRY(last_vector(m,"last_mixed.f32",MIXED,QG_H));
    TRY(projection(m,"output.weight",1,MIXED,RESULT,QG_VOCAB,QG_H,logits));
#ifndef QX_OPPO_PRODUCTION
    if (m->prefill_trace && logits) TRY(save(m,"logits.f32",logits,QG_VOCAB*4));
#endif
    if (m->next) TRY(rpc(m,QG_ARGMAX,(qg_request){0},0,m->next,(m->verifying?m->count:1)*sizeof(*m->next)));
    return 0;
}

#include "fixed_host.inc"

static int forward(qx_model *m,const uint32_t *ids,const float *hyper,float *output,float *logits) {
    TRY(prepare_fixed(m));
    unsigned count=m->count,k=hyper ? QG_X : QG_H;
    uint32_t *words=payload(m); memcpy(words,ids,count*4);
    float *inputs=(float *)(words+count);
    if (hyper) memcpy(inputs,hyper,(size_t)4*count*QG_X);
    else {
        const qx_tensor *t=m->embedding;
#ifndef QX_OPPO_PRODUCTION
        if (!t || t->rank!=2 || t->dims[1]!=QG_VOCAB) return -1;
#endif
        if (compact_enabled(m)) {
#ifndef QX_OPPO_PRODUCTION
            if (t->type!=30 || t->dims[0]!=QG_H || t->row_bytes!=2*QG_H) return -1;
#endif
            for (unsigned i=0;i<count;++i)
                TRY(compact_read(m,m->trunk,t,(uint64_t)ids[i]*t->row_bytes,0,(uint8_t *)inputs+i*t->row_bytes,t->row_bytes));
        } else for (unsigned i=0;i<count;++i) TRY(read_rows(m,m->trunk,t,0,ids[i],1,QG_H,inputs+i*QG_H,0));
    }
    unsigned input_mode=hyper?1:compact_enabled(m)?2:0;
    TRY(rpc(m,QG_BEGIN,(qg_request){.rows=count,.flag=input_mode},count*(4+k*(input_mode==2?2:4)),NULL,0));
    for (m->layer=m->first; m->layer<=m->last; ++m->layer) {
        TRY(layer_prefix(m));
        TRY(mixture(m));
        TRY(vector(m,"mlp.0.f32",RESULT,0,QG_H));
        TRY(rpc(m,QG_INJECT,(qg_request){0},0,NULL,0));
        TRY(vector(m,"output.f32",HYPER,0,QG_X));
        TRY(last_vector(m,"last_residual.f32",HYPER,QG_X));
        TRY(cache_trace(m));
    }
    if (output) TRY(rpc(m,QG_READ,(qg_request){0},0,output,count*QG_X*4));
    if (logits || m->next) TRY(output_head(m,logits));
    return rpc(m,QG_END,(qg_request){0},0,NULL,0);
}
int qx_model_forward(qx_model *m,const uint32_t *ids,unsigned count,const float *hyper,float *output,float *logits) {
#ifdef QX_OPPO_PRODUCTION
    if (hyper || output || logits) return -1;
#endif
    if (!m || m->failed || !ids || !count || count>QG_CHUNK || count>m->context-m->position || (logits && m->last!=39)) return -1;
    for (unsigned i=0; i<count; ++i) if (ids[i]>=QG_VOCAB) return -1;
    m->count=count;
    if (m->mtp) memcpy(m->mtp_ids+m->position,ids,count*4);
    int rc=forward(m,ids,hyper,output,logits);
    if (rc) m->failed=1; else m->position+=count;
    return rc;
}

#include "resident_host.inc"

static int start_recording(qx_model *m) {
    if (!m->first && !m->plan && !m->epoch) {
        m->plan=calloc(QG_PLAN_LIMIT,sizeof(*m->plan));
        if (!m->plan) return -2;
        m->recording=1;
    }
    return 0;
}
static int finish_recording(qx_model *m,int rc) {
    if (m->recording) {
        m->recording=0;
        if (!rc) {
            unsigned epoch=atomic_load(&next_epoch);
            do {
                if (epoch==UINT32_MAX) { m->failed=1; return -1; }
            } while (!atomic_compare_exchange_weak(&next_epoch,&epoch,epoch+1));
            size_t bytes=m->plan_count*sizeof(*m->plan);
            memcpy(payload(m),m->plan,bytes);
            unsigned batch=1;
#ifndef QX_OPPO_PRODUCTION
            batch=m->routed_batch;
#endif
            rc=rpc(m,QG_INSTALL_PLAN,(qg_request){.rows=m->plan_count,.id=epoch,.flag=batch},bytes,NULL,0);
            if (!rc) m->epoch=epoch; else m->failed=1;
        }
    }
    return rc;
}

int qx_model_predict(qx_model *m,const uint32_t *ids,unsigned count,float *trace_logits,uint32_t *next) {
#ifdef QX_OPPO_PRODUCTION
    if (trace_logits) return -1;
#endif
    if (!m || m->failed || !compact_enabled(m) || !ids || !next || !count || m->last!=39 ||
        count>QG_CHUNK || count>m->context-m->position) return -1;
    if (m->epoch && count==1 && !trace_logits && !tracing(m)) {
        if (*ids>=QG_VOCAB) return -1;
        if (m->mtp) m->mtp_ids[m->position]=*ids;
        uint64_t hits=m->cache.hits,misses=m->cache.misses,hit_bytes=m->cache.hit_bytes,read_bytes=m->cache.read_bytes;
        int rc=resident_decode(m,*ids,next);
        if (m->cache.report)
            fprintf(stderr,"expert_cache_pos=%u budget_bytes=%zu hits=%llu misses=%llu hit_bytes=%llu source_read_bytes=%llu rc=%d\n",
                    m->position,m->cache.budget,(unsigned long long)(m->cache.hits-hits),
                    (unsigned long long)(m->cache.misses-misses),(unsigned long long)(m->cache.hit_bytes-hit_bytes),
                    (unsigned long long)(m->cache.read_bytes-read_bytes),rc);
        if (rc) m->failed=1;
        else { ++m->position; ++m->stats.resident_steps; }
        return rc;
    }
    TRY(start_recording(m));
    m->next=next;
    int rc=qx_model_forward(m,ids,count,NULL,NULL,trace_logits);
    m->next=NULL;
    return finish_recording(m,rc);
}


#include "slab_host.inc"

#include "mtp_host.inc"
