#include "wire.h"
#include "kernel.h"
#include "../bank_dsp.h"
#include <AEEStdErr.h>
#include <HAP_perf.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <HAP_mem.h>
#include <qurt_process.h>
#include <qurt_thread.h>
#include <qurt_sem.h>
#pragma weak qurt_thread_create
#pragma weak qurt_thread_join
#pragma weak qurt_thread_exit
#pragma weak qurt_thread_get_id
#pragma weak qurt_thread_get_priority
#pragma weak qurt_sem_init_val
#pragma weak qurt_sem_add
#pragma weak qurt_sem_down
#pragma weak qurt_sem_destroy
#include <qurt_memory.h>
#pragma weak HAP_mmap_get
#pragma weak HAP_mmap_put
#pragma weak qurt_mem_region_query
#pragma weak qurt_mem_region_attr_get
#pragma weak qurt_process_get_id
#pragma weak qurt_mem_cache_clean
#include <stdlib.h>
#include <string.h>
#include "../compact_workers.h"
#include "../k_int.h"
#include "../k_tile_int.h"
// The kernel headers are C. C++ spells restrict as __restrict.
#define restrict __restrict
#include "../q5_head_int.h"
#include "../dense_int.h"
#undef restrict

namespace {
#include "../compact_decode.hpp"
#include "parallel_dsp.inc"
#include "rate_dsp.inc"

float hvx_dot(const uint16_t *a,const uint16_t *b,unsigned k) {
    HVX_Vector zero=Q6_V_vzero();
    HVX_VectorPair sum=Q6_W_vcombine_VV(zero,zero);
    for (unsigned i=0;i<k;i+=64) {
        HVX_Vector x,y;
        memcpy(&x,a+i,sizeof(x));
        memcpy(&y,b+i,sizeof(y));
        sum=Q6_Wsf_vmpyacc_WsfVhfVhf(sum,x,y);
    }
    HVX_Vector both=Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum),Q6_V_hi_W(sum));
    float lanes[32];
    memcpy(lanes,&both,sizeof(lanes));
    float total=0;
    for (float v:lanes) total+=v;
    return total;
}

int matrix(qx_dsp_context *ctx,unsigned op,const uint8_t *in,size_t ni,uint8_t *out,size_t no) {
    if (ni<sizeof(qb_shape)) return AEE_EBADPARM;
    qb_shape s;
    memcpy(&s,in,sizeof(s));
    Format f=format(s.type);
    bool dense64=op==QB_DENSE64_REFERENCE || op==QB_DENSE64 || op==QB_DENSE64_PAIR;
    bool dense=(dense64 || op==QB_DENSE_HVX || op==QB_DENSE_DIRECT || op==QB_PACKED) &&
               qx_dense_bytes(QX_DENSE_V1,s.type,s.n,s.k);
    if (!f.block || !s.m || s.m>(dense64?128u:64u) || !s.n || (dense64 ? !dense : s.n>1024) ||
        (!dense && s.k!=512 && s.k!=2048))
        return AEE_EBADPARM;
    if (op==QB_DENSE64_PAIR && s.m<=64) return AEE_EBADPARM;
    size_t activations=op==QB_DECODE?0:s.m*s.k*2;
    size_t stride=op==QB_FP16?s.k*2:s.k/256*f.block;
    size_t payload=op==QB_DECODE?s.n*s.k*2:s.n*s.m*4;
    size_t header=dense64?sizeof(qb_dense64_result):sizeof(qb_result);
    if (ni!=sizeof(s)+activations+s.n*stride || no!=header+payload)
        return AEE_EBADPARM;
    const auto *a=(const uint16_t *)(in+sizeof(s));
    const auto *w=in+sizeof(s)+activations;
    auto *y=(float *)(out+header);
    auto *decoded=(uint16_t *)y;
    if (op==QB_PROD_SERIAL || op==QB_PROD_WORKERS) {
        if (s.m>32) return AEE_EBADPARM;
        ctx->worker_probe=op==QB_PROD_SERIAL?-1:1;
        op=QB_PACKED;
    }
    if (dense64) {
        qb_dense64_result result={};
        uint64_t start=HAP_perf_get_time_us();
        int rc=0;
        if (op==QB_DENSE64_PAIR) {
            rc=qx_dsp_dense_matmul64(ctx,QX_DENSE_V1,s.type,64,s.n,s.k,a,w,s.n*stride,y,1,&result.prep_tiles);
            if (!rc) {
                uint32_t tail=0;
                rc=qx_dsp_dense_matmul64(ctx,QX_DENSE_V1,s.type,s.m-64,s.n,s.k,a+64*s.k,w,s.n*stride,y+64*s.n,1,&tail);
                result.prep_tiles+=tail;
            }
        } else {
            auto matmul=s.m>64?qx_dsp_dense_matmul128:qx_dsp_dense_matmul64;
            rc=matmul(ctx,QX_DENSE_V1,s.type,s.m,s.n,s.k,a,w,s.n*stride,y,op==QB_DENSE64,&result.prep_tiles);
        }
        result.loop_us=HAP_perf_get_time_us()-start;
        result.grant_bytes=qx_dsp_workspace_bytes(ctx);
        memcpy(out,&result,sizeof(result));
        return rc;
    }
    if (op==QB_DENSE_HVX) {
        if (s.m!=1 || !dense) return AEE_EBADPARM;
        uint64_t start=HAP_perf_get_time_us();
        int rc=qx_dsp_dense_hvx(QX_DENSE_V1,s.type,s.n,s.k,a,w,s.n*stride,y);
        qb_result result={HAP_perf_get_time_us()-start,0,0};
        memcpy(out,&result,sizeof(result));
        return rc;
    }
    if (op==QB_DENSE_DIRECT || (op==QB_PACKED && (s.m<=32 || dense))) {
        uint64_t start=HAP_perf_get_time_us();
        int rc=0;
        for (unsigned first=0;!rc && first<s.m;first+=32) {
            unsigned rows=s.m-first<32?s.m-first:32;
            const uint16_t *input=a+first*s.k;
            float *output=y+first*s.n;
            rc=op==QB_DENSE_DIRECT ? qx_dsp_dense_matmul(ctx,QX_DENSE_V1,s.type,rows,s.n,s.k,input,w,s.n*stride,output) :
                                      qx_dsp_compact_matmul(ctx,s.type,rows,s.n,s.k,input,w,output);
        }
        qb_result result={HAP_perf_get_time_us()-start,ctx->workers_used,0};
        memcpy(out,&result,sizeof(result));
        return rc;
    }
    unsigned panel=32;
    auto *scratch=(uint16_t *)(op==QB_PACKED || op==QB_HVX?memalign(128,panel*s.k*2+64*panel*4):nullptr);
    if ((op==QB_PACKED || op==QB_HVX) && !scratch) return AEE_ENOMEMORY;
    float *partial=scratch?(float *)(scratch+panel*s.k):nullptr;
    uint64_t start=HAP_perf_get_time_us();
    int rc=0;
    if (op==QB_FP16)
        rc=qx_dsp_matmul(ctx,s.m,s.n,s.k,a,(const uint16_t *)w,y);
    else for (unsigned j=0;j<s.n && !rc;j+=panel) {
        unsigned n=s.n-j<panel?s.n-j:panel;
        for (unsigned i=0;i<n;++i) {
            uint16_t *row=op==QB_DECODE?decoded+(j+i)*s.k:scratch+i*s.k;
            decode_row(f,w+(j+i)*stride,s.k,row);
            if (op==QB_HVX) for (unsigned m=0;m<s.m;++m)
                y[m*s.n+j+i]=hvx_dot(a+m*s.k,row,s.k);
        }
        if (op==QB_PACKED) {
            rc=qx_dsp_matmul(ctx,s.m,n,s.k,a,scratch,partial);
            if (!rc) for (unsigned m=0;m<s.m;++m)
                memcpy(y+m*s.n+j,partial+m*n,n*4);
        }
    }
    qb_result r={HAP_perf_get_time_us()-start,0,0};
    memcpy(out,&r,sizeof(r));
    free(scratch);
    return rc;
}

int copy_words(void *out,const void *in,size_t bytes) {
    if (((uintptr_t)out|(uintptr_t)in|bytes)&3u) return AEE_EBADPARM;
    auto *dst=(volatile uint32_t *)out;
    auto *src=(const volatile uint32_t *)in;
    for (size_t i=0;i<bytes/4;++i) dst[i]=src[i];
    return 0;
}

int diagnose_copy(unsigned op,const uint8_t *in,size_t ni,uint8_t *out,size_t no) {
    if (ni!=(1u<<20) || no!=ni+QB_PAGE) return AEE_EBADPARM;
    // Keep diagnostic fields on the first output page and align the echoed payload to the next page.
    memset(out,0,QB_PAGE);
    auto *payload=out+QB_PAGE;
    if (op==QB_DIAG_MEMCPY) memcpy(payload,in,ni);
    else {
        int rc=copy_words(payload,in,ni);
        if (rc) return rc;
    }
    const volatile uint8_t *source=in,*dest=payload;
    qb_copy_report report={0x51424531u,source[0],source[QB_PAGE],dest[QB_PAGE],UINT32_MAX,UINT32_MAX,0};
    for (unsigned i=0;i<ni;i+=QB_PAGE) {
        uint8_t expected=(i*13u+report.seed)%251;
        if (source[i]!=expected && report.first_bad_source_page==UINT32_MAX) report.first_bad_source_page=i/QB_PAGE;
        if (dest[i]!=expected && report.first_bad_destination_page==UINT32_MAX) report.first_bad_destination_page=i/QB_PAGE;
    }
    if (op==QB_DIAG_WORD_FLUSH)
        report.flush_status=qurt_mem_cache_clean?qurt_mem_cache_clean((qurt_addr_t)payload,ni,
                            QURT_MEM_CACHE_FLUSH,QURT_MEM_DCACHE):AEE_EUNSUPPORTED;
    memcpy(out,&report,sizeof(report));
    return 0;
}

int pool_read(const void *in,size_t ni,void *out,size_t no) {
    if (ni!=sizeof(qb_pool_request) || no!=sizeof(qb_pool_result)) return AEE_EBADPARM;
    qb_pool_request q;
    memcpy(&q,in,ni);
    if (q.version!=1 || !q.span.length || (q.span.offset|q.span.length)%QB_PAGE) return AEE_EBADPARM;
    qx_bank_lease lease={};
    qb_pool_result result={};
    result.acquire_status=qx_bank_acquire(&q.span,&lease);
    if (!result.acquire_status) {
        const volatile uint32_t *p=(const volatile uint32_t *)lease.data;
        for (;result.words<q.span.length/4;++result.words) {
            result.observed=p[result.words];
            if (result.observed!=q.seed+q.span.offset/4+result.words) break;
            result.checksum+=result.observed;
        }
    }
    result.release_status=qx_bank_release(&lease);
    if (result.release_status) result.release_status=qx_bank_release(&lease);
    memcpy(out,&result,sizeof(result));
    return 0;
}

int map_read(bool owned,const void *in,size_t ni,void *out,size_t no) {
    if (ni!=sizeof(qb_map_request) || no!=(owned?sizeof(qb_map_result):QB_MAP_V1_RESULT_BYTES)) return AEE_EBADPARM;
    qb_map_request q;
    memcpy(&q,in,ni);
    if (q.fd<0 || (q.bytes!=(1u<<20) && q.bytes!=(8u<<20) && q.bytes!=(32u<<20) && q.bytes!=(64u<<20)))
        return AEE_EBADPARM;
    qb_map_result r={};
    r.pd=qurt_process_get_id?qurt_process_get_id():-1;
    r.stage=QB_MAP_GET;
    void *base=nullptr;
    uint64 phys=0;
    r.status=HAP_mmap_get && HAP_mmap_put ? HAP_mmap_get(q.fd,&base,&phys) : AEE_EUNSUPPORTED;
    if (!r.status) {
        qurt_addr_t addr=(qurt_addr_t)base;
        qurt_mem_region_t region;
        qurt_mem_region_attr_t attr;
        r.extent_stage=QB_MAP_REGION;
        r.extent_status=qurt_mem_region_query ? qurt_mem_region_query(&region,addr,QURT_EINVALID) : AEE_EUNSUPPORTED;
        if (!r.extent_status) {
            r.extent_stage=QB_MAP_ATTR;
            r.extent_status=qurt_mem_region_attr_get ? qurt_mem_region_attr_get(region,&attr) : AEE_EUNSUPPORTED;
        }
        if (!r.extent_status) {
            qurt_size_t length;
            unsigned start;
            qurt_mem_region_attr_get_size(&attr,&length);
            qurt_mem_region_attr_get_virtaddr(&attr,&start);
            r.region_bytes=length;
            r.extent_stage=QB_MAP_EXTENT;
            if (addr<start || length<q.bytes || addr-start>length-q.bytes) r.extent_status=AEE_EBADPARM;
        }
        r.stage=QB_MAP_EXTENT;
        if (!base || (addr & (QB_PAGE-1))) r.status=AEE_EBADPARM;
        // An FD mapping owns at least its first page. Require a verified extent for a larger scan.
        r.tested_bytes=r.extent_status?QB_PAGE:q.bytes;
        const volatile uint32_t *words=(const volatile uint32_t *)base;
        if (owned && !r.status) {
            r.stage=QB_MAP_GUARD;
            r.cache_status=qurt_mem_cache_clean ? qurt_mem_cache_clean(addr,QB_PAGE,QURT_MEM_CACHE_INVALIDATE,
                                                                       QURT_MEM_DCACHE) : AEE_EUNSUPPORTED;
            r.status=r.cache_status;
            for (unsigned i=0;!r.status && i<QB_PAGE/4;++i) {
                r.observed=words[i];
                if (r.observed!=qb_owned_word(i,&q)) r.status=AEE_EBADPARM;
            }
            if (!r.status) r.first_page_ok=1;
            // Do not override a measured QuRT extent that contradicts the registered allocation.
            if (!r.status && r.extent_stage==QB_MAP_EXTENT && r.extent_status) r.status=r.extent_status;
            if (!r.status && addr<=UINTPTR_MAX-(q.bytes-1)) r.tested_bytes=q.bytes;
            else if (!r.status) r.status=AEE_EBADPARM;
        }
        if (!r.status) {
            r.stage=QB_MAP_INVALIDATE;
            r.cache_status=qurt_mem_cache_clean ? qurt_mem_cache_clean(addr,r.tested_bytes,QURT_MEM_CACHE_INVALIDATE,
                                                                  QURT_MEM_DCACHE) : AEE_EUNSUPPORTED;
            r.status=r.cache_status;
        }
        if (!r.status) {
            r.stage=QB_MAP_CHECK;
            for (;r.checked_words<r.tested_bytes/4;++r.checked_words) {
                r.observed=words[r.checked_words];
                uint32_t expected=owned?qb_owned_word(r.checked_words,&q):qb_map_word(r.checked_words,q.seed);
                if (owned && r.checked_words%(QB_PAGE/4)==QB_PAGE/4-1) r.page_marker_hash=(r.page_marker_hash^r.observed)*16777619u;
                if (r.observed!=expected) { r.status=AEE_EFAILED; break; }
            }
            if (!r.status) r.stage=QB_MAP_DONE;
        }
        r.put_status=HAP_mmap_put(q.fd);
    }
    memcpy(out,&r,no);
    return 0;
}

int memory(unsigned op,qb_memory q,qb_result *r) {
    if (op==QB_VTCM) {
        if (q.bytes<8192 || q.bytes>(16u<<20) || (q.bytes & (q.bytes-1))) return AEE_EBADPARM;
        compute_res_attr_t attr;
        uint64_t start=HAP_perf_get_time_us();
        int rc=HAP_compute_res_attr_init(&attr);
        if (!rc) rc=HAP_compute_res_attr_set_vtcm_param_v2(&attr,q.bytes,0,0);
        if (!rc) rc=HAP_compute_res_attr_set_hmx_param(&attr,1);
        unsigned id=rc?0:HAP_compute_res_acquire(&attr,100000);
        if (!rc && !id) rc=AEE_ENOMEMORY;
        void *ptr=nullptr;
        unsigned grant=0;
        if (!rc) rc=HAP_compute_res_attr_get_vtcm_ptr_v2(&attr,&ptr,&grant);
        r->value=grant;
        if (!rc && (!ptr || r->value<q.bytes)) rc=AEE_EBADSTATE;
        if (id) {
            int release=HAP_compute_res_release(id);
            if (release) return release;
        }
        r->status=rc;
        r->loop_us=HAP_perf_get_time_us()-start;
        return 0;
    }
    if (q.bytes!=(8u<<20) && q.bytes!=(32u<<20) && q.bytes!=(64u<<20) && q.bytes!=(128u<<20))
        return AEE_EBADPARM;
    auto *p=(uint32_t *)memalign(128,q.bytes);
    if (!p) { r->status=AEE_ENOMEMORY; return 0; }
    for (unsigned i=0;i<q.bytes/4;++i) p[i]=q.seed+(i&255);
    unsigned passes=4;
    if (op==QB_DDR_FLUSH) {
        passes=1;
        r->status=qurt_mem_cache_clean ? qurt_mem_cache_clean((qurt_addr_t)p,q.bytes,
                  QURT_MEM_CACHE_FLUSH_INVALIDATE,QURT_MEM_DCACHE) : AEE_EUNSUPPORTED;
        if (r->status) { free(p); return 0; }
    }
    auto *vectors=(volatile HVX_Vector *)p;
    HVX_Vector acc=Q6_V_vzero();
    uint64_t start=HAP_perf_get_time_us();
    for (unsigned pass=0;pass<passes;++pass)
        for (unsigned j=0;j<q.bytes/128;++j) acc=Q6_Vw_vadd_VwVw(acc,vectors[j]);
    uint32_t lanes[32];
    memcpy(lanes,&acc,sizeof(lanes));
    for (auto v:lanes) r->value+=v;
    r->loop_us=HAP_perf_get_time_us()-start;
    free(p);
    return 0;
}
}

/* The DSP writes a new random expert for each iteration, so a stale DDR copy differs from the current one.
   Candidate: the tiled expert, which qx_dsp_slab_expert converts into its own heap buffer and stages by DMA.
   Reference: the same staged path on a GGUF copy that this probe converts and publishes. */
static int converted_expert(qx_dsp_context *ctx,const void *in,size_t ni,void *out,size_t no) {
    enum { H=2048, F=512 };
    qb_converted_request q;
    if (ni!=sizeof(q) || no!=sizeof(qb_converted_result)) return AEE_EBADPARM;
    memcpy(&q,in,sizeof(q));
    if (q.m<=QX_INT_MAX_ROWS || q.m>32 || !q.iterations) return AEE_EBADPARM;
    static const uint32_t tiled[3]={QX_TYPE_Q2_K_TILED,QX_TYPE_Q2_K_TILED,QX_TYPE_Q4_K_TILED},base[3]={10,10,12};
    static const unsigned rows[3]={F,F,H},cols[3]={H,H,F};
    size_t bytes[3],total=0;
    for (unsigned i=0;i<3;++i) total+=bytes[i]=(size_t)rows[i]*qx_dsp_row_bytes(base[i],cols[i]);
    qb_converted_result r={};
    auto *record=(uint8_t *)memalign(128,total),*gguf=(uint8_t *)memalign(128,total);
    auto *x=(uint16_t *)memalign(128,q.m*H*2);
    auto *y=(float *)memalign(128,q.m*H*4),*expected=(float *)memalign(128,q.m*H*4);
    uint32_t state=q.seed;
    auto next=[&]() { return state=state*1664525u+1013904223u; };
    if (!record || !gguf || !x || !y || !expected) r.status=AEE_ENOMEMORY;
    for (unsigned i=0;i<q.m*H && !r.status;++i) {
        __fp16 h=(__fp16)(((int)(next()>>16)-32768)/131072.0f);
        memcpy(x+i,&h,2);
    }
    for (;r.done<q.iterations && !r.status;++r.done) {
        for (size_t i=0;i<total;++i) gguf[i]=(uint8_t)(next()>>24);
        /* Small finite binary16 d and dmin: Q2_K keeps them at byte 80 of its 84-byte block, Q4_K at byte 0. */
        for (size_t at=0,p=0;p<3;at+=bytes[p++]) {
            unsigned block=base[p]==10?84:144,offset=base[p]==10?80:0;
            for (size_t b=at;b<at+bytes[p];b+=block) { gguf[b+offset]=gguf[b+offset+2]=0; gguf[b+offset+1]=gguf[b+offset+3]=0x20; }
        }
        for (size_t at=0,p=0;p<3;at+=bytes[p++]) qx_k_tile_rows(base[p],rows[p],cols[p],record+at,gguf+at,1);
        if ((r.status=qx_dma_publish(gguf,total))) break;
        qx_expert_dma_counts counts={},reference={};
        uint32_t wide=0;
        r.status=qx_dsp_slab_expert(ctx,q.m,0,x,gguf,base,expected,&reference,&wide);
        if (!r.status) r.status=qx_dsp_slab_expert(ctx,q.m,0,x,record,tiled,y,&counts,&wide);
        if (r.status) break;
        r.panels+=counts.panels;
        if (!reference.panels || !counts.panels) { r.status=AEE_EUNSUPPORTED; break; }
        if (memcmp(expected,y,q.m*H*4)) {
            if (!r.mismatches) r.first_bad=r.done;
            ++r.mismatches;
        }
    }
    free(record); free(gguf); free(x); free(y); free(expected);
    memcpy(out,&r,sizeof(r));
    return 0;
}

extern "C" int qb_dma_probe(const void *,size_t,void *,size_t);
extern "C" int qb_dma64_probe(qx_dsp_context *,const void *,size_t,void *,size_t);
extern "C" int qb_dsp(qx_dsp_context *ctx,uint32_t op,const void *in,size_t ni,void *out,size_t no) {
    if (op==QB_CONVERTED_EXPERT) return converted_expert(ctx,in,ni,out,no);
    if (op==QB_MAP_OWNED && ni==sizeof(qb_pool_request)) return pool_read(in,ni,out,no);
    if ((op==QB_DDR || op==QB_PACKED) && ni>=sizeof(qb_parallel_request)) {
        uint32_t tag;
        memcpy(&tag,in,sizeof(tag));
        if (tag==0x51505733u) return parallel_probe(ctx,op,in,ni,out,no);
    }
    bool wide=op==QB_EXPERT_WIDE_REFERENCE || op==QB_EXPERT_WIDE || op==QB_EXPERT_WIDE_FALLBACK;
    if (wide || op==QB_EXPERT_REFERENCE || op==QB_EXPERT_PIPELINE || op==QB_EXPERT_AUTO) {
        qb_expert_shape s;
        uint32_t shared=0;
        size_t header=wide?sizeof(qb_wide_expert_shape):sizeof(s);
        if (ni<header) return AEE_EBADPARM;
        memcpy(&s,in,sizeof(s));
        if (wide) memcpy(&shared,(const uint8_t *)in+offsetof(qb_wide_expert_shape,shared),sizeof(shared));
        if (!s.m || (wide?(s.m<=32 || s.m>64 || shared>1):s.m>32) ||
            no!=sizeof(qb_expert_result)+s.m*2048*4) return AEE_EBADPARM;
        size_t pos=header+s.m*2048*2,bytes=pos;
        for (unsigned i=0;i<3;++i) {
            unsigned stride=qx_dsp_row_bytes(s.types[i],i==2?512:2048);
            if (!stride) return AEE_EBADPARM;
            bytes+=stride*(i==2?2048:512);
        }
        if (ni!=bytes) return AEE_EBADPARM;
        if (op==QB_EXPERT_REFERENCE) ctx->expert_pipeline_mode=QX_EXPERT_REFERENCE;
        if (op==QB_EXPERT_PIPELINE) ctx->expert_pipeline_mode=QX_EXPERT_FORCE;
        const auto *input=(const uint16_t *)((const uint8_t *)in+header);
        const auto *weights=(const uint8_t *)in+pos;
        auto *output=(float *)((uint8_t *)out+sizeof(qb_expert_result));
        if (op==QB_EXPERT_WIDE_FALLBACK) {
            qx_activation_panel panel;
            int rc=qx_dsp_prepare_panel(ctx,32,2048,input,&panel);
            if (rc) return rc;
        }
        uint32_t prep=0;
        uint64_t start=HAP_perf_get_time_us();
        int rc=wide ? qx_dsp_wide_expert(ctx,s.m,shared,input,weights,s.types,output,op!=QB_EXPERT_WIDE_REFERENCE,&prep) :
                      qx_dsp_compact_expert(ctx,s.m,input,weights,s.types,output);
        qb_expert_result result={HAP_perf_get_time_us()-start,ctx->expert_packed_panels,ctx->vtcm_bytes,ctx->workers_used,prep};
        memcpy(out,&result,sizeof(result));
        return rc;
    }
    if (op==QB_KERNEL_RATE) return rate_probe(ctx,in,ni,out,no);
    if (op==QB_DMA) return qb_dma_probe(in,ni,out,no);
    if (op==QB_DMA64) return qb_dma64_probe(ctx,in,ni,out,no);
    if (op==QB_MAP_READ || op==QB_MAP_OWNED) return map_read(op==QB_MAP_OWNED,in,ni,out,no);
    if (op==QB_POISON_REFERENCE || op==QB_POISON_CANDIDATE) {
        if (ni || !no) return AEE_EBADPARM;
        int byte=op==QB_POISON_REFERENCE?QB_REFERENCE_BYTE:QB_CANDIDATE_BYTE;
        memset(out,byte,no);
        return 0;
    }
    if (op==QB_EMPTY) return ni || no?AEE_EBADPARM:0;
    if (op==QB_COPY) {
        if (ni!=no || (ni!=4096 && ni!=(1u<<20))) return AEE_EBADPARM;
        return copy_words(out,in,no);
    }
    if (op>=QB_DIAG_MEMCPY && op<=QB_DIAG_WORD_FLUSH)
        return diagnose_copy(op,(const uint8_t *)in,ni,(uint8_t *)out,no);
    if (op==QB_DDR || op==QB_DDR_FLUSH || op==QB_VTCM) {
        if (ni!=sizeof(qb_memory) || no!=sizeof(qb_result)) return AEE_EBADPARM;
        qb_result r={};
        qb_memory q;
        memcpy(&q,in,ni);
        int rc=memory(op,q,&r);
        memcpy(out,&r,no);
        return rc;
    }
    return matrix(ctx,op,(const uint8_t *)in,ni,(uint8_t *)out,no);
}
