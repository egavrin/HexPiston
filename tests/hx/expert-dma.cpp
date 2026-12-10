/* Compare the compact bytes, projection order, and rounded output with software HMX. */
#include <cassert>
#include <cstdlib>
#include <vector>
#include "../../hx/activation.h"


static void *test_memalign(size_t align,size_t bytes) {
    void *p=nullptr;
    return posix_memalign(&p,align,bytes)==0 ? p : nullptr;
}
#define memalign test_memalign
#include "../../hx/compact.cpp"
#include "../../hx/dma.h"

struct qx_compact_workers {
    qx_decode_rows decode;
    const uint8_t *raw;
    unsigned type,k;
    uint16_t *bank;
};
static qx_compact_workers worker;
static const uint8_t *dma_src;
static uint8_t *dma_dst;
static size_t dma_bytes;
static unsigned waits,overlapped,wait_failure;
static bool persistent_failure,worker_pending;
static qx_dma dma;
static uint8_t *mapped_begin,*mapped_end;

int qx_dma_open(qx_dma *d) { assert(!d->active); return 0; }
int qx_dma_start(qx_dma *d,const void *src,size_t extent,size_t offset,void *vtcm,size_t grant,
                 size_t dst,size_t length) {
    assert(!d->active && offset+length<=extent && dst+length<=grant);
    assert(length && length%128==0);
    dma_src=(const uint8_t *)src+offset;
    dma_dst=(uint8_t *)vtcm+dst;
    assert(dma_src>=mapped_begin && dma_src+length<=mapped_end);
    assert(!((uintptr_t)dma_src%128) && !((uintptr_t)dma_dst%128));
    dma_bytes=length;
    d->active=1;
    return 0;
}
int qx_dma_wait(qx_dma *d,unsigned timeout) {
    assert(d->active && timeout);
    if (++waits==wait_failure || (persistent_failure && waits>wait_failure)) return AEE_EEXPIRED;
    memcpy(dma_dst,dma_src,dma_bytes);
    d->active=0;
    return 0;
}
qx_compact_workers *qx_workers_for_matrix(qx_dsp_context *,unsigned,unsigned,unsigned,unsigned) {
    return nullptr;
}
uint16_t *qx_expert_bank(qx_dsp_context *ctx,unsigned k,unsigned buffer) {
    return ctx->expert_banks+buffer*QX_WORKER_PANEL*k;
}
uint16_t *qx_workers_submit(qx_compact_workers *w,qx_decode_rows decode,unsigned type,
                            const uint8_t *raw,unsigned rows,unsigned k,unsigned stride,unsigned buffer,
                            uint16_t *bank) {
    (void)stride; (void)buffer;
    assert(!worker_pending && rows==QX_WORKER_PANEL);
    *w={decode,raw,type,k,bank};
    worker_pending=true;
    return bank;
}
void qx_workers_run(qx_dsp_context *,qx_worker_job job,void *arg) { job(arg,0,1); }
void qx_workers_finish(qx_compact_workers *w) {
    assert(worker_pending);
    w->decode(w->type,w->raw,QX_WORKER_PANEL,w->k,w->bank);
    worker_pending=false;
}
int qx_dsp_prepare_panel(qx_dsp_context *,unsigned rows,unsigned k,const uint16_t *input,
                         qx_activation_panel *panel) {
    *panel={input,rows,k,1};
    return 0;
}
static float dot(const uint16_t *a,const uint16_t *b,unsigned count) {
    float sum=0;
    for (unsigned i=0;i<count;++i) sum+=qz_h2f(a[i])*qz_h2f(b[i]);
    return qz_h2f(qz_f2h(sum));
}
void qx_dsp_panel_matmul(qx_dsp_context *,const qx_activation_panel *p,unsigned n,const uint16_t *bank,
                         float *out,unsigned stride) {
    for (unsigned r=0;r<p->rows;++r)
        for (unsigned c=0;c<n;++c) out[r*stride+c]=dot(p->input+r*p->k,bank+c*p->k,p->k);
}
static uint16_t swiglu(float gate,float up) {
    return qz_f2h(qx_expert_silu(gate)*up);
}
void qx_consume_expert_tiles(qx_dsp_context *ctx,const qx_activation_panel *p,unsigned n,
                             const uint16_t *bank,float *out,unsigned stride) {
    if (dma.active && worker_pending) ++overlapped;
    qx_dsp_panel_matmul(ctx,p,n,bank,out,stride);
}
void qx_consume_expert_pair(qx_dsp_context *,const qx_activation_panel *p,const uint16_t *bank,
                            __fp16 *gate,uint16_t *middle,unsigned stride) {
    if (dma.active && worker_pending) ++overlapped;
    for (unsigned r=0;r<p->rows;++r) for (unsigned c=0;c<QX_WORKER_PANEL;++c) {
        float value=dot(p->input+r*p->k,bank+c*p->k,p->k);
        if (middle) middle[r*stride+c]=swiglu((float)gate[r*QX_WORKER_PANEL+c],value);
        else gate[r*QX_WORKER_PANEL+c]=(__fp16)value;
    }
}

static void check(const uint32_t types[3],unsigned skew) {
    constexpr unsigned h=2048, f=512, m=2;
    const unsigned k[]={h,h,f}, n[]={f,f,h};
    unsigned bytes[3];
    for (unsigned i=0;i<3;++i) bytes[i]=qx_dsp_row_bytes(types[i],k[i])*n[i];
    std::vector<uint8_t> data(skew+bytes[0]+bytes[1]+bytes[2]);
    uint8_t *raw=data.data()+skew;
    mapped_begin=raw;
    mapped_end=data.data()+data.size();
    const uint8_t *weights[]={raw,raw+bytes[0],raw+bytes[0]+bytes[1]};
    unsigned seed=3;
    for (unsigned part=0;part<3;++part) {
        Format fmt=format(types[part]);
        for (unsigned j=0;j<bytes[part];j+=fmt.block) {
            for (unsigned t=0;t<fmt.block;++t) {
                seed=1664525u*seed+1013904223u;
                raw[j+t]=seed>>24;
            }
            const uint8_t scale[]={7,0x24};
            memcpy(raw+j,scale,sizeof(scale));
        }
        raw+=bytes[part];
    }
    const auto original=data;
    std::vector<uint16_t> activations(m*h),middle(m*(f+QX_WORKER_PANEL));
    for (unsigned i=0;i<m*h;++i) activations[i]=qz_f2h((float)((int)(i%11)-5)*0.0078125f);
    std::vector<float> gate(m*f),up(m*f),expected(m*h),actual(m*h);
    auto *vtcm=(uint8_t *)test_memalign(128,2u<<20);
    assert(vtcm);
    qx_dsp_context ctx={};
    ctx.vtcm=vtcm;
    ctx.vtcm_bytes=2u<<20;
    ctx.expert_banks=(uint16_t *)(vtcm+(128u<<10));
    ctx.expert_dma=&dma;
    qx_activation_panel panel={activations.data(),m,h,1};

    assert(qx_dsp_compact_panel_matmul(&ctx,&panel,types[0],f,weights[0],gate.data())==0);
    assert(qx_dsp_compact_panel_matmul(&ctx,&panel,types[1],f,weights[1],up.data())==0);
    for (unsigned i=0;i<m*f;++i) middle[i]=swiglu(gate[i],up[i]);
    assert(qx_dsp_compact_matmul(&ctx,types[2],m,h,f,middle.data(),weights[2],expected.data())==0);
    waits=overlapped=0;
    qx_expert_dma_counts counts={99,99};
    unsigned grant=ctx.vtcm_bytes;
    ctx.vtcm_bytes=1200u<<10;
    assert(qx_compact_expert_dma(&ctx,&panel,&worker,weights,types,middle.data(),actual.data(),&counts)==
           (int)AEE_EUNSUPPORTED);
    assert(!counts.panels && !counts.handoffs && !waits && !overlapped);
    ctx.vtcm_bytes=grant;
    assert(qx_compact_expert_dma(&ctx,&panel,&worker,weights,types,middle.data(),actual.data(),&counts)==0);
    assert(waits==24 && overlapped==20 && !dma.active && !worker_pending);
    assert(counts.panels==24 && counts.handoffs==20);
    assert(!memcmp(expected.data(),actual.data(),actual.size()*sizeof(float)) && data==original);

    for (bool retained:{false,true}) {
        waits=0;
        wait_failure=3;
        persistent_failure=retained;
        assert(qx_compact_expert_dma(&ctx,&panel,&worker,weights,types,middle.data(),actual.data(),&counts)==
               (int)AEE_EEXPIRED);
        assert(!counts.panels && !counts.handoffs);
        assert(waits==4 && !worker_pending && dma.active==(unsigned)retained && data==original);
        persistent_failure=false;
        if (dma.active) assert(qx_dma_wait(&dma,1)==0);
    }
    wait_failure=0;
    free(vtcm);
}

int main() {
    check((const uint32_t[]){16,16,21},13);
    check((const uint32_t[]){16,22,23},63);
    puts("PASS compact expert DMA counts, serial fallback, exact rounded output, and timeout fencing");
}
