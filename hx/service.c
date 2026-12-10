#include "kernel.h"
#include "wire.h"
#include "qx_rpc.h"
#include <AEEStdErr.h>
#include <HAP_farf.h>
#include <HAP_perf.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#ifdef QX_BUILD_BENCH
#include "bench/wire.h"
int qb_dsp(qx_dsp_context *,uint32_t,const void *,size_t,void *,size_t);
#endif

#include "compact_workers.h"
typedef struct {
    void *graph;
    qx_compact_workers *workers;
    int workers_disabled;
    atomic_uint busy;
    qx_dma expert_dma;
} session;
#include "compact_workers.inc"

__attribute__((weak)) int qx_dsp_graph_command(qx_dsp_context *ctx,void **state,uint32_t op,
                                               const void *input,size_t ni,void *output,size_t no) {
    (void)ctx; (void)state; (void)op; (void)input; (void)ni; (void)output; (void)no;
    return AEE_EUNSUPPORTED;
}
__attribute__((weak)) int qx_dsp_graph_close(void *state) { (void)state; return 0; }

int qx_rpc_open(const char *uri, remote_handle64 *handle) {
    (void)uri;
    session *s=memalign(128,sizeof(*s));
    if (!s) return AEE_ENOMEMORY;
    memset(s,0,sizeof(*s));
    atomic_init(&s->busy,0);
    *handle=(uintptr_t)s;
    FARF(ALWAYS,"QX_V81 cDSP session open");
    return 0;
}
static int reset_session(session *s) {
    if (s->expert_dma.active) return AEE_EBADSTATE;
    int rc=compact_workers_close(&s->workers);
    if (rc) return rc;
    s->workers_disabled=0;
    rc=qx_dsp_graph_close(s->graph);
    if (rc) return rc;
    s->graph=NULL;
    return 0;
}
static int close_session(remote_handle64 handle,int close) {
    session *s=(session *)(uintptr_t)handle;
    if (!s) return AEE_EBADPARM;
    if (atomic_exchange_explicit(&s->busy,1,memory_order_acquire)) return AEE_EBADSTATE;
    int rc=reset_session(s);
    if (!rc && close) free(s);
    else atomic_store_explicit(&s->busy,0,memory_order_release);
    return rc;
}
int qx_rpc_reset(remote_handle64 handle) { return close_session(handle,0); }
int qx_rpc_close(remote_handle64 handle) { return close_session(handle,1); }
static int matrix_command(qx_dsp_context *ctx,uint32_t op,const uint8_t *in,size_t ni,
                          uint8_t *out,size_t no) {
    qx_dims d;
    if (ni<sizeof(d)) return AEE_EBADPARM;
    memcpy(&d,in,sizeof(d));
    const uint16_t *x=(const uint16_t *)(in+sizeof(d));
    size_t xi=qx_bytes(d.m,d.k,2), wi=qx_bytes(d.n,d.k,2);
    size_t yo=qx_bytes(d.m,op==QX_OP_EXPERT?d.k:d.n,4);
    if (!xi || !wi || !yo || no!=yo || ni!=sizeof(d)+xi+wi*(op==QX_OP_EXPERT?3:1))
        return AEE_EBADPARM;
    const uint16_t *w=x+xi/2;
    if (op==QX_OP_MATMUL) return qx_dsp_matmul(ctx,d.m,d.n,d.k,x,w,(float *)out);
    return qx_dsp_expert(ctx,d.m,d.k,d.n,x,w,w+wi/2,w+wi,(float *)out);
}
static int run(remote_handle64 handle, unsigned int op, const unsigned char *in,int ni,
               unsigned char *out,int no,uint64 *tiles,uint64 *dsp_time_us,uint64_t *profile) {
    session *s=(session *)(uintptr_t)handle;
    if (!s || !tiles || !dsp_time_us || ni<0 || no<0 || (unsigned)ni>QX_HMX_SLOT_BYTES ||
        (unsigned)no>QX_HMX_SLOT_BYTES || (ni && !in) || (no && !out)) return AEE_EBADPARM;
    if (atomic_exchange_explicit(&s->busy,1,memory_order_acquire)) return AEE_EBADSTATE;
    if (s->expert_dma.active) {
        atomic_store_explicit(&s->busy,0,memory_order_release);
        return AEE_EBADSTATE;
    }
    uint64 start=HAP_perf_get_time_us();
    qx_dsp_context ctx={0};
#ifdef QX_PREFILL_PROFILE
    ctx.profile=profile;
#else
    (void)profile;
#endif
    ctx.expert_dma=&s->expert_dma;
    ctx.worker_owner=s;
    int rc=AEE_EUNSUPPORTED;
    if (op==QX_OP_MATMUL || op==QX_OP_EXPERT)
        rc=matrix_command(&ctx,op,in,(size_t)ni,out,(size_t)no);
#ifdef QX_BUILD_BENCH
    else if (qb_valid_opcode(op))
        rc=qb_dsp(&ctx,op,in,(size_t)ni,out,(size_t)no);
#endif
    else if (op>=QX_HMX_GRAPH_BASE)
        rc=qx_dsp_graph_command(&ctx,&s->graph,op,in,(size_t)ni,out,(size_t)no);
    int release=qx_dsp_release(&ctx);
    *dsp_time_us=HAP_perf_get_time_us()-start;
    *tiles=ctx.tiles;
    atomic_store_explicit(&s->busy,0,memory_order_release);
    return rc ? rc : release;
}

int qx_rpc_run(remote_handle64 handle,unsigned int op,const unsigned char *in,int ni,
               unsigned char *out,int no,uint64 *tiles,uint64 *dsp_time_us) {
    return run(handle,op,in,ni,out,no,tiles,dsp_time_us,NULL);
}

int qx_rpc_run_profile(remote_handle64 handle,unsigned int op,const unsigned char *in,int ni,
                       unsigned char *out,int no,uint64 *tiles,uint64 *dsp_time_us,
                       unsigned char *profile,int profile_size) {
#ifdef QX_PREFILL_PROFILE
    uint64 start=HAP_perf_get_time_us();
    uint64_t times[QX_DSP_PROFILE_COUNT]={0};
    if (!profile || profile_size!=(int)sizeof(times)) return AEE_EBADPARM;
    int rc=run(handle,op,in,ni,out,no,tiles,dsp_time_us,times);
    if (!rc) {
        memcpy(profile,times,sizeof(times));
        *dsp_time_us=HAP_perf_get_time_us()-start;
    }
    return rc;
#else
    (void)handle; (void)op; (void)in; (void)ni; (void)out; (void)no;
    (void)tiles; (void)dsp_time_us; (void)profile; (void)profile_size;
    return AEE_EUNSUPPORTED;
#endif
}
