/* Treat the VTCM and HMX resource of the session context as a state machine across commands.
   The service calls qx_dsp_begin, the command, then qx_dsp_finish, as hx/service.c does.
   A decode command that waits for routed experts sets keep_workspace. The compute resource stubs count each call.
   Run: QX_TOOLS_ROOT=... bash tests/hx/workspace-hold.sh */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <AEEStdErr.h>
#include <HAP_compute_res.h>
#include <HAP_power.h>
#include "kernel.h"
#include "compact_workers.h"

enum { VTCM_BYTES=8u<<20, RESOURCE=5 };
static uint8_t vtcm[VTCM_BYTES] __attribute__((aligned(4096)));
static unsigned held,available=VTCM_BYTES,acquires,releases,locks,unlocks,power_up,power_down;
static void *power_context;
int compute_resource_attr_init(compute_res_attr_t *attr) { memset(attr,0,sizeof(*attr)); return 0; }
int compute_resource_attr_set_vtcm_param(compute_res_attr_t *attr,unsigned size,unsigned char single) {
    (void)single; memcpy(attr,&size,sizeof(size)); return 0;
}
int compute_resource_attr_set_hmx_param(compute_res_attr_t *attr,unsigned char enable) { (void)attr; (void)enable; return 0; }
void *compute_resource_attr_get_vtcm_ptr(compute_res_attr_t *attr) { (void)attr; return vtcm; }
int compute_resource_query_VTCM(unsigned app,unsigned *total,compute_res_vtcm_page_t *total_layout,
                                unsigned *avail,compute_res_vtcm_page_t *avail_layout) {
    (void)app; (void)total_layout; (void)avail_layout;
    *total=VTCM_BYTES;
    *avail=held?0:available;
    return 0;
}
unsigned compute_resource_acquire(compute_res_attr_t *attr,unsigned timeout) {
    unsigned size;
    memcpy(&size,attr,sizeof(size));
    (void)timeout;
    assert(!held && size<=available);
    ++acquires;
    return held=RESOURCE;
}
int compute_resource_release(unsigned id) { assert(held==id); held=0; ++releases; return 0; }
int compute_resource_hmx_lock2(unsigned id,compute_res_hmx_type_t type) { (void)type; assert(held==id); ++locks; return 0; }
int compute_resource_hmx_unlock2(unsigned id,compute_res_hmx_type_t type) { (void)type; assert(held==id); ++unlocks; return 0; }
/* The HMX power vote must come and go from one client context. */
int HAP_power_set(void *context,HAP_power_request_t *request) {
    if (request->type!=HAP_power_set_HMX) return 0;
    if (request->hmx.power_up) {
        assert(!power_context);
        power_context=context;
        ++power_up;
    } else {
        assert(context==power_context);
        power_context=NULL;
        ++power_down;
    }
    return 0;
}
int qx_dma_open(qx_dma *d) { (void)d; return 0; }
int qx_dma_publish(const void *data,size_t bytes) { (void)data; (void)bytes; return 0; }
int qx_dma_start64(qx_dma *d,uint64_t s,void *v,size_t gb,size_t vo,size_t n) { abort(); }
int qx_dma_start(qx_dma *d,const void *s,size_t sb,size_t so,void *v,size_t gb,size_t vo,size_t n) { abort(); }
int qx_dma_wait(qx_dma *d,unsigned timeout_us) { abort(); }
void qx_workers_run(qx_dsp_context *ctx,qx_worker_job job,void *arg) { abort(); }
qx_compact_workers *qx_workers_for_matrix(qx_dsp_context *ctx,unsigned type,unsigned m,unsigned n,unsigned k) { return NULL; }
qx_compact_workers *qx_workers_for_dense(qx_dsp_context *ctx) { return NULL; }
uint16_t *qx_workers_submit(qx_compact_workers *p,qx_decode_rows d,unsigned type,const uint8_t *raw,
                            unsigned count,unsigned k,unsigned stride,unsigned buffer,uint16_t *bank) { abort(); }
void qx_workers_submit_dense(qx_compact_workers *p,unsigned type,const uint8_t *raw,unsigned k,uint16_t *bank) { abort(); }
void qx_workers_finish(qx_compact_workers *p) { abort(); }

static qx_dsp_context session;
static qx_dma stream[QX_WORKER_MAX];

/* One command: an acquiring kernel, then the keep decision of the graph. */
static int command(int keep,int rc) {
    qx_dsp_begin(&session);
    assert(!session.keep_workspace && !session.tiles && !session.stream_dma);
    session.stream_dma=stream;
    int enabled;
    assert(!qx_dsp_dense64_workspace(&session,2048,&enabled) && enabled);
    session.tiles=7;
    session.keep_workspace=keep;
    return qx_dsp_finish(&session,rc);
}
static void reset_counts(void) { acquires=releases=locks=unlocks=power_up=power_down=0; }
static int holding(void) {
    return held && session.resource==RESOURCE && session.locked && session.powered && power_context==&session.res;
}
static int clear(void) {
    return !held && !session.resource && !session.locked && !session.powered && !session.vtcm && !session.vtcm_bytes &&
           !power_context;
}

int main(void) {
    /* A decode token: START and each READY or RESUME that ends at an expert wait keep the resource. */
    for (unsigned i=0;i<80;++i) {
        assert(!command(1,0));
        assert(holding() && session.vtcm==vtcm && session.vtcm_bytes==VTCM_BYTES);
    }
    assert(!command(0,0));
    assert(clear() && acquires==1 && releases==1 && locks==1 && unlocks==1 && power_up==1 && power_down==1);
    printf("token commands=81 acquires=%u releases=%u (one of each before for each command: 81)\n",acquires,releases);

    /* A command without the keep flag, such as PUBLISH or a prefill operation, acquires and releases alone. */
    reset_counts();
    assert(!command(0,0) && clear() && acquires==1 && releases==1);

    /* An error in the middle of a token releases the resource, even with the keep flag. */
    reset_counts();
    assert(!command(1,0) && holding());
    assert(command(1,-1)==0 && clear() && acquires==1 && releases==1 && unlocks==1);
    assert(!command(1,0) && holding() && acquires==2);

    /* Session reset or close while held: qx_dsp_release from reset_session. A second release does nothing. */
    assert(!qx_dsp_release(&session) && clear() && releases==2);
    assert(!qx_dsp_release(&session) && releases==2);

    /* Prefill after decode: the next command takes a fresh grant of the size that is free now. */
    available=4u<<20;
    assert(!command(0,0) && clear() && acquires==3 && releases==3);
    qx_dsp_begin(&session);
    int enabled;
    assert(!qx_dsp_dense64_workspace(&session,2048,&enabled) && session.vtcm_bytes==available);
    assert(!qx_dsp_finish(&session,0) && clear());
    available=VTCM_BYTES;

    /* A DMA that did not drain keeps the resource. The service rejects commands until it drains. */
    reset_counts();
    assert(!command(1,0) && holding());
    qx_dsp_begin(&session);
    session.stream_dma=stream;
    stream[1].active=1;
    assert(qx_dsp_finish(&session,-1)==AEE_EBADSTATE && holding() && !releases);
    stream[1].active=0;
    assert(!qx_dsp_finish(&session,-1) && clear() && releases==1);
    puts("PASS workspace held across commands, released at done, error, reset, and after drain; one power client");
    return 0;
}
