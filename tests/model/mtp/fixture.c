#include "qx_dsp.h"
#include "graph_wire.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint64_t draft_cache_hash(const void *state);
extern unsigned active_maps,active_leases,fail_put_once;

static int check_cell(qx_dsp_context *ctx, void **state, uint32_t op,
                      const void *input, size_t bytes, void *out, size_t capacity) {
    static unsigned next_target_cell, staged, unavailable, inline_experts;
    static uint64_t committed_cache;
    const qg_request *p=input;
    unsigned leases=active_leases;
    if (op==QG_COMPACT_UPLOAD && p->flag && getenv("QX_TEST_MTP_PUT_FAIL")) fail_put_once=1;
    int rc=qx_dsp_graph_command(ctx,state,op,input,bytes,out,capacity);
    if (rc && op==QG_COMPACT_UPLOAD && p->flag && getenv("QX_TEST_MTP_PUT_FAIL"))
        assert(rc==-5 && active_leases==leases+1);
    if (!rc && op==QG_MTP_ENABLE) next_target_cell=staged=unavailable=inline_experts=0;
    if (!rc && op==QG_COMPACT_UPLOAD && p->id>=QG_FIXED_SLOTS) {
        uint32_t ack=*(uint32_t *)out;
        if (!p->flag) inline_experts+=ack==1;
        else {
            assert(active_maps<=QG_WINDOWS && active_leases==leases);
            if (ack==QG_STAGE_UNAVAILABLE) ++unavailable;
            if (ack==1 && staged++==0) {
                uint8_t stale[sizeof(qg_request)+sizeof(qg_bank_spec)+sizeof(qx_bank_span)];
                assert(bytes==sizeof(stale) && p->id+1<QG_BANKS);
                qg_request other=*p; ++other.id;
                memcpy(stale,input,bytes);memcpy(stale,&other,sizeof(other));
                uint32_t stale_ack=0;
                assert(qx_dsp_graph_command(ctx,state,op,stale,bytes,&stale_ack,sizeof(stale_ack))<0);
                assert(active_leases==leases);
            }
        }
    }
    if (!rc && op==QG_MTP_MARK && getenv("QX_TEST_MTP_STAGE")) {
        if (getenv("STAGE_FAIL_GET")) assert(unavailable==1 && !staged && inline_experts);
        else assert(staged && !unavailable && !inline_experts);
        fprintf(stderr,"stage_accepted=%u stage_unavailable=%u inline_experts=%u\n",staged,unavailable,inline_experts);
    }
    if (!rc && op==QG_MTP_CELL && !p->flag) {
        /* Each committed target residual supplies exactly one draft KV cell. */
        assert(p->start==next_target_cell);
        ++next_target_cell;
    }
    if (!rc && op==QG_MTP_END && p->flag) committed_cache=draft_cache_hash(*state);
    if (!rc && op==QG_MTP_REWIND) assert(draft_cache_hash(*state)==committed_cache);
    if (!rc && (op==QG_ARGMAX || op==QG_DECODE_START || op==QG_DECODE_RESUME)) {
        const char *scenario=getenv("SCENARIO");
        if (scenario && !strcmp(scenario,"eos")) {
            if (op==QG_ARGMAX)
                for (size_t j=0;j<capacity/sizeof(uint32_t);++j) ((uint32_t *)out)[j]=QG_EOS;
            else if (((qg_reply *)out)->kind==QG_DONE)
                ((qg_reply *)out)->value[0]=QG_EOS;
        }
    }
    return rc;
}
#ifdef QX_TEST_MTP_RELEASE_MAIN
/* The release-failure fixture supplies its own entry point. */
__attribute__((weak)) int main(int,char **);
#endif
#define qx_dsp_graph_command check_cell
#include "../../../build/mtp/harness.c"
#undef qx_dsp_graph_command

size_t qx_dsp_expert_heap_bytes(const qx_dsp_context *ctx) {
    return ctx->expert_heap_peak;
}

/* The native fixture uses raw GGUF layouts. A packed call is a fixture error. */
int qx_dsp_q5_head_matmul(qx_dsp_context *ctx,const qx_q5_head_window *w,unsigned m,
                          const uint16_t *x,const void *encoded,size_t bytes,float *y,size_t count) {
    abort();
}
int qx_dsp_dense_matmul(qx_dsp_context *ctx,unsigned version,unsigned type,unsigned m,
                        unsigned n,unsigned k,const uint16_t *x,const void *encoded,size_t bytes,float *y) {
    abort();
}
