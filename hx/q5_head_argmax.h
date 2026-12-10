#ifndef QX_Q5_HEAD_ARGMAX_H
#define QX_Q5_HEAD_ARGMAX_H
#include "qx_dsp.h"
#include <math.h>

static inline int q5_head_reduce_tile(const __fp16 *out,uint32_t first,qx_q5_head_pick *pick) {
    /* HMX interleaves rows 0 and 1 across 32 output columns. */
    enum { cols=32 };
    unsigned winner=cols;
    float best=pick->logit;
    for (unsigned c=0;c<cols;++c) {
        float logit=out[2*c];
        if (!isfinite(logit)) return -1;
        if (logit>best) {
            best=logit;
            winner=c;
        }
    }
    if (winner<cols) {
        /* Read the selected lane to preserve its zero sign after v81 sfmax. */
        pick->logit=out[2*winner];
        pick->token=first+winner;
    }
    return 0;
}
#endif
