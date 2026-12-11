/* Close a model whose queue failed. The reset fails with EPIPE. The banks go only when the queue stop
   confirms that the DSP runs no command. A stop that stays busy keeps every bank mapped.
   Run: clang -std=gnu11 -O2 -Iinclude -Ihx tests/model/model-close.c -lm -Wl,-undefined,dynamic_lookup -o model-close
   (on Linux, use -Wl,--unresolved-symbols=ignore-all) && ./model-close */
#include "../../model/graph_host.c"
#include <assert.h>
#include <errno.h>

struct qx_hmx_bank { int id; };
static int reset_rc,stop_rc[2];
static unsigned resets,stops,bank_closes;
int qx_hmx_reset(qx_hmx *s) { (void)s; ++resets; return reset_rc; }
int qx_hmx_stop(qx_hmx *s) { (void)s; return stop_rc[stops++<1?0:1]; }
int qx_hmx_bank_close(qx_hmx_bank **b) {
    if (!*b) return 0;
    ++bank_closes;
    free(*b); *b=NULL;
    return 0;
}

static qx_model *model(void) {
    qx_model *m=calloc(1,sizeof(*m));
    assert(m);
    m->route_stage=calloc(1,sizeof(qx_hmx_bank));
    for (unsigned i=0;i<3;++i) m->windows[i*7]=calloc(1,sizeof(qx_hmx_bank));
    return m;
}

int main(void) {
    /* A healthy reset closes all four banks without a stop. */
    resets=stops=bank_closes=0; reset_rc=0;
    assert(!qx_model_close(model()) && resets==1 && !stops && bank_closes==4);

    /* A poisoned queue: the stop confirms idle, so close releases every bank and returns the reset error. */
    resets=stops=bank_closes=0; reset_rc=EPIPE; stop_rc[0]=stop_rc[1]=0;
    qx_model *m=model();
    assert(qx_model_close(m)==EPIPE && stops==1 && bank_closes==4);
    /* The caller retries once. The second call finds no bank and still reports the error. */
    assert(qx_model_close(m)==EPIPE && bank_closes==4);

    /* A command still runs: the stop stays busy after one retry, and no bank closes. */
    resets=stops=bank_closes=0; stop_rc[0]=stop_rc[1]=EBUSY;
    m=model();
    assert(qx_model_close(m)==EPIPE && stops==2 && !bank_closes && m->route_stage);

    /* The first stop is busy, the retry confirms idle. */
    stops=0; stop_rc[1]=0;
    assert(qx_model_close(m)==EPIPE && stops==2 && bank_closes==4);
    puts("model-close: PASS");
    return 0;
}
