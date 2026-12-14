/* Treat the VTCM and HMX resource of the session context as a state machine across commands.
   The service calls qx_dsp_begin, the command, then qx_dsp_finish, as hx/service.c does.
   A decode command that waits for routed experts sets keep_workspace. The compute resource stubs count each call.
   Run: QX_TOOLS_ROOT=... bash tests/hx/workspace-hold.sh */
#include "standalone.inc"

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
