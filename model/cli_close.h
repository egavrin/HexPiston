#ifndef QX_CLI_CLOSE_H
#define QX_CLI_CLOSE_H
#include "qx_hmx.h"
#include <stdio.h>

static inline int close_session(qx_hmx **session) {
    int rc=qx_hmx_close(session);
    if (*session) {
        fprintf(stderr,"cDSP close retained the handle rc=%d; retrying once\n",rc);
        rc=qx_hmx_close(session);
    }
    if (rc || *session) fprintf(stderr,"cDSP close failed rc=%d handle_retained=%d\n",rc,*session!=NULL);
    return rc ? rc : (*session!=NULL);
}
#endif
