#ifndef QX_BANK_DSP_H
#define QX_BANK_DSP_H
#include "qx_hmx.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Zero-initialize a lease. Its read-only data lives until release.
   If release fails, preserve the lease and retry before bank reuse. */
typedef struct {
    const uint8_t *data;
    int fd,held;
} qx_bank_lease;
int qx_bank_acquire(const qx_bank_span *span,qx_bank_lease *lease);
int qx_bank_release(qx_bank_lease *lease);
#ifdef __cplusplus
}
#endif
#endif
