#include "qx_hmx.h"
#include "remote.h"
#include "rpcmem.h"
#include <errno.h>
#include <stdio.h>

extern __typeof__(fastrpc_mmap) __real_fastrpc_mmap;
extern __typeof__(fastrpc_munmap) __real_fastrpc_munmap;
extern __typeof__(rpcmem_free) __real_rpcmem_free;

static int maps_before_failure, fail_next_unmap, premature_free;
static void *retained;

int __wrap_fastrpc_mmap(int domain,int fd,void *addr,int offset,size_t size,
                        enum fastrpc_map_flags flags) {
    if (maps_before_failure && --maps_before_failure == 0) return ENOMEM;
    return __real_fastrpc_mmap(domain,fd,addr,offset,size,flags);
}
int __wrap_fastrpc_munmap(int domain,int fd,void *addr,size_t size) {
    if (fail_next_unmap) {
        fail_next_unmap=0;
        retained=addr;
        return EBUSY;
    }
    int rc=__real_fastrpc_munmap(domain,fd,addr,size);
    if (!rc && addr==retained) retained=NULL;
    return rc;
}
void __wrap_rpcmem_free(void *addr) {
    if (addr==retained) ++premature_free;
    __real_rpcmem_free(addr);
}

int check_close_retry(qx_hmx **session) {
    fail_next_unmap=1;
    int rc=qx_hmx_close(session);
    if (rc!=EBUSY || !*session || !retained || premature_free) return 1;
    if (!qx_hmx_reset(*session)) return 1;
    if (qx_hmx_close(session) || *session || retained || premature_free) return 1;
    puts("close retry released retained mapping");
    return 0;
}
int check_partial_open(void) {
    qx_hmx *session=NULL;
    maps_before_failure=2;
    fail_next_unmap=1;
    int rc=qx_hmx_open(&session);
    if (rc!=EBUSY || !session || !retained || premature_free) return 1;
    if (qx_hmx_close(&session) || session || retained || premature_free) return 1;
    puts("partial-open cleanup retry released retained mapping");
    return 0;
}
