#include "bank_dsp.h"
#include "bank_wire.h"
#include <AEEStdErr.h>
#include <HAP_mem.h>
#include <qurt_memory.h>
#include <string.h>

#pragma weak HAP_mmap_get
#pragma weak HAP_mmap_put
#pragma weak qurt_mem_cache_clean

int qx_bank_release(qx_bank_lease *lease) {
    if (!lease) return AEE_EBADPARM;
    lease->data=NULL;
    if (!lease->held) return 0;
    int rc=HAP_mmap_put(lease->fd);
    if (!rc) *lease=(qx_bank_lease){0};
    return rc;
}

int qx_bank_acquire(const qx_bank_span *span,qx_bank_lease *lease) {
    if (!lease || lease->held || !span || span->fd<0 || !span->length ||
        !span->identity || !span->generation || span->reserved) return AEE_EBADPARM;
    if (!HAP_mmap_get || !HAP_mmap_put || !qurt_mem_cache_clean) return AEE_EUNSUPPORTED;
    void *base=NULL;
    uint64 physical=0;
    int rc=HAP_mmap_get(span->fd,&base,&physical);
    if (rc) return rc;
    *lease=(qx_bank_lease){.fd=span->fd,.held=1};
    uintptr_t addr=(uintptr_t)base;
    if (!addr || (addr&(QX_BANK_PAGE-1))) rc=AEE_EBADPARM;
    if (!rc) rc=qurt_mem_cache_clean(addr,QX_BANK_PAGE,QURT_MEM_CACHE_INVALIDATE,QURT_MEM_DCACHE);
    qx_bank_header header;
    if (!rc) {
        memcpy(&header,base,sizeof(header));
        if (header.magic!=QX_BANK_MAGIC || header.version!=1 || header.fd!=span->fd ||
            header.identity!=span->identity || header.generation!=span->generation ||
            !header.capacity || header.capacity>QX_HMX_BANK_MAX_PAYLOAD || header.used>header.capacity ||
            header.extent!=QX_BANK_PAGE+((header.capacity+QX_BANK_PAGE-1)&~(QX_BANK_PAGE-1)) ||
            addr>UINTPTR_MAX-(header.extent-1) || span->offset>header.used ||
            span->length>header.used-span->offset) rc=AEE_EBADPARM;
    }
    if (!rc) {
        const uint8_t *data=(const uint8_t *)base+QX_BANK_PAGE+span->offset;
        rc=qurt_mem_cache_clean((qurt_addr_t)data,span->length,QURT_MEM_CACHE_INVALIDATE,QURT_MEM_DCACHE);
        if (!rc) { lease->data=data; return 0; }
    }
    int cleanup=qx_bank_release(lease);
    return cleanup?cleanup:rc;
}
