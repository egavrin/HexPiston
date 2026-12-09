#include "wire.h"
#include "qx_hmx.h"
#include <remote.h>
#include <rpcmem.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <vector>
#include <cerrno>
#include <cstdio>
#include <initializer_list>

static int sync_write(int fd,uint64_t action) {
    dma_buf_sync sync={action|DMA_BUF_SYNC_WRITE};
    int rc;
    do { rc=ioctl(fd,DMA_BUF_IOCTL_SYNC,&sync); } while (rc<0 && (errno==EINTR || errno==EAGAIN));
    return rc<0?errno:0;
}

int qb_map(qx_hmx *session,bool owned) {
    unsigned passed=0,base_only=0;
    bool invalid=false;
    int pd=-1;
    const char *stages[]={"invalid","HAP_mmap_get","qurt_mem_region_query","qurt_mem_region_attr_get","extent","dcache_invalidate","word_check","done","first_page_guard"};
    for (unsigned bytes:{1u<<20,8u<<20,32u<<20,64u<<20}) {
        auto *bank=(uint32_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM,RPCMEM_DEFAULT_FLAGS,bytes);
        if (!bank) { std::printf("map bytes=%u stage=rpcmem_alloc result=unavailable\n",bytes); continue; }
        int fd=rpcmem_to_fd(bank);
        int rc=fd<0?EBADF:fastrpc_mmap(CDSP_DOMAIN_ID,fd,bank,0,bytes,FASTRPC_MAP_FD);
        std::printf("map bytes=%u domain=cDSP mode=FASTRPC_MAP_FD stage=%s status=0x%x\n",
                    bytes,fd<0?"rpcmem_to_fd":"fastrpc_mmap",rc);
        if (rc) { rpcmem_free(bank); continue; }
        std::printf("map bytes=%u bound=%s\n",bytes,owned?"private_rpcmem_allocation_and_registered_length":"qurt_region");
        bool complete=true,full_extent=true;
        for (unsigned generation=1;generation<=2;++generation) {
            qb_map_request q={fd,bytes,0x35479812u*generation};
            rc=sync_write(fd,DMA_BUF_SYNC_START);
            if (!rc) {
                for (unsigned i=0;i<bytes/4;++i) bank[i]=owned?qb_owned_word(i,&q):qb_map_word(i,q.seed);
                rc=sync_write(fd,DMA_BUF_SYNC_END);
                if (rc) std::printf("map bytes=%u generation=%u stage=dma_buf_sync_end_write errno=%d\n",bytes,generation,rc);
            } else std::printf("map bytes=%u generation=%u stage=dma_buf_sync_start_write errno=%d\n",bytes,generation,rc);
            if (rc) { complete=false; break; }
            qb_map_result r={};
            rc=qx_hmx_command(session,owned?QB_MAP_OWNED:QB_MAP_READ,&q,sizeof(q),&r,owned?sizeof(r):QB_MAP_V1_RESULT_BYTES);
            if (rc) {
                std::printf("map bytes=%u generation=%u stage=rpc status=0x%x\n",bytes,generation,rc);
                complete=false; invalid=true; break;
            }
            const char *stage=r.stage<=QB_MAP_GUARD?stages[r.stage]:stages[0];
            const char *extent=r.extent_stage<=QB_MAP_DONE?stages[r.extent_stage]:stages[0];
            std::printf("map bytes=%u generation=%u fd=%d dsp_pd=%d stage=%s status=0x%x put_status=0x%x extent_stage=%s extent_status=0x%x region_bytes=%u tested_bytes=%u checked_words=%u observed=0x%x seed=0x%x\n",
                        bytes,generation,fd,r.pd,stage,r.status,r.put_status,extent,r.extent_status,r.region_bytes,r.tested_bytes,r.checked_words,r.observed,q.seed);
            uint32_t expected_hash=0;
            uint32_t expected_bytes=owned || !r.extent_status?bytes:QB_PAGE;
            for (unsigned i=QB_PAGE/4-1;owned && i<expected_bytes/4;i+=QB_PAGE/4)
                expected_hash=(expected_hash^qb_map_word(i,q.seed))*16777619u;
            if (owned) std::printf("map_pages bytes=%u generation=%u first_page_guard=%u cache_status=0x%x checked_pages=%u marker_hash=0x%x expected_hash=0x%x\n",
                        bytes,generation,r.first_page_ok,r.cache_status,r.checked_words/(QB_PAGE/4),r.page_marker_hash,expected_hash);
            if ((owned && !r.first_page_ok) || r.page_marker_hash!=expected_hash || r.status || r.put_status || r.stage!=QB_MAP_DONE || r.checked_words!=r.tested_bytes/4 ||
                r.tested_bytes!=expected_bytes ||
                r.pd<0 || (pd>=0 && pd!=r.pd)) {
                if (r.stage==QB_MAP_GUARD || r.stage==QB_MAP_CHECK || r.put_status || (!r.status && r.stage==QB_MAP_DONE)) invalid=true;
                complete=false; break;
            }
            pd=r.pd;
            if (r.tested_bytes!=bytes) full_extent=false;
        }
        rc=fastrpc_munmap(CDSP_DOMAIN_ID,fd,bank,bytes);
        std::printf("map bytes=%u stage=fastrpc_munmap status=0x%x\n",bytes,rc);
        if (rc) {
            rc=fastrpc_munmap(CDSP_DOMAIN_ID,fd,bank,bytes);
            std::printf("map bytes=%u stage=fastrpc_munmap_retry status=0x%x\n",bytes,rc);
            if (rc) return 1; // Preserve the registered buffer until process teardown.
        }
        rpcmem_free(bank);
        if (complete && full_extent) ++passed;
        if (complete && !full_extent) ++base_only;
    }
    std::printf("map_summary checked_sizes=%u first_page_only_sizes=%u invalid=%u domain=cDSP dsp_pd=%d\n",passed,base_only,invalid,pd);
    return !passed || invalid;
}

static int64_t available_mib() {
    FILE *f=std::fopen("/proc/meminfo","r");
    if (!f) return -1;
    char line[128];
    unsigned long long kib=0;
    while (std::fgets(line,sizeof(line),f) && std::sscanf(line,"MemAvailable: %llu kB",&kib)!=1) {}
    std::fclose(f);
    return kib?(int64_t)(kib/1024):-1;
}

static uint32_t pool_seed(unsigned slot,unsigned generation) {
    return 0x37a12edbu*(slot+1u) ^ (0x957ad129u*generation);
}

static int fill_bank(qx_hmx_bank *bank,unsigned capacity,uint32_t seed) {
    void *p=nullptr;
    int rc=qx_hmx_bank_begin(bank,&p);
    if (rc) return rc;
    auto *words=(uint32_t *)p;
    for (unsigned i=0;i<capacity/4;++i) words[i]=seed+i;
    return qx_hmx_bank_publish(bank,capacity);
}

static int check_slice(qx_hmx *session,qx_hmx_bank *bank,unsigned slot,unsigned generation,
                       unsigned offset,unsigned length,int &max_fd) {
    qb_pool_request request={};
    request.version=1;
    request.seed=pool_seed(slot,generation);
    int rc=qx_hmx_bank_slice(bank,offset,length,&request.span);
    if (rc) return rc;
    if (request.span.fd>max_fd) max_fd=request.span.fd;
    qb_pool_result r={};
    rc=qx_hmx_command(session,QB_MAP_OWNED,&request,sizeof(request),&r,sizeof(r));
    uint64_t n=length/4;
    uint32_t expected=(uint32_t)(n*(request.seed+offset/4)+n*(n-1)/2);
    bool ok=!rc && !r.acquire_status && !r.release_status && r.words==n && r.checksum==expected;
    std::printf("pool_slice slot=%u generation=%u fd=%d offset=%u length=%u rpc_status=0x%x acquire_status=0x%x release_status=0x%x words=%u sum=0x%x expected_sum=0x%x observed=0x%x passed=%u\n",
                slot,generation,request.span.fd,offset,length,rc,r.acquire_status,r.release_status,
                r.words,r.checksum,expected,r.observed,ok);
    if (r.acquire_status && !rc && !r.release_status) return 2;
    return !ok;
}

int qb_pool(qx_hmx *session,unsigned bank_mib,unsigned target_mib) {
    const unsigned capacity=(bank_mib<<20)-QB_PAGE;
    const unsigned target=target_mib/bank_mib;
    std::vector<qx_hmx_bank *> banks;
    banks.reserve(target);
    struct rlimit limits;
    if (getrlimit(RLIMIT_NOFILE,&limits)) return 1;
    std::printf("pool_start bank_mib=%u target_mib=%u target_banks=%u payload_per_bank=%u fd_soft_limit=%llu available_mib=%lld reserve_mib=1024\n",
                bank_mib,target_mib,target,capacity,(unsigned long long)limits.rlim_cur,(long long)available_mib());
    int rc=0,max_fd=-1;
    unsigned verified=0,live=0,peak=0;
    const char *stop="target";
    for (unsigned slot=0;slot<target;++slot) {
        int64_t avail=available_mib();
        if (avail<1024+bank_mib) {
            stop=avail<0?"meminfo_unavailable":"memory_reserve";
            std::printf("pool_stop slot=%u reason=%s available_mib=%lld\n",slot,stop,(long long)avail);
            break;
        }
        qx_hmx_bank *bank=nullptr;
        int open_status=qx_hmx_bank_open(session,capacity,&bank);
        if (open_status) {
            stop="bank_open";
            std::printf("pool_stop slot=%u reason=bank_open status=0x%x live_banks=%zu live_mib=%zu max_fd=%d available_mib=%lld\n",
                        slot,open_status,banks.size(),banks.size()*bank_mib,max_fd,(long long)avail);
            break;
        }
        banks.push_back(bank);
        peak=live=banks.size();
        rc=fill_bank(bank,capacity,pool_seed(slot,1));
        if (rc) { std::printf("pool_stop slot=%u reason=publish status=0x%x\n",slot,rc); stop="publish"; break; }
        rc=check_slice(session,bank,slot,1,QB_PAGE,QB_PAGE,max_fd);
        if (rc==2) {
            stop="new_bank_acquire";
            rc=qx_hmx_bank_close(&banks.back());
            if (!rc) { banks.pop_back(); live=banks.size(); }
            break;
        }
        if (rc) { stop="new_bank_check"; break; }
    }
    for (unsigned generation=1;!rc && generation<=2;++generation) {
        if (generation==2) for (unsigned i=live;i>0;--i) {
            rc=fill_bank(banks[i-1],capacity,pool_seed(i-1,generation));
            if (rc) { std::printf("pool_stop slot=%u reason=republish status=0x%x\n",i-1,rc); stop="republish"; break; }
        }
        for (unsigned i=0;!rc && i<live;++i) {
            rc=check_slice(session,banks[i],i,generation,0,capacity,max_fd);
            if (!rc) rc=check_slice(session,banks[i],i,generation,QB_PAGE,256u<<10,max_fd);
            if (!rc) rc=check_slice(session,banks[i],i,generation,capacity-(1u<<20)-QB_PAGE,1u<<20,max_fd);
            if (rc) stop="pool_check";
        }
        if (!rc && generation==2) verified=live;
    }
    int cleanup=0;
    for (unsigned i=live;i>0;--i) {
        int released=qx_hmx_bank_close(&banks[i-1]);
        if (released) released=qx_hmx_bank_close(&banks[i-1]);
        if (released) {
            cleanup=released;
            std::printf("pool_cleanup slot=%u status=0x%x\n",i-1,released);
        }
    }
    std::printf("pool_summary bank_mib=%u stop=%s live_banks=%u peak_registered_mib=%u verified_banks=%u verified_registered_mib=%u verified_payload_bytes=%llu max_fd=%d cleanup_status=0x%x reached_target=%u\n",
                bank_mib,stop,live,peak*bank_mib,verified,verified*bank_mib,(unsigned long long)verified*capacity,
                max_fd,cleanup,verified==target);
    return rc || cleanup || !verified;
}
