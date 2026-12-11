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

/* dma64: register host buffers as extended DSP mappings and read them only by 40-bit DMA.
   A buffer is rpcmem (a system-heap DMA-BUF) or udmabuf (a DMA-BUF over memfd pages, which O_DIRECT can fill). */
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/udmabuf.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
namespace {
using D64Clock=std::chrono::steady_clock;
double d64_us(D64Clock::time_point t) { return std::chrono::duration<double,std::micro>(D64Clock::now()-t).count(); }
struct D64Buffer { uint32_t *base=nullptr; int fd=-1,memfd=-1; size_t bytes=0; bool udma=false,host=false,dsp=false; };

int d64_call(qx_hmx *s,qb_dma64_request q,qb_dma64_result &r) {
    r={};
    return qx_hmx_command(s,QB_DMA64,&q,sizeof(q),&r,sizeof(r));
}
int d64_alloc(D64Buffer &b,size_t bytes,bool udma) {
    b.bytes=bytes; b.udma=udma;
    if (!udma) {
        b.base=(uint32_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM,RPCMEM_DEFAULT_FLAGS,(int)bytes);
        if (!b.base) return ENOMEM;
        b.fd=rpcmem_to_fd(b.base);
        return b.fd<0?EBADF:0;
    }
    b.memfd=(int)syscall(SYS_memfd_create,"qx_cache",MFD_CLOEXEC|MFD_ALLOW_SEALING);
    if (b.memfd<0 || ftruncate(b.memfd,(off_t)bytes) || fcntl(b.memfd,F_ADD_SEALS,F_SEAL_SHRINK)) return errno;
    int dev=open("/dev/udmabuf",O_RDWR|O_CLOEXEC);
    if (dev<0) return errno;
    udmabuf_create c={(uint32_t)b.memfd,UDMABUF_FLAGS_CLOEXEC,0,bytes};
    b.fd=ioctl(dev,UDMABUF_CREATE,&c);
    int e=errno;
    close(dev);
    if (b.fd<0) return e;
    void *p=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,b.memfd,0);
    if (p==MAP_FAILED) return errno;
    b.base=(uint32_t *)p;
    return 0;
}
int d64_open(qx_hmx *s,D64Buffer &b,size_t bytes,bool udma,double &host_us,double &dsp_us,uint64_t &va) {
    auto t=D64Clock::now();
    int rc=d64_alloc(b,bytes,udma);
    if (rc) { std::printf("dma64 stage=alloc kind=%s bytes=%zu errno=%d\n",udma?"udmabuf":"rpcmem",bytes,rc); return rc; }
    double alloc_us=d64_us(t);
    t=D64Clock::now();
    rc=fastrpc_mmap(CDSP_DOMAIN_ID,b.fd,b.base,0,bytes,FASTRPC_MAP_FD_DELAYED_EXTENDED);
    host_us=d64_us(t)+alloc_us;
    if (rc) { std::printf("dma64 stage=fastrpc_mmap_extended bytes=%zu status=0x%x\n",bytes,rc); return rc; }
    b.host=true;
    qb_dma64_result r;
    t=D64Clock::now();
    rc=d64_call(s,{b.fd,QB_D64_MAP,0,0,0,0,bytes,0,0},r);
    dsp_us=d64_us(t);
    va=r.va;
    if (rc || r.status) { std::printf("dma64 stage=HAP_mem_request_map bytes=%zu rpc=0x%x status=0x%x\n",bytes,rc,r.status); return rc?rc:(int)r.status; }
    b.dsp=true;
    return 0;
}
int d64_close(qx_hmx *s,D64Buffer &b) {
    int rc=0;
    qb_dma64_result r;
    if (b.dsp) { rc=d64_call(s,{b.fd,QB_D64_UNMAP,0,0,0,0,b.bytes,0,0},r); if (!rc) rc=r.status; if (!rc) b.dsp=false; }
    if (!rc && b.host) { rc=fastrpc_munmap(CDSP_DOMAIN_ID,b.fd,b.base,b.bytes); if (!rc) b.host=false; }
    if (rc) { std::printf("dma64 stage=close status=0x%x\n",rc); return rc; } // Keep a registered buffer until teardown.
    if (b.udma) {
        if (b.base) munmap(b.base,b.bytes);
        if (b.fd>=0) close(b.fd);
        if (b.memfd>=0) close(b.memfd);
    } else if (b.base) rpcmem_free(b.base);
    b=D64Buffer{};
    return 0;
}
int d64_fill(D64Buffer &b,size_t offset,size_t bytes,uint32_t seed,bool sync) {
    if (sync && sync_write(b.fd,DMA_BUF_SYNC_START)) return -1;
    for (size_t i=offset/4;i<(offset+bytes)/4;++i) b.base[i]=seed+(uint32_t)i;
    return sync?sync_write(b.fd,DMA_BUF_SYNC_END):0;
}
uint64_t d64_hash(const void *p,size_t bytes,size_t first_word) {
    uint64_t h=0;
    for (size_t w=0;w<bytes/4;++w) h+=qb_d64_mix(((const uint32_t *)p)[w],first_word+w);
    return h;
}
/* 1,000 rewrites of rotating record slots, each checked by a DSP hash. mode: 0 O_DIRECT into the slot,
   1 buffered pread into the slot, 2 O_DIRECT into a bounce buffer then memcpy, 3 CPU pattern without sync. */
int d64_rewrites(qx_hmx *s,D64Buffer &b,int direct,int plain,unsigned mode,const char *kind) {
    const size_t record=1277952;
    static const char *names[]={"O_DIRECT_into_slot","buffered_pread_into_slot","O_DIRECT_bounce_memcpy","cpu_pattern"};
    void *expect=nullptr,*bounce=nullptr;
    if (posix_memalign(&expect,4096,record) || posix_memalign(&bounce,4096,record)) return 1;
    unsigned bad=0,done=0;
    double fill_us=0;
    int err=0;
    qb_dma64_result r;
    for (unsigned i=0;i<1000;++i) {
        size_t slot=(i%48)*record;
        off_t at=(off_t)(((uint64_t)i*7919u%2000u)*record+4096u*(i%8));
        uint8_t *dst=(uint8_t *)b.base+slot;
        auto t=D64Clock::now();
        ssize_t got=(ssize_t)record;
        if (mode==0) got=pread(direct,dst,record,at);
        else if (mode==1) got=pread(plain,dst,record,at);
        else if (mode==2) { got=pread(direct,bounce,record,at); if (got==(ssize_t)record) memcpy(dst,bounce,record); }
        else d64_fill(b,slot,record,0x9e3779b9u*(i+1),false);
        fill_us+=d64_us(t);
        if (got!=(ssize_t)record) { err=errno; break; }
        uint64_t hash;
        if (mode==3) {
            for (size_t w=0;w<record/4;++w) ((uint32_t *)expect)[w]=0x9e3779b9u*(i+1)+(uint32_t)(slot/4+w);
            hash=d64_hash(expect,record,slot/4);
        } else {
            if (pread(plain,expect,record,at)!=(ssize_t)record) { err=errno; break; }
            hash=d64_hash(expect,record,slot/4);
        }
        int rc=d64_call(s,{b.fd,QB_D64_HASH,1,4096,0,1,b.bytes,slot,record},r);
        if (rc || r.status) { std::printf("dma64 stage=hash rpc=0x%x status=0x%x i=%u\n",rc,r.status,i); return 1; }
        ++done; bad+=r.hash!=hash;
    }
    std::printf("dma64 coherence buffer=%s fill=%s sync=none rewrites=%u mismatches=%u errno=%d fill_us_mean=%.0f\n",
                kind,names[mode],done,bad,err,done?fill_us/done:0);
    free(expect); free(bounce);
    return 0;
}
}

int qb_dma64(qx_hmx *s,const char *pack) {
    const size_t main_bytes=64u<<20, chunk=20480, length=chunk*3200;
    int direct=open(pack,O_RDONLY|O_DIRECT|O_CLOEXEC),plain=open(pack,O_RDONLY|O_CLOEXEC);
    if (direct<0 || plain<0 || lseek(plain,0,SEEK_END)<(off_t)(1277952ull*2001)) { std::printf("dma64 stage=pack_open\n"); return 1; }
    for (bool udma:{false,true}) {
        const char *kind=udma?"udmabuf":"rpcmem";
        D64Buffer b;
        double host_us=0,dsp_us=0;
        uint64_t va=0;
        int rc=d64_open(s,b,main_bytes,udma,host_us,dsp_us,va);
        std::printf("dma64 register buffer=%s bytes=%zu status=0x%x alloc_and_fastrpc_mmap_us=%.0f dsp_map_rpc_us=%.0f dsp_va=0x%llx extended=%u\n",
                    kind,main_bytes,rc,host_us,dsp_us,(unsigned long long)va,(unsigned)(va>>32!=0));
        if (rc) { d64_close(s,b); continue; }
        qb_dma64_result r;
        // (a) Correctness: the whole window, CPU pattern after DMA_BUF sync.
        for (unsigned workers:{1u,8u}) {
            uint32_t seed=0x1000u*workers;
            if (d64_fill(b,0,main_bytes,seed,true)) return 1;
            rc=d64_call(s,{b.fd,QB_D64_VERIFY,workers,(uint32_t)chunk,seed,1,main_bytes,0,length},r);
            std::printf("dma64 verify buffer=%s workers=%u ran=%u bytes=%zu rpc=0x%x status=0x%x words=%u bad_word=%u observed=0x%x engine=0x%x retained=%u us=%llu\n",
                        kind,workers,r.ran,length,rc,r.status,r.words,r.bad_word,r.observed,r.engine_status,r.retained,(unsigned long long)r.us);
            if (rc || r.status || r.words!=length/4) return 1;
        }
        // (b) Rate at 20 KB chunks against a 32-bit source in the DSP heap with 1-D descriptors.
        for (unsigned rep=0;rep<2;++rep) for (unsigned workers:{1u,8u}) for (unsigned mode:{QB_D64_RATE,QB_D64_RATE32}) {
            uint64_t len=mode==QB_D64_RATE?length:chunk*800,bytes=mode==QB_D64_RATE?main_bytes:len;
            uint32_t reps=mode==QB_D64_RATE?2:8;
            rc=d64_call(s,{b.fd,mode,workers,(uint32_t)chunk,0,reps,bytes,0,len},r);
            double gbs=r.us?double(len*reps)/r.us/1000:0;
            std::printf("dma64 rate buffer=%s source=%s workers=%u ran=%u chunk=%zu bytes=%llu rpc=0x%x status=0x%x us=%llu GB_s=%.2f\n",
                        kind,mode==QB_D64_RATE?"extended_40bit_type10":"heap_32bit_1d",workers,r.ran,chunk,
                        (unsigned long long)(len*reps),rc,r.status,(unsigned long long)r.us,gbs);
            if (rc || r.status) return 1;
        }
        // (c) Coherence of each fill method, 1,000 rewrites each, no DMA_BUF sync.
        for (unsigned mode=0;mode<4;++mode) if (d64_rewrites(s,b,direct,plain,mode,kind)) return 1;
        if (d64_close(s,b)) return 1;
    }
    close(direct); close(plain);
    // (d) Limits: many 256 MiB buffers while MemAvailable stays above 2 GiB, then many small buffers.
    for (bool udma:{false,true}) for (size_t each:{(size_t)256<<20,(size_t)16<<20}) {
        std::vector<D64Buffer> all;
        double host_sum=0,dsp_sum=0;
        uint64_t va=0;
        const char *stop="target";
        unsigned limit=each>(16u<<20)?24:60;
        while (all.size()<limit) {
            if (available_mib()<2048+(int64_t)(each>>20)) { stop="memavailable_2GiB"; break; }
            all.emplace_back();
            double h=0,d=0;
            if (d64_open(s,all.back(),each,udma,h,d,va)) { stop="register_failed"; break; }
            host_sum+=h; dsp_sum+=d;
        }
        size_t live=all.size()-(all.empty() || all.back().dsp?0:1);
        int check=-1;
        if (live) {
            auto t=D64Clock::now();
            int a=sync_write(all[0].fd,DMA_BUF_SYNC_START),z=sync_write(all[0].fd,DMA_BUF_SYNC_END);
            std::printf("dma64 sync buffer=%s buffer_mib=%zu start_end_us=%.0f status=%d/%d\n",udma?"udmabuf":"rpcmem",each>>20,d64_us(t),a,z);
            D64Buffer &last=all[live-1];
            qb_dma64_result r;
            check=d64_fill(last,each-1277952,1277952,77,true) ||
                  d64_call(s,{last.fd,QB_D64_VERIFY,1,4096,77,1,each,each-1277952,1277952},r) || r.status;
        }
        std::printf("dma64 limit buffer=%s buffer_mib=%zu registered=%zu registered_mib=%zu stop=%s mean_alloc_map_us=%.0f mean_dsp_map_rpc_us=%.0f last_verify=%s available_mib=%lld\n",
                    udma?"udmabuf":"rpcmem",each>>20,live,live*(each>>20),stop,live?host_sum/live:0,live?dsp_sum/live:0,check?"failed":"ok",(long long)available_mib());
        auto t=D64Clock::now();
        for (auto &x:all) if (d64_close(s,x)) return 1;
        std::printf("dma64 release buffers=%zu us=%.0f\n",all.size(),d64_us(t));
    }
    return 0;
}
