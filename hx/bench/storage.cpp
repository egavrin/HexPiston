#include "qx_weights.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using Clock=std::chrono::steady_clock;
struct Span { uint64_t offset; size_t length; };
struct Sample { uint64_t us=0,bytes=0; unsigned checksum=0; int error=0; };

unsigned random32(unsigned &seed) { seed=1664525u*seed+1013904223u; return seed; }

long long block_bytes() {
    FILE *f=fopen("/proc/self/io","r");
    if (!f) return -1;
    char line[128];
    long long value=-1;
    while (fgets(line,sizeof(line),f) && sscanf(line,"read_bytes: %lld",&value)!=1) {}
    fclose(f);
    return value;
}

int measure(const char *path,const char *pattern,const std::vector<Span> &work,
            unsigned depth,bool direct,unsigned &checksum) {
    int fd=open(path,O_RDONLY|O_CLOEXEC|(direct?O_DIRECT:0));
    if (fd<0) return errno;
    size_t max_length=0;
    for (auto s:work) max_length=std::max(max_length,s.length);
    std::vector<void *> buffers(depth,nullptr);
    int rc=0;
    for (auto &p:buffers) {
        rc=posix_memalign(&p,4096,max_length+8192);
        if (rc) break;
    }
    std::vector<Sample> samples(work.size());
    std::vector<std::thread> threads;
    std::atomic<unsigned> next{0},ready{0};
    std::atomic<bool> start{false};
    if (!rc) for (unsigned t=0;t<depth;++t) threads.emplace_back([&,t] {
        auto *buf=(uint8_t *)buffers[t];
        ++ready;
        while (!start.load()) std::this_thread::yield();
        for (;;) {
            unsigned i=next++;
            if (i>=work.size()) break;
            auto s=work[i];
            uint64_t offset=direct?s.offset & ~uint64_t(4095):s.offset;
            size_t prefix=s.offset-offset;
            size_t size=direct?(prefix+s.length+4095)&~size_t(4095):s.length;
            auto begin=Clock::now();
            ssize_t got;
            do { got=pread(fd,buf,size,offset); } while (got<0 && errno==EINTR);
            auto &sample=samples[i];
            sample.us=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-begin).count();
            if (got<0 || (size_t)got<prefix+s.length) { sample.error=got<0?errno:EIO; break; }
            sample.bytes=got;
            sample.checksum=buf[prefix]*257u+buf[prefix+s.length-1];
        }
    });
    while (ready<threads.size()) std::this_thread::yield();
    long long blocks_before=block_bytes();
    auto begin=Clock::now();
    start=true;
    for (auto &thread:threads) thread.join();
    auto elapsed=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-begin).count();
    long long blocks_after=block_bytes();
    for (auto p:buffers) free(p);
    close(fd);
    if (rc) return rc;
    uint64_t requested=0,actual=0;
    std::vector<uint64_t> times;
    checksum=0;
    for (size_t i=0;i<samples.size();++i) {
        if (samples[i].error) return samples[i].error;
        requested+=work[i].length;
        actual+=samples[i].bytes;
        checksum=checksum*31u+samples[i].checksum;
        times.push_back(samples[i].us);
    }
    std::sort(times.begin(),times.end());
    std::printf("storage pattern=%s mode=%s depth=%u seed=42 cache=uncontrolled ops=%zu logical_bytes=%llu syscall_bytes=%llu process_read_bytes=%lld wall_us=%lld p50_us=%llu p95_us=%llu checksum=%u\n",
                pattern,direct?"direct":"buffered",depth,work.size(),(unsigned long long)requested,
                (unsigned long long)actual,blocks_before<0 || blocks_after<0?-1:blocks_after-blocks_before,
                (long long)elapsed,(unsigned long long)times[(times.size()-1)/2],
                (unsigned long long)times[(95*times.size()+99)/100-1],checksum);
    return 0;
}

int sweep(const char *path,const char *pattern,const std::vector<Span> &spans) {
    unsigned reference=0;
    bool seen=false;
    for (unsigned depth:{1u,4u,8u}) for (bool direct:{false,true}) {
        unsigned sum=0;
        int rc=measure(path,pattern,spans,depth,direct,sum);
        if (direct && (rc==EINVAL || rc==ENOTSUP || rc==EPERM)) {
            std::printf("storage pattern=%s mode=direct depth=%u unavailable_errno=%d\n",pattern,depth,rc);
            continue;
        }
        if (rc || (seen && reference!=sum)) {
            std::fprintf(stderr,"storage failed pattern=%s depth=%u direct=%d errno=%d checksum=%u expected=%u\n",
                         pattern,depth,direct,rc,sum,reference);
            return 1;
        }
        reference=sum; seen=true;
    }
    return 0;
}

int cases(const char *path,qx_weights *file,bool ple) {
    unsigned seed=42;
    std::vector<Span> spans;
    if (ple) {
        const auto *t=qx_weights_at(file,0);
        if (!t || t->rank!=2 || t->type!=8 || t->row_bytes!=136) return 1;
        for (unsigned i=0;i<1024;++i)
            spans.push_back({t->offset+(random32(seed)%t->dims[1])*t->row_bytes,(size_t)t->row_bytes});
        return sweep(path,"ple_q8_rows",spans);
    }
    struct stat st;
    if (stat(path,&st) || st.st_size<(64<<20)) return 1;
    for (unsigned i=0;i<64;++i) spans.push_back({(uint64_t)i<<20,1u<<20});
    if (sweep(path,"sequential_1m",spans)) return 1;
    spans.clear();
    for (unsigned i=0;i<1024;++i)
        spans.push_back({(random32(seed)%(uint64_t(st.st_size)/4096))*4096,4096});
    if (sweep(path,"random_4k",spans)) return 1;
    spans.clear();
    seed=42;
    uint64_t layer_mask=0;
    unsigned expert_parities=0;
    for (unsigned i=0;i<64;++i) {
        // A coprime stride covers all 40 layers before the schedule repeats.
        unsigned layer=(42+17*i)%40;
        unsigned draw=random32(seed);
        layer_mask|=uint64_t(1)<<layer;
        for (const char *op:{"gate","up","down"}) {
            char name[64];
            snprintf(name,sizeof(name),"blk.%u.ffn_%s_exps.weight",layer,op);
            const auto *t=qx_weights_find(file,name);
            if (!t || t->rank!=3) return 1;
            size_t bytes=t->dims[1]*t->row_bytes;
            unsigned expert=(uint64_t(draw)*t->dims[2])>>32;
            expert_parities|=1u<<(expert&1u);
            spans.push_back({t->offset+expert*bytes,bytes});
        }
    }
    if (layer_mask!=(uint64_t(1)<<40)-1 || expert_parities!=3) {
        std::fprintf(stderr,"expert workload lacks layer or expert parity coverage\n");
        return 1;
    }
    std::printf("expert_selection seed=42 layers=40 even_experts=1 odd_experts=1 requests=%zu\n",spans.size());
    return sweep(path,"expert_gate_up_down",spans);
}
}

int qb_storage(const char *trunk,const char *ple) {
    for (unsigned role=0;role<2;++role) {
        const char *path=role?ple:trunk;
        qx_weights *file=nullptr;
        char error[256];
        if (qx_weights_open(path,&file,error,sizeof(error))) { std::fprintf(stderr,"%s\n",error); return 1; }
        int rc=cases(path,file,role);
        qx_weights_close(file);
        if (rc) return rc;
    }
    return 0;
}
