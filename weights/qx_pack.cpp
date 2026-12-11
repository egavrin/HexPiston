#include "pack_internal.h"
#include "qx_k_panel.h"
#include "vendor/picosha2.h"
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

// Version 3 has a canonical header. Each layer stores 256 routed records and its shared record.
// The header pins the trunk, then build-B shards 1 to 3, which supply the routed records.
// Routed projections hold the build-B Q2_K and Q4_K rows as 32-row tiles (qx_k_panel.h), a lossless relayout.
// Version 2 held the GGUF rows. Its header no longer matches, so open rejects it.
const std::array<unsigned char, qxp_alignment> qxp_header = [] {
    std::array<unsigned char, qxp_alignment> bytes{};
    constexpr char id[] = "QX-EXPERT-PACK-v3\nd7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11\n"
                          "6461af7b5ba3b888925e85cfbd15834705e30e69234c528963170b1ee051efd1\n"
                          "71b83f6501e5356adffa7ae5c4dbb485018e2c47b9c1784b44d903cc31af174f\n"
                          "92caba995e51efe9f9ccca4752f14d4cf753d893e7ed57d5d171483f66a86f8f\n";
    memcpy(bytes.data(),id,sizeof(id));
    return bytes;
}();

namespace {
void require(bool ok,const char *why) { if (!ok) throw std::runtime_error(why); }
int fail(char *error,size_t cap,const char *why) {
    if (error && cap) snprintf(error,cap,"%s",why);
    return -1;
}
void verify(const qx_weights *trunk) {
    char error[128];
    if (qx_weights_verify(trunk,QX_TRUNK,error,sizeof(error))) throw std::runtime_error(error);
}
}
void verify_routed(const qx_weights *const routed[qxp_routed_shards]) {
    char error[128];
    for (unsigned i=0;i<qxp_routed_shards;++i)
        if (qx_weights_verify(routed[i],qx_weight_role(QX_ROUTED_1+i),error,sizeof(error)))
            throw std::runtime_error("build-B shard "+std::to_string(i+1)+": "+error);
}
namespace {
bool read_all(int fd,uint64_t offset,void *out,size_t bytes) {
    auto *dst = static_cast<unsigned char *>(out);
    while (bytes) {
        ssize_t n=pread(fd,dst,bytes,offset);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) return false;
        dst+=n; offset+=n; bytes-=n;
    }
    return true;
}
void append(int fd,const unsigned char *src,size_t bytes,picosha2::hash256_one_by_one &hash) {
    hash.process(src,src+bytes);
    while (bytes) {
        ssize_t n=write(fd,src,bytes);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) throw std::runtime_error(std::string("pack write: ")+strerror(errno));
        src+=n; bytes-=n;
    }
}
struct Temporary {
    std::string path;
    int fd;
    explicit Temporary(const char *target): path(std::string(target)+".tmp.XXXXXX"),fd(mkstemp(path.data())) {
        require(fd>=0,"cannot create temporary pack");
    }
    ~Temporary() { close(fd); if (!path.empty()) unlink(path.c_str()); }
    void publish(const char *target) {
#ifdef __ANDROID__
        if (renameat2(AT_FDCWD,path.c_str(),AT_FDCWD,target,RENAME_NOREPLACE)==0) {
            path.clear();
            return;
        }
#else
        if (link(path.c_str(),target)==0) return;
#endif
        int err=errno;
        throw std::runtime_error("cannot publish pack: errno "+std::to_string(err)+" ("+strerror(err)+")");
    }
};
}

namespace {
// The pinned build-B shards hold Q2_K gate and up and Q4_K down projections in every layer. The pack tiles them.
constexpr uint32_t routed_type[3]={QX_TYPE_Q2_K_TILED,QX_TYPE_Q2_K_TILED,QX_TYPE_Q4_K_TILED},
                   routed_row_bytes[3]={672,672,288};
const qx_tensor *expert_tensor(const qx_weights *const files[],size_t count,unsigned layer,unsigned i,
                               bool shared,const qx_weights **owner) {
    const char *names[]={"gate","up","down"};
    char name[96];
    snprintf(name,sizeof(name),"blk.%u.ffn_%s_%s.weight",layer,names[i],shared?"shexp":"exps");
    auto *t=qx_weights_find_split(files,count,name,owner);
    uint32_t cols=i==2?512:2048, rows=i==2?2048:512;
    require(t && t->rank==(shared?2u:3u) && t->dims[0]==cols && t->dims[1]==rows &&
            t->dims[2]==(shared?1u:qxp_shared) && t->dims[3]==1,"unexpected expert shape");
    return t;
}
}

qx_pack::~qx_pack() { if (fd>=0) close(fd); }
void qx_pack::init(const qx_weights *trunk) {
    size=qxp_header.size();
    for (unsigned l=0;l<qxp_layers;++l) for (unsigned shared=0;shared<2;++shared) {
        auto &g=groups[l][shared];
        g.first.offset=size;
        for (unsigned i=0;i<3;++i) {
            uint32_t cols=i==2?512:2048, rows=i==2?2048:512;
            uint64_t type=routed_type[i],row_bytes=routed_row_bytes[i];
            if (shared) {
                auto *t=expert_tensor(&trunk,1,l,i,true,nullptr);
                g.tensor[i]=t; g.file[i]=trunk; type=t->type; row_bytes=t->row_bytes;
            }
            uint64_t bytes=row_bytes*rows;
            require(bytes && bytes<=UINT32_MAX-g.first.bytes,"invalid expert extent");
            g.first.projection[i]={uint32_t(g.first.bytes),uint32_t(bytes),uint32_t(type),rows,cols,uint32_t(row_bytes)};
            g.first.bytes+=bytes;
        }
        g.stride=(g.first.bytes+qxp_alignment-1)/qxp_alignment*qxp_alignment;
        size+=g.stride*(shared?1:qxp_shared);
    }
}
qx_pack_record qx_pack::record(unsigned layer,unsigned expert) const {
    bool shared=expert==qxp_shared;
    const auto &g=groups[layer][shared];
    auto r=g.first;
    if (!shared) r.offset+=g.stride*expert;
    return r;
}
void qx_pack::source(const qx_weights *const shards[],size_t count) {
    for (unsigned l=0;l<qxp_layers;++l) for (unsigned i=0;i<3;++i) {
        auto &g=groups[l][0];
        const qx_weights *owner=nullptr;
        auto *t=expert_tensor(shards,count,l,i,false,&owner);
        require(t->type==qx_k_tile_base(g.first.projection[i].type) && t->row_bytes==g.first.projection[i].row_bytes,
                "unexpected routed expert format");
        g.tensor[i]=t; g.file[i]=owner;
    }
}
std::vector<unsigned char> qx_pack::encode(unsigned layer,unsigned expert) const {
    bool shared=expert==qxp_shared;
    const auto &g=groups[layer][shared];
    std::vector<unsigned char> data(g.stride); // Zero record padding for reproducible output.
    for (unsigned i=0;i<3;++i) {
        const auto &p=g.first.projection[i];
        uint64_t src=shared?0:uint64_t(expert)*p.bytes;
        if (shared) {
            require(g.tensor[i] && !qx_weights_raw(g.file[i],g.tensor[i],src,data.data()+p.offset,p.bytes),
                    "cannot read expert source");
            continue;
        }
        std::vector<unsigned char> rows(p.bytes);
        require(g.tensor[i] && !qx_weights_raw(g.file[i],g.tensor[i],src,rows.data(),p.bytes),"cannot read expert source");
        qx_k_tile_rows(qx_k_tile_base(p.type),p.rows,p.cols,data.data()+p.offset,rows.data(),1);
    }
    return data;
}

int qx_pack_open(const char *path,const qx_weights *trunk,qx_pack **out,char *error,size_t capacity) {
    if (!out) return fail(error,capacity,"missing output handle");
    *out=nullptr;
    try {
        require(path,"missing pack path");
        auto pack=std::make_unique<qx_pack>();
        pack->fd=open(path,O_RDONLY|O_CLOEXEC);
        require(pack->fd>=0,"cannot open pack");
        decltype(qxp_header)::value_type header[qxp_alignment];
        require(read_all(pack->fd,0,header,sizeof(header)) && !memcmp(header,qxp_header.data(),sizeof(header)),
                "wrong pack version, source pin, or header");
        verify(trunk);
        pack->init(trunk);
        struct stat st{};
        require(!fstat(pack->fd,&st) && S_ISREG(st.st_mode) && uint64_t(st.st_size)==pack->size,"incorrect pack extent");
        *out=pack.release();
        return 0;
    } catch (const std::exception &e) { return fail(error,capacity,e.what()); }
}
void qx_pack_close(qx_pack *pack) { delete pack; }
int qx_pack_get(const qx_pack *pack,unsigned layer,unsigned expert,qx_pack_record *out) {
    if (!pack || !out || layer>=qxp_layers || expert>qxp_shared) return -1;
    *out=pack->record(layer,expert);
    return 0;
}
int qx_pack_read(const qx_pack *pack,unsigned layer,unsigned expert,void *out,size_t capacity) {
    qx_pack_record r;
    if (!out || qx_pack_get(pack,layer,expert,&r) || capacity<r.bytes) return -1;
    return read_all(pack->fd,r.offset,out,r.bytes)?0:-1;
}
int qx_pack_read_adjacent(const qx_pack *pack,unsigned layer,unsigned first,unsigned count,
                          void *const out[],size_t capacity) {
    qx_pack_record r;
    if (!out || count<2 || count>QX_PACK_RUN_MAX || first>=qxp_shared || count>qxp_shared-first ||
        qx_pack_get(pack,layer,first,&r) || capacity<r.bytes) return -1;
    if (pack->groups[layer][0].stride!=r.bytes) return 1;

    iovec buffers[QX_PACK_RUN_MAX];
    for (unsigned i=0;i<count;++i) {
        if (!out[i]) return -1;
        buffers[i]={out[i],size_t(r.bytes)};
    }
    uint64_t offset=r.offset;
    for (unsigned i=0;i<count;) {
        ssize_t n=preadv(pack->fd,buffers+i,count-i,offset);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) return -1;
        offset+=n;
        while (i<count && size_t(n)>=buffers[i].iov_len) n-=buffers[i++].iov_len;
        if (n) {
            buffers[i].iov_base=static_cast<unsigned char *>(buffers[i].iov_base)+n;
            buffers[i].iov_len-=n;
        }
    }
    return 0;
}

void qxp_write(const qx_weights *trunk,const qx_weights *const routed[],size_t count,const char *path) {
    require(path,"missing pack path");
    qx_pack layout;
    layout.init(trunk);
    layout.source(routed,count);
    Temporary output(path);
    picosha2::hash256_one_by_one hash;
    append(output.fd,qxp_header.data(),qxp_header.size(),hash);
    for (unsigned l=0;l<qxp_layers;++l) for (unsigned e=0;e<=qxp_shared;++e) {
        auto data=layout.encode(l,e);
        append(output.fd,data.data(),data.size(),hash);
    }
    struct stat st;
    require(!fstat(output.fd,&st) && uint64_t(st.st_size)==layout.size,"incomplete pack");
    require(!fsync(output.fd),"cannot sync pack");
    output.publish(path);
    hash.finish();
    printf("bytes=%llu sha256=%s\n",(unsigned long long)layout.size,picosha2::get_hash_hex_string(hash).c_str());
}
int qxp_build(const qx_weights *trunk,const qx_weights *const routed[qxp_routed_shards],const char *path,
              char *error,size_t capacity) {
    try {
        require(path,"missing pack path");
        struct stat st;
        require(lstat(path,&st)<0 && errno==ENOENT,"output pack already exists or is inaccessible");
        verify(trunk);
        verify_routed(routed);
        qxp_write(trunk,routed,qxp_routed_shards,path);
        return 0;
    } catch (const std::exception &e) { return fail(error,capacity,e.what()); }
}
