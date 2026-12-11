#include "pack_internal.h"
#include "k_quant.h"
#include "qx_q5_head.h"
#include "vendor/picosha2.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>
#include <cstddef>
#include <mutex>
#include <thread>
#include <unistd.h>

namespace {
#include "vendor/decode.inc"
void require(bool ok,const char *why) { if (!ok) throw std::runtime_error(why); }
int fail(char *error,size_t cap,const char *why) {
    if (error && cap) snprintf(error,cap,"%s",why);
    return -1;
}
uint64_t align(uint64_t x) { return (x+qxp_alignment-1)/qxp_alignment*qxp_alignment; }
bool read_all(int fd,uint64_t offset,void *out,size_t bytes) {
    auto *dst=static_cast<unsigned char *>(out);
    while (bytes) {
        ssize_t n=pread(fd,dst,std::min<size_t>(bytes,64u<<20),offset);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) return false;
        dst+=n; offset+=n; bytes-=n;
    }
    return true;
}
void write_all(int fd,uint64_t offset,const void *data,size_t bytes) {
    auto *src=static_cast<const unsigned char *>(data);
    while (bytes) {
        ssize_t n=pwrite(fd,src,std::min<size_t>(bytes,64u<<20),offset);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) throw std::runtime_error(std::string("pack write: ")+strerror(errno));
        src+=n; offset+=n; bytes-=n;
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

// Routed records hold the gate, up and down projections of the pinned set as tiles. The sources are Q2_K, Q2_K
// and Q4_K. The lossless pack keeps them. The dense pack requantizes the down projection to Q3_K
// (rel_l2 0.145 against its Q4_K values on 320 experts, Q2_K 0.286).
constexpr uint32_t routed_source[3]={10,10,12}, routed_row_bytes[3]={672,672,288}, routed_down=11;
uint32_t down_base(qxp_variant variant) { return variant==qxp_variant::dense ? routed_down : routed_source[2]; }
// The record of a down projection of GGUF type down (10, 11 or 12). The table entries of the routed tensors hold
// their tiled types, so open takes the record geometry from the pack.
qx_pack_record routed_record(uint32_t down) {
    require(down>=10 && down<=12,"unsupported routed down type");
    qx_pack_record r{};
    for (unsigned i=0;i<3;++i) {
        uint32_t cols=i==2?512:2048, rows=i==2?2048:512, base=i==2?down:routed_source[i], row=cols/256*qx_k_block_bytes(base);
        r.projection[i]={uint32_t(r.bytes),row*rows,qx_k_tile_type(base),rows,cols,row};
        r.bytes+=row*rows;
    }
    // 1277952 bytes (lossless) or 1138688 (Q3_K down): a multiple of 4096, so records are adjacent.
    require(r.bytes%qxp_alignment==0,"routed record is not page aligned");
    return r;
}
const qx_tensor *routed_tensor(const qx_weights *set,unsigned layer,unsigned i) {
    const char *names[]={"gate","up","down"};
    char name[96];
    snprintf(name,sizeof(name),"blk.%u.ffn_%s_exps.weight",layer,names[i]);
    auto *t=qx_weights_find(set,name);
    uint32_t cols=i==2?512:2048, rows=i==2?2048:512;
    require(t && t->rank==3 && t->dims[0]==cols && t->dims[1]==rows && t->dims[2]==qxp_experts &&
            t->type==routed_source[i] && t->row_bytes==routed_row_bytes[i],"unexpected routed expert format");
    return t;
}
std::string class_name(const char *name) {
    std::string s=name;
    if (!s.compare(0,4,"blk.")) s.erase(0,s.find('.',4)+1);
    return s;
}
bool starts(const char *s,const char *prefix) { return !strncmp(s,prefix,strlen(prefix)); }
// Matrices of the projection kernels (graph_host.c projection) and the shared expert.
bool kernel_matrix(const qx_tensor *t) {
    const char *dot=strrchr(t->name,'.');
    std::string base=class_name(t->name);
    return t->rank==2 && t->type==8 && t->dims[0]%256==0 && t->dims[0]<=8192 && dot && !strcmp(dot,".weight") &&
           base!="token_embd.weight" && base!="per_layer_token_embd.weight" && base!="ffn_gate_inp.weight" &&
           (!starts(base.c_str(),"ffn_") || base.find("_shexp.")!=std::string::npos);
}
uint64_t rows_of(const qx_tensor *t) { return t->dims[1]*t->dims[2]*t->dims[3]; }
// Dense classes of the attention and GDN projections take Q3_K tiles. Their rel_l2 against the Q8_0 source is
// 0.157 to 0.183 (Q4_K 0.078 to 0.094). The other Q8_0 matrices (hyperconnection up, PLE, MTP) take Q4_K.
bool q3_class(const std::string &base) {
    for (const char *name : {"attn_qkv_gate.weight","attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight","ssm_out.weight"})
        if (base==name) return true;
    return false;
}
void quantize_block(unsigned base,const float *x,unsigned char *out) {
    if (base==10) qx_k_quant::q2_k(x,out);
    else if (base==11) qx_k_quant::q3_k(x,out);
    else if (base==12) qx_k_quant::q4_k(x,out);
    else qx_k_quant::q5_k(x,out);
}
void decode_blocks(unsigned base,const unsigned char *in,float *out,int64_t count) {
    if (base==10) qz_decode_q2_k(in,out,count);
    else if (base==11) qx_q3_k_decode(in,out,count);
    else if (base==12) qz_decode_q4_k(in,out,count);
    else qz_decode_q5_k(in,out,count);
}

// Run f(first, count) over n rows on the hardware threads, in parts that are multiples of 32 rows.
template<class F> void parallel_rows(uint64_t n,F f) {
    unsigned threads=std::max(1u,std::min(8u,std::thread::hardware_concurrency()));
    uint64_t part=(n/threads+31)/32*32;
    if (n<=64 || threads==1) { f(0,n); return; }
    std::vector<std::thread> pool;
    std::exception_ptr error;
    std::mutex lock;
    for (uint64_t first=0;first<n;first+=part)
        pool.emplace_back([&,first] {
            try { f(first,std::min(part,n-first)); }
            catch (...) { std::lock_guard<std::mutex> g(lock); error=std::current_exception(); }
        });
    for (auto &t:pool) t.join();
    if (error) std::rethrow_exception(error);
}
}

qx_pack::~qx_pack() {
    if (fd>=0) close(fd);
    if (direct>=0) close(direct);
    qx_weights_close(weights);
}
qx_pack_record qx_pack::record(unsigned layer,unsigned expert) const {
    auto r=first;
    r.offset=routed_offset+(uint64_t(layer)*qxp_experts+expert)*first.bytes;
    return r;
}

qxp_plan qxp_layout(const qx_weights *set,qxp_variant variant) {
    qxp_plan plan;
    plan.variant=variant;
    require(qx_weights_count(set)==qxp_tensors,"unexpected tensor count in the model set");
    for (unsigned l=0;l<qxp_layers;++l) for (unsigned i=0;i<3;++i) routed_tensor(set,l,i);
    const qx_pack_record record=routed_record(down_base(variant));
    const uint64_t record_bytes=record.bytes;
    uint64_t offset=align(qxp_alignment+uint64_t(qxp_layers)*qxp_experts*record_bytes);
    for (size_t i=0;i<qxp_tensors;++i) {
        const qx_tensor *t=qx_weights_at(set,i);
        qxp_item item{t,qxp_kind::raw,{}};
        require(strlen(t->name)<sizeof(item.entry.name),"tensor name too long");
        strcpy(item.entry.name,t->name);
        item.entry.rank=t->rank;
        std::copy_n(t->dims,4,item.entry.dims);
        uint32_t stored;
        uint64_t bytes;
        require(!qx_weights_stored(set,t,0,nullptr,0,&stored,&bytes),"cannot describe a source tensor");
        unsigned layer=0;
        bool routed=t->rank==3 && sscanf(t->name,"blk.%u.",&layer)==1 && layer<qxp_layers &&
                    strstr(t->name,"_exps.weight");
        if (routed) {
            item.kind=qxp_kind::routed;
            stored=record.projection[strstr(t->name,"ffn_gate_")?0:strstr(t->name,"ffn_up_")?1:2].type;
            bytes=0;
        } else if (kernel_matrix(t)) {
            bool shared=strstr(t->name,"_shexp.")!=nullptr, head=!strcmp(t->name,"output.weight");
            item.kind=qxp_kind::panel;
            stored=QX_TYPE_Q8_0_TILED;
            // The 4.5-bit pack requantizes Q8_0 sources. The shared expert, Q4_0 sources and matrices with a
            // partial final panel keep their values.
            if (variant==qxp_variant::dense && head) item.kind=qxp_kind::head, stored=QX_TYPE_Q5_K_HEAD;
            else if (variant==qxp_variant::dense && !shared && stored==QX_TYPE_Q8_0_TILED &&
                     t->dims[1]%32==0 && bytes==t->bytes) {
                // Q3_K tiles stay 128-byte aligned for an even block count.
                bool q3=q3_class(class_name(t->name)) && t->dims[0]%512==0;
                item.kind=q3?qxp_kind::q3k:qxp_kind::q4k;
                stored=q3?QX_TYPE_Q3_K_TILED:QX_TYPE_Q4_K_TILED;
            }
            uint64_t blocks=rows_of(t)*(t->dims[0]/(stored==QX_TYPE_Q8_0_TILED?32:256));
            bytes=blocks*(stored==QX_TYPE_Q8_0_TILED?34:stored==QX_TYPE_Q5_K_HEAD?176:qx_k_block_bytes(qx_k_tile_base(stored)));
        }
        item.entry.type=stored;
        item.entry.bytes=bytes;
        item.entry.offset=bytes?offset:0;
        offset=align(offset+bytes);
        plan.items.push_back(item);
    }
    auto &h=plan.header;
    memcpy(h.magic,qxp_magic,sizeof(h.magic));
    h.version=QX_PACK_VERSION;
    h.tensors=qxp_tensors;
    h.routed_offset=qxp_alignment;
    h.routed_stride=record_bytes;
    h.table_offset=offset;
    h.file_bytes=offset+qxp_tensors*sizeof(qx_pack_entry);
    snprintf(h.variant,sizeof(h.variant),"%s",variant==qxp_variant::lossless?"lossless":"dense-q3k");
    std::vector<unsigned char> data(sizeof(h)+qxp_tensors*sizeof(qx_pack_entry));
    memcpy(data.data(),&h,sizeof(h));
    for (size_t i=0;i<qxp_tensors;++i) memcpy(data.data()+sizeof(h)+i*sizeof(qx_pack_entry),&plan.items[i].entry,sizeof(qx_pack_entry));
    picosha2::hash256(data.begin(),data.end(),h.record,h.record+32);
    return plan;
}

// Decode rows [first, first + count) of expert expert of t, quantize each 256-value block to GGUF type base
// on the hardware threads, and add the error to errors. Returns the GGUF rows.
static std::vector<unsigned char> requantize(const qx_weights *set,const qx_tensor *t,uint64_t expert,uint64_t first,
                                             uint64_t count,unsigned base,qxp_error *errors) {
    const uint64_t k=t->dims[0];
    const unsigned block=base==13?176:qx_k_block_bytes(base);
    std::vector<unsigned char> gguf(count*k/256*block);
    double error=0,signal=0;
    std::mutex lock;
    parallel_rows(count,[&](uint64_t a,uint64_t n) {
        std::vector<float> x(k),y(k);
        double e=0,s=0;
        for (uint64_t r=a;r<a+n;++r) {
            require(!qx_weights_f32(set,t,expert,first+r,1,x.data(),k),"cannot decode a source row");
            unsigned char *dst=gguf.data()+r*(k/256)*block;
            for (uint64_t b=0;b<k/256;++b) quantize_block(base,&x[256*b],dst+b*block);
            if (!errors) continue;
            decode_blocks(base,dst,y.data(),k);
            for (uint64_t i=0;i<k;++i) e+=double(y[i]-x[i])*(y[i]-x[i]), s+=double(x[i])*x[i];
        }
        std::lock_guard<std::mutex> g(lock);
        error+=e; signal+=s;
    });
    if (errors) { errors->error+=error; errors->signal+=signal; }
    return gguf;
}

std::vector<unsigned char> qxp_encode_routed(const qx_weights *set,qxp_variant variant,unsigned layer,unsigned expert,
                                             qxp_error *errors) {
    qx_pack_record r=routed_record(down_base(variant));
    std::vector<unsigned char> data(r.bytes);
    for (unsigned i=0;i<3;++i) {
        const auto &p=r.projection[i];
        const qx_tensor *t=routed_tensor(set,layer,i);
        const unsigned base=qx_k_tile_base(p.type);
        std::vector<unsigned char> rows;
        if (base==routed_source[i]) {
            rows.resize(p.bytes);
            require(!qx_weights_raw(set,t,uint64_t(expert)*p.bytes,rows.data(),p.bytes),"cannot read expert source");
        } else rows=requantize(set,t,expert,0,p.rows,base,i==2?errors:nullptr);
        qx_k_tile_rows(base,p.rows,p.cols,data.data()+p.offset,rows.data(),1);
    }
    return data;
}

std::vector<unsigned char> qxp_encode(const qx_weights *set,const qxp_item &item,uint64_t first,uint64_t count,
                                      qxp_error *errors) {
    const qx_tensor *t=item.source;
    const uint64_t k=t->dims[0], stored_row=item.entry.bytes/rows_of(t);
    std::vector<unsigned char> out(count*stored_row);
    if (item.kind==qxp_kind::raw) {
        require(!qx_weights_stored(set,t,first*stored_row,out.data(),out.size(),nullptr,nullptr),"cannot read a source tensor");
        return out;
    }
    std::vector<unsigned char> rows(count*t->row_bytes);
    require(!qx_weights_raw(set,t,first*t->row_bytes,rows.data(),rows.size()),"cannot read a source tensor");
    if (item.kind==qxp_kind::panel) {
        // shortcut: a non-finite Q8_0 scale fails the build, keep such a matrix as GGUF rows if one appears.
        require(qx_dense_finite(8,rows.data(),rows.size()),"non-finite Q8_0 scale in a kernel matrix");
        qx_k_tile_rows(8,count,k,out.data(),rows.data(),1);
        return out;
    }
    // Lossy kinds: decode the Q8_0 values, quantize each row, then lay the rows out for the kernel.
    const unsigned base=item.kind==qxp_kind::q3k?11:item.kind==qxp_kind::q4k?12:13;
    auto gguf=requantize(set,t,0,first,count,base,errors);
    if (base!=13) {
        qx_k_tile_rows(base,count,k,out.data(),gguf.data(),1);
        return out;
    }
    // The head: whole 1024-row windows from a window start.
    for (uint64_t r=0;r<count;r+=QX_Q5_HEAD_WINDOW) {
        qx_q5_head_window w{QX_Q5_HEAD_V1,uint32_t(first+r),uint32_t(std::min<uint64_t>(QX_Q5_HEAD_WINDOW,count-r))};
        size_t bytes=qx_q5_head_bytes(&w);
        require(bytes && !qx_q5_head_encode(&w,gguf.data()+r*QX_Q5_HEAD_ROW_BYTES,bytes,out.data()+r*QX_Q5_HEAD_ROW_BYTES,bytes),
                "cannot encode the Q5_K head");
    }
    return out;
}

namespace {
// Rows per conversion step: a multiple of 1024 (whole head windows and panels), at most about 64 MiB.
uint64_t step_rows(const qxp_item &item) {
    uint64_t row=std::max<uint64_t>(item.source->row_bytes,item.entry.bytes/rows_of(item.source));
    return std::max<uint64_t>(1024,(64u<<20)/row/1024*1024);
}
template<class F> void each_step(const qxp_item &item,F f) {
    uint64_t rows=rows_of(item.source),step=step_rows(item);
    for (uint64_t first=0;first<rows;first+=step) f(first,std::min(step,rows-first));
}
qxp_error *class_error(qxp_plan &plan,const qxp_item &item) {
    if (item.kind!=qxp_kind::q3k && item.kind!=qxp_kind::q4k && item.kind!=qxp_kind::head) return nullptr;
    std::string name=class_name(item.source->name);
    for (auto &e:plan.errors) if (e.name==name) { ++e.tensors; return &e; }
    plan.errors.push_back({name,1,0,0});
    return &plan.errors.back();
}
}

void qxp_check(const qx_weights *set,const qx_pack *pack,const qxp_plan &plan) {
    require(!memcmp(&pack->header,&plan.header,sizeof(plan.header)),"pack header differs from the sources");
    std::vector<unsigned char> data;
    for (unsigned l=0;l<qxp_layers;++l) for (unsigned e=0;e<qxp_experts;++e) {
        auto expected=qxp_encode_routed(set,plan.variant,l,e,nullptr);
        data.resize(expected.size());
        if (qx_pack_read(pack,l,e,data.data(),data.size()) || data!=expected) {
            char why[96];
            snprintf(why,sizeof(why),"pack data mismatch at layer %u expert %u",l,e);
            throw std::runtime_error(why);
        }
    }
    for (const auto &item:plan.items) {
        if (item.kind==qxp_kind::routed) continue;
        const uint64_t stored_row=item.entry.bytes/rows_of(item.source);
        each_step(item,[&](uint64_t first,uint64_t count) {
            auto expected=qxp_encode(set,item,first,count,nullptr);
            data.resize(expected.size());
            if (!read_all(pack->fd,item.entry.offset+first*stored_row,data.data(),data.size()) || data!=expected)
                throw std::runtime_error(std::string("pack data mismatch in ")+item.source->name);
            if (item.kind==qxp_kind::panel) {
                // The lossless layout converts back to the source rows.
                std::vector<unsigned char> rows(count*item.source->row_bytes),back(rows.size());
                require(!qx_weights_raw(set,item.source,first*item.source->row_bytes,rows.data(),rows.size()),"cannot read a source tensor");
                qx_k_tile_rows(8,count,item.source->dims[0],data.data(),back.data(),0);
                if (back!=rows) throw std::runtime_error(std::string("tiled Q8_0 does not invert in ")+item.source->name);
            }
        });
    }
}

void qxp_write(const qx_weights *set,qxp_variant variant,const char *path) {
    require(path,"missing pack path");
    auto plan=qxp_layout(set,variant);
    Temporary output(path);
    require(!ftruncate(output.fd,plan.header.file_bytes),"cannot size pack");
    write_all(output.fd,0,&plan.header,sizeof(plan.header));
    qxp_error routed{"ffn_down_exps.weight",qxp_layers*qxp_experts,0,0};
    for (unsigned l=0;l<qxp_layers;++l) for (unsigned e=0;e<qxp_experts;++e) {
        auto data=qxp_encode_routed(set,variant,l,e,&routed);
        write_all(output.fd,plan.header.routed_offset+(uint64_t(l)*qxp_experts+e)*plan.header.routed_stride,data.data(),data.size());
    }
    for (auto &item:plan.items) {
        if (item.kind==qxp_kind::routed) continue;
        const uint64_t stored_row=item.entry.bytes/rows_of(item.source);
        qxp_error *errors=class_error(plan,item);
        each_step(item,[&](uint64_t first,uint64_t count) {
            auto data=qxp_encode(set,item,first,count,errors);
            write_all(output.fd,item.entry.offset+first*stored_row,data.data(),data.size());
        });
    }
    for (size_t i=0;i<qxp_tensors;++i)
        write_all(output.fd,plan.header.table_offset+i*sizeof(qx_pack_entry),&plan.items[i].entry,sizeof(qx_pack_entry));
    require(!fsync(output.fd),"cannot sync pack");
    if (routed.signal) plan.errors.push_back(routed);
    for (auto &e:plan.errors)
        printf("quant_error class=%s tensors=%u rel_l2=%.6f\n",e.name.c_str(),e.tensors,std::sqrt(e.error/e.signal));
    // Verify at build: open the written file as the runtime does, then compare it with the sources.
    char error[256]{};
    qx_pack *raw=nullptr;
    if (qx_pack_open(output.path.c_str(),&raw,error,sizeof(error))) throw std::runtime_error(error);
    std::unique_ptr<qx_pack,decltype(&qx_pack_close)> pack(raw,qx_pack_close);
    qxp_check(set,pack.get(),plan);
    output.publish(path);
    printf("bytes=%llu variant=%s record=%s\n",(unsigned long long)plan.header.file_bytes,plan.header.variant,
           picosha2::bytes_to_hex_string(plan.header.record,plan.header.record+32).c_str());
}

int qx_pack_open(const char *path,qx_pack **out,char *error,size_t capacity) {
    if (!out) return fail(error,capacity,"missing output handle");
    *out=nullptr;
    try {
        require(path,"missing pack path");
        auto pack=std::make_unique<qx_pack>();
        pack->fd=open(path,O_RDONLY|O_CLOEXEC);
        require(pack->fd>=0,"cannot open pack");
#ifdef O_DIRECT
        pack->direct=open(path,O_RDONLY|O_CLOEXEC|O_DIRECT);
#endif
        auto &h=pack->header;
        require(read_all(pack->fd,0,&h,sizeof(h)) && !memcmp(h.magic,qxp_magic,sizeof(h.magic)) &&
                h.version==QX_PACK_VERSION,"wrong pack version or header");
        struct stat st{};
        require(!fstat(pack->fd,&st) && S_ISREG(st.st_mode) && uint64_t(st.st_size)==h.file_bytes,"incorrect pack extent");
        require(h.tensors==qxp_tensors && memchr(h.variant,0,sizeof(h.variant)) &&
                h.table_offset<=h.file_bytes && h.file_bytes-h.table_offset==h.tensors*sizeof(qx_pack_entry),
                "invalid pack table");
        std::vector<unsigned char> data(sizeof(h)+h.tensors*sizeof(qx_pack_entry));
        memcpy(data.data(),&h,sizeof(h));
        memset(data.data()+offsetof(qx_pack_header,record),0,sizeof(h.record));
        require(read_all(pack->fd,h.table_offset,data.data()+sizeof(h),data.size()-sizeof(h)),"cannot read pack table");
        uint8_t record[32];
        picosha2::hash256(data.begin(),data.end(),record,record+32);
        require(!memcmp(record,h.record,sizeof(record)),"pack integrity record mismatch");
        const auto *entries=reinterpret_cast<const qx_pack_entry *>(data.data()+sizeof(h));
        uint32_t down=0;
        for (size_t i=0;i<h.tensors;++i)
            if (!strncmp(entries[i].name,"blk.0.ffn_down_exps.weight",sizeof(entries[i].name))) down=qx_k_tile_base(entries[i].type);
        pack->first=routed_record(down);
        pack->routed_offset=h.routed_offset;
        require(h.routed_stride==pack->first.bytes && h.routed_offset%qxp_alignment==0 &&
                h.routed_offset>=sizeof(h) && h.routed_offset+uint64_t(qxp_layers)*qxp_experts*h.routed_stride<=h.table_offset,
                "invalid routed records");
        std::vector<qx_tensor> table(h.tensors);
        for (size_t i=0;i<h.tensors;++i) {
            const auto &e=entries[i];
            require(memchr(e.name,0,sizeof(e.name)) && (!e.bytes || (e.offset>=h.routed_offset+uint64_t(qxp_layers)*qxp_experts*h.routed_stride &&
                    e.offset<=h.table_offset && e.bytes<=h.table_offset-e.offset)),"invalid pack tensor extent");
            // Every routed tensor has the tiled type of its record projection.
            unsigned layer=0;
            bool routed=e.rank==3 && sscanf(e.name,"blk.%u.",&layer)==1 && layer<qxp_layers && strstr(e.name,"_exps.weight");
            require(!routed || e.type==pack->first.projection[strstr(e.name,"ffn_gate_")?0:strstr(e.name,"ffn_up_")?1:2].type,
                    "invalid routed records");
            table[i]=qx_tensor{e.name,e.type,e.rank,{e.dims[0],e.dims[1],e.dims[2],e.dims[3]},e.offset,e.bytes,0,i};
        }
        if (qx_weights_open_table(path,table.data(),table.size(),&pack->weights,error,capacity)) return -1;
        *out=pack.release();
        return 0;
    } catch (const std::exception &e) { return fail(error,capacity,e.what()); }
}
void qx_pack_close(qx_pack *pack) { delete pack; }
qx_weights *qx_pack_weights(const qx_pack *pack) { return pack ? pack->weights : nullptr; }
const char *qx_pack_variant(const qx_pack *pack) { return pack ? pack->header.variant : ""; }
int qx_pack_get(const qx_pack *pack,unsigned layer,unsigned expert,qx_pack_record *out) {
    if (!pack || !out || layer>=qxp_layers || expert>=qxp_experts) return -1;
    *out=pack->record(layer,expert);
    return 0;
}
/* The host expert cache stores routed records, so aligned reads skip the page cache.
   One direct request reads a record about three times faster than a buffered read. */
static int routed_fd(const qx_pack *pack,const void *out,const qx_pack_record &r) {
    return pack->direct>=0 && (reinterpret_cast<uintptr_t>(out)|r.offset|r.bytes)%qxp_alignment==0 ? pack->direct : pack->fd;
}
int qx_pack_read(const qx_pack *pack,unsigned layer,unsigned expert,void *out,size_t capacity) {
    qx_pack_record r;
    if (!out || qx_pack_get(pack,layer,expert,&r) || capacity<r.bytes) return -1;
    return read_all(routed_fd(pack,out,r),r.offset,out,r.bytes)?0:-1;
}
int qx_pack_read_range(const qx_pack *pack,unsigned layer,unsigned expert,uint64_t offset,void *out,size_t bytes) {
    qx_pack_record r;
    if (!out || qx_pack_get(pack,layer,expert,&r) || offset>r.bytes || bytes>r.bytes-offset) return -1;
    r.offset+=offset;
    r.bytes=bytes;
    return read_all(routed_fd(pack,out,r),r.offset,out,bytes)?0:-1;
}
