#include "wire.h"
#include "qx_hmx.h"
#include "qx_weights.h"
#include "qx_dense_layout.h"
#include "../../model/cli_close.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Bytes=std::vector<uint8_t>;
using Clock=std::chrono::steady_clock;
int qb_storage(const char *,const char *);
int qb_map(qx_hmx *,bool);
int qb_pool(qx_hmx *,unsigned bank_mib,unsigned target_mib);

extern "C" int qb_mapped_slots(qx_hmx *,uint8_t **,uint8_t **);
extern "C" int qb_mapped_run(qx_hmx *,unsigned,size_t,size_t);
struct Time { uint64_t loop=0,service=0,wall=0,rpc=0,tiles=0,calls=0; };
static int invoke(qx_hmx *session,unsigned op,const void *input,size_t ni,void *output,size_t no,
                  Time &t,bool has_header=false) {
    qx_hmx_stats before,after;
    if (qx_hmx_get_stats(session,&before)) return 1;
    uint8_t *mapped_in,*mapped_out;
    if (ni>QX_HMX_SLOT_BYTES || no>QX_HMX_SLOT_BYTES || qb_mapped_slots(session,&mapped_in,&mapped_out)) return 1;
    auto start=Clock::now();
    if (ni) std::memcpy(mapped_in,input,ni);
    auto rpc_start=Clock::now();
    int rc=qb_mapped_run(session,op,ni,no);
    auto rpc_end=Clock::now();
    if (!rc && no) std::memcpy(output,mapped_out,no);
    t.rpc+=std::chrono::duration_cast<std::chrono::microseconds>(rpc_end-rpc_start).count();
    auto us=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
    if (rc) { std::fprintf(stderr,"rpc op=%u rc=0x%x\n",op,rc); return rc; }
    if (qx_hmx_get_stats(session,&after)) return 1;
    t.wall+=us;
    t.service+=after.dsp_time_us-before.dsp_time_us;
    t.tiles+=after.hmx_tiles-before.hmx_tiles;
    ++t.calls;
    if (has_header) { qb_result r; std::memcpy(&r,output,sizeof(r)); t.loop+=r.loop_us; }
    return 0;
}

#include "parallel_host.inc"

static int dma_sweep(qx_hmx *session) {
    const char *stages[]={"invalid","user_dma_capability","vtcm_lease","ddr_prepare","submit","wait","verify"};
    for (unsigned tile:{16384u,262144u,1048576u}) for (unsigned rep=0;rep<6;++rep)
        for (unsigned trial=0;trial<2;++trial) {
            unsigned buffers=1+(trial+rep)%2;
            qb_dma_request q={tile,buffers,17+rep};
            qb_dma_result r={};
            int rc=qx_hmx_command(session,QB_DMA,&q,sizeof(q),&r,sizeof(r));
            if (rc) { std::printf("dma stage=rpc status=0x%x\n",rc); return 1; }
            uint64_t words=QB_DMA_BYTES/4;
            uint64_t expected=words*(2*q.seed+words-1)/2;
            bool valid=!r.status && !r.release_status && !r.retained && r.checked_words==words &&
                       r.checksum==expected && r.pipeline_us;
            double rate=valid?double(QB_DMA_BYTES)/r.pipeline_us/1000:0;
            std::printf("dma mode=user_dma_1d buffers=%u tile_bytes=%u bytes=%u grant_bytes=%u rep=%u warmup=%u stage=%s status=0x%x release_status=0x%x retained=%u engine_status=0x%x checked_words=%u checksum=%llu expected=%llu pipeline_us=%llu wait_us=%llu submit_to_done_us=%llu verified_pipeline_GB_s=%.4f\n",
                        buffers,tile,QB_DMA_BYTES,r.grant,rep,rep==0,r.stage<=6?stages[r.stage]:stages[0],r.status,
                        r.release_status,r.retained,r.engine_status,r.checked_words,(unsigned long long)r.checksum,
                        (unsigned long long)expected,(unsigned long long)r.pipeline_us,(unsigned long long)r.wait_us,
                        (unsigned long long)r.transfer_us,rate);
            if (!valid) return 1;
        }
    return 0;
}

static int echo(qx_hmx *session) {
    bool passed=true;
    for (unsigned bytes:{0u,4096u,1u<<20}) {
        Bytes in(bytes),out(bytes);
        for (unsigned rep=0;rep<12;++rep) {
            for (unsigned i=0;i<bytes;++i) in[i]=(i*13u+rep)%251;
            Time t;
            int rc=invoke(session,bytes?QB_COPY:QB_EMPTY,in.data(),bytes,out.data(),bytes,t);
            if (rc) {
                std::printf("rpc copy=volatile_word bytes=%u rep=%u result=error status=0x%x\n",bytes,rep,rc);
                passed=false;
                break;
            }
            auto mismatch=std::mismatch(in.begin(),in.end(),out.begin());
            if (mismatch.first!=in.end()) {
                std::printf("rpc copy=volatile_word bytes=%u rep=%u result=mismatch offset=%zu expected=%u observed=%u\n",
                            bytes,rep,(size_t)(mismatch.first-in.begin()),*mismatch.first,*mismatch.second);
                passed=false;
                break;
            }
            std::printf("rpc copy=%s bytes=%u rep=%u warmup=%u service_us=%llu android_rpc_us=%llu android_command_us=%llu\n",
                        bytes?"volatile_word":"none",bytes,rep,rep==0,(unsigned long long)t.service,(unsigned long long)t.rpc,(unsigned long long)t.wall);
        }
    }
    std::printf("rpc_summary passed=%u\n",passed);
    return !passed;
}

static int diagnose_echo(qx_hmx *session) {
    size_t bytes=1u<<20;
    Bytes in(bytes),out(QB_PAGE+bytes);
    bool passed=true;
    const char *names[]={"libc_memcpy","volatile_word","volatile_word_qurt_dcache_flush"};
    for (unsigned i=0;i<3;++i) {
        uint32_t seed=42+i;
        for (size_t j=0;j<bytes;++j) in[j]=(j*13u+seed)%251;
        Time t;
        int rc=invoke(session,QB_DIAG_MEMCPY+i,in.data(),in.size(),out.data(),out.size(),t);
        if (rc) {
            std::printf("rpc_diagnosis copy=%s rpc_status=0x%x\n",names[i],rc);
            passed=false;
            continue;
        }
        qb_copy_report r;
        std::memcpy(&r,out.data(),sizeof(r));
        auto mismatch=std::mismatch(in.begin(),in.end(),out.begin()+QB_PAGE);
        bool equal=mismatch.first==in.end();
        std::printf("rpc_diagnosis copy=%s bytes=%zu dsp_report_magic=0x%x seed=%u dsp_seed=%u expected_at_4096=%u dsp_source_4096=%u dsp_dest_4096=%u host_dest_4096=%u first_bad_source_page=%lld first_bad_dest_page=%lld flush_status=0x%x host_equal=%u",
                    names[i],bytes,r.magic,seed,r.seed,in[QB_PAGE],r.source_4096,r.destination_4096,out[2*QB_PAGE],
                    r.first_bad_source_page==UINT32_MAX?-1ll:(long long)r.first_bad_source_page,
                    r.first_bad_destination_page==UINT32_MAX?-1ll:(long long)r.first_bad_destination_page,r.flush_status,equal);
        if (!equal) std::printf(" first_bad_offset=%zu expected=%u observed=%u",
                                (size_t)(mismatch.first-in.begin()),*mismatch.first,*mismatch.second);
        std::puts("");
        if (!equal || r.magic!=0x51424531u || r.seed!=seed || r.first_bad_source_page!=UINT32_MAX ||
            r.first_bad_destination_page!=UINT32_MAX || r.flush_status) passed=false;
    }
    return !passed;
}

static int memory_sweep(qx_hmx *session) {
    unsigned checked_ddr=0,checked_flushed=0;
    bool invalid_ddr=false,transport_error=false;
    for (unsigned op:{QB_DDR,QB_DDR_FLUSH,QB_VTCM}) {
        std::vector<unsigned> sizes;
        bool ddr=op!=QB_VTCM;
        unsigned passes=op==QB_DDR_FLUSH?1:4;
        if (ddr) sizes={8u<<20,32u<<20,64u<<20,128u<<20};
        else for (unsigned n=8192;n<=(16u<<20);n*=2) sizes.push_back(n);
        for (unsigned bytes:sizes) for (unsigned rep=0;rep<4;++rep) {
            qb_memory q={bytes,17u+rep};
            qb_result r={};
            Time t;
            int rc=invoke(session,op,&q,sizeof(q),&r,sizeof(r),t,true);
            if (rc) {
                std::printf("memory op=%u request_bytes=%u rep=%u result=rpc_error status=0x%x\n",op,bytes,rep,rc);
                transport_error=true;
                break;
            }
            uint32_t expected=(uint32_t)((uint64_t)bytes*passes*(2*q.seed+255)/8);
            std::printf("%s request_bytes=%u rep=%u warmup=%u grant_or_checksum=%u status=0x%x loop_us=%llu service_us=%llu android_rpc_us=%llu android_command_us=%llu",
                op==QB_VTCM?"vtcm_hmx_v2":"ddr_hvx",bytes,rep,rep==0,r.value,r.status,
                (unsigned long long)t.loop,(unsigned long long)t.service,(unsigned long long)t.rpc,(unsigned long long)t.wall);
            if (ddr) {
                bool valid=!r.status && r.value==expected && t.loop>0;
                if (valid && rep) {
                    if (op==QB_DDR_FLUSH) ++checked_flushed;
                    else ++checked_ddr;
                }
                if (!r.status && !valid) invalid_ddr=true;
                std::printf(" result=%s passes=%u logical_read_bytes=%llu expected_checksum=%u cache=%s",
                            r.status?"unavailable":(valid?"checked":"invalid"),
                            passes,r.status?0ull:(unsigned long long)bytes*passes,expected,
                            op==QB_DDR_FLUSH?"qurt_dcache_flush_invalidate":"initialized_no_flush");
            }
            std::puts("");
        }
    }
    std::printf("ddr_summary available=%u checked_post_warmup_samples=%u checked_flushed_samples=%u invalid_sample=%u\n",
                checked_ddr+checked_flushed>0,checked_ddr,checked_flushed,invalid_ddr);
    return !(checked_ddr+checked_flushed) || invalid_ddr || transport_error;
}

struct Probe { const char *name; unsigned type,k,n; };
struct Error {
    double squared=0,reference=0,maximum=0;
    bool finite=true;
    void compare(const Bytes &actual,const Bytes &base) {
        for (size_t i=sizeof(qb_result);i<actual.size();i+=4) {
            float a,b;
            std::memcpy(&a,actual.data()+i,4);
            std::memcpy(&b,base.data()+i,4);
            finite=finite && std::isfinite(a) && std::isfinite(b);
            double diff=(double)a-b;
            squared+=diff*diff; reference+=(double)b*b;
            maximum=std::max(maximum,std::abs(diff));
        }
    }
    double rel() const { return std::sqrt(squared/std::max(reference,1e-30)); }
};
static int quant(qx_hmx *session,qx_weights *file,Probe probe,unsigned rows,unsigned m,unsigned repeats) {
    const auto *tensor=qx_weights_find(file,probe.name);
    if (!tensor || tensor->type!=probe.type || tensor->dims[0]!=probe.k || tensor->dims[1]!=probe.n ||
        rows>probe.n) return 1;
    const unsigned k=probe.k;
    struct Trial { Time matmul[3],decoder; Error errors[3]; };
    std::vector<Trial> trials(repeats);
    uint64_t host_prepare_us=0;
    uint64_t decoded=0;
    for (unsigned first=0;first<rows;first+=1024) {
        unsigned n=std::min(1024u,rows-first);
        auto prep_start=Clock::now();
        qb_shape shape={probe.type,m,n,k};
        size_t active=m*k*2,raw=n*tensor->row_bytes,fpbytes=n*k*2;
        Bytes packed(sizeof(shape)+active+raw),fp(sizeof(shape)+active+fpbytes);
        std::memcpy(fp.data(),&shape,sizeof(shape));
        for (unsigned i=0;i<m*k;++i) {
            uint32_t bits=i*2654435761u+1013904223u;
            uint16_t half=(bits>>16&0x8000u)|0x2800u|(bits>>18&0x7ffu);
            std::memcpy(fp.data()+sizeof(shape)+2*i,&half,2);
        }
        std::memcpy(packed.data(),fp.data(),sizeof(shape)+active);
        auto *w=packed.data()+sizeof(shape)+active;
        auto *control=fp.data()+sizeof(shape)+active;
        if (qx_weights_raw(file,tensor,first*tensor->row_bytes,w,raw) ||
            qx_weights_f16(file,tensor,0,first,n,(uint16_t *)control,n*k)) return 1;
        Bytes decode(sizeof(shape)+raw),bits(sizeof(qb_result)+fpbytes);
        std::memcpy(decode.data(),&shape,sizeof(shape));
        std::memcpy(decode.data()+sizeof(shape),w,raw);
        host_prepare_us+=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-prep_start).count();
        Time warm;
        for (unsigned phase=0;phase<=repeats;++phase) {
            if (invoke(session,QB_DECODE,decode.data(),decode.size(),bits.data(),bits.size(),
                       phase?trials[phase-1].decoder:warm,true)) return 1;
            if (std::memcmp(bits.data()+sizeof(qb_result),control,fpbytes)) {
                std::fprintf(stderr,"decoder parity failed %s first_row=%u phase=%u\n",probe.name,first,phase);
                return 1;
            }
        }
        decoded+=n*k;
        Bytes reference(sizeof(qb_result)+m*n*4),out(reference.size());
        for (unsigned phase=0;phase<=repeats;++phase) for (unsigned slot=0;slot<3;++slot) {
            unsigned variant=phase?(slot+phase-1)%3:slot;
            auto &input=variant?packed:fp;
            auto &result=(!phase && !variant)?reference:out;
            if (invoke(session,QB_FP16+variant,input.data(),input.size(),result.data(),result.size(),
                       phase?trials[phase-1].matmul[variant]:warm,true)) return 1;
            Error e;
            e.compare(result,reference);
            size_t header=sizeof(qb_result);
            if (variant!=2 && std::memcmp(result.data()+header,reference.data()+header,result.size()-header)) {
                auto mismatch=std::mismatch(result.begin()+header,result.end(),reference.begin()+header);
                size_t index=(mismatch.first-result.begin()-header)/sizeof(float);
                uint32_t observed,expected;
                std::memcpy(&observed,result.data()+header+index*sizeof(float),sizeof(observed));
                std::memcpy(&expected,reference.data()+header+index*sizeof(float),sizeof(expected));
                std::fprintf(stderr,"projection bit mismatch %s m=%u first=%u variant=%u phase=%u row=%zu col=%zu expected=0x%08x observed=0x%08x max=%g rel=%g\n",
                             probe.name,m,first,variant,phase,index/n,first+index%n,expected,observed,e.maximum,e.rel());
                return 1;
            }
            if (!e.finite || e.rel()>=0.002) {
                std::fprintf(stderr,"projection parity failed %s m=%u first=%u variant=%u phase=%u max=%g rel=%g\n",
                             probe.name,m,first,variant,phase,e.maximum,e.rel());
                return 1;
            }
            if (phase) trials[phase-1].errors[variant].compare(result,reference);
        }
    }
    for (unsigned sample=0;sample<repeats;++sample) {
        const auto &decoder=trials[sample].decoder;
        std::printf("decoder sample=%u name=%s type=%u expert=0 m=%u n=%u k=%u decoder_f16_equal=%llu host_prepare_us=%llu loop_us=%llu service_us=%llu android_rpc_us=%llu android_command_us=%llu calls=%llu command_excludes=host_prepare\n",
                    sample+1,probe.name,probe.type,m,rows,k,(unsigned long long)decoded,(unsigned long long)host_prepare_us,
                    (unsigned long long)decoder.loop,(unsigned long long)decoder.service,(unsigned long long)decoder.rpc,
                    (unsigned long long)decoder.wall,(unsigned long long)decoder.calls);
        const char *names[]={"fp16_hmx","exact_packed_hmx","exact_packed_hvx_dot"};
        for (unsigned i=0;i<3;++i) {
            auto &t=trials[sample].matmul[i];
            auto &error=trials[sample].errors[i];
            std::printf("quant sample=%u order=%u name=%s type=%u expert=0 m=%u n=%u k=%u path=%s decoder_f16_equal=%llu max_abs=%g rel_l2=%g compact_bytes=%llu loop_us=%llu service_us=%llu android_rpc_us=%llu android_command_us=%llu hmx_tiles=%llu hvx_dot_vectors=%llu calls=%llu command_excludes=host_prepare\n",
                sample+1,(i+3-sample%3)%3+1,probe.name,probe.type,m,rows,k,names[i],(unsigned long long)decoded,error.maximum,error.rel(),
                (unsigned long long)rows*tensor->row_bytes,(unsigned long long)t.loop,(unsigned long long)t.service,
                (unsigned long long)t.rpc,(unsigned long long)t.wall,(unsigned long long)t.tiles,i==2?(unsigned long long)m*rows*k/64:0,
                (unsigned long long)t.calls);
        }
    }
    return 0;
}

#include "production_workers.inc"

static int expert_pipeline_check(qx_hmx *session,qx_weights *file,unsigned m) {
    qb_expert_shape shape={{},m};
    Bytes payload(sizeof(shape)+2*m*2048);
    for (unsigned i=0;i<m*2048;++i) {
        uint32_t bits=i*2654435761u+1013904223u;
        uint16_t half=(bits>>16&0x8000u)|0x2800u|(bits>>18&0x7ffu);
        memcpy(payload.data()+sizeof(shape)+2*i,&half,2);
    }
    const char *names[]={"blk.3.ffn_gate_exps.weight","blk.3.ffn_up_exps.weight","blk.3.ffn_down_exps.weight"};
    for (unsigned i=0;i<3;++i) {
        const auto *tensor=qx_weights_find(file,names[i]);
        unsigned k=i==2?512:2048,n=i==2?2048:512;
        if (!tensor || tensor->rank!=3 || tensor->dims[0]!=k || tensor->dims[1]!=n) return 1;
        size_t pos=payload.size(),bytes=n*tensor->row_bytes;
        if (pos+bytes>QX_HMX_SLOT_BYTES) return 1;
        payload.resize(pos+bytes);
        if (qx_weights_raw(file,tensor,0,payload.data()+pos,bytes)) return 1;
        shape.types[i]=tensor->type;
    }
    memcpy(payload.data(),&shape,sizeof(shape));
    Bytes out[2]={Bytes(sizeof(qb_expert_result)+4*m*2048),Bytes(sizeof(qb_expert_result)+4*m*2048)};
    for (unsigned rep=0;rep<6;++rep) {
        Time t[2];
        for (unsigned slot=0;slot<2;++slot) {
            unsigned idx=(rep+slot)%2;
            if (parallel_invoke(session,idx?QB_EXPERT_PIPELINE:QB_EXPERT_REFERENCE,payload.data(),payload.size(),
                                out[idx].data(),out[idx].size(),t[idx],true)) return 1;
        }
        qb_expert_result base,result;
        memcpy(&base,out[0].data(),sizeof(base));
        memcpy(&result,out[1].data(),sizeof(result));
        bool equal=!memcmp(out[0].data()+sizeof(result),out[1].data()+sizeof(result),4*m*2048);
        bool passed=equal && !base.panels && base.workers==(m==32?4u:0u) && result.workers==4 &&
                    result.panels==(512+512+2048)/32 && t[0].tiles==t[1].tiles;
        printf("expert_pipeline layer=3 expert=0 m=%u rep=%u warmup=%u ref_us=%llu candidate_us=%llu "
               "packed_panels=%u grant_bytes=%u ref_workers=%u candidate_workers=%u output_bits_equal=%u passed=%u\n",
               m,rep,rep==0,(unsigned long long)t[0].loop,(unsigned long long)t[1].loop,
               result.panels,result.grant_bytes,base.workers,result.workers,equal,passed);
        if (!passed) return 1;
    }
    return 0;
}

static int dense_check(qx_hmx *session,qx_weights *file,const char *name,unsigned m,unsigned n,bool hvx) {
    const auto *tensor=qx_weights_find(file,name);
    if (!tensor || tensor->rank!=2 || tensor->dims[0]>8192 || tensor->dims[1]<n) return 1;
    unsigned k=tensor->dims[0],type=tensor->type;
    qb_shape shape={type,m,n,k};
    size_t bytes=qx_dense_bytes(QX_DENSE_V1,type,n,k),offset=sizeof(shape)+2*m*k;
    if (!bytes || bytes+offset>QX_HMX_SLOT_BYTES) return 1;
    Bytes raw(offset+bytes);
    memcpy(raw.data(),&shape,sizeof(shape));
    for (unsigned i=0;i<m*k;++i) {
        uint32_t bits=i*2654435761u+1013904223u;
        uint16_t half=(bits>>16&0x8000u)|0x2800u|(bits>>18&0x7ffu);
        memcpy(raw.data()+sizeof(shape)+2*i,&half,2);
    }
    if (qx_weights_raw(file,tensor,0,raw.data()+offset,bytes) || !qx_dense_finite(type,raw.data()+offset,bytes)) return 1;
    Bytes encoded(raw);
    for (unsigned j=0;j<n;j+=32) {
        size_t pos=offset+j*tensor->row_bytes;
        qx_dense_reorder_panel(type,std::min(32u,n-j),k,raw.data()+pos,encoded.data()+pos,0);
    }
    Bytes outputs[3];
    unsigned paths=hvx?3:2;
    const unsigned ops[]={QB_PACKED,QB_DENSE_DIRECT,QB_DENSE_HVX};
    for (unsigned i=0;i<paths;++i) outputs[i].resize(sizeof(qb_result)+4*m*n);
    bool passed=true;
    for (unsigned rep=0;rep<6;++rep) {
        Time t[3];
        for (unsigned slot=0;slot<paths;++slot) {
            unsigned idx=(rep+slot)%paths;
            auto &in=idx?encoded:raw;
            if (invoke(session,ops[idx],in.data(),in.size(),outputs[idx].data(),outputs[idx].size(),t[idx],true)) return 1;
        }
        bool equal=!memcmp(outputs[0].data()+sizeof(qb_result),outputs[1].data()+sizeof(qb_result),4*m*n);
        printf("dense_bench tensor=%s type=%u m=%u n=%u k=%u rep=%u warmup=%u raw_us=%llu direct_us=%llu output_bits_equal=%u",
               name,type,m,n,k,rep,rep==0,(unsigned long long)t[0].loop,(unsigned long long)t[1].loop,equal);
        if (hvx) {
            unsigned mismatches=0;
            for (unsigned i=0;i<n;++i)
                mismatches+=memcmp(outputs[0].data()+sizeof(qb_result)+4*i,outputs[2].data()+sizeof(qb_result)+4*i,4)!=0;
            printf(" hvx_us=%llu hvx_mismatches=%u",(unsigned long long)t[2].loop,mismatches);
            passed=passed && !mismatches && !t[2].tiles;
        }
        puts("");
        passed=passed && equal && t[0].tiles==t[1].tiles;
    }
    return !passed;
}

int main(int argc,char **argv) {
    setvbuf(stdout,nullptr,_IOLBF,0);
    if (argc==4 && !strcmp(argv[1],"storage")) return qb_storage(argv[2],argv[3]);
    bool dense_hvx=argc==6 && !strcmp(argv[1],"dense-hvx");
    bool dense=dense_hvx || (argc==6 && !strcmp(argv[1],"dense"));
    unsigned dense_m=0,dense_n=0;
    if (dense) {
        char *end;
        long m=strtol(argv[4],&end,10);
        if (*end || m<1 || m>64 || (dense_hvx && m!=1)) return 2;
        long n=strtol(argv[5],&end,10);
        if (*end || n<1 || n>1024) return 2;
        dense_m=(unsigned)m; dense_n=(unsigned)n;
    }
    bool expert_pipeline=argc==3 && !strcmp(argv[1],"expert-pipeline");
    bool production_workers=argc==3 && !strcmp(argv[1],"production-workers");
    bool parallel_ddr=argc==2 && !strcmp(argv[1],"hvx-ddr");
    bool parallel_expert=argc==3 && !strcmp(argv[1],"hvx-expert");
    bool pool=(argc==3 || argc==4) && !strcmp(argv[1],"map-pool");
    unsigned bank_mib=0,target_mib=1792;
    if (pool) {
        if (!strcmp(argv[2],"32")) bank_mib=32;
        else if (!strcmp(argv[2],"64")) bank_mib=64;
        if (argc==4) {
            char *end=nullptr;
            long target=std::strtol(argv[3],&end,10);
            if (*end || target<1 || target>2048) return 2;
            target_mib=(unsigned)target;
        }
        if (!bank_mib || target_mib<bank_mib || target_mib%bank_mib) {
            std::fprintf(stderr,"map-pool requires a 32 or 64 MiB bank and a target divisible by its size\n");
            return 2;
        }
    }
    bool dma=argc==2 && !strcmp(argv[1],"dma");
    bool calibrate=argc==2 && !strcmp(argv[1],"calibrate");
    bool owned=argc==2 && !strcmp(argv[1],"map-owned");
    bool map=owned || (argc==2 && !strcmp(argv[1],"map"));
    bool diagnosis=argc==2 && !strcmp(argv[1],"rpc-diagnose");
    bool rpc=calibrate || (argc==2 && !strcmp(argv[1],"rpc"));
    bool memory=calibrate || (argc==2 && !strcmp(argv[1],"memory"));
    bool panel=(argc==3 || argc==4) && !strcmp(argv[1],"quant");
    bool head=(argc==3 || argc==4) && !strcmp(argv[1],"head");
    if (!expert_pipeline && !dense && !production_workers && !parallel_ddr && !parallel_expert && !pool && !dma && !map && !diagnosis && !rpc && !memory && !panel && !head) {
        std::fprintf(stderr,"Usage: qx-bench expert-pipeline TRUNK | dense-hvx TRUNK TENSOR 1 N | dense TRUNK TENSOR M N | production-workers TRUNK | hvx-ddr | hvx-expert TRUNK | dma | calibrate | rpc | rpc-diagnose | memory | map | map-owned | map-pool BANK_MIB [TARGET_MIB] | storage TRUNK PLE | quant TRUNK [REPEATS] | head TRUNK [REPEATS]\n");
        return 2;
    }
    unsigned repeats=panel?5:1;
    if (!pool && argc==4) {
        char *end=nullptr;
        long count=std::strtol(argv[3],&end,10);
        if (*end || count<1 || count>64) { std::fprintf(stderr,"REPEATS must be 1 through 64\n"); return 2; }
        repeats=count;
    }
    qx_hmx *session=nullptr;
    int rc=qx_hmx_open(&session);
    qx_weights *file=nullptr;
    if (!rc && production_workers) rc=production_workers_check(session,argv[2]);
    if (!rc && parallel_ddr) rc=parallel_ddr_sweep(session);
    if (!rc && parallel_expert) rc=parallel_expert_sweep(session,argv[2]);
    if (!rc && pool) rc=qb_pool(session,bank_mib,target_mib);
    if (!rc && dma) rc=dma_sweep(session);
    if (!rc && map) rc=qb_map(session,owned);
    if (!rc && diagnosis) rc=diagnose_echo(session);
    if (!rc && (rpc || memory)) {
        int rpc_rc=rpc?echo(session):0;
        int memory_rc=memory?memory_sweep(session):0;
        rc=rpc_rc || memory_rc;
    }
    if (!rc && (panel || head || dense || expert_pipeline)) {
        char error[256];
        rc=qx_weights_open(argv[2],&file,error,sizeof(error));
        if (rc) std::fprintf(stderr,"%s\n",error);
        Probe probes[]={{"blk.3.ffn_gate_exps.weight",16,2048,512},{"blk.1.ffn_down_exps.weight",16,512,2048},
                        {"blk.16.ffn_gate_exps.weight",21,2048,512},{"blk.3.ffn_down_exps.weight",21,512,2048},
                        {"output.weight",13,2048,248320}};
        if (!rc && expert_pipeline) for (unsigned m:{1u,32u}) {
            rc=expert_pipeline_check(session,file,m);
            if (rc) break;
        }
        if (!rc && dense) rc=dense_check(session,file,argv[3],dense_m,dense_n,dense_hvx);
        if (!rc && head) rc=quant(session,file,probes[4],248320,1,repeats);
        if (panel) for (auto probe:probes) for (unsigned m=1;m<=64 && !rc;m*=2)
            rc=quant(session,file,probe,probe.type==13?1024:probe.n,m,repeats);
    }
    qx_weights_close(file);
    int cleanup=close_session(&session);
    return rc || cleanup?1:0;
}
