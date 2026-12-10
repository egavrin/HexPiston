#include "qx_model.h"
#include "qx_tokenizer.h"
#include "graph_wire.h"
#include "cli_close.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
unsigned integer(const char *arg,unsigned min,unsigned max) {
    char *end=nullptr;
    errno=0;
    unsigned long v=std::strtoul(arg,&end,10);
    if (errno || !*arg || *end || v<min || v>max) throw std::runtime_error("numeric argument outside supported range");
    return static_cast<unsigned>(v);
}
void check(int rc,const char *label) {
    if (rc) throw std::runtime_error(std::string(label)+" failed rc="+std::to_string(rc));
}
struct Phase {
    Clock::time_point start;
    qx_weight_stats weights{};
    qx_hmx_stats dsp{};
    qx_model_stats model{};
};
struct Session {
    qx_weights *trunk=nullptr,*ple=nullptr;
    qx_hmx *hmx=nullptr;
    qx_model *model=nullptr;
    bool closed=false;
    void open_weights(const char *trunk_path,const char *ple_path) {
        char error[256]={};
        if (qx_weights_open(trunk_path,&trunk,error,sizeof(error)) || qx_weights_open(ple_path,&ple,error,sizeof(error)))
            throw std::runtime_error(error);
    }
    void open(const char *trunk_path,const char *ple_path,unsigned context,unsigned first,unsigned last) {
        open_weights(trunk_path,ple_path);
        qx_weights_enable_stats(trunk,1); qx_weights_enable_stats(ple,1);
        check(qx_hmx_open(&hmx),"cDSP session");
        check(qx_model_open(&model,trunk,ple,hmx,context,first,last),"model open");
    }
    void snapshot(Phase &p) const {
        p.start=Clock::now();
        qx_weight_stats other{};
        qx_weights_stats(trunk,&p.weights); qx_weights_stats(ple,&other);
        p.weights.io_bytes+=other.io_bytes; p.weights.io_us+=other.io_us; p.weights.decode_us+=other.decode_us;
        check(qx_hmx_get_stats(hmx,&p.dsp),"cDSP statistics");
        p.model=qx_model_get_stats(model);
        p.weights.io_bytes+=p.model.compact_read_bytes;
        p.weights.io_us+=static_cast<uint64_t>(p.model.compact_read_seconds*1e6);
    }
    Phase begin_phase() const {
        Phase p;
        snapshot(p);
        return p;
    }
    void phase(const char *name,unsigned step,const Phase &before) const {
        Phase after;
        snapshot(after);
        double elapsed=std::chrono::duration<double>(after.start-before.start).count();
        std::fprintf(stderr,"phase=%s step=%u wall_s=%.6f io_bytes=%" PRIu64 " io_us=%" PRIu64
                     " unpack_us=%" PRIu64 " rpc_calls=%" PRIu64 " rpc_input_bytes=%" PRIu64
                     " compact_read_bytes=%" PRIu64 " compact_read_us=%" PRIu64
                     " compact_upload_bytes=%" PRIu64 " compact_uploads=%" PRIu64
                     " rpc_output_bytes=%" PRIu64 " rpc_s=%.6f dsp_us=%" PRIu64 " hmx_tiles=%" PRIu64 "\n",
                     name,step,elapsed,after.weights.io_bytes-before.weights.io_bytes,after.weights.io_us-before.weights.io_us,
                     after.weights.decode_us-before.weights.decode_us,after.dsp.commands-before.dsp.commands,
                     after.dsp.input_bytes-before.dsp.input_bytes,after.model.compact_read_bytes-before.model.compact_read_bytes,
                     static_cast<uint64_t>((after.model.compact_read_seconds-before.model.compact_read_seconds)*1e6),
                     after.model.compact_upload_bytes-before.model.compact_upload_bytes,
                     after.model.compact_uploads-before.model.compact_uploads,after.dsp.output_bytes-before.dsp.output_bytes,
                     after.model.rpc_seconds-before.model.rpc_seconds,after.dsp.dsp_time_us-before.dsp.dsp_time_us,after.dsp.hmx_tiles-before.dsp.hmx_tiles);
        std::fprintf(stderr,"fixed_phase=%s step=%u fixed_read_bytes=%" PRIu64 " fixed_rpc_weight_bytes=%" PRIu64
                     " fixed_pinned_bytes=%" PRIu64 " head_pinned_bytes=%" PRIu64 " fixed_windows=%" PRIu64
                     " fixed_records=%" PRIu64 " registered_bytes=%" PRIu64 " direct_head_bytes=%" PRIu64 "\n",
                     name,step,after.model.fixed_read_bytes-before.model.fixed_read_bytes,
                     after.model.fixed_upload_bytes-before.model.fixed_upload_bytes,after.model.fixed_window_bytes,
                     after.model.fixed_head_bytes,after.model.fixed_windows,after.model.fixed_records,after.model.fixed_window_extent,after.model.direct_head_bytes);
        if (after.model.resident_steps!=before.model.resident_steps) {
            const auto &a=after.model,&b=before.model;
            std::fprintf(stderr,"resident_profile step=%u head_us=%" PRIu64 " dense_us=%" PRIu64
                         " moe_us=%" PRIu64 " gdn_us=%" PRIu64 " qsa_us=%" PRIu64
                         " routed_requests=%" PRIu64 " loaded_experts=%" PRIu64 " publish_rpcs=%" PRIu64
                         " ready_experts=%" PRIu64 " reader_wall_us=%" PRIu64 " ready_rpc_us=%" PRIu64
                         " reader_ready_overlap_us=%" PRIu64 " session_peak_batch_bytes=%" PRIu64 " staged_bytes=%" PRIu64
                         " routed_rpc_weight_bytes=%" PRIu64 " map_fallbacks=%" PRIu64 "\n",
                         step,a.resident_head_us-b.resident_head_us,a.resident_dense_us-b.resident_dense_us,
                         a.resident_moe_us-b.resident_moe_us,a.resident_gdn_us-b.resident_gdn_us,a.resident_qsa_us-b.resident_qsa_us,
                         a.routed_batches-b.routed_batches,a.routed_reads-b.routed_reads,a.routed_groups-b.routed_groups,
                         a.routed_ready_experts-b.routed_ready_experts,a.routed_read_wall_us-b.routed_read_wall_us,
                         a.routed_ready_rpc_us-b.routed_ready_rpc_us,a.routed_overlap_us-b.routed_overlap_us,a.routed_peak_batch,
                         a.routed_staged_bytes-b.routed_staged_bytes,a.routed_rpc_bytes-b.routed_rpc_bytes,
                         a.routed_map_fallbacks-b.routed_map_fallbacks);
            std::fprintf(stderr,"resident_stream step=%u demand_wait_us=%" PRIu64 " publish_attempts=%" PRIu64
                         " graph_host_copy_bytes=%" PRIu64 " dsp_copy_bytes=%" PRIu64
                         " shared_groups=%" PRIu64 " shared_bytes=%" PRIu64
                         " shared_revisits=%" PRIu64 " shared_reread_bytes=%" PRIu64 "\n",
                         step,a.routed_demand_wait_us-b.routed_demand_wait_us,a.routed_publish_calls-b.routed_publish_calls,
                         a.routed_graph_host_copy_bytes-b.routed_graph_host_copy_bytes,a.routed_dsp_copy_bytes-b.routed_dsp_copy_bytes,
                         a.routed_shared_groups-b.routed_shared_groups,a.routed_shared_bytes-b.routed_shared_bytes,
                         a.routed_shared_revisits-b.routed_shared_revisits,a.routed_shared_reread_bytes-b.routed_shared_reread_bytes);
        }
    }
    void report() const {
        qx_hmx_stats dsp{}; check(qx_hmx_get_stats(hmx,&dsp),"cDSP statistics");
        auto s=qx_model_get_stats(model);
        std::fprintf(stderr,"compact_uploads=%" PRIu64 " compact_upload_bytes=%" PRIu64
                     " compact_evictions=%" PRIu64 " compact_evicted_bytes=%" PRIu64 " compact_fixed_evictions=%" PRIu64
                     " compact_pressure_retries=%" PRIu64 " compact_experts=%" PRIu64 " compact_head_windows=%" PRIu64 "\n",
                     s.compact_uploads,s.compact_upload_bytes,s.compact_evictions,s.compact_evicted_bytes,s.compact_fixed_evictions,s.compact_pressure_retries,s.compact_experts,s.compact_head_windows);
        std::fprintf(stderr,"compact_mapped_bytes=%" PRIu64 " mapped_live_bytes=%" PRIu64
                     " mapped_peak_bytes=%" PRIu64 " copy_peak_bytes=%" PRIu64 " resident_steps=%" PRIu64 " resident_misses=%" PRIu64 " resident_yields=%" PRIu64 " ple_read_ranges=%" PRIu64 "\n",
                     s.compact_mapped_bytes,s.mapped_live_bytes,s.mapped_peak_bytes,s.copy_peak_bytes,s.resident_steps,s.resident_misses,s.resident_yields,s.ple_read_ranges);
        std::fprintf(stderr,"weight_map_attempts=%" PRIu64 " weight_maps_live=%" PRIu64 " weight_maps_peak=%" PRIu64 "\n",
                     s.weight_map_attempts,s.weight_maps_live,s.weight_maps_peak);
        struct rusage usage{};
        if (!getrusage(RUSAGE_SELF,&usage)) {
#ifdef __APPLE__
            std::fprintf(stderr,"host_peak_rss_bytes=%ld\n",usage.ru_maxrss);
#else
            std::fprintf(stderr,"host_peak_rss_kib=%ld\n",usage.ru_maxrss);
#endif
        }
        uint64_t retained=0,peak=0,vtcm=0;
        check(qx_model_dsp_memory(model,&retained,&peak),"cDSP graph memory");
        check(qx_model_dsp_vtcm(model,&vtcm),"cDSP VTCM peak");
        std::fprintf(stderr,"dsp_graph_retained_bytes=%" PRIu64 " dsp_graph_peak_requested_bytes=%" PRIu64
                     " hmx_vtcm_request_bytes=%" PRIu64 "\n",retained,peak,vtcm);
        std::fprintf(stderr,"hmx_tiles=%llu commands=%llu rpc_in=%llu rpc_out=%llu slot_bytes=%u mapped_slots=%u "
                     "expert_sets=%llu ple_rows=%llu weight_rows=%llu read_unpack_s=%.6f rpc_s=%.6f\n",
                     (unsigned long long)dsp.hmx_tiles,(unsigned long long)dsp.commands,(unsigned long long)dsp.input_bytes,
                     (unsigned long long)dsp.output_bytes,dsp.slot_bytes,dsp.mapped_slots,(unsigned long long)s.expert_sets,
                     (unsigned long long)s.ple_rows,(unsigned long long)s.weight_rows,s.unpack_seconds,s.rpc_seconds);
    }
    int close() {
        if (closed) return 0;
        int rc=qx_model_close(model);
        if (rc) {
            std::fprintf(stderr,"model close retained resources rc=%d; retrying\n",rc);
            rc=qx_model_close(model);
            if (rc) return rc;
        }
        model=nullptr;
        closed=true;
        int hrc=close_session(&hmx);
        if (trunk) qx_weights_close(trunk);
        if (ple) qx_weights_close(ple);
        return rc ? rc : hrc;
    }
    ~Session() { if (!closed) close(); }
};
void verify(char **a) {
    Session s; s.open_weights(a[0],a[1]);
    char error[256]={};
    if (qx_weights_verify(s.trunk,QX_TRUNK,error,sizeof(error)) || qx_weights_verify(s.ple,QX_PLE,error,sizeof(error)))
        throw std::runtime_error(error);
    check(s.close(),"close"); std::puts("Verified pinned sizes and SHA-256 for trunk and PLE");
}

void emit_token(qx_tokenizer *tok,uint32_t id) {
    int64_t n=qx_tokenizer_decode_token(tok,id,nullptr,0);
    if (n<0) throw std::runtime_error("token has no released byte representation");
    std::string bytes(size_t(n),'\0');
    if (qx_tokenizer_decode_token(tok,id,&bytes[0],bytes.size())!=n || std::fwrite(bytes.data(),1,bytes.size(),stdout)!=bytes.size())
        throw std::runtime_error("cannot emit token");
    std::fflush(stdout);
}
void generate(char **a,bool fixed_count) {
    auto start=Clock::now();
    constexpr unsigned context=QG_CONTEXT,panel=QG_CHUNK,draft_width=QX_OPPO_MTP_WIDTH;
    if (integer(a[3],1,QG_CONTEXT)!=context || integer(a[4],1,QG_SLAB_MAX)!=panel)
        throw std::runtime_error("production requires context 4096 and panel 32");
    unsigned cap=integer(a[5],1,context);
    std::unique_ptr<qx_tokenizer,decltype(&qx_tokenizer_close)> tok(qx_tokenizer_open(a[2]),&qx_tokenizer_close);
    if (!tok) throw std::runtime_error("cannot open released tokenizer");
    auto length=qx_tokenizer_encode(tok.get(),a[6],std::strlen(a[6]),0,nullptr,0);
    if (length<=0 || uint64_t(length)+cap>context) throw std::runtime_error("empty prompt or requested tokens exceed context");
    std::vector<uint32_t> ids(static_cast<size_t>(length));
    if (qx_tokenizer_encode(tok.get(),a[6],std::strlen(a[6]),0,ids.data(),ids.size())!=length) throw std::runtime_error("tokenization failed");
    std::fprintf(stderr,"mode=%s shard_verification=external_preflight mtp_width=%u\n",
                 fixed_count ? "fixed-count-benchmark" : "generate",draft_width);
    std::fprintf(stderr,"prompt_ids=");
    for (size_t j=0; j<ids.size(); ++j) std::fprintf(stderr,"%s%u",j ? "," : "",ids[j]);
    std::fputc('\n',stderr);
    auto open_start=Clock::now();
    Session s; s.open(a[0],a[1],context,0,39);
    std::fprintf(stderr,"model_open_s=%.6f startup_s=%.6f\n",seconds(open_start),seconds(start));
    check(qx_model_mtp_enable(s.model),"enable MTP");
    uint32_t verified[5]; unsigned verified_count=0, verified_at=0;
    uint32_t next=0;
    auto prefill=s.begin_phase();
    bool use_slabs=ids.size()>QG_CHUNK;
    unsigned slab=use_slabs?QG_SLAB_MAX:panel;
    for (size_t i=0;i<ids.size();i+=slab) {
        size_t count=std::min<size_t>(slab,ids.size()-i);
        bool final_chunk=i+count==ids.size();
        if (use_slabs)
            check(qx_model_prefill_slab(s.model,ids.data()+i,count,panel,nullptr,final_chunk?&next:nullptr),"prefill slab");
        else check(qx_model_predict(s.model,ids.data()+i,count,nullptr,&next),"prefill");
    }
    s.phase("prefill",0,prefill);
    for (unsigned j=0; j<cap; ++j) {
        std::fprintf(stderr,"generated[%u]=%u elapsed_s=%.6f\n",j,next,seconds(start));
        if (qx_tokenizer_is_eos(next)) {
            if (!fixed_count) break;
        } else emit_token(tok.get(),next);
        if (j+1<cap) {
            if (verified_at==verified_count) {
                auto decode=s.begin_phase();
                check(qx_model_mtp_step(s.model,next,draft_width,cap-j-1,!fixed_count,verified,&verified_count),"verified MTP");
                verified_at=0;
                s.phase("verified_decode",j+1,decode);
            }
            next=verified[verified_at++];
        }
    }
    s.report(); check(s.close(),"close");
}
}
int main(int argc,char **argv) {
    try {
        if (argc==4 && !std::strcmp(argv[1],"verify")) verify(argv+2);
        else if (argc==9 && !std::strcmp(argv[1],"generate")) generate(argv+2,false);
        else if (argc==9 && !std::strcmp(argv[1],"benchmark")) generate(argv+2,true);
        else throw std::runtime_error("usage: qx-run verify TRUNK PLE\n"
                                     "       qx-run generate VERIFIED_TRUNK VERIFIED_PLE TIKTOKEN_MODEL 4096 32 MAX_NEW RAW_TEXT\n"
                                     "       qx-run benchmark VERIFIED_TRUNK VERIFIED_PLE TIKTOKEN_MODEL 4096 32 FIXED_COUNT RAW_TEXT");
    } catch (const std::exception &e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
    return 0;
}
