#include "qx_model.h"
#include "qx_tokenizer.h"
#include "graph_wire.h"
#include "cli_close.h"
#include "qx_pack.h"
#ifdef QX_PREFILL_PROFILE
#include "prefill_profile.h"
#endif
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <memory>
#include <thread>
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
#ifdef QX_PREFILL_PROFILE
int64_t process_read_bytes() {
    std::FILE *file=std::fopen("/proc/self/io","r");
    if (!file) return -1;
    char line[128];
    int64_t value=-1;
    while (std::fgets(line,sizeof(line),file) && std::sscanf(line,"read_bytes: %" SCNd64,&value)!=1) {}
    std::fclose(file);
    return value;
}
#endif
struct Phase {
    Clock::time_point start;
    qx_weight_stats weights{};
    qx_hmx_stats dsp{};
    qx_model_stats model{};
#ifdef QX_PREFILL_PROFILE
    int64_t process_read_bytes=-1;
#endif
};
struct Session {
    qx_pack *pack=nullptr;
    qx_df_pack *draft=nullptr;
    qx_weights *trunk=nullptr;
    qx_hmx *hmx=nullptr;
    qx_model *model=nullptr;
    bool closed=false;
#ifdef QX_PREFILL_PROFILE
    qx_prefill_profile prefill_profile{};
#endif
    /* The device pack that qx-pack wrote. Open checks its integrity record and reads no tensor data. */
    void open_weights(const char *path) {
        char error[256]={};
        if (qx_pack_open(path,&pack,error,sizeof(error))) throw std::runtime_error(error);
        trunk=qx_pack_weights(pack);
    }
    void open_transport(const char *path) {
        open_weights(path);
        qx_weights_enable_stats(trunk,1);
        check(qx_hmx_open(&hmx),"cDSP session");
    }
    void open_graph(unsigned context,unsigned first,unsigned last) {
        check(qx_model_open(&model,pack,hmx,context,first,last),"model open");
    }
    void snapshot(Phase &p) const {
        p.start=Clock::now();
        qx_weights_stats(trunk,&p.weights);
        check(qx_hmx_get_stats(hmx,&p.dsp),"cDSP statistics");
        p.model=qx_model_get_stats(model);
        p.weights.io_bytes+=p.model.compact_read_bytes;
        p.weights.io_us+=static_cast<uint64_t>(p.model.compact_read_seconds*1e6);
    }
    Phase begin_phase([[maybe_unused]] bool prefill=false) const {
        Phase p;
#ifdef QX_PREFILL_PROFILE
        if (prefill) p.process_read_bytes=process_read_bytes();
#endif
        snapshot(p);
        return p;
    }
#ifdef QX_PREFILL_PROFILE
    void report_prefill(int64_t wall,const Phase &before,const Phase &after) const {
        const auto &p=prefill_profile;
        const auto &a=after.model,&b=before.model;
        const auto &d=p.dsp_us;
        int64_t dsp_service=after.dsp.dsp_time_us-before.dsp.dsp_time_us;
        int64_t actual_rpc=p.rpc_ns/1000,slot_copy=p.slot_copy_ns/1000,bank_sync=p.bank_sync_ns/1000;
        int64_t storage=p.storage_s*1e6,serial_reads=p.serial_reader_s*1e6;
        int64_t reader_wait=p.reader_wait_s*1e6,reader_dispatch=p.reader_dispatch_s*1e6;
        int64_t host_residual=wall-actual_rpc-slot_copy-bank_sync-storage-serial_reads-reader_wait-reader_dispatch;
        int64_t dsp_residual=dsp_service;
        for (auto us:d) dsp_residual-=static_cast<int64_t>(us);
        std::fprintf(stderr,"prefill_host wall_us=%" PRId64 " fastrpc_rpc_us=%" PRId64 " fastrpc_transport_us=%" PRId64
                     " slot_copy_us=%" PRId64 " bank_sync_us=%" PRId64 " storage_us=%" PRId64
                     " serial_reader_us=%" PRId64 " reader_wait_us=%" PRId64 " reader_dispatch_us=%" PRId64
                     " host_unattributed_us=%" PRId64 "\n",
                     wall,actual_rpc,actual_rpc-dsp_service,slot_copy,bank_sync,storage,serial_reads,
                     reader_wait,reader_dispatch,host_residual);
        std::fprintf(stderr,"prefill_dsp service_us=%" PRId64 " acquire_us=%" PRIu64 " release_us=%" PRIu64
                     " worker_wait_us=%" PRIu64 " dma_wait_us=%" PRIu64 " slab_activation_us=%" PRIu64
                     " ple_us=%" PRIu64 " groups_us=%" PRIu64 " advance_us=%" PRIu64
                     " bank_sync_us=%" PRIu64 " slab_reduce_us=%" PRIu64 " activation_pack_us=%" PRIu64
                     " projection_io_us=%" PRIu64 " hyper_us=%" PRIu64
                     " compute_us=%" PRIu64 " dsp_unattributed_us=%" PRId64 "\n",
                     dsp_service,d[QX_DSP_ACQUIRE],d[QX_DSP_RELEASE],d[QX_DSP_WORKER_WAIT],d[QX_DSP_DMA_WAIT],
                     d[QX_DSP_ACTIVATION],d[QX_DSP_PLE],d[QX_DSP_GROUPS],d[QX_DSP_ADVANCE],d[QX_DSP_BANK_SYNC],
                     d[QX_DSP_SLAB_REDUCE],d[QX_DSP_ACTIVATION_PACK],d[QX_DSP_PROJECTION_IO],
                     d[QX_DSP_HYPER],d[QX_DSP_COMPUTE],dsp_residual);
        std::fprintf(stderr,"prefill_inclusive head_us=%" PRIu64 " dense_us=%" PRIu64 " moe_us=%" PRIu64
                     " gdn_us=%" PRIu64 " qsa_us=%" PRIu64 " reader_wall_us=%" PRIu64
                     " reader_graph_rpc_overlap_us=%" PRIu64 "\n",
                     a.resident_head_us-b.resident_head_us,a.resident_dense_us-b.resident_dense_us,
                     a.resident_moe_us-b.resident_moe_us,a.resident_gdn_us-b.resident_gdn_us,
                     a.resident_qsa_us-b.resident_qsa_us,p.reader_wall_us,
                     a.routed_overlap_us-b.routed_overlap_us);
        if (before.process_read_bytes<0 || after.process_read_bytes<before.process_read_bytes)
            std::fputs("prefill_storage process_read_bytes=unavailable\n",stderr);
        else std::fprintf(stderr,"prefill_storage process_read_bytes=%" PRId64 "\n",
                          after.process_read_bytes-before.process_read_bytes);
        const auto &replay=p.slab_replay;
        if (replay.layer)
            std::fprintf(stderr,"prefill_readahead_replay mode=%s start=0 rows=%u layer=%u first_expert=%d"
                         " attempted=%u transition_seen=%u transition_resume_us=%" PRIu64
                         " target_demand_refill_us=%" PRIu64 " target_demand_reader_wait_us=%" PRIu64
                         " target_demand_pack_bytes=%" PRIu64 " target_demand_pack_ranges=%" PRIu64
                         " pack_bytes=%" PRIu64 " pack_ranges=%" PRIu64 " supplied_hits=%" PRIu64
                         " supplied_bytes=%" PRIu64 " unused_bytes=%" PRIu64 " reader_wait_us=%" PRIu64
                         " reader_wall_us=%" PRIu64 " overlap_us=%" PRIu64 "\n",
                         replay.first<QG_EXPERTS?"replay":"control",(unsigned)QG_PREFILL_CAPTURE_ROWS,replay.layer,
                         replay.first<QG_EXPERTS?(int)replay.first:-1,replay.attempted,replay.transition_seen,
                         replay.transition_resume_us,replay.demand_refill_us,replay.demand_reader_wait_us,
                         replay.demand_pack_bytes,replay.demand_pack_ranges,
                         replay.pack_bytes,replay.pack_ranges,replay.supplied_hits,replay.supplied_bytes,
                         replay.pack_bytes-replay.supplied_bytes,replay.reader_wait_us,replay.reader_wall_us,replay.overlap_us);
    }
#endif
    void phase(const char *name,unsigned step,const Phase &before) const {
        Phase after;
        snapshot(after);
#ifdef QX_PREFILL_PROFILE
        bool prefill=!std::strcmp(name,"prefill");
        if (prefill) after.process_read_bytes=process_read_bytes();
#endif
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
#ifdef QX_PREFILL_PROFILE
        if (prefill)
            report_prefill(std::chrono::duration_cast<std::chrono::microseconds>(after.start-before.start).count(),
                           before,after);
#endif
        if (after.model.resident_steps!=before.model.resident_steps) {
            const auto &a=after.model,&b=before.model;
            std::fprintf(stderr,"resident_profile step=%u head_us=%" PRIu64 " dense_us=%" PRIu64
                         " moe_us=%" PRIu64 " gdn_us=%" PRIu64 " qsa_us=%" PRIu64
                         " routed_requests=%" PRIu64 " loaded_experts=%" PRIu64 " routed_groups=%" PRIu64
                         " ready_experts=%" PRIu64 " reader_wall_us=%" PRIu64 " ready_rpc_us=%" PRIu64
                         " reader_ready_overlap_us=%" PRIu64 " session_peak_batch_bytes=%" PRIu64 " staged_bytes=%" PRIu64
                         " routed_rpc_weight_bytes=%" PRIu64 " map_fallbacks=%" PRIu64
                         " routed_source_bytes=%" PRIu64 "\n",
                         step,a.resident_head_us-b.resident_head_us,a.resident_dense_us-b.resident_dense_us,
                         a.resident_moe_us-b.resident_moe_us,a.resident_gdn_us-b.resident_gdn_us,a.resident_qsa_us-b.resident_qsa_us,
                         a.routed_batches-b.routed_batches,a.routed_reads-b.routed_reads,a.routed_groups-b.routed_groups,
                         a.routed_ready_experts-b.routed_ready_experts,a.routed_read_wall_us-b.routed_read_wall_us,
                         a.routed_ready_rpc_us-b.routed_ready_rpc_us,a.routed_overlap_us-b.routed_overlap_us,a.routed_peak_batch,
                         a.routed_staged_bytes-b.routed_staged_bytes,a.routed_rpc_bytes-b.routed_rpc_bytes,
                         a.routed_map_fallbacks-b.routed_map_fallbacks,a.routed_source_bytes-b.routed_source_bytes);
            std::fprintf(stderr,"prefetch_profile step=%u reads=%" PRIu64 " used=%" PRIu64 " wasted=%" PRIu64
                         " joined=%" PRIu64 " dropped=%" PRIu64 " join_us=%" PRIu64 " refill_us=%" PRIu64 "\n",
                         step,a.prefetch_reads-b.prefetch_reads,a.prefetch_used-b.prefetch_used,
                         a.prefetch_wasted-b.prefetch_wasted,a.prefetch_joined-b.prefetch_joined,
                         a.prefetch_dropped-b.prefetch_dropped,a.prefetch_join_us-b.prefetch_join_us,
                         a.routed_refill_us-b.routed_refill_us);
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
        qx_dsp_counters c{}; check(qx_hmx_dsp_counters(hmx,&c),"cDSP counters");
        std::fprintf(stderr,"dsp_counters power_vote_failures=0x%x workers=%u hvx_units=0x%x vtcm_max_bytes=%u"
                     " stream_rows dense_vtcm=%" PRIu64 " dense_ddr=%" PRIu64 " expert_vtcm=%" PRIu64 " expert_ddr=%" PRIu64
                     " row_hits=%" PRIu64 " row_misses=%" PRIu64 " workspace_acquires=%" PRIu64
                     " workspace_releases=%" PRIu64 "\n",
                     c.power_vote_failures,c.workers,c.hvx_units,c.vtcm_max_bytes,
                     c.stream_rows[0],c.stream_rows[1],c.stream_rows[2],c.stream_rows[3],c.row_hits,c.row_misses,
                     c.workspace_acquires,c.workspace_releases);
        static const char *names[QX_KERNEL_CLASSES]={"head","dense","expert"};
        for (unsigned i=0;i<QX_KERNEL_CLASSES;++i) {
            const auto &k=c.kernel[i];
            auto rate=[&](uint64_t us) { return us ? static_cast<double>(k.bytes)/us/1e3 : 0.0; };
            std::fprintf(stderr,"dsp_kernel class=%s calls=%" PRIu64 " bytes=%" PRIu64 " total_us=%" PRIu64
                         " acquire_us=%" PRIu64 " run_us=%" PRIu64 " kernel_us=%" PRIu64 " dma_wait_us=%" PRIu64
                         " total_GB_s=%.3f run_GB_s=%.3f kernel_GB_s=%.3f\n",
                         names[i],k.calls,k.bytes,k.total_us,k.acquire_us,k.run_us,k.kernel_us,k.dma_wait_us,
                         rate(k.total_us),rate(k.run_us),rate(k.kernel_us));
        }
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
        qx_df_close(draft);draft=nullptr;
        qx_pack_close(pack);
        pack=nullptr;trunk=nullptr;
        return rc ? rc : hrc;
    }
    ~Session() { if (!closed) close(); }
};

void emit_token(qx_tokenizer *tok,uint32_t id) {
    int64_t n=qx_tokenizer_decode_token(tok,id,nullptr,0);
    if (n<0) throw std::runtime_error("token has no released byte representation");
    std::string bytes(size_t(n),'\0');
    if (qx_tokenizer_decode_token(tok,id,&bytes[0],bytes.size())!=n || std::fwrite(bytes.data(),1,bytes.size(),stdout)!=bytes.size())
        throw std::runtime_error("cannot emit token");
    std::fflush(stdout);
}
#ifdef QX_PREFILL_PROFILE
void load_prefill_replay(qx_prefill_profile &profile,const std::vector<uint32_t> &ids,
                         const char *path,unsigned layer) {
    auto capture=std::make_unique<qg_prefill_capture>();
    std::FILE *input=std::fopen(path,"rb");
    if (!input) throw std::runtime_error(std::string("cannot open prefill replay ")+path);
    bool read=std::fread(capture.get(),sizeof(*capture),1,input)==1 && std::fgetc(input)==EOF && !std::ferror(input);
    if (std::fclose(input) || !read || capture->magic!=QG_PREFILL_CAPTURE_MAGIC || capture->layer>=40 ||
        capture->rows!=QG_PREFILL_CAPTURE_ROWS || capture->vocab!=QG_VOCAB ||
        ids.size()!=capture->rows || !std::equal(ids.begin(),ids.end(),capture->tokens))
        throw std::runtime_error("invalid prefill replay or mismatched prompt tokens");
    for (const auto &groups:capture->groups) {
        unsigned assigned=0;
        for (unsigned e=0;e<QG_EXPERTS;++e) {
            if (groups[e]>capture->rows) throw std::runtime_error("invalid prefill replay group size");
            assigned+=groups[e];
        }
        if (assigned!=capture->rows*QG_TOP || groups[QG_EXPERTS]!=capture->rows)
            throw std::runtime_error("invalid prefill replay group totals");
    }
    unsigned first=0,best=0;
    for (unsigned start=0;start+QX_PACK_RUN_MAX<=QG_EXPERTS;++start) {
        unsigned selected=0;
        for (unsigned i=0;i<QX_PACK_RUN_MAX;++i) selected+=capture->groups[layer][start+i]!=0;
        if (selected>best) { first=start;best=selected; }
    }
    profile.slab_replay.layer=layer;
    profile.slab_replay.first=first;
    std::fprintf(stderr,"prefill_readahead_fixture source=QPC1 layer=%u first_expert=%u span_records=%u selected_records=%u\n",
                 layer,first,(unsigned)QX_PACK_RUN_MAX,best);
}

void write_prefill_capture(qx_model *model,const char *path,unsigned layer) {
    auto capture=std::make_unique<qg_prefill_capture>();
    check(qx_model_prefill_capture(model,0,capture.get()),"read prefill capture");
    if (capture->magic!=QG_PREFILL_CAPTURE_MAGIC || capture->layer!=layer ||
        capture->rows!=QG_PREFILL_CAPTURE_ROWS || capture->vocab!=QG_VOCAB)
        throw std::runtime_error("invalid prefill capture");
    std::FILE *file=std::fopen(path,"wbx");
    if (!file) throw std::runtime_error(std::string("cannot create prefill capture ")+path);
    auto written=std::fwrite(capture.get(),sizeof(*capture),1,file);
    if (std::fclose(file) || written!=1) {
        if (std::remove(path)) throw std::runtime_error(std::string("cannot write or remove prefill capture ")+path);
        throw std::runtime_error(std::string("cannot write prefill capture ")+path);
    }
}
#endif
void generate(char **args,bool fixed_count) {
    auto start=Clock::now();
    /* PACK DRAFT_PACK TIKTOKEN_MODEL CONTEXT PANEL COUNT TEXT */
    constexpr unsigned context=QG_CONTEXT,panel=QG_CHUNK;
    if (integer(args[3],1,QG_CONTEXT)!=context || integer(args[4],1,QG_SLAB_MAX)!=panel)
        throw std::runtime_error("production requires context 4096 and panel 32");
    unsigned cap=integer(args[5],1,context);
    /* Only the fixed-count benchmark may run the target alone, as the reference for the draft output. */
    const char *draft_path=std::strcmp(args[1],"-")?args[1]:nullptr;
    if (!draft_path && !fixed_count) throw std::runtime_error("generate requires a DFlash2 draft pack");
    Session s;
    /* TEXT "-" loads the model first and then reads the prompt from standard input, so that a caller can
       keep a loaded model ready. Its times count from the end of that input. */
    bool preload=!fixed_count && !std::strcmp(args[6],"-");
    auto encode=[context,cap](qx_tokenizer *tok,const char *text,size_t bytes) {
        auto length=qx_tokenizer_encode(tok,text,bytes,0,nullptr,0);
        if (length<=0 || uint64_t(length)+cap>context) throw std::runtime_error("empty prompt or requested tokens exceed context");
        std::vector<uint32_t> ids(static_cast<size_t>(length));
        if (qx_tokenizer_encode(tok,text,bytes,0,ids.data(),ids.size())!=length) throw std::runtime_error("tokenization failed");
        return ids;
    };
    std::packaged_task prepare_prompt([path=args[2],text=args[6],preload,&encode] {
        std::unique_ptr<qx_tokenizer,decltype(&qx_tokenizer_close)> tok(qx_tokenizer_open(path),&qx_tokenizer_close);
        if (!tok) throw std::runtime_error("cannot open released tokenizer");
        auto ids=preload?std::vector<uint32_t>():encode(tok.get(),text,std::strlen(text));
        return std::pair{std::move(tok),std::move(ids)};
    });
    auto prompt=prepare_prompt.get_future();
    std::exception_ptr transport_error;
    double transport_s;
    {
        struct TokenizerWorker {
            std::thread thread;
            ~TokenizerWorker() { if (thread.joinable()) thread.join(); }
        } worker;
        try { worker.thread=std::thread([&prepare_prompt] { prepare_prompt(); }); }
        catch (const std::system_error &) { prepare_prompt(); }
        auto transport_start=Clock::now();
        try { s.open_transport(args[0]); }
        catch (...) { transport_error=std::current_exception(); }
        transport_s=seconds(transport_start);
    }
    // Observe tokenizer errors first, even if opening the transport also failed.
    auto prepared=prompt.get();
    auto &tok=prepared.first;
    auto &ids=prepared.second;
#ifdef QX_PREFILL_PROFILE
    const char *capture_path=std::getenv("QX_PREFILL_CAPTURE");
    unsigned capture_layer=3;
    if (capture_path && *capture_path) {
        if (ids.size()!=QG_PREFILL_CAPTURE_ROWS) throw std::runtime_error("prefill capture requires 128 tokens");
        if (const char *layer=std::getenv("QX_PREFILL_CAPTURE_LAYER")) capture_layer=integer(layer,0,39);
    } else capture_path=nullptr;
#endif
    std::fprintf(stderr,"mode=%s pack=v%u pack_variant=%s mtp_width=0\n",fixed_count ? "fixed-count-benchmark" : "generate",
                 (unsigned)QX_PACK_VERSION,s.pack?qx_pack_variant(s.pack):"none");
    auto print_prompt=[&ids] {
        std::fprintf(stderr,"prompt_ids=");
        for (size_t j=0; j<ids.size(); ++j) std::fprintf(stderr,"%s%u",j ? "," : "",ids[j]);
        std::fputc('\n',stderr);
    };
    if (!preload) print_prompt();
    if (transport_error) std::rethrow_exception(transport_error);
    auto graph_start=Clock::now();
    s.open_graph(context,0,39);
    if (draft_path) {
        char error[256]={};
        if (qx_df_open(draft_path,&s.draft,error,sizeof(error))) throw std::runtime_error(error);
        check(qx_model_dflash_enable(s.model,s.draft),"install DFlash2 weights");
        const char *format=qx_df_layer_bytes(s.draft)==QX_DF_Q4_LAYER_BYTES?"q4k":"q8";
        std::fprintf(stderr,"draft=dflash2_%s max_verify_rows=%u\n",format,(unsigned)QX_DF_VERIFY);
    }
    std::fprintf(stderr,"model_open_s=%.6f startup_s=%.6f\n",transport_s+seconds(graph_start),seconds(start));
    if (preload) {
        std::fprintf(stderr,"ready\n");
        std::string text;
        char buffer[4096];
        for (size_t n;(n=std::fread(buffer,1,sizeof(buffer),stdin))>0;) text.append(buffer,n);
        start=Clock::now();
        ids=encode(tok.get(),text.data(),text.size());
        print_prompt();
    }
    /* The shipping MTP policy always selects one target row. Do not upload
       block 40 or retain a full FP32 anchor per position for unused drafts. */
    uint32_t next=0;
#ifdef QX_PREFILL_PROFILE
    const char *replay=std::getenv("QX_PREFILL_READAHEAD_REPLAY");
    const char *replay_layer=std::getenv("QX_PREFILL_READAHEAD_LAYER");
    if (replay_layer || (replay && *replay)) {
        if (ids.size()!=QG_PREFILL_CAPTURE_ROWS) throw std::runtime_error("read-ahead profiling requires 128 tokens");
        unsigned layer=replay_layer?integer(replay_layer,1,39):1;
        if (replay && *replay) load_prefill_replay(s.prefill_profile,ids,replay,layer);
        else {
            s.prefill_profile.slab_replay.layer=layer;
            s.prefill_profile.slab_replay.first=QG_EXPERTS;
        }
    }
    if (capture_path) check(qx_model_prefill_capture(s.model,capture_layer,nullptr),"enable prefill capture");
    qx_model_set_prefill_profile(s.model,&s.prefill_profile);
#endif
    auto prefill=s.begin_phase(true);
    for (size_t i=0;i<ids.size();i+=QG_SLAB_MAX) {
        size_t count=std::min<size_t>(QG_SLAB_MAX,ids.size()-i);
        bool final_chunk=i+count==ids.size();
        check(qx_model_prefill_slab(s.model,ids.data()+i,count,panel,nullptr,final_chunk?&next:nullptr),"prefill slab");
    }
    s.phase("prefill",0,prefill);
#ifdef QX_PREFILL_PROFILE
    qx_model_set_prefill_profile(s.model,nullptr);
    if (capture_path) write_prefill_capture(s.model,capture_path,capture_layer);
#endif
    uint32_t predictions[QX_DF_VERIFY]={next};
    unsigned emitted=1,total=0;
    for (;;) {
        bool stop=false;
        for (unsigned j=0;j<emitted;++j) {
            next=predictions[j];
            std::fprintf(stderr,"generated[%u]=%u elapsed_s=%.6f\n",total++,next,seconds(start));
            if (qx_tokenizer_is_eos(next)) {
                if (!fixed_count) { stop=true;break; }
            } else emit_token(tok.get(),next);
        }
        if (stop || total==cap) break;
        auto decode=s.begin_phase();
        if (s.draft) {
            check(qx_model_dflash_step(s.model,next,cap-total,!fixed_count,predictions,&emitted),"DFlash2 verification");
            if (!emitted || emitted>QX_DF_VERIFY || emitted>cap-total)
                throw std::runtime_error("invalid verified token count");
        } else {
            check(qx_model_predict(s.model,&next,1,nullptr,predictions),"target decode");
            emitted=1;
        }
        s.phase("verified_decode",total,decode);
    }
    s.report(); check(s.close(),"close");
}
}
int main(int argc,char **argv) {
    try {
        if (argc==9 && !std::strcmp(argv[1],"generate")) generate(argv+2,false);
        else if ((argc==9 || argc==10) && !std::strcmp(argv[1],"benchmark")) {
            if (argc==10) qx_model_cache_budget(integer(argv[9],720,5760));
            generate(argv+2,true);
        } else throw std::runtime_error("usage: qx-run generate PACK DRAFT_PACK TIKTOKEN_MODEL 4096 32 MAX_NEW RAW_TEXT\n"
                                       "       qx-run benchmark PACK DRAFT_PACK|- TIKTOKEN_MODEL 4096 32 FIXED_COUNT RAW_TEXT [CACHE_MIB]\n"
                                       "Write PACK with qx-pack build. The benchmark runs the target alone with -.\n"
                                       "generate with RAW_TEXT - loads the model, prints ready, then reads the prompt from standard input.");
    } catch (const std::exception &e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
    return 0;
}
