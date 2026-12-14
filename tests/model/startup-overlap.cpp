#ifdef NDEBUG
#error "The startup overlap check requires assertions."
#endif

#include <cassert>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unistd.h>

#define main qx_run_main
#include "../../model/main.cpp"
#undef main

struct qx_weights {};
struct qx_pack {};
struct qx_df_pack {};
struct qx_hmx {};
struct qx_model {};
struct qx_tokenizer {};

namespace {
const auto main_thread=std::this_thread::get_id();
std::mutex startup_mutex;
std::condition_variable startup_changed;
enum class Prompt { valid,missing_tokenizer,malformed };
enum class Open { valid,fastrpc_failure,weight_failure };
Prompt prompt_case;
Open open_case;
bool open_entered,transport_entered,tokenizer_entered,encode_finished,graph_entered,transport_closed;
qx_weights weight;
qx_pack device_pack;
qx_hmx transport;
qx_model graph;
qx_tokenizer tokenizer;
bool preload_case;
unsigned prompt_tokens,slab_tokens,slabs,targets,draft_steps,draft_enabled,draft_closed;
qx_df_pack draft_pack;

void meet_tokenizer() {
    assert(std::this_thread::get_id()==main_thread);
    std::unique_lock<std::mutex> lock(startup_mutex);
    open_entered=true;
    startup_changed.notify_one();
    assert(startup_changed.wait_for(lock,std::chrono::seconds(5),[]{ return tokenizer_entered; }));
}

void run_startup(Prompt prompt_input,Open open_result,const char *expected,unsigned tokens=1,bool fixed=false,
                 bool drafting=false,bool preload=false) {
    prompt_tokens=tokens;
    preload_case=preload;
    if (preload) {  // The prompt comes from standard input after the model is open.
        std::FILE *input=std::tmpfile();
        assert(input && std::fputc('x',input)=='x' && !std::fflush(input) && !std::fseek(input,0,SEEK_SET));
        assert(dup2(fileno(input),0)==0);
        std::clearerr(stdin);
        std::fclose(input);
    }
    slab_tokens=slabs=targets=draft_steps=draft_enabled=draft_closed=0;
    open_entered=transport_entered=tokenizer_entered=encode_finished=graph_entered=transport_closed=false;
    prompt_case=prompt_input;
    open_case=open_result;
    char pack[]="pack",vocab[]="vocab",context[]="4096",chunk[]="32",cap[]="4";
    char draft[]="draft.qxdf",none[]="-";
    char prompt[]={prompt_case==Prompt::malformed ? '\xff' : 'x','\0'};
    char *args[]={pack,drafting?draft:none,vocab,context,chunk,cap,preload?none:prompt};
    try {
        generate(args,fixed);
        assert(slabs==1 && slab_tokens==tokens);
        assert(draft_enabled==drafting && draft_closed==drafting);
        assert(targets==(fixed && !drafting?3u:0u));
        assert(draft_steps==(fixed && drafting?1u:0u));
        assert(!expected);
    } catch (const std::runtime_error &error) {
        assert(expected && !std::strcmp(error.what(),expected));
    }
    assert(open_entered && tokenizer_entered);
    assert(transport_entered==(open_case!=Open::weight_failure));
    assert(transport_closed==transport_entered);
    assert(encode_finished==(prompt_case==Prompt::valid));
    assert(graph_entered==(prompt_case==Prompt::valid && open_case==Open::valid));
}
}

qx_tokenizer *qx_tokenizer_open(const char *) {
    assert(std::this_thread::get_id()!=main_thread);
    std::unique_lock<std::mutex> lock(startup_mutex);
    assert(startup_changed.wait_for(lock,std::chrono::seconds(5),[]{ return open_entered; }));
    tokenizer_entered=true;
    startup_changed.notify_one();
    return prompt_case==Prompt::missing_tokenizer ? nullptr : &tokenizer;
}
void qx_tokenizer_close(qx_tokenizer *) {}
int64_t qx_tokenizer_encode(const qx_tokenizer *,const char *text,size_t bytes,int allow_special,uint32_t *ids,size_t capacity) {
    assert((std::this_thread::get_id()==main_thread)==preload_case);
    assert(bytes==1 && !allow_special);
    if (*text=='\xff') {
        assert(!ids && !capacity);
        return -1;
    }
    assert(*text=='x');
    if (ids) {
        assert(capacity==prompt_tokens);
        for (unsigned i=0;i<prompt_tokens;++i) ids[i]=42+i;
        encode_finished=true;
    }
    return prompt_tokens;
}
int64_t qx_tokenizer_decode_token(const qx_tokenizer *,uint32_t,char *,size_t) { std::abort(); }
int qx_tokenizer_is_eos(uint32_t id) { return id==1; }

int qx_pack_open(const char *path,qx_pack **out,char *error,size_t capacity) {
    assert(!std::strcmp(path,"pack"));
    if (open_case==Open::weight_failure) {
        meet_tokenizer();
        std::snprintf(error,capacity,"cannot open pack");
        return -1;
    }
    *out=&device_pack;
    return 0;
}
qx_weights *qx_pack_weights(const qx_pack *pack) { assert(pack==&device_pack); return &weight; }
const char *qx_pack_variant(const qx_pack *) { return "lossless"; }
void qx_pack_close(qx_pack *) {}
void qx_weights_enable_stats(qx_weights *,int) {}
void qx_weights_stats(const qx_weights *,qx_weight_stats *) {}

int qx_hmx_open(qx_hmx **out) {
    assert(open_case!=Open::weight_failure);
    transport_entered=true;
    meet_tokenizer();
    *out=&transport;
    return open_case==Open::fastrpc_failure ? EIO : 0;
}
int qx_hmx_close(qx_hmx **session) {
    assert(std::this_thread::get_id()==main_thread);
    if (open_case==Open::weight_failure) {
        assert(!*session);
        return 0;
    }
    assert(*session==&transport);
    *session=nullptr;
    transport_closed=true;
    return 0;
}
int qx_hmx_get_stats(qx_hmx *,qx_hmx_stats *) { return 0; }
int qx_hmx_dsp_counters(qx_hmx *,qx_dsp_counters *) { return 0; }

int qx_model_open(qx_model **out,qx_pack *pack,qx_hmx *hmx,unsigned context,unsigned first,unsigned last) {
    assert(std::this_thread::get_id()==main_thread && encode_finished!=preload_case);
    assert(pack==&device_pack && hmx==&transport && context==QG_CONTEXT && first==0 && last==39);
    graph_entered=true;
    *out=&graph;
    return 0;
}
int qx_model_close(qx_model *) { return 0; }
int qx_model_predict(qx_model *,const uint32_t *ids,unsigned count,float *,uint32_t *next) {
    assert(slab_tokens==prompt_tokens && count==1 && *ids==1);
    ++targets;
    *next=1;
    return 0;
}
int qx_df_open(const char *path,qx_df_pack **out,char *,size_t) {
    assert(!std::strcmp(path,"draft.qxdf")); *out=&draft_pack;return 0;
}
unsigned qx_df_layer_bytes(const qx_df_pack *pack) {
    assert(pack==&draft_pack);
    return prompt_tokens==77?QX_DF_LAYER_BYTES:QX_DF_Q4_LAYER_BYTES;
}
void qx_df_close(qx_df_pack *pack) { if (pack) { assert(pack==&draft_pack);++draft_closed; } }
int qx_model_dflash_enable(qx_model *m,const qx_df_pack *pack) {
    assert(m==&graph && pack==&draft_pack && !slabs);++draft_enabled;return 0;
}
int qx_model_dflash_step(qx_model *m,uint32_t anchor,unsigned remaining,int stop,
                         uint32_t *ids,unsigned *emitted) {
    assert(m==&graph && anchor==1 && remaining==3 && !stop && draft_enabled && !draft_closed);
    ++draft_steps;
    *emitted=3;
    for (unsigned i=0;i<3;++i) ids[i]=1;
    return 0;
}
void qx_model_cache_budget(unsigned) { std::abort(); }
int qx_model_mtp_enable(qx_model *) { std::abort(); }
int qx_model_mtp_step(qx_model *,uint32_t,unsigned,unsigned,int,uint32_t[5],unsigned *) { std::abort(); }
int qx_model_forward(qx_model *,const uint32_t *,unsigned,const float *,float *,float *) { std::abort(); }
int qx_model_prefill_slab(qx_model *model,const uint32_t *ids,unsigned count,unsigned panel,float *logits,uint32_t *next) {
    assert(model==&graph && count==std::min<unsigned>(QG_SLAB_MAX,prompt_tokens-slab_tokens));
    assert(panel==QG_CHUNK && !logits);
    for (unsigned i=0;i<count;++i) assert(ids[i]==42+slab_tokens+i);
    ++slabs;
    slab_tokens+=count;
    assert((next!=nullptr)==(slab_tokens==prompt_tokens));
    if (next) *next=1;
    return 0;
}
qx_model_stats qx_model_get_stats(const qx_model *) { return {}; }
int qx_model_dsp_memory(qx_model *,uint64_t *,uint64_t *) { return 0; }
int qx_model_dsp_vtcm(qx_model *,uint64_t *) { return 0; }

int main() {
    for (unsigned tokens:{1u,2u,6u,7u,31u,32u,33u,64u,2048u,2049u,4092u})
        run_startup(Prompt::valid,Open::valid,nullptr,tokens,true);
    run_startup(Prompt::valid,Open::valid,nullptr,77,true,true);
    run_startup(Prompt::valid,Open::valid,nullptr,1,false,true);
    run_startup(Prompt::valid,Open::valid,nullptr,5,false,true,true);
    const auto transport_error="cDSP session failed rc="+std::to_string(EIO);
    run_startup(Prompt::valid,Open::fastrpc_failure,transport_error.c_str(),1,false,true);
    run_startup(Prompt::missing_tokenizer,Open::valid,"cannot open released tokenizer",1,false,true);
    run_startup(Prompt::missing_tokenizer,Open::fastrpc_failure,"cannot open released tokenizer",1,false,true);
    run_startup(Prompt::malformed,Open::weight_failure,"empty prompt or requested tokens exceed context",1,false,true);
    std::puts("startup overlap checks passed");
}
