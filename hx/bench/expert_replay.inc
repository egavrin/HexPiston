#pragma push_macro("QX_PREFILL_PROFILE")
#undef QX_PREFILL_PROFILE
#define QX_PREFILL_PROFILE 1
#include "../../model/graph_wire.h"
#pragma pop_macro("QX_PREFILL_PROFILE")

static_assert(sizeof(qg_prefill_capture)==1544288,"QPC1 layout size");

constexpr unsigned EXPERT_PACKED_PANELS=(2*512+QG_H)/32;
constexpr unsigned EXPERT_HMX_TILES=3*(512/32)*(QG_H/32);
enum { ROUTE_SERIAL, ROUTE_WORKERS, ROUTE_PACKED, ROUTE_PARTIAL_PACKED, ROUTE_COUNT };

static unsigned expert_route(const qb_expert_result &r) {
    if (r.panels) return r.panels==EXPERT_PACKED_PANELS?ROUTE_PACKED:ROUTE_PARTIAL_PACKED;
    return r.workers?ROUTE_WORKERS:ROUTE_SERIAL;
}

static int expert_replay_case(qx_hmx *session,qx_weights *file,const qg_prefill_capture &capture,
                              unsigned expert,const std::vector<unsigned> &rows,unsigned first,unsigned m,
                              const char *selection,bool wide=false) {
    qb_expert_shape shape={{},m};
    size_t input_row=sizeof(capture.inputs[0]);
    size_t input_header=wide?sizeof(qb_wide_expert_shape):sizeof(shape);
    Bytes payload(input_header+m*input_row);
    for (unsigned i=0;i<m;++i)
        memcpy(payload.data()+input_header+i*input_row,capture.inputs[rows[first+i]],input_row);
    if (load_expert_weights(file,capture.layer,expert,shape,payload)) {
        std::fprintf(stderr,"expert_replay weights missing layer=%u expert=%u\n",capture.layer,expert);
        return 1;
    }
    if (wide) {
        qb_wide_expert_shape header={shape,expert==QG_EXPERTS};
        memcpy(payload.data(),&header,sizeof(header));
    }
    std::printf("%s_case layer=%u expert=%u group_rows=%zu m=%u selection=%s group_offset=%u "
                "gate_type=%u up_type=%u down_type=%u token_positions=",
                wide?"expert_wide":"expert_replay",capture.layer,expert,rows.size(),m,selection,first,
                shape.types[0],shape.types[1],shape.types[2]);
    for (unsigned i=0;i<m;++i) std::printf("%s%u",i?",":"",rows[first+i]);
    std::puts("");

    uint8_t *mapped_in,*mapped_out;
    if (qb_mapped_slots(session,&mapped_in,&mapped_out)) return 1;
    memcpy(mapped_in,payload.data(),payload.size());
    size_t header=sizeof(qb_expert_result),output_bytes=m*QG_H*sizeof(float);
    Bytes outputs[2]={Bytes(header+output_bytes),Bytes(header+output_bytes)};
    const char *names[]={"serial","workers","packed","partial_packed"};
    unsigned routes[2][ROUTE_COUNT]={};
    const unsigned ops[]={wide?QB_EXPERT_WIDE_REFERENCE:QB_EXPERT_AUTO,wide?QB_EXPERT_WIDE:QB_EXPERT_PIPELINE};
    const unsigned expected_hmx=wide?2*EXPERT_HMX_TILES:EXPERT_HMX_TILES;
    const unsigned expected_panels=wide?2*EXPERT_PACKED_PANELS:EXPERT_PACKED_PANELS;
    bool passed=true;
    for (unsigned rep=0;rep<6;++rep) {
        Time t[2];
        qb_expert_result r[2];
        unsigned unwritten[2],route[2];
        for (unsigned slot=0;slot<2;++slot) {
            unsigned idx=(rep+slot)%2;
            if (poison_output(session,mapped_out,outputs[idx].size(),idx!=0)) {
                std::fprintf(stderr,"expert_replay poison missing layer=%u expert=%u m=%u rep=%u path=%u\n",
                             capture.layer,expert,m,rep,idx);
                return 1;
            }
            if (parallel_invoke(session,ops[idx],mapped_in,payload.size(),
                                outputs[idx].data(),outputs[idx].size(),t[idx])) return 1;
            memcpy(&r[idx],outputs[idx].data(),header);
            unwritten[idx]=unwritten_output(outputs[idx],header,idx!=0);
            route[idx]=expert_route(r[idx]);
            if (rep) ++routes[idx][route[idx]];
        }
        bool equal=!memcmp(outputs[0].data()+header,outputs[1].data()+header,output_bytes);
        bool valid=equal && !unwritten[0] && !unwritten[1] && t[0].tiles==expected_hmx && t[1].tiles==expected_hmx &&
                   r[1].workers==4 && r[1].panels==expected_panels && (!wide || r[1].prep_tiles==EXPERT_HMX_TILES);
        if (wide) {
            std::printf("expert_wide layer=%u expert=%u m=%u group_offset=%u rep=%u warmup=%u first=%s "
                        "ref_loop_us=%llu candidate_loop_us=%llu ref_dsp_us=%llu candidate_dsp_us=%llu "
                        "ref_grant_bytes=%u candidate_grant_bytes=%u ref_workers=%u candidate_workers=%u "
                        "ref_packed_panels=%u candidate_packed_panels=%u candidate_prep_tiles=%u "
                        "ref_hmx_tiles=%llu candidate_hmx_tiles=%llu ref_unwritten=%u candidate_unwritten=%u "
                        "output_bits_equal=%u passed=%u\n",
                        capture.layer,expert,m,first,rep,rep==0,rep%2?"candidate":"reference",
                        (unsigned long long)r[0].loop_us,(unsigned long long)r[1].loop_us,
                        (unsigned long long)t[0].service,(unsigned long long)t[1].service,r[0].grant_bytes,r[1].grant_bytes,
                        r[0].workers,r[1].workers,r[0].panels,r[1].panels,r[1].prep_tiles,
                        (unsigned long long)t[0].tiles,(unsigned long long)t[1].tiles,unwritten[0],unwritten[1],equal,valid);
        } else std::printf("expert_replay layer=%u expert=%u m=%u rep=%u warmup=%u first=%s auto_route=%s force_route=%s "
                    "auto_loop_us=%llu force_loop_us=%llu auto_dsp_us=%llu force_dsp_us=%llu "
                    "auto_rpc_us=%llu force_rpc_us=%llu auto_android_us=%llu force_android_us=%llu "
                    "auto_grant_bytes=%u force_grant_bytes=%u auto_workers=%u force_workers=%u "
                    "auto_packed_panels=%u force_packed_panels=%u auto_hmx_tiles=%llu force_hmx_tiles=%llu "
                    "auto_unwritten=%u force_unwritten=%u output_bits_equal=%u passed=%u\n",
                    capture.layer,expert,m,rep,rep==0,rep%2?"force":"auto",names[route[0]],names[route[1]],
                    (unsigned long long)r[0].loop_us,(unsigned long long)r[1].loop_us,
                    (unsigned long long)t[0].service,(unsigned long long)t[1].service,
                    (unsigned long long)t[0].rpc,(unsigned long long)t[1].rpc,
                    (unsigned long long)t[0].wall,(unsigned long long)t[1].wall,
                    r[0].grant_bytes,r[1].grant_bytes,r[0].workers,r[1].workers,r[0].panels,r[1].panels,
                    (unsigned long long)t[0].tiles,(unsigned long long)t[1].tiles,unwritten[0],unwritten[1],equal,valid);
        passed=passed && valid;
    }
    if (wide) {
        Bytes fallback(header+output_bytes);
        Time t;
        if (poison_output(session,mapped_out,fallback.size(),true) ||
            parallel_invoke(session,QB_EXPERT_WIDE_FALLBACK,mapped_in,payload.size(),
                            fallback.data(),fallback.size(),t)) return 1;
        qb_expert_result result;
        memcpy(&result,fallback.data(),header);
        bool equal=!memcmp(outputs[0].data()+header,fallback.data()+header,output_bytes);
        unsigned unwritten=unwritten_output(fallback,header,true);
        bool valid=equal && !unwritten && !result.prep_tiles && !result.panels && result.grant_bytes && t.tiles==expected_hmx;
        std::printf("expert_wide_fallback layer=%u expert=%u m=%u group_offset=%u grant_bytes=%u prep_tiles=%u "
                    "workers=%u packed_panels=%u hmx_tiles=%llu unwritten=%u output_bits_equal=%u passed=%u\n",
                    capture.layer,expert,m,first,result.grant_bytes,result.prep_tiles,result.workers,result.panels,
                    (unsigned long long)t.tiles,unwritten,equal,valid);
        return !(passed && valid);
    }
    for (unsigned idx=0;idx<2;++idx) for (unsigned route=0;route<ROUTE_COUNT;++route)
        if (routes[idx][route]) std::printf("expert_replay_route_hist layer=%u expert=%u m=%u path=%s route=%s samples=%u\n",
                                            capture.layer,expert,m,idx?"force":"auto",names[route],routes[idx][route]);
    return !passed;
}

struct ExpertWideCase { unsigned expert,m,first; };

static int expert_wide_capture(qx_hmx *session,qx_weights *file,const qg_prefill_capture &capture,
                               const std::vector<unsigned> *members,const ExpertWideCase *one) {
    auto run=[&](unsigned expert,unsigned m,unsigned first) {
        const auto &rows=members[expert];
        if (first>rows.size() || m>rows.size()-first) {
            std::fprintf(stderr,"expert_wide insufficient rows layer=%u expert=%u group_rows=%zu m=%u group_offset=%u\n",
                         capture.layer,expert,rows.size(),m,first);
            return 1;
        }
        const char *selection=m==rows.size()?"natural":m==64 && first%64==0?"window":"subset";
        return expert_replay_case(session,file,capture,expert,rows,first,m,selection,true);
    };
    if (one) return run(one->expert,one->m,one->first);

    int failed=0;
    if (capture.layer==3) {
        const ExpertWideCase natural[]={{253,37,0},{101,43,0},{107,56,0}};
        for (const auto &test:natural) {
            if (members[test.expert].size()==test.m) failed|=run(test.expert,test.m,test.first);
            else std::printf("expert_wide_gap layer=%u expert=%u natural_rows=%u observed_rows=%zu\n",
                             capture.layer,test.expert,test.m,members[test.expert].size());
        }
    }
    for (unsigned m:{33u,63u}) {
        unsigned expert=QG_EXPERTS;
        for (unsigned e=0;e<QG_EXPERTS;++e)
            if (members[e].size()>m && members[e].size()<members[expert].size()) expert=e;
        if (expert<QG_EXPERTS) failed|=run(expert,m,0);
        else std::printf("expert_wide_gap layer=%u m=%u selection=subset\n",capture.layer,m);
    }
    for (unsigned count:{65u,124u}) {
        unsigned expert=0;
        while (expert<QG_EXPERTS && members[expert].size()!=count) ++expert;
        if (expert<QG_EXPERTS) failed|=run(expert,64,0);
        else std::printf("expert_wide_gap layer=%u m=64 group_rows=%u selection=window\n",capture.layer,count);
    }
    int shared=run(QG_EXPERTS,64,0);
    return failed || shared;
}

static int expert_replay(qx_hmx *session,qx_weights *file,const char *path,bool wide=false,const ExpertWideCase *one=nullptr) {
    auto capture=std::make_unique<qg_prefill_capture>();
    std::FILE *input=std::fopen(path,"rb");
    if (!input) {
        std::fprintf(stderr,"expert_replay cannot open capture %s\n",path);
        return 1;
    }
    bool read=std::fread(capture.get(),sizeof(*capture),1,input)==1 && std::fgetc(input)==EOF && !std::ferror(input);
    int closed=std::fclose(input);
    if (!read || closed || capture->magic!=QG_PREFILL_CAPTURE_MAGIC || capture->rows!=QG_PREFILL_CAPTURE_ROWS ||
        capture->vocab!=QG_VOCAB || capture->layer>=sizeof(capture->groups)/sizeof(capture->groups[0])) {
        std::fprintf(stderr,"expert_replay invalid QPC1 capture %s\n",path);
        return 1;
    }

    std::vector<unsigned> members[QG_EXPERTS+1];
    for (unsigned row=0;row<capture->rows;++row) {
        for (unsigned expert:capture->experts[row]) {
            auto &group=members[expert];
            if (!group.empty() && group.back()==row) {
                std::fprintf(stderr,"expert_replay duplicate route row=%u expert=%u\n",row,expert);
                return 1;
            }
            group.push_back(row);
        }
        members[QG_EXPERTS].push_back(row);
    }
    for (unsigned expert=0;expert<=QG_EXPERTS;++expert) {
        if (capture->groups[capture->layer][expert]!=members[expert].size()) {
            std::fprintf(stderr,"expert_replay inconsistent group layer=%u expert=%u\n",capture->layer,expert);
            return 1;
        }
    }
    if (wide) return expert_wide_capture(session,file,*capture,members,one);

    unsigned all[QG_PREFILL_CAPTURE_ROWS+1]={},selected[QG_PREFILL_CAPTURE_ROWS+1]={};
    unsigned largest=0;
    for (const auto &layer:capture->groups) for (unsigned expert=0;expert<QG_EXPERTS;++expert) {
        unsigned count=layer[expert];
        if (count>capture->rows) {
            std::fprintf(stderr,"expert_replay invalid group size expert=%u rows=%u\n",expert,count);
            return 1;
        }
        ++all[count];
    }
    for (unsigned expert=0;expert<QG_EXPERTS;++expert) {
        unsigned count=members[expert].size();
        ++selected[count];
        largest=std::max(largest,count);
    }
    for (unsigned m=1;m<=capture->rows;++m) if (all[m])
        std::printf("expert_replay_group_hist layer=%u group_rows=%u routed_groups_layer=%u routed_groups_all_layers=%u\n",
                    capture->layer,m,selected[m],all[m]);

    bool failed=false;
    for (unsigned m:{4u,8u,16u,24u,31u,32u}) {
        unsigned expert=QG_EXPERTS,first=0;
        bool natural=false;
        for (unsigned e=0;e<QG_EXPERTS;++e) {
            unsigned count=members[e].size();
            if (count<m) continue;
            bool exact=m==QG_CHUNK || count%QG_CHUNK==m;
            if (expert==QG_EXPERTS || (exact && !natural) || (exact==natural && count<members[expert].size())) {
                expert=e;
                natural=exact;
                first=exact && m<QG_CHUNK?count-m:0;
            }
        }
        if (expert==QG_EXPERTS) {
            std::printf("expert_replay_gap layer=%u m=%u max_routed_group_rows=%u\n",capture->layer,m,largest);
            continue;
        }
        int rc=expert_replay_case(session,file,*capture,expert,members[expert],first,m,natural?"natural":"subset");
        failed=failed || rc;
    }
    int shared=expert_replay_case(session,file,*capture,QG_EXPERTS,members[QG_EXPERTS],0,QG_CHUNK,"natural");
    return failed || shared;
}
