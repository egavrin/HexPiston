#include <unistd.h>
// The probe owns its Android process. Termination closes FastRPC if a DSP call stalls.
static int parallel_invoke(qx_hmx *session,unsigned op,const void *in,size_t ni,void *out,size_t no,Time &t,bool tiles=false) {
    std::fflush(stdout);
    alarm(45);
    int rc=invoke(session,op,in,ni,out,no,t,tiles);
    alarm(0);
    return rc;
}
static void parallel_resource(const qb_parallel_result &r) {
    std::printf("hvx_resource mode=qurt_first_use reserve=kernel_managed power=compute_session_default private_vote=none join_rc=0x%x\n",
                r.join_rc);
}
static bool worker_unavailable(const qb_parallel_result &r) {
    return r.status && (r.stage==1 || r.stage==2);
}
static uint64_t worker_sum(unsigned worker,unsigned workers,unsigned passes,unsigned seed) {
    const uint64_t words=QB_PAR_DDR_BYTES/4/workers;
    uint64_t blocks=words/65536,first=worker*blocks;
    return passes*(words*seed+words*127/2+65536*blocks*(2*first+blocks-1)/2);
}
static unsigned worker_window_overlap(const qb_parallel_result &r) {
    unsigned peak=0;
    for (unsigned i=0;i<r.created && i<8;++i) {
        unsigned count=0;
        for (unsigned j=0;j<r.created && j<8;++j)
            if (r.start_us[j]<=r.start_us[i] && r.start_us[i]<r.end_us[j]) ++count;
        peak=std::max(peak,count);
    }
    return peak;
}
static int parallel_ddr_sweep(qx_hmx *session) {
    qb_parallel_request control={0x51505733u,1,17,1,0,0,0,1};
    qb_parallel_result baseline={};
    Time timing;
    if (parallel_invoke(session,QB_DDR,&control,sizeof(control),&baseline,sizeof(baseline),timing)) return 1;
    bool ok=!baseline.status && baseline.completed==1 && baseline.work_us &&
            baseline.checksum[0]==worker_sum(0,1,1,control.seed);
    std::printf("hvx_rpc_thread_control bytes=%u status=0x%x sum=%llu scan_us=%llu passed=%u\n",
                QB_PAR_DDR_BYTES,baseline.status,(unsigned long long)baseline.checksum[0],
                (unsigned long long)baseline.work_us,ok);
    if (!ok) return 1;
    bool unavailable[4][2]={};
    unsigned checked[4][2]={};
    int failed=0;
    for (unsigned rep=0;rep<6;++rep) for (unsigned slot=0;slot<4;++slot) for (unsigned flushed=0;flushed<2;++flushed) {
        unsigned index=(slot+rep)%4,workers=1u<<index;
        if (unavailable[index][flushed]) continue;
        qb_parallel_request q={0x51505733u,workers,17+rep,flushed,0,0,0,0};
        qb_parallel_result r={};
        Time t;
        if (parallel_invoke(session,QB_DDR,&q,sizeof(q),&r,sizeof(r),t)) return 1;
        parallel_resource(r);
        unsigned passes=flushed?1:4;
        bool valid=!r.status && r.created==workers && r.completed==workers && r.work_us && r.wall_us;
        uint64_t total=0;
        for (unsigned i=0;i<workers;++i) {
            uint64_t expected=worker_sum(i,workers,passes,q.seed);
            if (r.checksum[i]!=expected || r.thread_status[i] || r.end_us[i]<r.start_us[i]) valid=false;
            total+=r.checksum[i];
            if (!valid) std::printf("hvx_worker worker=%u status=0x%x sum=%llu expected=%llu\n",i,
                r.thread_status[i],(unsigned long long)r.checksum[i],(unsigned long long)expected);
        }
        double bytes=(double)QB_PAR_DDR_BYTES*passes;
        std::printf("hvx_ddr workers=%u created=%u workers_completed=%u peak_worker_window_overlap=%u bytes=%u passes=%u cache=%s rep=%u warmup=%u stage=%u status=0x%x checked_sum=%llu dispatch_work_us=%llu create_through_join_us=%llu service_us=%llu android_command_us=%llu aggregate_work_GB_s=%.4f aggregate_with_threads_GB_s=%.4f passed=%u\n",
                    workers,r.created,r.completed,worker_window_overlap(r),QB_PAR_DDR_BYTES,passes,flushed?"dcache_flush_invalidate":"initialized_no_flush",
                    rep,rep==0,r.stage,r.status,(unsigned long long)total,(unsigned long long)r.work_us,
                    (unsigned long long)r.wall_us,(unsigned long long)t.service,(unsigned long long)t.wall,
                    valid?bytes/r.work_us/1000:0,valid?bytes/r.wall_us/1000:0,valid);
        if (!valid) {
            failed=1;
            if (worker_unavailable(r)) { unavailable[index][flushed]=true; continue; }
            return 1;
        }
        if (rep) ++checked[index][flushed];
    }
    for (unsigned i=0;i<4;++i)
        std::printf("hvx_ddr_summary workers=%u initialized_samples=%u flushed_samples=%u\n",1u<<i,checked[i][0],checked[i][1]);
    return failed;
}

static int parallel_expert(qx_hmx *session,qx_weights *file) {
    const char *name="blk.3.ffn_gate_exps.weight";
    auto *tensor=qx_weights_find(file,name);
    const unsigned m=32,n=512,k=2048;
    if (!tensor || tensor->type!=16 || tensor->dims[0]!=k || tensor->dims[1]!=n || !tensor->dims[2]) return 1;
    const size_t active=m*k*2,raw=n*tensor->row_bytes,fpbytes=n*k*2;
    Bytes fp(sizeof(qb_shape)+active+fpbytes),packed(sizeof(qb_parallel_request)+active+raw+fpbytes);
    qb_shape shape={16,m,n,k};
    std::memcpy(fp.data(),&shape,sizeof(shape));
    for (unsigned i=0;i<m*k;++i) {
        uint32_t bits=i*2654435761u+1013904223u;
        uint16_t half=(bits>>16&0x8000u)|0x2800u|(bits>>18&0x7ffu);
        std::memcpy(fp.data()+sizeof(shape)+2*i,&half,2);
    }
    auto *payload=packed.data()+sizeof(qb_parallel_request);
    std::memcpy(payload,fp.data()+sizeof(shape),active);
    auto *control=fp.data()+sizeof(shape)+active;
    if (qx_weights_raw(file,tensor,0,payload+active,raw) ||
        qx_weights_f16(file,tensor,0,0,n,(uint16_t *)control,n*k)) return 1;
    std::memcpy(payload+active+raw,control,fpbytes);
    Bytes reference(sizeof(qb_result)+m*n*4),out(sizeof(qb_parallel_result)+m*n*4);
    Time base;
    if (parallel_invoke(session,QB_FP16,fp.data(),fp.size(),reference.data(),reference.size(),base,true)) return 1;
    std::printf("hvx_expert_reference tensor=%s expert=0 type=16 m=%u n=%u k=%u packed_bytes=%zu hmx_tiles=%llu loop_us=%llu\n",
                name,m,n,k,raw,(unsigned long long)base.tiles,(unsigned long long)base.loop);
    bool unavailable[4][2]={};
    int failed=0;
    for (unsigned rep=0;rep<6;++rep) for (unsigned slot=0;slot<4;++slot) for (unsigned mode=0;mode<2;++mode) {
        unsigned index=(rep+slot)%4,workers=1u<<index,overlap=(mode+rep)%2;
        if (unavailable[index][overlap]) continue;
        qb_parallel_request q={0x51505733u,workers,0,0,1,overlap,rep==0,0};
        std::memcpy(packed.data(),&q,sizeof(q));
        Time t;
        if (parallel_invoke(session,QB_PACKED,packed.data(),sizeof(q)+active+raw+(q.verify?fpbytes:0),out.data(),out.size(),t)) return 1;
        qb_parallel_result r;
        std::memcpy(&r,out.data(),sizeof(r));
        parallel_resource(r);
        bool equal=!r.status && !std::memcmp(reference.data()+sizeof(qb_result),out.data()+sizeof(r),m*n*4);
        bool valid=equal && r.panels==n/QB_PAR_COLUMNS && r.completed==workers &&
                   r.checked_weights==(q.verify?n*k:0) && t.tiles==base.tiles;
        std::printf("hvx_expert tensor=%s expert=0 m=%u n=%u k=%u workers=%u workers_completed=%u buffers=2 overlapped=%u rep=%u warmup=%u stage=%u status=0x%x decoded_f16_checked=%u output_bits_equal=%u panels=%u hmx_tiles=%llu dispatch_work_us=%llu owner_hmx_us=%llu create_through_join_us=%llu service_us=%llu android_command_us=%llu passed=%u\n",
                    name,m,n,k,workers,r.completed,overlap,rep,rep==0,r.stage,r.status,r.checked_weights,equal,r.panels,
                    (unsigned long long)t.tiles,(unsigned long long)r.work_us,(unsigned long long)r.owner_hmx_us,
                    (unsigned long long)r.wall_us,(unsigned long long)t.service,(unsigned long long)t.wall,valid);
        if (!valid) {
            failed=1;
            if (worker_unavailable(r)) { unavailable[index][overlap]=true; continue; }
            return 1;
        }
    }
    return failed;
}

static int parallel_expert_sweep(qx_hmx *session,const char *path) {
    qx_weights *file=nullptr;
    char error[256];
    if (qx_weights_open(path,&file,error,sizeof(error))) { std::fprintf(stderr,"%s\n",error); return 1; }
    int rc=parallel_expert(session,file);
    qx_weights_close(file);
    return rc;
}
