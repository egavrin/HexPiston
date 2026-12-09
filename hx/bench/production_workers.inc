static int production_matrix(qx_hmx *session,qx_weights *file,const char *name,unsigned type,unsigned m) {
    auto *tensor=qx_weights_find(file,name);
    const unsigned n=512,k=2048;
    if (!tensor || tensor->type!=type || tensor->dims[0]!=k || tensor->dims[1]<n) return 1;
    qb_shape shape={type,m,n,k};
    size_t active=m*k*2,raw=n*tensor->row_bytes;
    Bytes fp(sizeof(shape)+active+n*k*2),packed(sizeof(shape)+active+raw);
    std::memcpy(fp.data(),&shape,sizeof(shape));
    for (unsigned i=0;i<m*k;++i) {
        uint32_t bits=i*2654435761u+1013904223u;
        uint16_t half=(bits>>16&0x8000u)|0x2800u|(bits>>18&0x7ffu);
        std::memcpy(fp.data()+sizeof(shape)+2*i,&half,2);
    }
    std::memcpy(packed.data(),fp.data(),sizeof(shape)+active);
    if (qx_weights_raw(file,tensor,0,packed.data()+sizeof(shape)+active,raw) ||
        qx_weights_f16(file,tensor,0,0,n,(uint16_t *)(fp.data()+sizeof(shape)+active),n*k)) return 1;
    Bytes reference(sizeof(qb_result)+m*n*4),out(reference.size());
    Time base;
    if (parallel_invoke(session,QB_FP16,fp.data(),fp.size(),reference.data(),reference.size(),base,true)) return 1;
    const unsigned routes[]={QB_PROD_SERIAL,QB_PROD_WORKERS,QB_PACKED};
    const char *names[]={"serial","candidate","automatic"};
    for (unsigned rep=0;rep<6;++rep) for (unsigned slot=0;slot<3;++slot) {
        unsigned route=(slot+rep)%3;
        Time t;
        if (parallel_invoke(session,routes[route],packed.data(),packed.size(),out.data(),out.size(),t,true)) return 1;
        qb_result result;
        std::memcpy(&result,out.data(),sizeof(result));
        bool equal=!std::memcmp(out.data()+sizeof(result),reference.data()+sizeof(result),m*n*4);
        const unsigned expected=type!=13 && (route==1 || (route==2 && m==32))?4:0;
        bool passed=equal && result.value==expected && t.tiles==base.tiles;
        std::printf("production_workers tensor=%s m=%u n=%u k=%u route=%s workers=%u rep=%u warmup=%u "
                    "loop_us=%llu service_us=%llu android_command_us=%llu output_bits_equal=%u passed=%u\n",
                    name,m,n,k,names[route],result.value,rep,rep==0,(unsigned long long)t.loop,
                    (unsigned long long)t.service,(unsigned long long)t.wall,equal,passed);
        if (!passed) return 1;
    }
    return 0;
}
static int production_workers_check(qx_hmx *session,const char *path) {
    qx_weights *file=nullptr;
    char error[256];
    if (qx_weights_open(path,&file,error,sizeof(error))) { std::fprintf(stderr,"%s\n",error); return 1; }
    int rc=0;
    for (unsigned m:{1u,32u}) {
        if (!rc) rc=production_matrix(session,file,"blk.3.ffn_gate_exps.weight",16,m);
        if (!rc) rc=production_matrix(session,file,"blk.16.ffn_gate_exps.weight",21,m);
        if (!rc) rc=production_matrix(session,file,"output.weight",13,m);
        if (!rc) {
            alarm(45);
            rc=qx_hmx_reset(session);
            alarm(0);
            std::printf("production_workers_reset after_m=%u rc=0x%x\n",m,rc);
        }
    }
    qx_weights_close(file);
    return rc;
}
