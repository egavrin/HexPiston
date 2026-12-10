#include "pack_internal.h"
#include <cstdio>
#include <cstring>
#include <memory>

static int check(const qx_weights *trunk,const qx_weights *const routed[],const char *path,char *error,size_t capacity) {
    qx_pack *raw=nullptr;
    if (qx_pack_open(path,trunk,&raw,error,capacity)) return -1;
    std::unique_ptr<qx_pack> pack(raw);
    verify_routed(routed);
    pack->source(routed,qxp_routed_shards);
    for (unsigned l=0;l<qxp_layers;++l) for (unsigned e=0;e<=qxp_shared;++e) {
        auto expected=pack->encode(l,e);
        auto r=pack->record(l,e);
        std::vector<unsigned char> data(r.bytes);
        if (qx_pack_read(pack.get(),l,e,data.data(),data.size()) ||
            memcmp(expected.data(),data.data(),data.size())) {
            snprintf(error,capacity,"pack data mismatch at layer %u expert %u",l,e);
            return -1;
        }
    }
    puts("PASS all 10280 expert records match the verified trunk and build-B shards");
    return 0;
}
int main(int argc,char **argv) {
    if (argc!=7 || (strcmp(argv[1],"build") && strcmp(argv[1],"check"))) {
        fputs("Usage: qx-pack build|check TRUNK Q2K_SHARD1 Q2K_SHARD2 Q2K_SHARD3 PACK\n",stderr);
        return 2;
    }
    char error[256]{};
    qx_weights *raw=nullptr,*shards[qxp_routed_shards]{};
    if (qx_weights_open(argv[2],&raw,error,sizeof(error)) ||
        qx_weights_open_split(argv+3,qxp_routed_shards,shards,error,sizeof(error))) {
        fprintf(stderr,"%s\n",error);
        qx_weights_close(raw);
        return 1;
    }
    std::unique_ptr<qx_weights,decltype(&qx_weights_close)> trunk(raw,qx_weights_close);
    int rc=1;
    try {
        rc=!strcmp(argv[1],"build") ? qxp_build(raw,shards,argv[6],error,sizeof(error))
                                    : check(raw,shards,argv[6],error,sizeof(error));
        if (rc) fprintf(stderr,"%s\n",error);
    } catch (const std::exception &e) {
        fprintf(stderr,"%s\n",e.what());
    }
    for (auto *shard:shards) qx_weights_close(shard);
    return rc ? 1 : 0;
}
