#include "pack_internal.h"
#include <cstdio>
#include <cstring>
#include <memory>

// The runtime reads only routed records. Shared records keep the version 3 layout but stay unread.
static int check(const qx_weights *set,const char *path,char *error,size_t capacity) {
    qx_pack *raw=nullptr;
    if (qx_pack_open(path,set,&raw,error,capacity)) return -1;
    std::unique_ptr<qx_pack> pack(raw);
    pack->source(&set,1);
    for (unsigned l=0;l<qxp_layers;++l) for (unsigned e=0;e<qxp_shared;++e) {
        auto expected=pack->encode(l,e);
        auto r=pack->record(l,e);
        std::vector<unsigned char> data(r.bytes);
        if (qx_pack_read(pack.get(),l,e,data.data(),data.size()) ||
            memcmp(expected.data(),data.data(),data.size())) {
            snprintf(error,capacity,"pack data mismatch at layer %u expert %u",l,e);
            return -1;
        }
    }
    puts("PASS all 10240 routed expert records match the verified Q2_K shards");
    return 0;
}
int main(int argc,char **argv) {
    if (argc!=6 || (strcmp(argv[1],"build") && strcmp(argv[1],"check"))) {
        fputs("Usage: qx-pack build|check Q2K_SHARD1 Q2K_SHARD2 Q2K_SHARD3 PACK\n",stderr);
        return 2;
    }
    char error[256]{};
    qx_weights *raw=nullptr;
    if (qx_weights_open_set(argv+2,qxp_routed_shards,&raw,error,sizeof(error))) {
        fprintf(stderr,"%s\n",error);
        return 1;
    }
    std::unique_ptr<qx_weights,decltype(&qx_weights_close)> set(raw,qx_weights_close);
    int rc=1;
    try {
        rc=!strcmp(argv[1],"build") ? qxp_build(raw,argv[5],error,sizeof(error))
                                    : check(raw,argv[5],error,sizeof(error));
        if (rc) fprintf(stderr,"%s\n",error);
    } catch (const std::exception &e) {
        fprintf(stderr,"%s\n",e.what());
    }
    return rc ? 1 : 0;
}
