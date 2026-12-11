#include "pack_internal.h"
#include "pack_export.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>

// qx-pack is the one offline converter: the pinned Q2_K split set and its MTP file in, one device pack out.
int main(int argc,char **argv) {
    if (argc==4 && !strcmp(argv[1],"export")) return qxe_main(argv[2],argv[3]);
    const char *verb=argc==7?argv[1]:"";
    bool build=!strcmp(verb,"build"), check=!strcmp(verb,"check");
    if (!build && !check) {
        fputs("Usage: qx-pack build|check SHARD1 SHARD2 SHARD3 MTP PACK\n"
              "  build      device pack: Q8_0 matrices as Q3_K and Q4_K tiles, routed down as Q3_K tiles, a Q5_K head\n"
              "  check      compare a pack with a fresh conversion of the sources\n"
              "Usage: qx-pack export PACK OUT_DIR\n"
              "  export     every pack tensor as the device values in safetensors shards and manifest.json\n",stderr);
        return 2;
    }
    auto start=std::chrono::steady_clock::now();
    char error[256]{};
    qx_weights *raw=nullptr;
    if (qx_weights_open_set(argv+2,4,&raw,error,sizeof(error))) {
        fprintf(stderr,"%s\n",error);
        return 1;
    }
    std::unique_ptr<qx_weights,decltype(&qx_weights_close)> set(raw,qx_weights_close);
    const char *path=argv[6];
    try {
        struct stat st;
        if (!check && lstat(path,&st)==0) throw std::runtime_error("output pack already exists");
        if (qx_weights_verify(raw,QX_MODEL,error,sizeof(error))) throw std::runtime_error(error);
        if (check) {
            qx_pack *opened=nullptr;
            if (qx_pack_open(path,&opened,error,sizeof(error))) throw std::runtime_error(error);
            std::unique_ptr<qx_pack,decltype(&qx_pack_close)> pack(opened,qx_pack_close);
            auto variant=!strcmp(qx_pack_variant(opened),"lossless")?qxp_variant::lossless:qxp_variant::dense;
            qxp_check(raw,opened,qxp_layout(raw,variant));
            puts("PASS every pack byte matches a fresh conversion of the verified sources");
        } else qxp_write(raw,qxp_variant::dense,path);
    } catch (const std::exception &e) {
        fprintf(stderr,"%s\n",e.what());
        return 1;
    }
    printf("seconds=%.1f\n",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    return 0;
}
