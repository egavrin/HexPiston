#include "qx_dflash.h"
#include "sha256.h"
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <limits>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

struct qx_df_pack { uint8_t *base; size_t bytes; };

int qx_df_open(const char *path,qx_df_pack **out,char *error,size_t capacity) {
    if (!out) return -1;
    *out=nullptr;
    auto fail=[&](const char *why) {
        if (error && capacity) std::snprintf(error,capacity,"DFlash2: %s",why);
        return -1;
    };
    if (!path) return fail("missing file");
    int fd=open(path,O_RDONLY|O_CLOEXEC);
    if (fd<0) return fail("cannot open companion pack");
    struct stat st{};
    if (fstat(fd,&st) || !S_ISREG(st.st_mode) ||
        (st.st_size!=QX_DF_BYTES && st.st_size!=QX_DF_Q4_BYTES)) {
        close(fd); return fail("wrong file size");
    }
    size_t bytes=(size_t)st.st_size;
    auto *data=static_cast<uint8_t *>(mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0));
    close(fd);
    if (data==MAP_FAILED) return fail("mapping failed");
    try {
        auto read=[&](uint64_t off,uint8_t *dst,size_t bytes) { std::memcpy(dst,data+off,bytes); };
        const char *expected=bytes==QX_DF_Q4_BYTES ?
            "7587b40b64f8c69a0c107e793544dde9e51e87070700a0926cf56231c1606299" :
            "e3a669c7bf594dc125c5971a3258260c3e34ff47af6fabde25be0b00c06a1406";
        if (qx_sha256::digest(bytes,read,qx_sha256::available())!=expected) {
            munmap(data,bytes);
            return fail("expected a pinned QXDFL2 v1 or v2 pack from tools/pack-dflash.py");
        }
        *out=new qx_df_pack{data,bytes};
        return 0;
    } catch (...) {
        munmap(data,bytes);
        return fail("validation allocation failed");
    }
}
void qx_df_close(qx_df_pack *pack) {
    if (!pack) return;
    munmap(pack->base,pack->bytes);
    delete pack;
}
unsigned qx_df_layer_bytes(const qx_df_pack *pack) {
    if (!pack) return 0;
    return pack->bytes==QX_DF_Q4_BYTES ? QX_DF_Q4_LAYER_BYTES : QX_DF_LAYER_BYTES;
}
const uint8_t *qx_df_section(const qx_df_pack *pack,unsigned section) {
    if (!pack || section>=QX_DF_SECTIONS) return nullptr;
    return pack->base+QX_DF_HEADER+(section?QX_DF_GLOBAL_BYTES+(section-1)*qx_df_layer_bytes(pack):0);
}

/* The low-rank transition depends on the preceding choice. Only 17 rows
   of the two Q8_0 tables are read for each verified proposal position. */
static void codebook(const uint8_t *table,unsigned token,float *values) {
    const uint8_t *row=table+token*QX_DF_CODE_BYTES;
    for (unsigned d=0;d<QX_DF_RANK;d+=32,row+=34) {
        _Float16 scale;
        std::memcpy(&scale,row,2);
        for (unsigned i=0;i<32;++i) values[d+i]=(float)scale*(int8_t)row[i+2];
    }
}
int qx_df_select(const qx_df_pack *pack,uint32_t anchor,const qx_df_candidates *rows,
                 unsigned count,uint32_t *path,unsigned *verify_rows) {
    if (!pack || !rows || !path || !count || count>=QX_DF_BLOCK || anchor>=QX_DF_VOCAB) return -1;
    const uint8_t *before=pack->base+pack->bytes-2*QX_DF_VOCAB*QX_DF_CODE_BYTES;
    const uint8_t *after=before+QX_DF_VOCAB*QX_DF_CODE_BYTES;
    constexpr float keep=0.40f;
    float survival=1;
    unsigned width=2;
    for (unsigned j=0;j<count;++j) {
        const auto &r=rows[j];
        float context[QX_DF_RANK],candidate[QX_DF_RANK];
        codebook(before,anchor,context);
        for (unsigned d=0;d<QX_DF_RANK;++d) context[d]*=r.feature[d];
        float scores[QX_DF_TOP],best=-std::numeric_limits<float>::infinity();
        for (unsigned i=0;i<QX_DF_TOP;++i) {
            if (r.ids[i]>=QX_DF_VOCAB) return -1;
            codebook(after,r.ids[i],candidate);
            float sum=0;
            for (unsigned d=0;d<QX_DF_RANK;++d) sum+=candidate[d]*context[d];
            // Calibrated for the Q8 draft and this target's greedy paths.
            // This changes proposals and their width only. See throughput.md.
            float score=r.logits[i]+0.75f*sum;
            if (!std::isfinite(score)) return -1;
            scores[i]=score;
            if (score>best) { best=score; anchor=r.ids[i]; }
        }
        path[j]=anchor;
        // Approximate survival from the conditional top-16 distribution.
        // Keep the anchor and at least one proposal. Stop extending the
        // verification prefix when the cumulative confidence falls below
        // the cutoff. Still validate every candidate and return its ID.
        if (verify_rows && survival>=keep) {
            float mass=0;
            for (float score:scores) mass+=std::exp(score-best);
            survival/=mass;
            if (survival>=keep) width=j+2;
        }
    }
    if (verify_rows) *verify_rows=width;
    return 0;
}
