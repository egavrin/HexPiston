#pragma once
#include "qx_pack.h"
#include <array>
#include <string>
#include <vector>

constexpr unsigned qxp_layers = 40, qxp_shared = 256, qxp_alignment = 4096, qxp_routed_shards = 3;
extern const std::array<unsigned char, qxp_alignment> qxp_header;
struct qx_pack {
    struct Group {
        const qx_tensor *tensor[3]{};
        const qx_weights *file[3]{};
        qx_pack_record first{};
        uint64_t stride = 0;
    };
    Group groups[qxp_layers][2]{};
    uint64_t size = 0;
    int fd = -1;
    qx_pack() = default;
    qx_pack(const qx_pack &) = delete;
    ~qx_pack();
    void init(const qx_weights *trunk);
    /* Bind the routed source tensors of a build-B split set and check them against the layout. */
    void source(const qx_weights *const shards[], size_t count);
    qx_pack_record record(unsigned layer,unsigned expert) const;
    std::vector<unsigned char> encode(unsigned layer,unsigned expert) const;
};
/* Throw unless the three handles match the pinned build-B shard sizes and SHA-256 values. */
void verify_routed(const qx_weights *const routed[qxp_routed_shards]);
/* Verify the pinned trunk and build-B shards, then write the pack. */
int qxp_build(const qx_weights *trunk,const qx_weights *const routed[qxp_routed_shards],const char *path,
              char *error,size_t capacity);
/* Write without source verification. Throws on failure and publishes nothing. */
void qxp_write(const qx_weights *trunk,const qx_weights *const routed[],size_t count,const char *path);
