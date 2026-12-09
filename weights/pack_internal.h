#pragma once
#include "qx_pack.h"
#include <array>
#include <string>
#include <vector>

constexpr unsigned qxp_layers = 40, qxp_shared = 256, qxp_alignment = 4096;
extern const std::array<unsigned char, qxp_alignment> qxp_header;
struct qx_pack {
    struct Group {
        const qx_tensor *tensor[3]{};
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
    qx_pack_record record(unsigned layer,unsigned expert) const;
    std::vector<unsigned char> encode(const qx_weights *trunk,unsigned layer,unsigned expert) const;
};
int qxp_build(const qx_weights *trunk,const char *path,char *error,size_t capacity);
