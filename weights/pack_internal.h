#pragma once
#include "qx_pack.h"
#include <string>
#include <vector>

constexpr unsigned qxp_layers = 40, qxp_experts = 256, qxp_alignment = 4096, qxp_tensors = 912;
constexpr char qxp_magic[16] = "QX-DEVICE-PACK\n";

struct qx_pack {
    qx_pack_record first{};     // The routed record of every layer and expert, at offset zero.
    uint64_t routed_offset = 0; // Record (l, e) starts at routed_offset + (256 l + e) * first.bytes.
    uint64_t size = 0;
    int fd = -1;
    int direct = -1; // O_DIRECT descriptor for aligned routed reads, or -1.
    qx_weights *weights = nullptr;
    qx_pack_header header{};
    qx_pack() = default;
    qx_pack(const qx_pack &) = delete;
    ~qx_pack();
    qx_pack_record record(unsigned layer, unsigned expert) const;
};

/* How the converter stores one tensor. */
enum class qxp_kind { routed, raw, panel, q3k, q4k, head };
enum class qxp_variant { lossless, dense };
struct qxp_item {
    const qx_tensor *source;
    qxp_kind kind;
    qx_pack_entry entry;
};
/* Relative L2 error of the lossy conversions, per tensor class (the name without "blk.N."). */
struct qxp_error {
    std::string name;
    unsigned tensors = 0;
    double error = 0, signal = 0;
};
struct qxp_plan {
    qxp_variant variant;
    qx_pack_header header{};
    std::vector<qxp_item> items;
    std::vector<qxp_error> errors;
};

/* Lay out the pack of a model set (qx_weights_open_set) without reading tensor data. Throws on an unexpected set. */
qxp_plan qxp_layout(const qx_weights *set, qxp_variant variant);
/* The stored bytes of rows [first, first + count) of an item (rows count dims[0] values). Lossy kinds add to errors. */
std::vector<unsigned char> qxp_encode(const qx_weights *set, const qxp_item &item, uint64_t first, uint64_t count,
                                      qxp_error *errors);
/* Routed record (layer, expert) as tiles. The dense variant requantizes the down projection and adds its error to errors. */
std::vector<unsigned char> qxp_encode_routed(const qx_weights *set, qxp_variant variant, unsigned layer, unsigned expert,
                                             qxp_error *errors);
/* Write the pack without source verification, then compare it with the sources. Throws on failure and
   publishes nothing. */
void qxp_write(const qx_weights *set, qxp_variant variant, const char *path);
/* Compare every pack byte with a fresh conversion of the sources. Lossless layouts also convert back to the
   source bytes. Throws on a mismatch. */
void qxp_check(const qx_weights *set, const qx_pack *pack, const qxp_plan &plan);
