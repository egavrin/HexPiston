// Pack version 5 on a synthetic model set with the real tensor count and the real routed and head shapes.
// Sparse files keep the unfilled extents at zero.
// c++ -std=c++17 -O2 -Iinclude tests/weights/pack.cpp weights/qx_pack.cpp weights/qx_weights.cpp -x c weights/q5_head.c -o pack-test
// ./pack-test PRIVATE_EMPTY_DIRECTORY
#include "../../weights/pack_internal.h"
#include "qx_q5_head.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace {
#include "../../weights/vendor/decode.inc"
}

struct Spec { std::string name; uint32_t rank; uint64_t dims[3]; uint32_t type; uint64_t bytes; };

static void put(std::vector<unsigned char> &out, const void *data, size_t bytes) {
    out.insert(out.end(), (const unsigned char *)data, (const unsigned char *)data + bytes);
}
template<typename T> static void put(std::vector<unsigned char> &out, T value) { put(out, &value, sizeof(value)); }
static void put(std::vector<unsigned char> &out, const std::string &s) { put(out, uint64_t(s.size())); put(out, s.data(), s.size()); }

// Write a GGUFv3 header and extend the file to its data size. Return the absolute data offsets.
static std::vector<uint64_t> gguf(const std::string &path, const std::vector<Spec> &tensors, int split_no = -1,
                                  uint16_t split_count = 0, int32_t split_total = 0) {
    std::vector<unsigned char> h;
    put(h, "GGUF", 4); put(h, uint32_t(3)); put(h, uint64_t(tensors.size())); put(h, uint64_t(split_no < 0 ? 0 : 3));
    if (split_no >= 0) {
        put(h, std::string("split.no")); put(h, uint32_t(2)); put(h, uint16_t(split_no));
        put(h, std::string("split.count")); put(h, uint32_t(2)); put(h, split_count);
        put(h, std::string("split.tensors.count")); put(h, uint32_t(5)); put(h, split_total);
    }
    uint64_t data = 0;
    std::vector<uint64_t> offsets;
    for (auto &t : tensors) {
        put(h, t.name); put(h, t.rank);
        for (uint32_t d = 0; d < t.rank; ++d) put(h, t.dims[d]);
        put(h, t.type); put(h, data);
        offsets.push_back(data);
        data += (t.bytes + 31) / 32 * 32;
    }
    uint64_t base = (h.size() + 31) / 32 * 32;
    for (auto &offset : offsets) offset += base;
    int fd = open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600);
    assert(fd >= 0 && write(fd, h.data(), h.size()) == (ssize_t)h.size() && !ftruncate(fd, base + data));
    close(fd);
    return offsets;
}

static void write_at(const std::string &path, uint64_t offset, const std::vector<unsigned char> &data) {
    int fd = open(path.c_str(), O_WRONLY);
    assert(fd >= 0 && pwrite(fd, data.data(), data.size(), offset) == (ssize_t)data.size());
    close(fd);
}

// Valid Q8_0 blocks, Q4_K blocks with finite d and dmin, or arbitrary bytes for other types.
static std::vector<unsigned char> blocks(uint64_t bytes, uint32_t type, unsigned seed) {
    std::vector<unsigned char> data(bytes);
    std::mt19937 rng(seed);
    for (auto &b : data) b = (unsigned char)rng();
    if (type == 8)
        for (uint64_t at = 0; at < bytes; at += 34) {
            __fp16 d = (__fp16)(0.0005f * (1 + rng() % 7));
            memcpy(&data[at], &d, 2);
        }
    if (type == 12)
        for (uint64_t at = 0; at < bytes; at += 144) {
            __fp16 d[2] = {(__fp16)(0.0004f * (1 + rng() % 7)), (__fp16)(0.0002f * (1 + rng() % 5))};
            memcpy(&data[at], d, 4);
        }
    return data;
}

static uint64_t q8_bytes(uint64_t k, uint64_t rows) { return k / 32 * 34 * rows; }

int main(int argc, char **argv) {
    assert(argc == 2);
    const std::string dir = argv[1];
    std::vector<Spec> shard1, shard2, extra;
    const char *names[] = {"gate", "up", "down"};
    for (unsigned l = 0; l < 40; ++l) for (unsigned i = 0; i < 3; ++i) {
        uint64_t cols = i == 2 ? 512 : 2048, rows = i == 2 ? 2048 : 512, row = i == 2 ? 288 : 672;
        shard1.push_back({"blk." + std::to_string(l) + ".ffn_" + names[i] + "_exps.weight", 3, {cols, rows, 256},
                          i == 2 ? 12u : 10u, row * rows * 256});
    }
    shard2 = {
        {"blk.0.attn_qkv_gate.weight", 2, {512, 64, 1}, 8, q8_bytes(512, 64)},
        {"blk.0.hc_attn_up.weight", 2, {256, 64, 1}, 8, q8_bytes(256, 64)},
        {"blk.0.hc_attn_down_inject.weight", 2, {256, 260, 1}, 8, q8_bytes(256, 260)},
        {"blk.0.ffn_gate_shexp.weight", 2, {256, 64, 1}, 8, q8_bytes(256, 64)},
        {"token_embd.weight", 2, {256, 32, 1}, 8, q8_bytes(256, 32)},
        {"output.weight", 2, {2048, 248320, 1}, 8, q8_bytes(2048, 248320)},
        {"per_layer_token_embd.weight", 2, {128, 64, 1}, 20, 72 * 64},
        {"blk.0.hc_ffn_up.weight", 2, {64, 32, 1}, 30, 64 * 2 * 32},
    };
    while (shard1.size() + shard2.size() + extra.size() < qxp_tensors)
        extra.push_back({"filler." + std::to_string(extra.size()) + ".weight", 1, {32, 1, 1}, 0, 128});
    const uint32_t total = shard1.size() + shard2.size();
    std::vector<std::string> files = {dir + "/s0.gguf", dir + "/s1.gguf", dir + "/s2.gguf", dir + "/mtp.gguf"};
    gguf(files[0], {}, 0, 3, total);
    auto at1 = gguf(files[1], shard1, 1, 3, total), at2 = gguf(files[2], shard2, 2, 3, total);
    gguf(files[3], extra);
    // Fill sampled routed experts and every small tensor. The head keeps its first 2048 rows.
    for (unsigned l : {0u, 39u}) for (unsigned e : {0u, 1u, 255u}) for (unsigned i = 0; i < 3; ++i) {
        const auto &s = shard1[3 * l + i];
        uint64_t bytes = s.bytes / 256;
        write_at(files[1], at1[3 * l + i] + e * bytes, blocks(bytes, s.type, l * 1000 + e * 3 + i));
    }
    for (size_t i = 0; i < shard2.size(); ++i)
        write_at(files[2], at2[i], blocks(shard2[i].name == "output.weight" ? q8_bytes(2048, 2048) : shard2[i].bytes,
                                          shard2[i].type, 77 + i));

    char error[256]{};
    qx_weights *set = nullptr;
    std::vector<const char *> paths;
    for (auto &f : files) paths.push_back(f.c_str());
    assert(!qx_weights_open_set(paths.data(), 4, &set, error, sizeof(error)));

    // The lossless pack: written, opened as the runtime does and compared with the sources (qxp_check).
    const std::string path = dir + "/lossless.qxpack";
    qxp_write(set, qxp_variant::lossless, path.c_str());
    qx_pack *pack = nullptr;
    assert(!qx_pack_open(path.c_str(), &pack, error, sizeof(error)) && !strcmp(qx_pack_variant(pack), "lossless"));
    qx_weights *w = qx_pack_weights(pack);
    assert(qx_weights_count(w) == qxp_tensors);
    for (size_t i = 0; i < qxp_tensors; ++i) {
        const qx_tensor *a = qx_weights_at(set, i), *b = qx_weights_at(w, i);
        assert(!strcmp(a->name, b->name) && b->ordinal == i && b->rank == a->rank && !memcmp(a->dims, b->dims, sizeof(a->dims)));
    }
    auto find = [&](const char *name) { return qx_weights_find(w, name); };
    assert(find("blk.0.ffn_gate_exps.weight")->type == QX_TYPE_Q2_K_TILED && !find("blk.0.ffn_gate_exps.weight")->bytes);
    assert(find("blk.0.ffn_down_exps.weight")->type == QX_TYPE_Q4_K_TILED);
    for (const char *name : {"blk.0.attn_qkv_gate.weight", "blk.0.hc_attn_down_inject.weight", "blk.0.ffn_gate_shexp.weight", "output.weight"})
        assert(find(name)->type == QX_TYPE_Q8_0_TILED && find(name)->row_bytes == qx_weights_find(set, name)->row_bytes);
    assert(find("token_embd.weight")->type == 8 && find("blk.0.hc_ffn_up.weight")->type == 30);
    // The PLE table keeps its IQ4_NL bytes and serves Q8_0 rows, as the source does.
    const qx_tensor *ple = find("per_layer_token_embd.weight");
    uint32_t stored = 0;
    assert(ple->type == 8 && ple->row_bytes == 136 && !qx_weights_stored(w, ple, 0, nullptr, 0, &stored, nullptr) && stored == 20);
    std::vector<unsigned char> ple_rows(136 * 3), source_rows(136 * 3);
    const uint32_t ids[] = {63, 0, 5};
    assert(!qx_weights_ple_rows(w, ple, ids, 3, ple_rows.data(), ple_rows.size(), nullptr));
    assert(!qx_weights_ple_rows(set, qx_weights_find(set, ple->name), ids, 3, source_rows.data(), source_rows.size(), nullptr));
    assert(ple_rows == source_rows);
    // Tiled Q8_0, including a partial final panel, converts back to the source rows.
    for (const char *name : {"blk.0.attn_qkv_gate.weight", "blk.0.hc_attn_down_inject.weight", "blk.0.ffn_gate_shexp.weight"}) {
        const qx_tensor *t = find(name), *s = qx_weights_find(set, name);
        std::vector<unsigned char> tiles(t->bytes), rows(s->bytes), back(s->bytes);
        assert(!qx_weights_raw(w, t, 0, tiles.data(), tiles.size()) && !qx_weights_raw(set, s, 0, rows.data(), rows.size()));
        qx_k_tile_rows(8, t->dims[1], t->dims[0], tiles.data(), back.data(), 0);
        assert(back == rows && tiles != rows);
    }
    // Routed records hold the tiles of the source rows.
    std::vector<unsigned char> record(1277952);
    assert(!qx_pack_read(pack, 39, 255, record.data(), record.size()) &&
           record == qxp_encode_routed(set, qxp_variant::lossless, 39, 255, nullptr));
    assert(qx_pack_read(pack, 40, 0, record.data(), record.size()) && qx_pack_read(pack, 0, 256, record.data(), record.size()));
    // Ranges of a record, in pages and a final remainder, give the record bytes. A range past its end fails.
    std::vector<unsigned char> ranges(record.size());
    const size_t page = 4096, split = record.size() / 3 / page * page;
    for (size_t offset = 0; offset < record.size(); offset += split)
        assert(!qx_pack_read_range(pack, 0, 1, offset, ranges.data() + offset, std::min(split, record.size() - offset)));
    assert(ranges == qxp_encode_routed(set, qxp_variant::lossless, 0, 1, nullptr));
    assert(qx_pack_read_range(pack, 0, 1, page, ranges.data(), record.size()));
    qx_pack_close(pack);

    // Open rejects a changed table, a changed header, a truncated file and an older version.
    auto rejects = [&](uint64_t offset, const char *bytes, size_t n, const char *why) {
        std::vector<unsigned char> saved(n);
        int fd = open(path.c_str(), O_RDWR);
        assert(fd >= 0 && pread(fd, saved.data(), n, offset) == (ssize_t)n && pwrite(fd, bytes, n, offset) == (ssize_t)n);
        qx_pack *bad = nullptr;
        assert(qx_pack_open(path.c_str(), &bad, error, sizeof(error)) && !bad && strstr(error, why));
        assert(pwrite(fd, saved.data(), n, offset) == (ssize_t)n);
        close(fd);
    };
    qx_pack_header h;
    int fd = open(path.c_str(), O_RDONLY);
    assert(pread(fd, &h, sizeof(h), 0) == sizeof(h));
    close(fd);
    rejects(h.table_offset + 70, "\x7f", 1, "integrity");
    rejects(offsetof(qx_pack_header, variant), "dense-q3k", 9, "integrity");
    rejects(0, "QX-EXPERT-PACK-v3\n", 18, "version");
    rejects(offsetof(qx_pack_header, version), "\x03", 1, "version");
    rejects(offsetof(qx_pack_header, version), "\x04", 1, "version");
    assert(!truncate(path.c_str(), h.file_bytes - 1));
    assert(qx_pack_open(path.c_str(), &pack, error, sizeof(error)) && strstr(error, "extent"));
    unlink(path.c_str());

    // The 4.5-bit layout: Q8_0 matrices become Q4_K tiles, the head Q5_K windows. The shared expert and a
    // matrix with a partial panel keep tiled Q8_0.
    qxp_plan plan = qxp_layout(set, qxp_variant::dense);
    auto item = [&](const char *name) -> const qxp_item & {
        for (auto &i : plan.items) if (!strcmp(i.source->name, name)) return i;
        abort();
    };
    assert(item("blk.0.attn_qkv_gate.weight").kind == qxp_kind::q3k && item("blk.0.hc_attn_up.weight").kind == qxp_kind::q4k &&
           item("output.weight").kind == qxp_kind::head);
    assert(item("blk.0.attn_qkv_gate.weight").entry.type == QX_TYPE_Q3_K_TILED &&
           item("blk.0.attn_qkv_gate.weight").entry.bytes == 64 * 2 * 110 && plan.header.routed_stride == 1138688 &&
           item("blk.39.ffn_down_exps.weight").entry.type == QX_TYPE_Q3_K_TILED &&
           item("blk.39.ffn_up_exps.weight").entry.type == QX_TYPE_Q2_K_TILED);
    assert(item("blk.0.ffn_gate_shexp.weight").kind == qxp_kind::panel && item("blk.0.hc_attn_down_inject.weight").kind == qxp_kind::panel);
    assert(item("output.weight").entry.bytes == 248320ull * QX_Q5_HEAD_ROW_BYTES && !strcmp(plan.header.variant, "dense-q3k"));
    auto decoded_error = [&](const qx_tensor *source, uint64_t expert, uint64_t rows, const std::vector<unsigned char> &gguf,
                             unsigned base) {
        const uint64_t k = source->dims[0];
        std::vector<float> a(rows * k), b(rows * k);
        assert(!qx_weights_f32(set, source, expert, 0, rows, a.data(), a.size()));
        if (base == 13) qz_decode_q5_k(gguf.data(), b.data(), b.size());
        else if (base == 12) qz_decode_q4_k(gguf.data(), b.data(), b.size());
        else qx_q3_k_decode(gguf.data(), b.data(), b.size());
        double e = 0, s = 0;
        for (size_t i = 0; i < a.size(); ++i) e += (a[i] - b[i]) * (a[i] - b[i]), s += a[i] * a[i];
        return std::sqrt(e / s);
    };
    // Each lossy kind: the tiles invert to GGUF blocks whose decoded error is the reported error.
    double e3 = 0, e4 = 0, e_down = 0;
    for (auto [name, base, k, limit, result] : {std::tuple{"blk.0.attn_qkv_gate.weight", 11u, 512u, 0.25, &e3},
                                                std::tuple{"blk.0.hc_attn_up.weight", 12u, 256u, 0.12, &e4}}) {
        qxp_error stats{};
        auto tiles = qxp_encode(set, item(name), 0, 64, &stats);
        std::vector<unsigned char> gguf(tiles.size());
        qx_k_tile_rows(base, 64, k, tiles.data(), gguf.data(), 0);
        *result = decoded_error(item(name).source, 0, 64, gguf, base);
        assert(*result < limit && std::fabs(std::sqrt(stats.error / stats.signal) - *result) < 1e-4);
    }
    // The dense routed record keeps the gate and up tiles and holds the down projection as Q3_K tiles.
    {
        qxp_error stats{};
        auto dense = qxp_encode_routed(set, qxp_variant::dense, 0, 1, &stats), lossless = qxp_encode_routed(set, qxp_variant::lossless, 0, 1, nullptr);
        const size_t gate_up = 2 * 512 * 672, down = 2048 * 220;
        assert(dense.size() == 1138688 && dense.size() == gate_up + down && !memcmp(dense.data(), lossless.data(), gate_up));
        std::vector<unsigned char> gguf(down);
        qx_k_tile_rows(11, 2048, 512, dense.data() + gate_up, gguf.data(), 0);
        e_down = decoded_error(qx_weights_find(set, "blk.0.ffn_down_exps.weight"), 1, 2048, gguf, 11);
        assert(e_down < 0.25 && std::fabs(std::sqrt(stats.error / stats.signal) - e_down) < 1e-4);
    }
    auto head = qxp_encode(set, item("output.weight"), 0, 2048, nullptr);
    std::vector<unsigned char> q5(head.size());
    for (unsigned r = 0; r < 2048; r += 1024) {
        qx_q5_head_window win{QX_Q5_HEAD_V1, r, 1024};
        assert(!qx_q5_head_decode(&win, head.data() + r * QX_Q5_HEAD_ROW_BYTES, qx_q5_head_bytes(&win),
                                  q5.data() + r * QX_Q5_HEAD_ROW_BYTES, qx_q5_head_bytes(&win)));
    }
    double e5 = decoded_error(item("output.weight").source, 0, 2048, q5, 13);
    assert(e5 < 0.06);

    qx_weights_close(set);
    for (auto &file : files) unlink(file.c_str());
    printf("PASS v5 lossless pack: 912 tensors in set order, tiled Q8_0 and routed tiles invert to source bytes, "
           "PLE rows equal; integrity, version, truncation rejected; dense-q3k rel_l2 q3_k=%.4f q4_k=%.4f "
           "routed_down_q3_k=%.4f q5_k_head=%.4f\n", e3, e4, e_down, e5);
}
