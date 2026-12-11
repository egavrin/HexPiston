// qx-pack export on a synthetic model set with every stored kind of the device pack (dense-q3k variant):
// routed Q2_K tiles and Q3_K down tiles, tiled Q8_0 (a 260-row matrix with a partial panel, the shared expert),
// Q3_K tiles (96 x 512) and Q4_K tiles (96 x 256), the Q5_K head, the BF16-rounded token embedding, IQ4_NL served as Q8_0, rank-3 Q4_0,
// F32 and BF16. Each exported value is compared with the reference decoder of the source and, for the
// requantized kinds, with an independent requantization of the source rows.
// cc -std=c11 -O2 -Iinclude -c weights/q5_head.c -o q5_head.o
// c++ -std=c++17 -O2 -pthread -Iinclude tests/weights/pack-export.cpp weights/pack_export.cpp weights/qx_pack.cpp weights/qx_weights.cpp q5_head.o -o pack-export-test
// ./pack-export-test PRIVATE_EMPTY_DIRECTORY && python3 -I tests/weights/export_check.py PRIVATE_EMPTY_DIRECTORY/export
#include "../../weights/pack_export.h"
#include "../../weights/k_quant.h"
#include "../../weights/sha256.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <random>
#include <stdexcept>
#include <sys/stat.h>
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

// A GGUFv3 header, extended to its data size. Returns the absolute data offsets. (As in pack.cpp.)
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

// Random blocks with finite, small scales: d (and dmin) at the field offsets of each type.
static std::vector<unsigned char> blocks(uint64_t bytes, uint32_t type, unsigned seed) {
    std::vector<unsigned char> data(bytes);
    std::mt19937 rng(seed);
    for (auto &b : data) b = (unsigned char)rng();
    auto scale = [&](uint64_t at) { uint16_t h = qz_f2h(0.0005f * (1 + rng() % 7)); memcpy(&data[at], &h, 2); };
    unsigned block = type == 8 ? 34 : type == 2 || type == 20 ? 18 : type == 10 ? 84 : type == 12 ? 144 : 0;
    unsigned d_at = type == 10 ? 80 : 0;
    if (block)
        for (uint64_t at = 0; at < bytes; at += block) {
            scale(at + d_at);
            if (type == 10 || type == 12) scale(at + d_at + 2);
        }
    if (type == 30) // BF16: finite values of about 0.01.
        for (uint64_t at = 0; at < bytes; at += 2) { data[at + 1] = 0x3c | (rng() & 0x80); }
    if (type == 0)
        for (uint64_t at = 0; at < bytes; at += 4) { float f = float(int(rng() % 2001) - 1000) / 1000; memcpy(&data[at], &f, 4); }
    return data;
}

static uint64_t q8_bytes(uint64_t k, uint64_t rows) { return k / 32 * 34 * rows; }

// One tensor of a safetensors shard, from the header that qxe_export writes.
struct Stored { std::string file, dtype; std::vector<uint64_t> shape; uint64_t begin, end; };
static std::map<std::string, Stored> read_headers(const std::string &dir) {
    std::map<std::string, Stored> out;
    for (unsigned s = 1;; ++s) {
        char name[64];
        std::string file;
        for (unsigned n = s; n < 100 && file.empty(); ++n) {
            snprintf(name, sizeof(name), "/model-%05u-of-%05u.safetensors", s, n);
            if (!access((dir + name).c_str(), R_OK)) file = dir + name;
        }
        if (file.empty()) break;
        FILE *f = fopen(file.c_str(), "rb");
        uint64_t length = 0;
        assert(f && fread(&length, 8, 1, f) == 1 && (8 + length) % 8 == 0);
        std::string h(length, 0);
        assert(fread(h.data(), 1, length, f) == length);
        fclose(f);
        for (size_t p = h.find("{\"dtype\":\""); p != std::string::npos; p = h.find("{\"dtype\":\"", p + 1)) {
            size_t open = h.rfind('"', p - 3) + 1;
            std::string tensor = h.substr(open, p - 2 - open);
            Stored st{file, h.substr(p + 10, h.find('"', p + 10) - p - 10), {}, 0, 0};
            size_t sh = h.find("\"shape\":[", p) + 9;
            while (h[sh] != ']') { st.shape.push_back(strtoull(&h[sh], nullptr, 10)); sh = h.find_first_of(",]", sh); if (h[sh] == ',') ++sh; }
            unsigned long long a = 0, b = 0;
            assert(sscanf(&h[h.find("\"data_offsets\":[", p) + 16], "%llu,%llu", &a, &b) == 2);
            st.begin = 8 + length + a; st.end = 8 + length + b;
            assert(!out.count(tensor));
            out[tensor] = st;
        }
    }
    return out;
}
// Values [first, first + count) of a 2-byte tensor.
static std::vector<uint16_t> read_values(const Stored &s, uint64_t first, uint64_t count) {
    std::vector<uint16_t> v(count);
    int fd = open(s.file.c_str(), O_RDONLY);
    assert(fd >= 0 && s.begin + 2 * (first + count) <= s.end &&
           pread(fd, v.data(), 2 * count, s.begin + 2 * first) == (ssize_t)(2 * count));
    close(fd);
    return v;
}
static float bf16_value(uint16_t b) { uint32_t bits = uint32_t(b) << 16; float f; memcpy(&f, &bits, 4); return f; }
static uint16_t bf16_round(float f) { uint32_t bits; memcpy(&bits, &f, 4); return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16); }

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
        {"blk.0.attn_qkv_gate.weight", 2, {512, 96, 1}, 8, q8_bytes(512, 96)},
        {"blk.0.hc_attn_up.weight", 2, {256, 96, 1}, 8, q8_bytes(256, 96)},
        {"blk.0.hc_attn_down_inject.weight", 2, {256, 260, 1}, 8, q8_bytes(256, 260)},
        {"blk.0.ffn_gate_shexp.weight", 2, {256, 64, 1}, 8, q8_bytes(256, 64)},
        {"token_embd.weight", 2, {256, 33, 1}, 8, q8_bytes(256, 33)},
        {"output.weight", 2, {2048, 248320, 1}, 8, q8_bytes(2048, 248320)},
        {"per_layer_token_embd.weight", 2, {128, 67, 1}, 20, 72 * 67},
        {"blk.0.hc_ffn_up.weight", 2, {64, 33, 1}, 30, 64 * 2 * 33},
        {"blk.0.ssm_conv1d.weight", 2, {4, 7, 1}, 0, 4 * 4 * 7},
        {"blk.40.ffn_gate_exps.weight", 3, {64, 5, 3}, 2, 2 * 18 * 5 * 3},
    };
    while (shard1.size() + shard2.size() + extra.size() < qxp_tensors)
        extra.push_back({"filler." + std::to_string(extra.size()) + ".weight", 1, {32, 1, 1}, 0, 128});
    const uint32_t total = shard1.size() + shard2.size();
    std::vector<std::string> files = {dir + "/s0.gguf", dir + "/s1.gguf", dir + "/s2.gguf", dir + "/mtp.gguf"};
    gguf(files[0], {}, 0, 3, total);
    auto at1 = gguf(files[1], shard1, 1, 3, total), at2 = gguf(files[2], shard2, 2, 3, total);
    auto at3 = gguf(files[3], extra);
    // Fill sampled routed experts of the exported projections. Other experts keep zero bytes (value zero).
    for (unsigned e : {0u, 1u, 200u, 255u}) for (unsigned k : {0u, 3u * 39 + 2}) {
        const auto &s = shard1[k];
        uint64_t bytes = s.bytes / 256;
        write_at(files[1], at1[k] + e * bytes, blocks(bytes, s.type, k * 1000 + e));
    }
    for (size_t i = 0; i < shard2.size(); ++i)
        write_at(files[2], at2[i], blocks(shard2[i].name == "output.weight" ? q8_bytes(2048, 2048) : shard2[i].bytes,
                                          shard2[i].type, 77 + i));
    for (size_t i = 0; i < 4; ++i) write_at(files[3], at3[i], blocks(128, 0, 5 + i));

    char error[256]{};
    qx_weights *set = nullptr;
    std::vector<const char *> paths;
    for (auto &f : files) paths.push_back(f.c_str());
    assert(!qx_weights_open_set(paths.data(), 4, &set, error, sizeof(error)));
    const std::string path = dir + "/dense.qxpack";
    qxp_write(set, qxp_variant::dense, path.c_str());
    for (auto &f : files) unlink(f.c_str()); // The sources stay readable through the open handle.
    qx_pack *pack = nullptr;
    assert(!qx_pack_open(path.c_str(), &pack, error, sizeof(error)));
    unlink(path.c_str());

    // (c) A kind that the exporter does not know stops the export with its name. It is never skipped.
    qx_tensor unknown{"blk.0.future.weight", 114, 2, {256, 32, 1, 1}, 4096, 32 * 256, 256, 0};
    try { qxe_kind_of(pack, unknown); assert(!"unknown kind accepted"); }
    catch (const std::runtime_error &e) { assert(strstr(e.what(), "unknown stored kind type 114 in tensor blk.0.future.weight")); }

    // Export every tensor except the routed projections other than layer 0 gate and layer 39 down
    // (each routed tensor is 512 MiB of F16). A 700 MiB shard limit puts the head (1 GiB) alone in a shard.
    auto keep = [](const qx_tensor &t) {
        return t.bytes || t.rank != 3 || !strcmp(t.name, "blk.0.ffn_gate_exps.weight") || !strcmp(t.name, "blk.39.ffn_down_exps.weight");
    };
    const std::string out = dir + "/export";
    qxe_export(pack, out.c_str(), 700ull << 20, keep);
    try { qxe_export(pack, out.c_str(), 700ull << 20, keep); assert(!"existing directory accepted"); }
    catch (const std::runtime_error &e) { assert(strstr(e.what(), "must not exist")); }

    // (a) Values. Expected F16 bits are qz_f2h of the reference decode of the source.
    auto stored = read_headers(out);
    const qx_weights *w = qx_pack_weights(pack);
    size_t exported = 0;
    double worst = 0; // Largest |f16 - exact| / |exact| over nonzero values.
    std::map<std::string, double> requant;
    for (size_t i = 0; i < qxp_tensors; ++i) {
        const qx_tensor *t = qx_weights_at(w, i), *s = qx_weights_at(set, i);
        if (!keep(*t)) { assert(!stored.count(t->name)); continue; }
        assert(stored.count(t->name));
        const Stored &st = stored[t->name];
        ++exported;
        std::vector<uint64_t> shape;
        uint64_t count = 1;
        for (unsigned d = t->rank; d-- > 0;) shape.push_back(t->dims[d]), count *= t->dims[d];
        assert(st.shape == shape);
        const qxe_kind kind = qxe_kind_of(pack, *t);
        assert(st.dtype == kind.dtype);
        if (kind.method == qxe_method::copy) {
            std::vector<unsigned char> a(st.end - st.begin), b(s->bytes);
            int fd = open(st.file.c_str(), O_RDONLY);
            assert(pread(fd, a.data(), a.size(), st.begin) == (ssize_t)a.size());
            close(fd);
            assert(!qx_weights_raw(set, s, 0, b.data(), b.size()) && a == b);
            continue;
        }
        assert(st.end - st.begin == 2 * count);
        const uint64_t k = t->dims[0], rows = t->dims[1], experts = t->dims[2] * t->dims[3];
        const uint64_t step = std::min<uint64_t>(rows, 4096); // Whole head windows and Q4_K panels.
        double e2 = 0, s2 = 0;
        bool lossy = false;
        for (uint64_t e = 0; e < experts; ++e) for (uint64_t r = 0; r < rows; r += step) {
            const uint64_t n = std::min(step, rows - r);
            std::vector<float> source(n * k), expected;
            assert(!qx_weights_f32(set, s, e, r, n, source.data(), source.size()));
            const auto got = read_values(st, (e * rows + r) * k, n * k);
            expected = source;
            // Requantized kinds: quantize each source row on its own path, then decode with the reference decoder.
            const unsigned requant = kind.method == qxe_method::head ? 13 : t->type == QX_TYPE_Q4_K_TILED ? 12 :
                                     kind.stored.rfind("Q3_K_TILED", 0) == 0 ? 11 : 0;
            if (requant) {
                std::vector<uint8_t> block(176);
                for (uint64_t b = 0; b < n * k / 256; ++b) {
                    if (requant == 13) { qx_k_quant::q5_k(&source[256 * b], block.data()); qz_decode_q5_k(block.data(), &expected[256 * b], 256); }
                    else if (requant == 12) { qx_k_quant::q4_k(&source[256 * b], block.data()); qz_decode_q4_k(block.data(), &expected[256 * b], 256); }
                    else { qx_k_quant::q3_k(&source[256 * b], block.data()); qx_q3_k_decode(block.data(), &expected[256 * b], 256); }
                }
                lossy = true;
            }
            for (uint64_t j = 0; j < n * k; ++j) {
                const uint16_t v = got[j];
                const double x = kind.method == qxe_method::embedding ? bf16_value(v) : qz_h2f(v);
                if (kind.method == qxe_method::embedding) {
                    assert(v == bf16_round(expected[j]) && std::fabs(x - source[j]) <= std::fabs(source[j]) * 0x1p-8);
                    lossy = true;
                } else {
                    assert(v == qz_f2h(expected[j]));
                    if (expected[j] != 0) worst = std::max(worst, std::fabs(x - expected[j]) / std::fabs(expected[j]));
                    else assert(v == 0 || v == 0x8000);
                }
                e2 += (x - source[j]) * (x - source[j]);
                s2 += double(source[j]) * source[j];
            }
        }
        if (lossy) requant[t->name] = std::sqrt(e2 / std::max(s2, 1e-30));
    }
    assert(worst <= 0x1p-11);
    assert(requant["blk.0.attn_qkv_gate.weight"] < 0.25 && requant["blk.0.hc_attn_up.weight"] < 0.12 &&
           requant["blk.39.ffn_down_exps.weight"] < 0.25 && requant["output.weight"] < 0.06);
    assert(stored.count("blk.0.attn_qkv_gate.weight") && qxe_kind_of(pack, *qx_weights_find(w, "blk.0.attn_qkv_gate.weight")).stored == "Q3_K_TILED (111)");
    // Shapes of non-square, non-multiple-of-32 tensors stay in PyTorch order.
    assert((stored["blk.0.hc_attn_down_inject.weight"].shape == std::vector<uint64_t>{260, 256}));
    assert((stored["blk.40.ffn_gate_exps.weight"].shape == std::vector<uint64_t>{3, 5, 64}));
    assert((stored["blk.39.ffn_down_exps.weight"].shape == std::vector<uint64_t>{256, 2048, 512}));
    assert(stored["output.weight"].file != stored["token_embd.weight"].file);
    // The manifest names the whole pack file. The software SHA-256 path checks the exporter's digest.
    FILE *mf = fopen((out + "/manifest.json").c_str(), "rb");
    char manifest[4096]{};
    assert(mf && fread(manifest, 1, sizeof(manifest) - 1, mf) > 0);
    fclose(mf);
    const std::string digest = qx_sha256::digest(pack->header.file_bytes, [&](uint64_t pos, uint8_t *data, size_t n) {
        assert(pread(pack->fd, data, n, pos) == (ssize_t)n);
    }, false);
    assert(strstr(manifest, ("\"sha256\": \"" + digest + "\"").c_str()));
    // Golden pack: the requantizers give the same bytes with every compiler and CPU (k_quant.h).
    printf("pack sha256=%s\n", digest.c_str());
    assert(digest == "1b4cf708c0a511bf55b83305d95892619ae3733c1239de016aed4980fd76810d");
    qx_pack_close(pack);
    qx_weights_close(set);
    printf("PASS export: %zu tensors, every kind bit-equal to the reference decode, max F16 rel error %.3g, "
           "requantized rel_l2 q3_k=%.4f q4_k=%.4f routed_down_q3_k=%.4f q5_k_head=%.4f\n", exported, worst,
           requant["blk.0.attn_qkv_gate.weight"], requant["blk.0.hc_attn_up.weight"], requant["blk.39.ffn_down_exps.weight"],
           requant["output.weight"]);
}
