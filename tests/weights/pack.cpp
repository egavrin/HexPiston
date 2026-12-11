// Synthetic trunk and build-B shards with real tensor shapes. Sparse files keep sampled extents only.
// c++ -std=c++17 -O2 -Iinclude tests/weights/pack.cpp weights/qx_pack.cpp weights/qx_weights.cpp -o pack-test
// ./pack-test PRIVATE_EMPTY_DIRECTORY
#include "../../weights/pack_internal.h"
#include "qx_k_panel.h"
#include <cassert>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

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

static void fill(const std::string &path, uint64_t offset, uint64_t bytes, unsigned seed) {
    std::vector<unsigned char> data(bytes);
    for (uint64_t i = 0; i < bytes; ++i) data[i] = (unsigned char)((i * 2654435761u + seed * 40503u) >> 11);
    int fd = open(path.c_str(), O_WRONLY);
    assert(fd >= 0 && pwrite(fd, data.data(), bytes, offset) == (ssize_t)bytes);
    close(fd);
}

static std::string name(unsigned layer, unsigned i, bool shared) {
    const char *names[] = {"gate", "up", "down"};
    return "blk." + std::to_string(layer) + ".ffn_" + names[i] + (shared ? "_shexp" : "_exps") + ".weight";
}

int main(int argc, char **argv) {
    assert(argc == 2);
    const std::string dir = argv[1];
    std::vector<std::string> files;
    const unsigned sampled[] = {0, 1, 2, 3, 150, 255};

    // Build-A trunk side: Q8_0 shared experts.
    std::vector<Spec> shared;
    for (unsigned l = 0; l < 40; ++l) for (unsigned i = 0; i < 3; ++i) {
        uint64_t cols = i == 2 ? 512 : 2048, rows = i == 2 ? 2048 : 512;
        shared.push_back({name(l, i, true), 2, {cols, rows, 1}, 8, cols / 32 * 34 * rows});
    }
    files.push_back(dir + "/trunk.gguf");
    auto trunk_at = gguf(files.back(), shared);
    for (unsigned i = 0; i < 3; ++i) fill(files.back(), trunk_at[39 * 3 + i], shared[39 * 3 + i].bytes, 900 + i);

    // Build-B side: a metadata-only first shard, then one routed tensor in each shard.
    const unsigned count = 121;
    files.push_back(dir + "/b-0.gguf");
    gguf(files.back(), {}, 0, count, 120);
    for (unsigned l = 0; l < 40; ++l) for (unsigned i = 0; i < 3; ++i) {
        uint64_t cols = i == 2 ? 512 : 2048, rows = i == 2 ? 2048 : 512, row = i == 2 ? 288 : 672;
        Spec t{name(l, i, false), 3, {cols, rows, 256}, i == 2 ? 12u : 10u, row * rows * 256};
        files.push_back(dir + "/b-" + std::to_string(files.size() - 1) + ".gguf");
        uint64_t at = gguf(files.back(), {t}, files.size() - 2, count, 120)[0];
        if (l == 0 || l == 39)
            for (unsigned e : sampled) fill(files.back(), at + e * row * rows, row * rows, l * 1000 + e * 3 + i);
    }

    char error[256]{};
    qx_weights *trunk = nullptr, *routed[count]{};
    assert(!qx_weights_open(files[0].c_str(), &trunk, error, sizeof(error)));
    std::vector<const char *> paths;
    for (unsigned i = 1; i <= count; ++i) paths.push_back(files[i].c_str());
    assert(!qx_weights_open_split(paths.data(), count, routed, error, sizeof(error)));

    qx_pack layout;
    layout.init(trunk);
    const uint64_t routed_bytes = 2 * 344064 + 589824, shared_bytes = 3 * 1114112;
    assert(routed_bytes % 4096 == 0 && layout.size == 4096 + 40 * (256 * routed_bytes + shared_bytes));
    uint64_t end = qxp_header.size();
    for (unsigned l = 0; l < 40; ++l) for (unsigned e = 0; e <= 256; ++e) {
        qx_pack_record r = layout.record(l, e);
        assert(r.offset == end && r.offset % 4096 == 0 && r.bytes == (e == 256 ? shared_bytes : routed_bytes));
        // Version 3 stores routed Q2_K and Q4_K as 32-row tiles.
        const uint32_t types[] = {QX_TYPE_Q2_K_TILED, QX_TYPE_Q2_K_TILED, QX_TYPE_Q4_K_TILED};
        for (unsigned i = 0; i < 3; ++i) assert(r.projection[i].type == (e == 256 ? 8 : types[i]));
        end = r.offset + r.bytes;
    }
    assert(end == layout.size);

    // A missing routed tensor or a trunk in place of build B fails before any read.
    const qx_weights *const *sources = routed;
    try { layout.source(sources, count - 1); assert(!"missing tensor accepted"); } catch (const std::exception &) {}
    try { layout.source((const qx_weights *const *)&trunk, 1); assert(!"trunk accepted"); } catch (const std::exception &) {}
    layout.source(sources, count);

    std::vector<std::pair<unsigned, unsigned>> checks;
    for (unsigned e : sampled) checks.push_back({0, e}), checks.push_back({39, e});
    checks.push_back({39, 256});
    for (auto [l, e] : checks) {
        auto bytes = layout.encode(l, e);
        auto r = layout.record(l, e);
        for (unsigned i = 0; i < 3; ++i) {
            const qx_weights *owner = nullptr;
            const qx_tensor *t = qx_weights_find_split(e == 256 ? (const qx_weights *const *)&trunk : sources,
                                                       e == 256 ? 1 : count, name(l, i, e == 256).c_str(), &owner);
            const auto &p = r.projection[i];
            std::vector<unsigned char> raw(p.bytes);
            assert(t && !qx_weights_raw(owner, t, (e == 256 ? 0 : e) * uint64_t(p.bytes), raw.data(), raw.size()));
            // Routed projections hold the tiles of the source rows, and the inverse gives the source bytes back.
            if (e != 256) {
                std::vector<unsigned char> tiles(raw.size()), back(raw.size());
                qx_k_tile_rows(qx_k_tile_base(p.type), p.rows, p.cols, tiles.data(), raw.data(), 1);
                qx_k_tile_rows(qx_k_tile_base(p.type), p.rows, p.cols, bytes.data() + p.offset, back.data(), 0);
                assert(!memcmp(tiles.data(), bytes.data() + p.offset, raw.size()) && back == raw);
            } else assert(!memcmp(raw.data(), bytes.data() + p.offset, raw.size()));
            assert(raw[7] != raw[8]);
        }
    }

    // The sample pack ends after layer 0 expert 150, so it stays below 200 MB.
    const std::string path = dir + "/sample";
    int fd = open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    assert(fd >= 0 && write(fd, qxp_header.data(), qxp_header.size()) == (ssize_t)qxp_header.size());
    for (unsigned e : {0u, 1u, 2u, 3u, 150u}) {
        auto bytes = layout.encode(0, e);
        assert(pwrite(fd, bytes.data(), bytes.size(), layout.record(0, e).offset) == (ssize_t)bytes.size());
    }
    layout.fd = open(path.c_str(), O_RDONLY);
    std::vector<unsigned char> data(routed_bytes), run[4];
    void *out[4];
    for (unsigned i = 0; i < 4; ++i) run[i].resize(routed_bytes), out[i] = run[i].data();
    assert(qx_pack_read(&layout, 0, 150, data.data(), data.size() - 1));
    assert(!qx_pack_read(&layout, 0, 150, data.data(), data.size()) && data == layout.encode(0, 150));
    assert(!qx_pack_read_adjacent(&layout, 0, 0, 4, out, routed_bytes));
    for (unsigned i = 0; i < 4; ++i) assert(run[i] == layout.encode(0, i));
    assert(qx_pack_read_adjacent(&layout, 0, 0, 1, out, routed_bytes) < 0);
    qx_pack_record bad{};
    assert(qx_pack_get(&layout, 40, 0, &bad) && qx_pack_get(&layout, 0, 257, &bad));

    // Open checks the header before the trunk pin. A synthetic trunk fails the pin.
    qx_pack *pack = nullptr;
    assert(qx_pack_open(path.c_str(), trunk, &pack, error, sizeof(error)) && !pack && strstr(error, "pinned"));
    // A version 2 pack (untiled experts) is rejected like any other header.
    assert(!memcmp(qxp_header.data(), "QX-EXPERT-PACK-v3\n", 18));
    assert(pwrite(fd, "2", 1, 16) == 1);
    assert(qx_pack_open(path.c_str(), trunk, &pack, error, sizeof(error)) && !pack && strstr(error, "header"));
    assert(pwrite(fd, "1", 1, 16) == 1);
    assert(qx_pack_open(path.c_str(), trunk, &pack, error, sizeof(error)) && !pack && strstr(error, "header"));
    close(fd);
    unlink(path.c_str());

    // The pinned build refuses synthetic sources, and an interrupted write publishes nothing.
    const qx_weights *const three[] = {routed[0], routed[1], routed[2]};
    assert(qxp_build(trunk, three, path.c_str(), error, sizeof(error)) && access(path.c_str(), F_OK) != 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) {
        struct rlimit limit{4 * 1024 * 1024, 4 * 1024 * 1024};
        assert(!setrlimit(RLIMIT_FSIZE, &limit));
        signal(SIGXFSZ, SIG_IGN);
        try { qxp_write(trunk, sources, count, path.c_str()); } catch (const std::exception &) { _exit(0); }
        _exit(1);
    }
    int status;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    assert(access(path.c_str(), F_OK) != 0);

    for (auto *shard : routed) qx_weights_close(shard);
    qx_weights_close(trunk);
    for (auto &file : files) unlink(file.c_str());
    printf("PASS 10280 record extents; %zu sampled records match build-A and build-B source bytes; "
           "tiled routed projections, 121-shard lookup, adjacent read, v1/v2 header, pin, missing tensor, interrupted publication\n", checks.size());
}
