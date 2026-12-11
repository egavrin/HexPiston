#include "pack_export.h"
#include "qx_q5_head.h"
#include "sha256.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
#include "vendor/decode.inc"

void require(bool ok, const std::string &why) { if (!ok) throw std::runtime_error(why); }

using Decode = void (*)(const void *, float *, int64_t);
// The reference decoder of a GGUF block type that a pack tile holds.
Decode decoder(unsigned base) {
    switch (base) {
    case 8: return qz_decode_q8_0;
    case 10: return qz_decode_q2_k;
    case 11: return qx_q3_k_decode;
    case 12: return qz_decode_q4_k;
    case 13: return qz_decode_q5_k;
    }
    throw std::runtime_error("no decoder for GGUF type " + std::to_string(base));
}
unsigned block_bytes(unsigned base) {
    return base == 8 ? 34 : base == 13 ? 176 : qx_k_block_bytes(base);
}

std::string type_name(uint32_t type) {
    static const struct { uint32_t type; const char *name; } names[] = {
        {0, "F32"}, {2, "Q4_0"}, {8, "Q8_0"}, {10, "Q2_K"}, {12, "Q4_K"}, {13, "Q5_K"}, {14, "Q6_K"},
        {16, "IQ2_XXS"}, {17, "IQ2_XS"}, {18, "IQ3_XXS"}, {19, "IQ1_S"}, {20, "IQ4_NL"}, {21, "IQ3_S"},
        {22, "IQ2_S"}, {23, "IQ4_XS"}, {29, "IQ1_M"}, {30, "BF16"}, {QX_TYPE_Q8_0_TILED, "Q8_0_TILED"},
        {QX_TYPE_Q2_K_TILED, "Q2_K_TILED"}, {QX_TYPE_Q3_K_TILED, "Q3_K_TILED"}, {QX_TYPE_Q4_K_TILED, "Q4_K_TILED"}, {QX_TYPE_Q5_K_HEAD, "Q5_K_HEAD"}};
    for (auto &n : names) if (n.type == type) return std::string(n.name) + " (" + std::to_string(type) + ")";
    return "type " + std::to_string(type);
}

uint32_t stored_type(const qx_pack *pack, const qx_tensor &t) {
    uint32_t type = t.type;
    if (t.bytes) require(!qx_weights_stored(qx_pack_weights(pack), &t, 0, nullptr, 0, &type, nullptr),
                         std::string("cannot describe ") + t.name);
    return type;
}

// The routed projection (gate, up, down) of a routed table entry, or -1.
int projection_of(const qx_tensor &t, unsigned *layer) {
    const char *names[] = {"gate", "up", "down"};
    for (int i = 0; i < 3; ++i) {
        char tail[32];
        snprintf(tail, sizeof(tail), ".ffn_%s_exps.weight", names[i]);
        const char *at = strstr(t.name, tail);
        if (at && !at[strlen(tail)] && sscanf(t.name, "blk.%u.", layer) == 1) return i;
    }
    return -1;
}
}

qxe_kind qxe_kind_of(const qx_pack *pack, const qx_tensor &t) {
    const std::string kind = type_name(t.type);
    // Routed table entries have no bytes. Their data is in the routed records.
    if (!t.bytes && t.rank == 3) {
        unsigned layer = 0;
        const int i = projection_of(t, &layer);
        qx_pack_record r;
        if (i < 0 || qx_pack_get(pack, layer, 0, &r))
            throw std::runtime_error(std::string("qx-pack export: routed tensor without a record: ") + t.name);
        const uint32_t type = r.projection[i].type;
        if (!qx_k_tile_base(type) || qx_k_tile_base(type) == 8)
            throw std::runtime_error("qx-pack export: unknown routed tile kind " + type_name(type) + " in tensor " + t.name);
        return {qxe_method::routed, "F16", type_name(type), std::string("routed records: 32-row tiles (qx_k_panel.h) of each "
                "expert converted back to GGUF rows, experts stacked as in the GGUF tensor") +
                (type == QX_TYPE_Q3_K_TILED ? "; the converter requantized the source Q4_K values" : "")};
    }
    switch (t.type) {
    case 0: return {qxe_method::copy, "F32", kind, "stored values"};
    case 30: return {qxe_method::copy, "BF16", kind, "stored values"};
    case QX_TYPE_Q8_0_TILED:
        return {qxe_method::tiled, "F16", kind, "32-row Q8_0 panels in plane order (qx_dense_reorder_panel) converted back to rows"};
    case QX_TYPE_Q3_K_TILED:
        return {qxe_method::tiled, "F16", kind, "32-row Q3_K tiles (qx_k_panel.h) converted back to rows; the converter "
                                                "requantized the source Q8_0 values"};
    case QX_TYPE_Q4_K_TILED:
        return {qxe_method::tiled, "F16", kind, "32-row Q4_K tiles (qx_k_panel.h) converted back to rows; the converter "
                                                "requantized the source Q8_0 values"};
    case QX_TYPE_Q5_K_HEAD:
        return {qxe_method::head, "F16", kind, "1024-row Q5_K head windows (qx_q5_head_decode) converted back to rows; the "
                                               "converter requantized the source Q8_0 values"};
    }
    if (t.type == 8 && !strcmp(t.name, "token_embd.weight"))
        return {qxe_method::embedding, "BF16", kind, "Q8_0 values rounded to BF16, nearest even, as the runtime does "
                                                     "before the DSP (graph_host.c read_embedding)"};
    if (t.type < 100) {
        // Q4_0 and IQ4_NL are served as Q8_0 rows with the same values.
        const uint32_t stored = stored_type(pack, t);
        return {qxe_method::gguf, "F16", type_name(stored), stored == t.type ? "GGUF blocks decoded"
                : "GGUF blocks decoded as the Q8_0 rows that the runtime reads, which hold the same values"};
    }
    throw std::runtime_error(std::string("qx-pack export: unknown stored kind ") + kind + " in tensor " + t.name);
}

namespace {
struct Item {
    const qx_tensor *t;
    qxe_kind kind;
    std::vector<uint64_t> shape; // PyTorch order: the GGUF dims reversed.
    uint64_t bytes = 0, offset = 0;
    unsigned shard = 0;
    unsigned element() const { return !strcmp(kind.dtype, "F32") ? 4 : 2; }
};

void write_all(int fd, const void *data, size_t bytes, const std::string &path) {
    auto *src = static_cast<const unsigned char *>(data);
    while (bytes) {
        ssize_t n = write(fd, src, std::min<size_t>(bytes, 64u << 20));
        if (n < 0 && errno == EINTR) continue;
        require(n > 0, "cannot write " + path + ": " + strerror(errno));
        src += n; bytes -= n;
    }
}

std::string json_name(const char *name) {
    for (const char *c = name; *c; ++c)
        require(*c > 0x20 && *c < 0x7f && *c != '"' && *c != '\\', std::string("tensor name needs JSON escaping: ") + name);
    return std::string("\"") + name + "\"";
}
std::string json_shape(const std::vector<uint64_t> &shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) s += (i ? "," : "") + std::to_string(shape[i]);
    return s + "]";
}

// Converts float values to the dtype of an item and appends them to a shard.
struct Sink {
    int fd;
    const std::string &path;
    const Item &item;
    std::vector<uint16_t> half;
    uint64_t written = 0;
    void put(const float *x, size_t n) {
        half.resize(n);
        const bool bf16 = !strcmp(item.kind.dtype, "BF16");
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(x[i])) throw std::runtime_error(std::string("non-finite value in ") + item.t->name);
            if (bf16) {
                uint32_t bits;
                memcpy(&bits, &x[i], 4);
                half[i] = uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
            } else {
                half[i] = qz_f2h(x[i]);
                if ((half[i] & 0x7c00) == 0x7c00) throw std::runtime_error(std::string("value outside the F16 range in ") + item.t->name);
            }
        }
        bytes(half.data(), 2 * n);
    }
    void bytes(const void *data, size_t n) { write_all(fd, data, n, path); written += n; }
};

uint64_t rows_of(const qx_tensor &t) { return t.dims[1] * t.dims[2] * t.dims[3]; }

void emit(const qx_pack *pack, Sink &out) {
    const qx_tensor &t = *out.item.t;
    const qx_weights *w = qx_pack_weights(pack);
    const uint64_t k = t.dims[0];
    const std::string name = t.name;
    std::vector<unsigned char> stored, gguf;
    std::vector<float> values;
    switch (out.item.kind.method) {
    case qxe_method::routed: {
        unsigned layer = 0;
        const int i = projection_of(t, &layer);
        require(i >= 0, "routed tensor without a projection name: " + name);
        for (unsigned e = 0; e < t.dims[2]; ++e) {
            qx_pack_record r;
            require(!qx_pack_get(pack, layer, e, &r), "no routed record for " + name);
            const qx_pack_projection &p = r.projection[i];
            const unsigned base = qx_k_tile_base(p.type);
            require(base && base != 8, "qx-pack export: unknown routed tile kind " + type_name(p.type) + " in tensor " + name);
            require(p.rows == t.dims[1] && p.cols == k && p.bytes == uint64_t(p.rows) * p.row_bytes &&
                    p.row_bytes == k / 256 * block_bytes(base), "routed record does not match " + name);
            stored.resize(p.bytes);
            gguf.resize(p.bytes);
            values.resize(uint64_t(p.rows) * k);
            require(!qx_pack_read_range(pack, layer, e, p.offset, stored.data(), p.bytes), "cannot read routed record of " + name);
            qx_k_tile_rows(base, p.rows, k, stored.data(), gguf.data(), 0);
            decoder(base)(gguf.data(), values.data(), values.size());
            out.put(values.data(), values.size());
        }
        return;
    }
    case qxe_method::copy: {
        uint64_t total = 0;
        require(!qx_weights_stored(w, &t, 0, nullptr, 0, nullptr, &total), "cannot read " + name);
        stored.resize(std::min<uint64_t>(total, 64u << 20));
        for (uint64_t at = 0; at < total; at += stored.size()) {
            size_t n = std::min<uint64_t>(stored.size(), total - at);
            require(!qx_weights_stored(w, &t, at, stored.data(), n, nullptr, nullptr), "cannot read " + name);
            out.bytes(stored.data(), n);
        }
        return;
    }
    case qxe_method::gguf:
    case qxe_method::embedding: {
        // Rank-3 tensors decode one expert at a time.
        const uint64_t step = std::max<uint64_t>(1, (16u << 20) / k);
        values.resize(step * k);
        for (uint64_t e = 0; e < t.dims[2] * t.dims[3]; ++e)
            for (uint64_t r = 0; r < t.dims[1]; r += step) {
                uint64_t n = std::min(step, t.dims[1] - r);
                require(!qx_weights_f32(w, &t, e, r, n, values.data(), n * k), "cannot decode " + name);
                out.put(values.data(), n * k);
            }
        return;
    }
    case qxe_method::tiled:
    case qxe_method::head: {
        const bool head = out.item.kind.method == qxe_method::head;
        const unsigned base = head ? 13 : qx_k_tile_base(t.type);
        const uint64_t rows = rows_of(t), row_bytes = t.bytes / rows;
        require(base && t.rank == 2 && row_bytes == k / (base == 8 ? 32 : 256) * block_bytes(base),
                "unexpected tiled layout in " + name);
        if (head) require(k == QX_Q5_HEAD_K && rows == QX_Q5_HEAD_ROWS, "unexpected head shape in " + name);
        // Whole 32-row panels and 1024-row head windows, at most about 16 MiB of values.
        const uint64_t step = std::max<uint64_t>(1, (16u << 20) / k / QX_Q5_HEAD_WINDOW) * QX_Q5_HEAD_WINDOW;
        for (uint64_t r = 0; r < rows; r += step) {
            const uint64_t n = std::min(step, rows - r);
            stored.resize(n * row_bytes);
            gguf.resize(stored.size());
            values.resize(n * k);
            require(!qx_weights_raw(w, &t, r * row_bytes, stored.data(), stored.size()), "cannot read " + name);
            if (head) {
                for (uint64_t at = 0; at < n; at += QX_Q5_HEAD_WINDOW) {
                    qx_q5_head_window win{QX_Q5_HEAD_V1, uint32_t(r + at), uint32_t(std::min<uint64_t>(QX_Q5_HEAD_WINDOW, n - at))};
                    size_t bytes = qx_q5_head_bytes(&win);
                    require(bytes && !qx_q5_head_decode(&win, stored.data() + at * row_bytes, bytes, gguf.data() + at * row_bytes, bytes),
                            "cannot decode the head windows of " + name);
                }
            } else {
                qx_k_tile_rows(base, unsigned(n), unsigned(k), stored.data(), gguf.data(), 0);
            }
            decoder(base)(gguf.data(), values.data(), values.size());
            out.put(values.data(), values.size());
        }
        return;
    }
    }
}
}

void qxe_export(const qx_pack *pack, const char *dir, uint64_t shard_bytes, const std::function<bool(const qx_tensor &)> &keep) {
    require(pack && dir && shard_bytes, "invalid export arguments");
    const qx_weights *w = qx_pack_weights(pack);
    // Plan every tensor and shard before any data is written, so an unknown kind stops the export first.
    std::vector<Item> items;
    for (size_t i = 0; i < qx_weights_count(w); ++i) {
        const qx_tensor *t = qx_weights_at(w, i);
        if (keep && !keep(*t)) continue;
        Item item{t, qxe_kind_of(pack, *t), {}};
        uint64_t count = 1;
        for (unsigned d = t->rank; d-- > 0;) item.shape.push_back(t->dims[d]), count *= t->dims[d];
        item.bytes = count * item.element();
        items.push_back(item);
    }
    std::vector<std::vector<Item *>> shards;
    uint64_t used = 0;
    for (auto &item : items) {
        if (shards.empty() || (used && used + item.bytes > shard_bytes)) shards.emplace_back(), used = 0;
        shards.back().push_back(&item);
        used += item.bytes;
    }
    require(!mkdir(dir, 0755), std::string("cannot create the output directory (it must not exist): ") + dir);
    const std::string root = dir;
    char count[16];
    snprintf(count, sizeof(count), "%05zu", shards.size());
    for (size_t s = 0; s < shards.size(); ++s) {
        // F32 data first, so each tensor starts at a multiple of its element size.
        auto &list = shards[s];
        std::stable_sort(list.begin(), list.end(), [](const Item *a, const Item *b) { return a->element() > b->element(); });
        char file[64];
        snprintf(file, sizeof(file), "model-%05zu-of-%s.safetensors", s + 1, count);
        std::string header = "{\"__metadata__\":{\"format\":\"pt\"}", path = root + "/" + file;
        uint64_t offset = 0;
        for (Item *item : list) {
            item->shard = unsigned(s);
            item->offset = offset;
            header += "," + json_name(item->t->name) + ":{\"dtype\":\"" + item->kind.dtype + "\",\"shape\":" + json_shape(item->shape) +
                      ",\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + item->bytes) + "]}";
            offset += item->bytes;
        }
        header += "}";
        header.append((8 - header.size() % 8) % 8, ' '); // The data starts 8-byte aligned.
        int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        require(fd >= 0, "cannot create " + path);
        std::unique_ptr<int, void (*)(int *)> closer(&fd, [](int *f) { close(*f); });
        uint64_t length = header.size();
        unsigned char prefix[8];
        for (int i = 0; i < 8; ++i) prefix[i] = uint8_t(length >> (8 * i));
        write_all(fd, prefix, 8, path);
        write_all(fd, header.data(), header.size(), path);
        for (Item *item : list) {
            Sink sink{fd, path, *item, {}, 0};
            emit(pack, sink);
            require(sink.written == item->bytes, std::string("export size mismatch in ") + item->t->name);
        }
        require(!fsync(fd), "cannot sync " + path);
        printf("wrote %s tensors=%zu bytes=%llu\n", file, list.size(), (unsigned long long)(8 + length + offset));
        fflush(stdout);
    }
    // The integrity record covers only the header and the table, so the manifest also names the whole file.
    const auto &h = pack->header;
    const std::string file_sha256 = qx_sha256::digest(h.file_bytes, [&](uint64_t pos, uint8_t *data, size_t n) {
        for (size_t done = 0; done < n;) {
            ssize_t got = pread(pack->fd, data + done, n - done, pos + done);
            if (got < 0 && errno == EINTR) continue;
            require(got > 0, "cannot read the pack for its SHA-256");
            done += got;
        }
    }, qx_sha256::available());
    // The manifest comes last: its presence marks a complete export.
    std::string m = "{\n  \"format\": \"qx-pack export 1\",\n  \"pack\": {\"version\": " + std::to_string(h.version) +
                    ", \"variant\": \"" + h.variant + "\", \"file_bytes\": " + std::to_string(h.file_bytes) +
                    ", \"sha256\": \"" + file_sha256 + "\", \"integrity_record\": \"" + picosha2::bytes_to_hex_string(h.record, h.record + 32) +
                    "\", \"integrity_scope\": \"SHA-256 of the pack header (record zeroed) and tensor table\"},\n"
                    "  \"gguf_metadata\": null,\n"
                    "  \"note\": \"The pack stores no GGUF metadata. Read general.architecture and the block count from the "
                    "source GGUF set. Names are the GGUF tensor names. Shapes are PyTorch order (GGUF dims reversed).\",\n"
                    "  \"tensors\": [\n";
    for (size_t i = 0; i < items.size(); ++i) {
        const Item &it = items[i];
        char file[64];
        snprintf(file, sizeof(file), "model-%05u-of-%s.safetensors", it.shard + 1, count);
        m += std::string("    {\"name\": ") + json_name(it.t->name) + ", \"gguf_name\": " + json_name(it.t->name) +
             ", \"shape\": " + json_shape(it.shape) + ", \"stored_kind\": \"" + it.kind.stored + "\", \"dtype\": \"" +
             it.kind.dtype + "\", \"file\": \"" + file + "\", \"layout\": \"" + it.kind.layout + "\"}" +
             (i + 1 < items.size() ? ",\n" : "\n");
    }
    m += "  ]\n}\n";
    const std::string path = root + "/manifest.json";
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    require(fd >= 0, "cannot create " + path);
    write_all(fd, m.data(), m.size(), path);
    require(!fsync(fd) && !close(fd), "cannot sync " + path);
}

int qxe_main(const char *path, const char *dir) {
    auto start = std::chrono::steady_clock::now();
    char error[256]{};
    qx_pack *raw = nullptr;
    if (qx_pack_open(path, &raw, error, sizeof(error))) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    std::unique_ptr<qx_pack, decltype(&qx_pack_close)> pack(raw, qx_pack_close);
    try {
        qxe_export(raw, dir);
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    printf("seconds=%.1f\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    return 0;
}
