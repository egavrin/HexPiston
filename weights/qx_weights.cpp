#include "qx_weights.h"
#include "sha256.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error The decoder requires a little-endian host.
#endif

static_assert(sizeof(off_t) >= 8 && sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "GGUF access requires 64-bit file offsets and IEEE binary32");

namespace {
#include "vendor/decode.inc"

struct Format {
    unsigned width, bytes;
    void (*decode)(const void *, float *, int64_t);
};

void decode_f32(const void *src, float *out, int64_t n) {
    memcpy(out, src, n * sizeof(float));
}

void decode_bf16(const void *src, float *out, int64_t n) {
    const auto *bits = static_cast<const uint8_t *>(src);
    for (int64_t i = 0; i < n; ++i) {
        uint16_t value;
        memcpy(&value, bits + i * 2, 2);
        out[i] = qz_float_of(uint32_t(value) << 16);
    }
}

// The reader serves Q4_0 and IQ4_NL blocks as Q8_0 blocks with the same scale and values.
void expand_q8_0(uint32_t type, const uint8_t *src, uint8_t *dst, size_t blocks) {
    for (size_t b = 0; b < blocks; ++b, src += 18, dst += sizeof(qz_blk_q8_0)) {
        memcpy(dst, src, 2);
        auto *q = reinterpret_cast<int8_t *>(dst + 2);
        for (int i = 0; i < 16; ++i) {
            int lo = src[2 + i] & 15, hi = src[2 + i] >> 4;
            q[i] = int8_t(type == 2 ? lo - 8 : qz_iq4_values[lo]);
            q[i + 16] = int8_t(type == 2 ? hi - 8 : qz_iq4_values[hi]);
        }
    }
}

bool served_as_q8_0(uint32_t type) { return type == 2 || type == 20; }

Format format(uint32_t type) {
    switch (type) {
    case 0:  return {1, 4, decode_f32};
    case 2:  return {32, 18, nullptr};
    case 8:  return {32, sizeof(qz_blk_q8_0), qz_decode_q8_0};
    case 10: return {256, sizeof(qz_blk_q2_k), qz_decode_q2_k};
    case 12: return {256, sizeof(qz_blk_q4_k), qz_decode_q4_k};
    case 13: return {256, sizeof(qz_blk_q5_k), qz_decode_q5_k};
    case 14: return {256, sizeof(qz_blk_q6_k), qz_decode_q6_k};
    case 16: return {256, sizeof(qz_blk_iq2_xxs), qz_decode_iq2_xxs};
    case 17: return {256, sizeof(qz_blk_iq2_xs), qz_decode_iq2_xs};
    case 18: return {256, sizeof(qz_blk_iq3_xxs), qz_decode_iq3_xxs};
    case 19: return {256, sizeof(qz_blk_iq1_s), qz_decode_iq1_s};
    case 20: return {32, sizeof(qz_blk_iq4_nl), qz_decode_iq4_nl};
    case 21: return {256, sizeof(qz_blk_iq3_s), qz_decode_iq3_s};
    case 22: return {256, sizeof(qz_blk_iq2_s), qz_decode_iq2_s};
    case 23: return {256, sizeof(qz_blk_iq4_xs), qz_decode_iq4_xs};
    case 29: return {256, sizeof(qz_blk_iq1_m), qz_decode_iq1_m};
    case 30: return {1, 2, decode_bf16};
    // Pack layouts (qx_pack.h, qx_k_panel.h) have the block sizes of their GGUF types and no row decoder.
    case 108: return {32, sizeof(qz_blk_q8_0), nullptr};
    case 110: return {256, sizeof(qz_blk_q2_k), nullptr};
    case 111: return {256, 110, nullptr};
    case 112: return {256, sizeof(qz_blk_q4_k), nullptr};
    case 113: return {256, sizeof(qz_blk_q5_k), nullptr};
    default: throw std::runtime_error("unsupported tensor type");
    }
}

struct Metadata {
    uint32_t type;
    uint64_t offset, bytes;
};

struct Pin {
    uint64_t bytes;
    const char *sha256;
};

constexpr Pin pins[] = {
    {10948256, "6461af7b5ba3b888925e85cfbd15834705e30e69234c528963170b1ee051efd1"},
    {23459811904, "71b83f6501e5356adffa7ae5c4dbb485018e2c47b9c1784b44d903cc31af174f"},
    {4393913760, "92caba995e51efe9f9ccca4752f14d4cf753d893e7ed57d5d171483f66a86f8f"},
    {1087188640, "a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57"}
};

constexpr uint64_t largest_pin() {
    uint64_t bytes = 0;
    for (const auto &pin : pins) bytes = std::max(bytes, pin.bytes);
    return bytes;
}

void require(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

bool within(uint64_t offset, uint64_t bytes, uint64_t limit) {
    return offset <= limit && bytes <= limit - offset;
}

uint64_t product(uint64_t a, uint64_t b) {
    require(!a || b <= UINT64_MAX / a, "GGUF size overflow");
    return a * b;
}

bool read_at(int fd, uint64_t offset, void *out, size_t bytes) {
    auto *dst = static_cast<uint8_t *>(out);
    while (bytes) {
        ssize_t got = pread(fd, dst, std::min<size_t>(bytes, 1024 * 1024), static_cast<off_t>(offset));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        offset += got;
        dst += got;
        bytes -= got;
    }
    return true;
}

class Header {
    int fd;
    const uint64_t limit;
    std::array<uint8_t, 32768> buf;
    uint64_t start = 0, end = 0, pos = 0;

    void copy(void *out, size_t bytes) {
        require(within(pos, bytes, limit), "truncated or oversized GGUF header");
        auto *dst = static_cast<uint8_t *>(out);
        while (bytes) {
            if (pos >= end) {
                start = pos;
                end = pos + std::min<uint64_t>(buf.size(), limit - pos);
                require(read_at(fd, start, buf.data(), end - start), "GGUF header read failed");
            }
            size_t n = std::min<uint64_t>(end - pos, bytes);
            memcpy(dst, buf.data() + (pos - start), n);
            dst += n;
            pos += n;
            bytes -= n;
        }
    }

public:
    Header(int descriptor, uint64_t size) : fd(descriptor), limit(std::min<uint64_t>(size, 32 << 20)) {}
    uint64_t position() const { return pos; }

    template<typename T> T scalar() {
        T result;
        copy(&result, sizeof(result));
        return result;
    }

    void skip(uint64_t n) {
        require(within(pos, n, limit), "GGUF metadata exceeds header bounds");
        pos += n;
    }

    std::string name() {
        uint64_t n = scalar<uint64_t>();
        require(n && n <= 1024, "invalid GGUF identifier length");
        std::string s(n, '\0');
        copy(s.data(), s.size());
        require(s.find('\0') == std::string::npos, "NUL in GGUF identifier");
        return s;
    }

    void value(uint32_t type) {
        uint64_t count = 1;
        if (type == 9) {
            type = scalar<uint32_t>();
            count = scalar<uint64_t>();
            require(count <= (1U << 20) && type != 9, "unsupported GGUF array");
        }
        if (type == 8) {
            for (uint64_t i = 0; i < count; ++i) skip(scalar<uint64_t>());
            return;
        }
        constexpr uint8_t widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        require(type < sizeof(widths) && widths[type], "unsupported GGUF metadata type");
        skip(count * widths[type]);
    }
};
}

struct qx_weights {
    int fd = -1;
    uint64_t size = 0;
    // A set handle owns its member files. Each tensor records its file and its type in that file.
    std::vector<std::unique_ptr<qx_weights>> members;
    struct Source { int fd; uint32_t type; };
    std::vector<Source> sources;
    std::atomic<bool> measure{false};
    mutable std::atomic<int> verified_role{-1};
    mutable std::atomic<uint64_t> io_bytes{0}, io_ns{0}, decode_ns{0};
    std::vector<qx_tensor> tensors;
    std::map<std::string, size_t, std::less<>> names;
    std::map<std::string, Metadata, std::less<>> metadata;
    // A table handle reads its PLE table through a second descriptor, so that random-access advice
    // leaves read-ahead on for the other tensors of the file.
    int ple_fd = -1;
    ~qx_weights() {
        if (fd >= 0) close(fd);
        if (ple_fd >= 0) close(ple_fd);
    }
};

namespace {
void scan(qx_weights &file) {
    Header header(file.fd, file.size);
    require(header.scalar<uint32_t>() == 0x46554747 && header.scalar<uint32_t>() == 3, "expected GGUFv3");
    uint64_t count = header.scalar<uint64_t>();
    uint64_t keys = header.scalar<uint64_t>();
    // The first shard of a split set holds metadata only.
    require(count <= 4096 && keys <= 4096, "invalid GGUF entry count");
    uint32_t alignment = 32;
    for (uint64_t i = 0; i < keys; ++i) {
        auto key = header.name();
        uint32_t type = header.scalar<uint32_t>();
        uint64_t offset = header.position();
        if (key == "general.alignment") {
            require(type == 4, "invalid general.alignment type");
            alignment = header.scalar<uint32_t>();
            require(alignment && alignment <= 65536 && !(alignment & (alignment - 1)), "invalid GGUF alignment");
        } else {
            header.value(type);
        }
        Metadata value{type, offset, header.position() - offset};
        require(file.metadata.emplace(std::move(key), value).second, "duplicate GGUF metadata key");
    }
    file.tensors.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        auto name = file.names.emplace(header.name(), i);
        require(name.second, "duplicate tensor name");
        qx_tensor t{};
        t.ordinal = i;
        t.name = name.first->first.c_str();
        t.rank = header.scalar<uint32_t>();
        require(t.rank >= 1 && t.rank <= 4, "unsupported tensor rank");
        std::fill_n(t.dims, 4, 1);
        for (size_t d = 0; d < t.rank; ++d) {
            t.dims[d] = header.scalar<uint64_t>();
            require(t.dims[d] != 0, "zero tensor dimension");
        }
        t.type = header.scalar<uint32_t>();
        Format f = format(t.type);
        require(t.dims[0] % f.width == 0, "unaligned quantized row");
        t.row_bytes = product(t.dims[0] / f.width, f.bytes);
        t.bytes = t.row_bytes;
        for (size_t d = 1; d < t.rank; ++d) t.bytes = product(t.bytes, t.dims[d]);
        t.offset = header.scalar<uint64_t>();
        require(t.offset % alignment == 0, "unaligned tensor offset");
        file.tensors.push_back(t);
        file.sources.push_back({file.fd, t.type});
    }
    uint64_t base = (header.position() + alignment - 1) & ~(uint64_t(alignment) - 1);
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(count);
    for (auto &t : file.tensors) {
        require(within(base, t.offset, file.size), "tensor offset outside file");
        t.offset += base;
        require(within(t.offset, t.bytes, file.size), "tensor extends beyond file");
        ranges.emplace_back(t.offset, t.offset + t.bytes);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        require(ranges[i - 1].second <= ranges[i].first, "overlapping tensors");
    for (auto &t : file.tensors) {
        if (!served_as_q8_0(t.type)) continue;
        t.row_bytes = t.row_bytes / 18 * sizeof(qz_blk_q8_0);
        t.bytes = t.bytes / 18 * sizeof(qz_blk_q8_0);
        t.type = 8;
    }
}

const qx_weights::Source &source(const qx_weights *file, const qx_tensor *t) { return file->sources[t->ordinal]; }

// Read bytes at a tensor-relative offset of the served form. Expanded tensors need whole blocks.
bool read_tensor(const qx_weights *file, const qx_tensor *t, uint64_t pos, void *out, size_t bytes) {
    const auto &src = source(file, t);
    if (!served_as_q8_0(src.type)) return read_at(src.fd, t->offset + pos, out, bytes);
    constexpr size_t q8 = sizeof(qz_blk_q8_0);
    if (pos % q8 || bytes % q8) return false;
    uint8_t packed[18 * 256];
    auto *dst = static_cast<uint8_t *>(out);
    for (size_t done = 0; done < bytes / q8;) {
        size_t n = std::min<size_t>(bytes / q8 - done, 256);
        if (!read_at(src.fd, t->offset + (pos / q8 + done) * 18, packed, n * 18)) return false;
        expand_q8_0(src.type, packed, dst + done * q8, n);
        done += n;
    }
    return true;
}

uint64_t file_size(int fd) {
    struct stat s{};
    require(fstat(fd, &s) == 0 && S_ISREG(s.st_mode) && s.st_size >= 0, "cannot stat GGUF file");
    return s.st_size;
}

int failure(char *error, size_t capacity, const char *message) {
    if (error && capacity) snprintf(error, capacity, "%s", message);
    return -1;
}

bool owns(const qx_weights *file, const qx_tensor *tensor) {
    return tensor && qx_weights_at(file, tensor->ordinal) == tensor;
}

constexpr size_t ple_row_bytes = 136;

bool is_ple_table(const qx_tensor &tensor) {
    return tensor.rank == 2 && tensor.type == 8 && tensor.dims[0] == 128 &&
           tensor.row_bytes == ple_row_bytes;
}

// Keep scratch space bounded when a caller requests an entire expert or vocabulary projection.
template<typename T>
int decode(const qx_weights *file, const qx_tensor *t, uint64_t expert,
           uint64_t first, uint64_t rows, T *out, size_t capacity) {
    if (!owns(file, t) || expert >= t->dims[2] * t->dims[3] ||
        !within(first, rows, t->dims[1]) || rows > capacity / t->dims[0] || (!out && rows)) return -1;
    if (!rows) return 0;
    try {
        uint64_t pos = t->offset + (expert * t->dims[1] + first) * t->row_bytes;
        Format f = format(t->type);
        if (!f.decode) return -1;
        uint64_t blocks = rows * t->dims[0] / f.width;
        const size_t batch = std::min<uint64_t>(blocks, 65536 / f.width);
        thread_local std::vector<uint8_t> encoded;
        encoded.resize(batch * f.bytes);
        thread_local std::vector<float> scratch;
        if constexpr (std::is_same_v<T, uint16_t>) scratch.resize(batch * f.width);
        using Clock = std::chrono::steady_clock;
        const bool measure = file->measure.load(std::memory_order_relaxed);
        while (blocks) {
            size_t n = std::min<uint64_t>(blocks, batch);
            size_t bytes = n * f.bytes, values = n * f.width;
            Clock::time_point start, read_done;
            if (measure) start = Clock::now();
            if (!read_tensor(file, t, pos - t->offset, encoded.data(), bytes)) return -1;
            if (measure) read_done = Clock::now();
            if constexpr (std::is_same_v<T, float>) {
                f.decode(encoded.data(), out, values);
            } else {
                f.decode(encoded.data(), scratch.data(), values);
                std::transform(scratch.begin(), scratch.begin() + values, out, qz_f2h);
            }
            if (measure) {
                using std::chrono::nanoseconds;
                using std::chrono::duration_cast;
                const auto done = Clock::now();
                file->io_bytes.fetch_add(bytes, std::memory_order_relaxed);
                file->io_ns.fetch_add(duration_cast<nanoseconds>(read_done - start).count(), std::memory_order_relaxed);
                file->decode_ns.fetch_add(duration_cast<nanoseconds>(done - read_done).count(), std::memory_order_relaxed);
            }
            blocks -= n;
            pos += bytes;
            out += values;
        }
        return 0;
    } catch (const std::exception &) {
        return -1;
    }
}
}

int qx_weights_open(const char *path, qx_weights **out, char *error, size_t capacity) {
    if (!out) return failure(error, capacity, "missing output handle");
    *out = nullptr;
    try {
        require(path, "missing GGUF path");
        auto file = std::make_unique<qx_weights>();
        file->fd = open(path, O_RDONLY | O_CLOEXEC);
        require(file->fd >= 0, "cannot open GGUF file");
        file->size = file_size(file->fd);
        require(file->size <= largest_pin(), "GGUF file exceeds pinned size limit");
        scan(*file);
        *out = file.release();
        return 0;
    } catch (const std::exception &e) {
        return failure(error, capacity, e.what());
    }
}

int qx_weights_open_table(const char *path, const qx_tensor *table, size_t count, qx_weights **out,
                          char *error, size_t capacity) {
    if (!out) return failure(error, capacity, "missing output handle");
    *out = nullptr;
    try {
        require(path && table && count && count <= 4096, "invalid tensor table");
        auto file = std::make_unique<qx_weights>();
        file->fd = open(path, O_RDONLY | O_CLOEXEC);
        require(file->fd >= 0, "cannot open tensor file");
        file->size = file_size(file->fd);
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        file->tensors.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            qx_tensor t = table[i];
            require(t.name && *t.name && strlen(t.name) < 64, "invalid tensor name");
            auto name = file->names.emplace(t.name, i);
            require(name.second, "duplicate tensor name");
            t.name = name.first->first.c_str();
            t.ordinal = i;
            require(t.rank >= 1 && t.rank <= 4, "unsupported tensor rank");
            for (size_t d = 0; d < 4; ++d) require(t.dims[d] && (d < t.rank || t.dims[d] == 1), "invalid tensor shape");
            Format f = format(t.type);
            require(t.dims[0] % f.width == 0, "unaligned quantized row");
            t.row_bytes = product(t.dims[0] / f.width, f.bytes);
            uint64_t bytes = product(product(product(t.row_bytes, t.dims[1]), t.dims[2]), t.dims[3]);
            // A tensor without bytes has no readable data. Its reads fail.
            require(!t.bytes || (t.bytes == bytes && within(t.offset, t.bytes, file->size)), "tensor extent outside file");
            if (t.bytes) ranges.emplace_back(t.offset, t.offset + t.bytes);
            const uint32_t stored = t.type;
            if (served_as_q8_0(t.type)) {
                t.row_bytes = t.row_bytes / 18 * sizeof(qz_blk_q8_0);
                t.type = 8;
            }
            t.bytes = t.bytes ? product(product(product(t.row_bytes, t.dims[1]), t.dims[2]), t.dims[3]) : 0;
            int fd = t.bytes ? file->fd : -1;
            if (fd >= 0 && is_ple_table(t)) {
                if (file->ple_fd < 0) file->ple_fd = open(path, O_RDONLY | O_CLOEXEC);
                require(file->ple_fd >= 0, "cannot open tensor file");
                fd = file->ple_fd;
            }
            file->sources.push_back({fd, stored});
            file->tensors.push_back(t);
        }
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i) require(ranges[i - 1].second <= ranges[i].first, "overlapping tensors");
        *out = file.release();
        return 0;
    } catch (const std::exception &e) {
        return failure(error, capacity, e.what());
    }
}

int qx_weights_stored(const qx_weights *file, const qx_tensor *t, uint64_t offset, void *out, size_t bytes,
                      uint32_t *type, uint64_t *total) {
    if (!owns(file, t)) return -1;
    const auto &src = source(file, t);
    uint64_t size = served_as_q8_0(src.type) ? t->bytes / sizeof(qz_blk_q8_0) * 18 : t->bytes;
    if (type) *type = src.type;
    if (total) *total = size;
    if ((!out && bytes) || !within(offset, bytes, size)) return -1;
    return read_at(src.fd, t->offset + offset, out, bytes) ? 0 : -1;
}

int qx_weights_verify(const qx_weights *file, qx_weight_role role, char *error, size_t capacity) {
    try {
        require(file && role >= QX_SHARD_1 && role <= QX_MODEL, "invalid model role or handle");
        if (role == QX_MODEL) {
            require(!file->members.empty() && file->members.size() <= QX_MTP + 1, "pinned model set required");
            for (size_t i = 0; i < file->members.size(); ++i)
                if (qx_weights_verify(file->members[i].get(), qx_weight_role(i), error, capacity)) return -1;
            return 0;
        }
        require(file->members.empty(), "a set handle has no single pin");
        const auto &pin = pins[role];
        require(file->size == pin.bytes && file_size(file->fd) == pin.bytes, "pinned size mismatch");
        if (file->verified_role.load() == role) return 0;
        auto digest = qx_sha256::digest(pin.bytes, [&](uint64_t pos, uint8_t *out, size_t n) {
            require(read_at(file->fd, pos, out, n), "model hash read failed");
        }, qx_sha256::available());
        require(digest == pin.sha256, "pinned SHA-256 mismatch");
        file->verified_role.store(role);
        return 0;
    } catch (const std::exception &e) {
        return failure(error, capacity, e.what());
    }
}

void qx_weights_advise_ple_random(const qx_weights *file) {
#ifdef POSIX_FADV_RANDOM
    for (size_t i = 0; i < qx_weights_count(file); ++i)
        if (is_ple_table(file->tensors[i])) (void)posix_fadvise(file->sources[i].fd, 0, 0, POSIX_FADV_RANDOM);
#else
    (void)file;
#endif
}

void qx_weights_close(qx_weights *file) { delete file; }
void qx_weights_enable_stats(qx_weights *file, int enabled) {
    if (file) file->measure.store(enabled != 0, std::memory_order_relaxed);
}

void qx_weights_stats(const qx_weights *file, qx_weight_stats *stats) {
    if (!stats) return;
    *stats = {};
    if (!file) return;
    stats->io_bytes = file->io_bytes.load(std::memory_order_relaxed);
    stats->io_us = file->io_ns.load(std::memory_order_relaxed) / 1000;
    stats->decode_us = file->decode_ns.load(std::memory_order_relaxed) / 1000;
}

size_t qx_weights_count(const qx_weights *file) { return file ? file->tensors.size() : 0; }

const qx_tensor *qx_weights_at(const qx_weights *file, size_t i) {
    return i < qx_weights_count(file) ? &file->tensors[i] : nullptr;
}

const qx_tensor *qx_weights_find(const qx_weights *file, const char *name) {
    if (!file || !name) return nullptr;
    auto it = file->names.find(name);
    return it == file->names.end() ? nullptr : &file->tensors[it->second];
}

static uint64_t split_value(const qx_weights &file, const char *key, uint32_t type, size_t bytes) {
    auto it = file.metadata.find(key);
    require(it != file.metadata.end() && it->second.type == type && it->second.bytes == bytes,
            "missing or invalid GGUF split metadata");
    uint64_t value = 0;
    require(read_at(file.fd, it->second.offset, &value, bytes), "GGUF split metadata read failed");
    return value;
}

int qx_weights_open_split(const char *const paths[], size_t count, qx_weights *out[], char *error, size_t capacity) {
    if (!paths || !out || !count) return failure(error, capacity, "invalid GGUF split set");
    std::fill_n(out, count, nullptr);
    try {
        uint64_t tensors = 0, expected = 0;
        for (size_t i = 0; i < count; ++i) {
            if (qx_weights_open(paths[i], &out[i], error, capacity)) throw std::runtime_error(error ? error : "");
            const qx_weights &file = *out[i];
            require(split_value(file, "split.no", 2, 2) == i && split_value(file, "split.count", 2, 2) == count,
                    "GGUF split number or count mismatch");
            uint64_t total = split_value(file, "split.tensors.count", 5, 4);
            require(!i || total == expected, "GGUF split tensor count mismatch");
            expected = total;
            for (const auto &t : file.tensors)
                require(!qx_weights_find_split(out, i, t.name, nullptr), "duplicate tensor across GGUF shards");
            tensors += file.tensors.size();
        }
        require(tensors == expected, "GGUF split tensor count mismatch");
        return 0;
    } catch (const std::exception &e) {
        for (size_t i = 0; i < count; ++i) qx_weights_close(out[i]), out[i] = nullptr;
        return failure(error, capacity, e.what());
    }
}

int qx_weights_open_set(const char *const paths[], size_t count, qx_weights **out, char *error, size_t capacity) {
    if (!out) return failure(error, capacity, "missing output handle");
    *out = nullptr;
    if (!paths || !count) return failure(error, capacity, "invalid GGUF file set");
    try {
        auto set = std::make_unique<qx_weights>();
        {
            qx_weights *first = nullptr;
            if (qx_weights_open(paths[0], &first, error, capacity)) return -1;
            set->members.emplace_back(first);
        }
        uint64_t split = split_value(*set->members[0], "split.count", 2, 2);
        require(split && split <= count, "GGUF split set incomplete");
        set->members.clear();
        std::vector<qx_weights *> shards(split);
        if (qx_weights_open_split(paths, split, shards.data(), error, capacity)) return -1;
        for (auto *shard : shards) set->members.emplace_back(shard);
        for (size_t i = split; i < count; ++i) {
            qx_weights *extra = nullptr;
            if (qx_weights_open(paths[i], &extra, error, capacity)) return -1;
            set->members.emplace_back(extra);
        }
        for (const auto &member : set->members)
            for (const auto &t : member->tensors) {
                if (set->names.count(t.name)) continue;
                set->names.emplace(t.name, set->tensors.size());
                qx_tensor merged = t;
                merged.ordinal = set->tensors.size();
                set->tensors.push_back(merged);
                set->sources.push_back(member->sources[t.ordinal]);
            }
        *out = set.release();
        return 0;
    } catch (const std::exception &e) {
        return failure(error, capacity, e.what());
    }
}

const qx_tensor *qx_weights_find_split(const qx_weights *const shards[], size_t count, const char *name,
                                       const qx_weights **owner) {
    for (size_t i = 0; shards && i < count; ++i)
        if (const qx_tensor *t = qx_weights_find(shards[i], name)) {
            if (owner) *owner = shards[i];
            return t;
        }
    return nullptr;
}

int qx_weights_raw(const qx_weights *file, const qx_tensor *t, uint64_t offset, void *out, size_t bytes) {
    if (!owns(file, t) || (!out && bytes) || !within(offset, bytes, t->bytes)) return -1;
    return read_tensor(file, t, offset, out, bytes) ? 0 : -1;
}

template<size_t limit, bool merge_page_gaps>
static int ple_rows(const qx_weights *file, const qx_tensor *t, const uint32_t *rows,
                    size_t count, void *out, size_t capacity, qx_row_io *io) {
    constexpr size_t page = 4096;
    if (io) *io = {};
    if (!owns(file, t) || !is_ple_table(*t) || count > limit || capacity < count * ple_row_bytes ||
        (count && (!rows || !out))) return -1;
    const auto &src = source(file, t);
    const bool expand = served_as_q8_0(src.type);
    const size_t stride = expand ? 72 : ple_row_bytes;
    auto row_out = [&](size_t slot, const uint8_t *row) {
        uint8_t *dst = static_cast<uint8_t *>(out) + slot * ple_row_bytes;
        if (expand) expand_q8_0(src.type, row, dst, 4);
        else memcpy(dst, row, stride);
    };

    struct Request { uint64_t offset; size_t slot; };
    std::array<Request, limit> requests;
    for (size_t i = 0; i < count; ++i) {
        if (rows[i] >= t->dims[1]) return -1;
        requests[i] = {t->offset + uint64_t(rows[i]) * stride, i};
    }
    std::sort(requests.begin(), requests.begin() + count,
              [](const Request &a, const Request &b) { return a.offset < b.offset; });
    uint8_t scratch[page + 2 * ple_row_bytes];
    qx_row_io totals{};
    for (size_t first = 0; first < count;) {
        uint64_t start = requests[first].offset, end = start + stride;
        size_t next = first + 1;
        while (next < count) {
            uint64_t pos = requests[next].offset;
            if (pos > end && (!merge_page_gaps || pos / page != (end - 1) / page)) break;
            if (pos + stride - start > sizeof(scratch)) break;
            end = pos + stride;
            ++next;
        }
        size_t bytes = end - start;
        if (!read_at(src.fd, start, scratch, bytes)) return -1;
        for (size_t i = first; i < next; ++i) row_out(requests[i].slot, scratch + (requests[i].offset - start));
        ++totals.ranges;
        totals.bytes += bytes;
        first = next;
    }
    if (io) *io = totals;
    return 0;
}

int qx_weights_ple_rows(const qx_weights *file, const qx_tensor *t, const uint32_t *rows,
                        size_t count, void *out, size_t capacity, qx_row_io *io) {
    return ple_rows<16, true>(file, t, rows, count, out, capacity, io);
}

int qx_weights_ple_panel(const qx_weights *file, const qx_tensor *t, const uint32_t *rows,
                         size_t count, void *out, size_t capacity, qx_row_io *io) {
    return ple_rows<512, false>(file, t, rows, count, out, capacity, io);
}

int qx_weights_meta(const qx_weights *file, const char *key, uint32_t *type, uint64_t *bytes) {
    if (!file || !key || !type || !bytes) return -1;
    auto it = file->metadata.find(key);
    if (it == file->metadata.end()) return -1;
    *type = it->second.type;
    *bytes = it->second.bytes;
    return 0;
}

int qx_weights_meta_read(const qx_weights *file, const char *key, uint64_t offset, void *out, size_t bytes) {
    if (!file || !key || (!out && bytes)) return -1;
    auto it = file->metadata.find(key);
    if (it == file->metadata.end() || !within(offset, bytes, it->second.bytes)) return -1;
    return read_at(file->fd, it->second.offset + offset, out, bytes) ? 0 : -1;
}

int qx_weights_f32(const qx_weights *file, const qx_tensor *t, uint64_t expert, uint64_t first,
                   uint64_t rows, float *out, size_t capacity) {
    return decode(file, t, expert, first, rows, out, capacity);
}

int qx_weights_f16(const qx_weights *file, const qx_tensor *t, uint64_t expert, uint64_t first,
                   uint64_t rows, uint16_t *out, size_t capacity) {
    return decode(file, t, expert, first, rows, out, capacity);
}
