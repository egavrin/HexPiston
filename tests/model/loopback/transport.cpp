// Integration test only. Connect the production CLI, tokenizer, pack and both graph
// halves, replacing FastRPC and hardware matrix operations with local FP32 reference dots.
// Values use the scalar decode quantizer. Timings have no relationship to a phone.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#ifdef __AVX512F__
#include <immintrin.h>
#endif
#include <map>
#include <memory>
#include <mutex>
#include <vector>
#include <sys/mman.h>
#include "bank_dsp.h"
#include "qx_dsp.h"
#include "graph_wire.h"
#include "qx_k_panel.h"
#include "int_row.h"
#include "activation.h"

namespace ref {
#include "vendor/decode.inc"
}
struct qx_hmx {
    void *graph = nullptr;
    qx_hmx_stats stats{};
};
struct qx_hmx_bank {
    uint8_t *p;
    size_t cap, used;
    uint64_t generation = 0;
    int fd = 0;
    unsigned held = 0;
    bool writing = false;
};
namespace {
struct Extent {
    uint8_t *p;
    size_t size;
};
std::mutex gate;
std::map<int, qx_hmx_bank *> banks;
std::map<int, Extent> extents;
int nextfd = 1;
unsigned head_calls, head_windows;
struct {
    unsigned projections[5], pairs;
    uint64_t bytes, paired_bytes;
} prefill;
struct Matrix {
    unsigned n, k, type, version;
    uint64_t generation;
    std::unique_ptr<float[]> decoded;
};
// Decode read-only, leased, fixed projections once. Validate identity,
// publication generation and layout on every reuse. Never retain routed
// records because the host can recycle extended slots between commands.
std::map<const void *, Matrix> cache;
size_t cached = 0;
uint64_t held_id(const void *ptr, size_t length) {
    uintptr_t p = (uintptr_t)ptr;
    std::lock_guard<std::mutex> lock(gate);
    for (auto &it : banks) {
        auto b = it.second;
        if (b->held && p >= (uintptr_t)b->p && length <= b->used && p - (uintptr_t)b->p <= b->used - length)
            return (uint64_t(b->fd) << 32) + b->generation;
    }
    return 0;
}
void *allocate(size_t len) {
    void *p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(p != MAP_FAILED);
    return p;
}
} // namespace
int qx_hmx_open(qx_hmx **s) {
    head_calls = head_windows = 0;
    prefill = {};
    std::fputs("Linux CPU loopback. No FastRPC, HVX or HMX. Do not use timings for throughput.\n", stderr);
    *s = new qx_hmx;
    return 0;
}
int qx_hmx_reset(qx_hmx *s) {
    int rc = qx_dsp_graph_close(s->graph);
    if (!rc) {
        s->graph = nullptr;
        s->stats = {};
        cache.clear();
        cached = 0;
    }
    return rc;
}
int qx_hmx_stop(qx_hmx *s) {
    return qx_hmx_reset(s);
}
int qx_hmx_close(qx_hmx **s) {
    if (!*s) return 0;
    int rc = qx_hmx_reset(*s);
    if (rc) return rc;
    assert(banks.empty() && extents.empty());
    std::fprintf(stderr, "loopback_q5 windows=%u dispatches=%u\n", head_windows, head_calls);
    std::fprintf(stderr, "loopback_dense widths64_128_192_256=%u,%u,%u,%u bytes=%llu paired_calls=%u paired_bytes=%llu\n",
                 prefill.projections[1], prefill.projections[2], prefill.projections[3], prefill.projections[4],
                 (unsigned long long)prefill.bytes, prefill.pairs, (unsigned long long)prefill.paired_bytes);
    delete *s;
    *s = nullptr;
    return 0;
}
int qx_hmx_get_stats(qx_hmx *s, qx_hmx_stats *p) {
    *p = s->stats;
    return 0;
}
int qx_hmx_dsp_counters(qx_hmx *, qx_dsp_counters *c) {
    *c = {};
    return 0;
}
int qx_hmx_command(qx_hmx *s, uint32_t op, const void *in, size_t ni, void *out, size_t no) {
    assert(ni <= QX_HMX_SLOT_BYTES && no <= QX_HMX_SLOT_BYTES);
    ++s->stats.commands;
    s->stats.input_bytes += ni;
    s->stats.output_bytes += no;
    int rc = qx_dsp_graph_command(nullptr, &s->graph, op, in, ni, out, no);
    // The target-only calibration run observes DSP demand before the host
    // supplies hits or misses. Verify replies may omit a suffix of hits.
    static FILE *routes = []() -> FILE * {
        const char *path = std::getenv("QX_LOOPBACK_ROUTES");
        if (!path) return nullptr;
        FILE *f = std::fopen(path, "wx");
        assert(f);
        return f;
    }();
    bool prefill = op == QG_SLAB_START || op == QG_SLAB_RESUME;
    if (routes && !rc && (prefill || op == QG_DECODE_START || op == QG_DECODE_RESUME)) {
        assert(ni >= sizeof(qg_request) && no >= sizeof(qg_reply));
        qg_reply reply;
        std::memcpy(&reply, out, sizeof(reply));
        if (reply.kind == QG_NEED_EXPERTS) {
            assert(reply.count && reply.count <= QG_TOP);
            unsigned layer = (reply.value[0] - QG_DENSE_KEYS) / 257;
            assert(layer < 40);
            std::fprintf(routes, "%c %u %u", prefill ? 'P' : 'D', static_cast<const qg_request *>(in)->start, layer);
            for (unsigned i = 0; i < reply.count; ++i) {
                unsigned id = reply.value[i] - qg_expert_key(layer, 0);
                assert(id < QG_EXPERTS);
                std::fprintf(routes, " %u", id);
            }
            if (std::fputc('\n', routes) == EOF) std::abort();
        }
    }
    if (rc) std::fprintf(stderr, "loopback command %u (%zu,%zu) failed %d\n", op, ni, no, rc);
    return rc;
}
int qx_hmx_bank_open(qx_hmx *, uint32_t cap, qx_hmx_bank **slot) {
    assert(cap && cap <= QX_HMX_BANK_MAX_PAYLOAD && !*slot);
    auto b = new qx_hmx_bank{static_cast<uint8_t *>(allocate(cap)), cap, 0};
    std::lock_guard<std::mutex> lock(gate);
    b->fd = nextfd++;
    banks.emplace(b->fd, b);
    *slot = b;
    return 0;
}
int qx_hmx_bank_begin(qx_hmx_bank *b, void **out) {
    std::lock_guard<std::mutex> lock(gate);
    assert(!b->held && !b->writing);
    b->writing = true;
    b->used = 0;
    ++b->generation;
    *out = b->p;
    return 0;
}
int qx_hmx_bank_publish(qx_hmx_bank *b, uint32_t used) {
    std::lock_guard<std::mutex> lock(gate);
    assert(b->writing && used <= b->cap);
    b->used = used;
    b->writing = false;
    return 0;
}
int qx_hmx_bank_cancel(qx_hmx_bank *b) {
    return qx_hmx_bank_publish(b, 0);
}
int qx_hmx_bank_slice(const qx_hmx_bank *b, uint32_t off, uint32_t n, qx_bank_span *p) {
    std::lock_guard<std::mutex> lock(gate);
    assert(n && !b->writing && off + n <= b->used);
    *p = {uint64_t(b->fd), b->generation, b->fd, off, n, 0};
    return 0;
}
int qx_hmx_bank_close(qx_hmx_bank **bp) {
    std::lock_guard<std::mutex> lock(gate);
    if (!*bp) return 0;
    auto b = *bp;
    assert(!b->held);
    banks.erase(b->fd);
    munmap(b->p, b->cap);
    delete b;
    *bp = nullptr;
    return 0;
}
int qx_bank_acquire(const qx_bank_span *s, qx_bank_lease *l) {
    std::lock_guard<std::mutex> lock(gate);
    auto b = banks.at(s->fd);
    assert(!b->writing && !l->held && s->generation == b->generation && s->offset + s->length <= b->used);
    ++b->held;
    *l = {b->p + s->offset, b->fd, 1};
    return 0;
}
int qx_bank_release(qx_bank_lease *l) {
    std::lock_guard<std::mutex> lock(gate);
    if (l->held) {
        auto b = banks.at(l->fd);
        assert(b->held);
        --b->held;
        *l = {};
    }
    return 0;
}
int qx_hmx_extended_alloc(qx_hmx *, uint32_t bytes, void **base, int32_t *fd) {
    std::lock_guard<std::mutex> lock(gate);
    *fd = nextfd++;
    *base = allocate(bytes);
    extents.emplace(*fd, Extent{(uint8_t *)*base, bytes});
    return 0;
}
int qx_hmx_extended_free(void *p, int32_t fd, uint32_t bytes) {
    std::lock_guard<std::mutex> lock(gate);
    auto x = extents.at(fd);
    assert(x.p == p && x.size == bytes);
    extents.erase(fd);
    return munmap(p, bytes);
}
size_t qx_dsp_expert_heap_bytes(const qx_dsp_context *) {
    return 0;
}
unsigned qx_dsp_workspace_bytes(const qx_dsp_context *) {
    return 0;
}
int qx_dsp_dense64_workspace(qx_dsp_context *, unsigned, int *enabled) {
    *enabled = 1;
    return 0;
}
int qx_dsp_prepare_dense_panel(qx_dsp_context *, unsigned m, unsigned k, const uint16_t *a,
                               qx_activation_panel *p) {
    *p = {a, m, k, 0};
    return 0;
}
unsigned qx_dsp_row_bytes(unsigned t, unsigned k) {
    if (qx_k_tile_base(t)) t = qx_k_tile_base(t);
    if (t == 0) return 4 * k;
    if (t == 30) return 2 * k;
    if (t == 8 && k % 32 == 0) return 34 * (k / 32);
    if (k % 256) return 0;
    switch (t) {
    case 10:
    case 11:
    case 12:
        return qx_k_block_bytes(t) * (k / 256);
    case 13:
        return 176 * (k / 256);
    case 14:
        return 210 * (k / 256);
    case 23:
        return 136 * (k / 256);
    default:
        return 0;
    }
}
int qx_dsp_decode_f32(unsigned t, const void *src, unsigned count, float *out) {
    using namespace ref;
    switch (t) {
    case 0:
        memcpy(out, src, count * 4);
        break;
    case 30:
        for (size_t i = 0; i < count; ++i) {
            uint16_t h;
            memcpy(&h, (const char *)src + 2 * i, 2);
            out[i] = qz_float_of(uint32_t(h) << 16);
        }
        break;
    case 8:
        qz_decode_q8_0(src, out, count);
        break;
    case 10:
        qz_decode_q2_k(src, out, count);
        break;
    case 11:
        qx_q3_k_decode(src, out, count);
        break;
    case 12:
        qz_decode_q4_k(src, out, count);
        break;
    case 13:
        qz_decode_q5_k(src, out, count);
        break;
    case 14:
        qz_decode_q6_k(src, out, count);
        break;
    case 23:
        qz_decode_iq4_xs(src, out, count);
        break;
    default:
        std::fprintf(stderr, "Unsupported type %u\n", t);
        std::abort();
    }
    return 0;
}
namespace {
float dot(const float *a, const float *b, unsigned n) {
#ifdef __AVX512F__
    __m512 sum = _mm512_setzero_ps();
    for (unsigned k = 0; k < n; k += 16)
        sum = _mm512_add_ps(sum, _mm512_mul_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k)));
    return _mm512_reduce_add_ps(sum);
#else
    // Use the same partial sums and reduction order on hosts without AVX512.
    float sum[16] = {};
    for (unsigned k = 0; k < n; k += 16)
        for (unsigned i = 0; i < 16; ++i)
            sum[i] += a[k + i] * b[k + i];
    for (unsigned width = 8; width; width /= 2)
        for (unsigned i = 0; i < width; ++i)
            sum[i] += sum[i + width];
    return sum[0];
#endif
}
int gemm(unsigned t, unsigned v, unsigned m, unsigned n, unsigned k, const uint16_t *input, const void *encoded,
         float *out, const qx_q5_head_window *head = nullptr, bool persistent = true) {
    const unsigned stride = qx_dsp_row_bytes(t, k), base = qx_k_tile_base(t);
    if (!stride || !m || !n || k % 32) {
        std::fprintf(stderr, "invalid mat %u/%u %ux%ux%u\n", t, v, m, n, k);
        std::abort();
    }
    auto raw = (const uint8_t *)encoded;
    std::vector<float> act(m * k);
    qx_int_row row;
    for (unsigned r = 0; r < m; ++r) {
        const uint16_t *a = input + r * k;
        if (t != 0 && t != 30 && m <= QX_INT_MAX_ROWS && !qx_int_quantize_scalar(a, k, &row)) {
            for (unsigned j = 0; j < k; ++j)
                act[r * k + j] = row.scale[j / 256] * float(qx_int_unit(&row, j / 32) * ((const int8_t *)row.q)[j]);
        } else
            for (unsigned j = 0; j < k; ++j)
                act[r * k + j] = ref::qz_h2f(a[j]);
    }
    uint64_t id = persistent ? held_id(raw, size_t(n) * stride) : 0;
    float *fixed = nullptr;
    bool hit = false;
    if (id) {
        auto &entry = cache[raw];
        if (entry.decoded && entry.generation == id && entry.n == n && entry.k == k && entry.type == t &&
            entry.version == v) {
            hit = true;
            fixed = entry.decoded.get();
        } else if (cached + 4ull * n * k < 8ull * 1024 * 1024 * 1024) {
            if (entry.decoded) cached -= 4ull * entry.n * entry.k;
            entry = {n, k, t, v, id, std::unique_ptr<float[]>(new float[size_t(n) * k])};
            fixed = entry.decoded.get();
            cached += 4ull * n * k;
        }
    }
    std::unique_ptr<uint8_t[]> decoded_head;
    if (!hit && head) {
        decoded_head.reset(new uint8_t[n * stride]);
        if (qx_q5_head_decode(head, raw, n * stride, decoded_head.get(), n * stride)) return -1;
        raw = decoded_head.get();
    }
#pragma omp parallel for schedule(static) if (n * k >= 262144)
    for (unsigned j = 0; j < n; j += 32) {
        thread_local std::vector<float> tmp;
        thread_local std::vector<uint8_t> bytes;
        unsigned nr = std::min(32u, n - j);
        if (!fixed && tmp.size() < size_t(nr) * k) tmp.resize(nr * k);
        float *w = fixed ? fixed + size_t(j) * k : tmp.data();
        if (!hit) {
            const uint8_t *p = raw + size_t(j) * stride;
            if (v || base) {
                if (bytes.size() < size_t(nr) * stride) bytes.resize(nr * stride);
                if (v)
                    qx_dense_reorder_panel(t, nr, k, p, bytes.data(), 1);
                else
                    qx_k_tile_rows(base, nr, k, const_cast<uint8_t *>(p), bytes.data(), 0);
                p = bytes.data();
            }
            qx_dsp_decode_f32(base ? base : t, p, nr * k, w);
        }
        for (unsigned o = 0; o < nr; ++o)
            for (unsigned r = 0; r < m; ++r)
                out[r * n + j + o] = dot(w + o * k, act.data() + r * k, k);
    }
    return 0;
}
} // namespace
int qx_dsp_tiled_prefill(qx_dsp_context *, unsigned type, unsigned m, unsigned n, unsigned k,
                         const uint16_t *input, const uint8_t *raw, float *out) {
    assert(m >= 64 && m <= 256 && m % 64 == 0);
    unsigned bytes = n * qx_dsp_row_bytes(type, k);
    ++prefill.projections[m / 64];
    prefill.bytes += bytes;
    prefill.pairs += m / 64;
    prefill.paired_bytes += uint64_t(m / 64) * bytes;
    // Dense Q8 has a partial final panel for the 260-row injection.
    int rc = type == QX_TYPE_Q8_0_TILED ? gemm(8, QX_DENSE_V1, m, n, k, input, raw, out)
                                        : gemm(type, 0, m, n, k, input, raw, out);
    return rc ? rc : 1;
}
int qx_dsp_compact_matmul(qx_dsp_context *, unsigned t, unsigned m, unsigned n, unsigned k, const uint16_t *in,
                          const void *src, float *out) {
    return gemm(t, 0, m, n, k, in, src, out);
}
int qx_dsp_dense_matmul(qx_dsp_context *, unsigned v, unsigned t, unsigned m, unsigned n, unsigned k,
                        const uint16_t *in, const void *src, size_t bytes, float *out) {
    assert(bytes && bytes == qx_dense_bytes(v, t, n, k));
    return gemm(t, v, m, n, k, in, src, out);
}
int qx_dsp_dense_matmul64(qx_dsp_context *c, unsigned v, unsigned t, unsigned m, unsigned n, unsigned k,
                          const uint16_t *in, const void *src, size_t bytes, float *out, int, uint32_t *prepared) {
    *prepared = 0;
    return qx_dsp_dense_matmul(c, v, t, m, n, k, in, src, bytes, out);
}
int qx_dsp_dense_panel_matmul(qx_dsp_context *c, const qx_activation_panel *p, unsigned v, unsigned t, unsigned n,
                              const void *src, size_t len, float *out) {
    return qx_dsp_dense_matmul(c, v, t, p->rows, n, p->k, p->input, src, len, out);
}
int qx_dsp_compact_panel_matmul(qx_dsp_context *c, const qx_activation_panel *p, unsigned t, unsigned n,
                                const void *src, float *out) {
    return qx_dsp_compact_matmul(c, t, p->rows, n, p->k, p->input, src, out);
}
int qx_dsp_q5_head_matmul(qx_dsp_context *, const qx_q5_head_window *w, unsigned m, const uint16_t *a,
                          const void *src, size_t bytes, float *y, size_t len, qx_activation_panel *,
                          qx_q5_head_pick *pick) {
    assert(bytes == qx_dsp_q5_bytes(w) && (pick || len >= size_t(m) * w->rows));
    ++head_calls;
    head_windows += (w->rows + QX_Q5_HEAD_WINDOW - 1) / QX_Q5_HEAD_WINDOW;
    if (w->version == QX_DSP_Q5_RUN) {
        assert(!pick);
        // Decode the original descriptors individually, preserving the
        // per-window weight cache across different verification widths.
        constexpr unsigned width = QX_Q5_HEAD_WINDOW;
        std::vector<float> part(m * width);
        for (unsigned i = 0; i < w->rows; i += width) {
            qx_q5_head_window window{QX_Q5_HEAD_V1, w->first_row + i, width};
            auto data = static_cast<const uint8_t *>(src) + i * QX_Q5_HEAD_ROW_BYTES;
            int rc = gemm(13, 0, m, width, QX_Q5_HEAD_K, a, data, part.data(), &window);
            if (rc) return rc;
            for (unsigned r = 0; r < m; ++r)
                std::memcpy(y + r * w->rows + i, part.data() + r * width, width * sizeof(float));
        }
        return 0;
    }
    float tmp[QX_Q5_HEAD_WINDOW];
    if (pick) {
        assert(m == 1);
        y = tmp;
    }
    int rc = gemm(13, 0, m, w->rows, 2048, a, src, y, w);
    if (!rc && pick) {
        *pick = {y[0], w->first_row};
        for (unsigned i = 0; i < w->rows; ++i) {
            if (!std::isfinite(y[i])) return -1;
            if (y[i] > pick->logit) *pick = {y[i], w->first_row + i};
        }
    }
    return rc;
}
int qx_dsp_compact_expert(qx_dsp_context *, unsigned m, const uint16_t *x, const uint8_t *w, const uint32_t t[3],
                          float *out) {
    constexpr unsigned f = 512, h = 2048;
    std::vector<float> y(2 * m * f);
    std::vector<uint16_t> middle(m * f);
    for (unsigned i = 0; i < 2; ++i) {
        int rc = gemm(t[i], 0, m, f, h, x, w, y.data() + i * m * f, nullptr, false);
        if (rc) return rc;
        w += f * qx_dsp_row_bytes(t[i], h);
    }
    qx_swiglu_half(y.data(), y.data() + m * f, m * f, middle.data());
    return gemm(t[2], 0, m, h, f, middle.data(), w, out, nullptr, false);
}
int qx_dsp_extended_expert(qx_dsp_context *c, unsigned m, const uint16_t *x, uint64_t src, uint32_t bytes,
                           const uint32_t t[3], float *y) {
    // Model the simulated 40-bit address assigned to this mapping by graph_dsp.c.
    int fd = (src >> 32) - 16;
    uint32_t off = src;
    std::unique_lock<std::mutex> lock(gate);
    Extent e = extents.at(fd);
    assert(bytes <= e.size && off <= e.size - bytes);
    lock.unlock();
    return qx_dsp_compact_expert(c, m, x, e.p + off, t, y);
}
int qx_dsp_slab_expert(qx_dsp_context *c, unsigned m, int, const uint16_t *x, const uint8_t *w, const uint32_t t[3],
                       float *out, qx_expert_dma_counts *counts, uint32_t *wide) {
    if (counts) *counts = {};
    if (wide) *wide = 0;
    return qx_dsp_compact_expert(c, m, x, w, t, out);
}
