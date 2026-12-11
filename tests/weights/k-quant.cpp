// The pack quantizers give GGUF Q4_K and Q5_K blocks that the vendor decoder reads, with less error
// than a plain min/max 4-bit quantizer of each 32-value group (FP16 scale and minimum, 5 bits per weight).
// Q3_K (qx_q3_k_decode) and Q2_K blocks have less error than plain quantizers of each 16-value group with
// the same codes and FP16 fields (3 + 1 and 2 + 2 bits per weight).
// c++ -std=c++17 -O2 -Iinclude tests/weights/k-quant.cpp -o k-quant && ./k-quant
#include "../../weights/k_quant.h"
#include "qx_k_panel.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

namespace {
#include "../../weights/vendor/decode.inc"
}

static double error(const std::vector<float> &x, const std::vector<float> &y) {
    double e = 0, s = 0;
    for (size_t i = 0; i < x.size(); ++i) e += (x[i] - y[i]) * (x[i] - y[i]), s += x[i] * x[i];
    return std::sqrt(e / s);
}

int main() {
    const size_t blocks = 4096, n = blocks * 256;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0, 0.02f);
    std::vector<float> x(n), q4(n), q5(n), plain(n);
    for (size_t i = 0; i < n; ++i) x[i] = normal(rng) * (i % 97 == 0 ? 8 : 1) + (i / 256 % 5 == 0 ? 0.01f : 0);
    // Constant, zero and one-sided blocks take the edge cases of the search.
    for (size_t i = 0; i < 256; ++i) x[i] = 0, x[256 + i] = 0.5f, x[512 + i] = std::fabs(x[512 + i]);
    std::vector<uint8_t> b4(blocks * 144), b5(blocks * 176);
    for (size_t b = 0; b < blocks; ++b) {
        qx_k_quant::q4_k(&x[b * 256], &b4[b * 144]);
        qx_k_quant::q5_k(&x[b * 256], &b5[b * 176]);
    }
    qz_decode_q4_k(b4.data(), q4.data(), n);
    qz_decode_q5_k(b5.data(), q5.data(), n);
    for (size_t g = 0; g < n / 32; ++g) {
        float lo = x[32 * g], hi = lo;
        for (int i = 0; i < 32; ++i) lo = std::fmin(lo, x[32 * g + i]), hi = std::fmax(hi, x[32 * g + i]);
        float d = qx_k_quant::half_float(qx_k_quant::half_bits((hi - lo) / 15)), m = qx_k_quant::half_float(qx_k_quant::half_bits(lo));
        for (int i = 0; i < 32; ++i) {
            int l = d ? qx_k_quant::nearest((x[32 * g + i] - m) / d) : 0;
            plain[32 * g + i] = m + d * (l < 0 ? 0 : l > 15 ? 15 : l);
        }
    }
    // The zero and constant blocks decode almost exactly.
    for (size_t i = 0; i < 512; ++i) assert(std::fabs(q4[i] - x[i]) <= 1e-3f && std::fabs(q5[i] - x[i]) <= 1e-3f);
    double e4 = error(x, q4), e5 = error(x, q5), e0 = error(x, plain);
    std::printf("rel_l2 q4_k=%.5f q5_k=%.5f plain_minmax_4bit=%.5f\n", e4, e5, e0);
    assert(e4 < e0 && e5 < 0.6 * e4);
    std::vector<float> q3(n), q2(n), plain3(n), plain2(n);
    std::vector<uint8_t> b3(blocks * 110), b2(blocks * 84);
    for (size_t b = 0; b < blocks; ++b) {
        qx_k_quant::q3_k(&x[b * 256], &b3[b * 110]);
        qx_k_quant::q2_k(&x[b * 256], &b2[b * 84]);
    }
    qx_q3_k_decode(b3.data(), q3.data(), n);
    qz_decode_q2_k(b2.data(), q2.data(), n);
    auto h = [](float v) { return qx_k_quant::half_float(qx_k_quant::half_bits(v)); };
    for (size_t g = 0; g < n / 16; ++g) {
        float lo = x[16 * g], hi = lo, amax = 0;
        for (int i = 0; i < 16; ++i) {
            float v = x[16 * g + i];
            lo = std::fmin(lo, v), hi = std::fmax(hi, v), amax = std::fmax(amax, std::fabs(v));
        }
        float d3 = h(amax / 4), d2 = h((hi - lo) / 3), m = h(lo);
        for (int i = 0; i < 16; ++i) {
            float v = x[16 * g + i];
            int l3 = d3 ? qx_k_quant::nearest(v / d3) : 0, l2 = d2 ? qx_k_quant::nearest((v - m) / d2) : 0;
            plain3[16 * g + i] = d3 * (l3 < -4 ? -4 : l3 > 3 ? 3 : l3);
            plain2[16 * g + i] = m + d2 * (l2 < 0 ? 0 : l2 > 3 ? 3 : l2);
        }
    }
    // The zero block decodes exactly. The constant block keeps its value within the coarse grid.
    for (size_t i = 0; i < 256; ++i) assert(q3[i] == 0 && q2[i] == 0);
    for (size_t i = 256; i < 512; ++i) assert(std::fabs(q3[i] - 0.5f) <= 0.02f && std::fabs(q2[i] - 0.5f) <= 0.02f);
    double e3 = error(x, q3), e2 = error(x, q2), p3 = error(x, plain3), p2 = error(x, plain2);
    std::printf("rel_l2 q3_k=%.5f plain_absmax_3bit=%.5f q2_k=%.5f plain_minmax_2bit=%.5f\n", e3, p3, e2, p2);
    assert(e3 < p3 && e2 < p2 && e4 < e3 && e3 < e2);
    std::puts("PASS Q4_K and Q5_K quantizers decode with the vendor decoder below the plain 4-bit error; "
              "Q3_K and Q2_K below their plain quantizers");
}
