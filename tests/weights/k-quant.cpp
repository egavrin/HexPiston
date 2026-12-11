// The pack quantizers give GGUF Q4_K and Q5_K blocks that the vendor decoder reads, with less error
// than a plain min/max 4-bit quantizer of each 32-value group (FP16 scale and minimum, 5 bits per weight).
// c++ -std=c++17 -O2 -Iinclude tests/weights/k-quant.cpp -o k-quant && ./k-quant
#include "../../weights/k_quant.h"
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
    std::puts("PASS Q4_K and Q5_K quantizers decode with the vendor decoder below the plain 4-bit error");
}
