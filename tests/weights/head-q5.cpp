// The Q5_K head of the 4.5-bit pack against the Q8_0 head of the pinned set: relative L2 error of all
// weights, and the argmax over the vocabulary for a test set of hidden rows.
// The test set has no captured final hidden states. It holds 32 token embedding rows (proxies with the
// model's own statistics) and 32 Gaussian rows.
// c++ -std=c++17 -O3 -Iinclude tests/weights/head-q5.cpp weights/qx_weights.cpp -o head-q5
// ./head-q5 SHARD1 SHARD2 SHARD3 MTP
#include "../../weights/k_quant.h"
#include "qx_weights.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

namespace {
#include "../../weights/vendor/decode.inc"
}

int main(int argc, char **argv) {
    assert(argc == 5);
    char error[256]{};
    qx_weights *set = nullptr;
    if (qx_weights_open_set((const char *const *)argv + 1, 4, &set, error, sizeof(error))) { fprintf(stderr, "%s\n", error); return 1; }
    const qx_tensor *head = qx_weights_find(set, "output.weight"), *embed = qx_weights_find(set, "token_embd.weight");
    assert(head && head->type == 8 && head->dims[0] == 2048 && embed);
    const unsigned K = 2048, V = head->dims[1], H = 64;
    std::vector<float> hidden(H * K);
    // Prompt tokens of the phone benchmark, then spread ids.
    const uint32_t ids[] = {7734, 264, 12654, 709, 310, 10562, 1330, 10300, 11140, 13};
    for (unsigned j = 0; j < 32; ++j) {
        uint32_t id = j < 10 ? ids[j] : (j * 7919u) % V;
        assert(!qx_weights_f32(set, embed, 0, id, 1, &hidden[j * K], K));
    }
    std::mt19937 rng(3);
    std::normal_distribution<float> normal(0, 1);
    for (unsigned i = 32 * K; i < H * K; ++i) hidden[i] = normal(rng);
    std::vector<float> best8(H, -INFINITY), best5(H, -INFINITY);
    std::vector<unsigned> arg8(H), arg5(H);
    double error2 = 0, signal2 = 0;
    std::mutex lock;
    unsigned threads = std::thread::hardware_concurrency();
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t) pool.emplace_back([&, t] {
        std::vector<float> w(K), q(K);
        std::vector<uint8_t> block(176);
        std::vector<float> b8(H, -INFINITY), b5(H, -INFINITY);
        std::vector<unsigned> a8(H), a5(H);
        double e = 0, s = 0;
        for (unsigned r = t; r < V; r += threads) {
            assert(!qx_weights_f32(set, head, 0, r, 1, w.data(), K));
            for (unsigned b = 0; b < K / 256; ++b) {
                qx_k_quant::q5_k(&w[256 * b], block.data());
                qz_decode_q5_k(block.data(), &q[256 * b], 256);
            }
            for (unsigned i = 0; i < K; ++i) e += double(q[i] - w[i]) * (q[i] - w[i]), s += double(w[i]) * w[i];
            for (unsigned j = 0; j < H; ++j) {
                float x8 = 0, x5 = 0;
                const float *h = &hidden[j * K];
                for (unsigned i = 0; i < K; ++i) x8 += h[i] * w[i], x5 += h[i] * q[i];
                if (x8 > b8[j]) b8[j] = x8, a8[j] = r;
                if (x5 > b5[j]) b5[j] = x5, a5[j] = r;
            }
        }
        std::lock_guard<std::mutex> g(lock);
        error2 += e; signal2 += s;
        for (unsigned j = 0; j < H; ++j) {
            if (b8[j] > best8[j] || (b8[j] == best8[j] && a8[j] < arg8[j])) best8[j] = b8[j], arg8[j] = a8[j];
            if (b5[j] > best5[j] || (b5[j] == best5[j] && a5[j] < arg5[j])) best5[j] = b5[j], arg5[j] = a5[j];
        }
    });
    for (auto &t : pool) t.join();
    unsigned same[2] = {0, 0};
    for (unsigned j = 0; j < H; ++j) same[j / 32] += arg8[j] == arg5[j];
    printf("head_q5_k rel_l2=%.6f argmax_match embedding_rows=%u/32 gaussian_rows=%u/32\n",
           std::sqrt(error2 / signal2), same[0], same[1]);
    qx_weights_close(set);
    return 0;
}
