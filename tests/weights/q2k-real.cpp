// Decode one routed expert of the build-B Q2_K split set and print value statistics.
// c++ -std=c++17 -O2 -Iinclude tests/weights/q2k-real.cpp weights/qx_weights.cpp -o q2k-real
// ./q2k-real SHARD1 SHARD2 SHARD3 LAYER EXPERT
#include "qx_weights.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 6) { fputs("usage: q2k-real SHARD1 SHARD2 SHARD3 LAYER EXPERT\n", stderr); return 2; }
    char error[256]{};
    qx_weights *shards[3]{};
    if (qx_weights_open_split(argv + 1, 3, shards, error, sizeof(error))) { fprintf(stderr, "%s\n", error); return 1; }
    unsigned layer = atoi(argv[4]), expert = atoi(argv[5]);
    double rms[3];
    for (unsigned i = 0; i < 3; ++i) {
        const char *names[] = {"gate", "up", "down"};
        std::string name = "blk." + std::to_string(layer) + ".ffn_" + names[i] + "_exps.weight";
        const qx_weights *owner = nullptr;
        const qx_tensor *t = qx_weights_find_split(shards, 3, name.c_str(), &owner);
        assert(t && t->rank == 3);
        std::vector<float> v(t->dims[0] * t->dims[1]);
        assert(!qx_weights_f32(owner, t, expert, 0, t->dims[1], v.data(), v.size()));
        double sum = 0, squares = 0, lo = INFINITY, hi = -INFINITY;
        size_t bad = 0;
        for (float x : v) {
            if (!std::isfinite(x)) { ++bad; continue; }
            sum += x; squares += double(x) * x; lo = std::min<double>(lo, x); hi = std::max<double>(hi, x);
        }
        size_t n = v.size() - bad;
        rms[i] = std::sqrt(squares / n);
        printf("layer=%u expert=%u %s type=%u shard=%s min=%.6g max=%.6g mean=%.6g rms=%.6g nonfinite=%.6g\n",
               layer, expert, names[i], t->type, owner == shards[2] ? "3" : owner == shards[1] ? "2" : "1",
               lo, hi, sum / n, rms[i], double(bad) / v.size());
        assert(!bad && std::isfinite(rms[i]) && rms[i] > 0);
    }
    assert(rms[0] / rms[1] < 10 && rms[1] / rms[0] < 10);
    for (auto *shard : shards) qx_weights_close(shard);
    puts("PASS finite statistics, gate and up RMS within one order of magnitude");
}
