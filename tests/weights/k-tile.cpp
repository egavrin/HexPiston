// Prove that the pack v3 expert tiles are lossless on real build-B weights.
// For each sampled routed expert: tiles back to GGUF give the same bytes, and a decoder that reads
// the tile fields directly gives float weights bit-equal to the GGUF decoder.
// c++ -std=c++17 -O2 -Iinclude tests/weights/k-tile.cpp weights/qx_weights.cpp -o k-tile
// ./k-tile SHARD1 SHARD2 SHARD3
#include "qx_k_panel.h"
#include "qx_weights.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static float half_float(const uint8_t *p) {
    __fp16 h;
    memcpy(&h, p, 2);
    return (float)h;
}

// The weights of row r (0 to 31) of one tile, read from the tile fields only.
static void tile_decode(unsigned base, const uint8_t *tile, unsigned r, float *out) {
    const float d = half_float(tile + 2*r), dmin = half_float(tile + 64 + 2*r);
    auto scale_byte = [&](unsigned j) { return tile[128 + 128*(j/4) + 4*r + j%4]; };
    if (base == 10) {
        for (unsigned g = 0; g < 16; ++g) {
            const float dl = d*(float)(scale_byte(g) & 0xf), ml = dmin*(float)(scale_byte(g) >> 4);
            for (unsigned i = 0; i < 16; ++i) out[16*g+i] = dl*(float)qx_k_tile_code(base, tile, r, 16*g+i) - ml;
        }
        return;
    }
    for (unsigned g = 0; g < 8; ++g) {
        unsigned sc, mn;
        if (g < 4) { sc = scale_byte(g) & 63; mn = scale_byte(g+4) & 63; }
        else { sc = (scale_byte(g+4) & 0xf) | ((scale_byte(g-4) >> 6) << 4); mn = (scale_byte(g+4) >> 4) | ((scale_byte(g) >> 6) << 4); }
        const float dl = d*(float)sc, ml = dmin*(float)mn;
        for (unsigned i = 0; i < 32; ++i) out[32*g+i] = dl*(float)qx_k_tile_code(base, tile, r, 32*g+i) - ml;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fputs("usage: k-tile SHARD1 SHARD2 SHARD3\n", stderr); return 2; }
    char error[256]{};
    qx_weights *shards[3]{};
    if (qx_weights_open_split(argv + 1, 3, shards, error, sizeof(error))) { fprintf(stderr, "%s\n", error); return 1; }
    const unsigned samples[][2] = {{0, 0}, {0, 255}, {13, 77}, {27, 140}, {39, 3}, {39, 254}};
    unsigned failures = 0;
    size_t weights = 0, bytes = 0;
    for (auto sample : samples) for (unsigned i = 0; i < 3; ++i) {
        const char *names[] = {"gate", "up", "down"};
        std::string name = "blk." + std::to_string(sample[0]) + ".ffn_" + names[i] + "_exps.weight";
        const qx_weights *owner = nullptr;
        const qx_tensor *t = qx_weights_find_split(shards, 3, name.c_str(), &owner);
        unsigned k = t ? t->dims[0] : 0, rows = t ? t->dims[1] : 0, base = t ? t->type : 0;
        if (!t || !qx_k_tile_type(base) || rows%32 || k%256) { printf("unexpected tensor %s\n", name.c_str()); return 1; }
        size_t size = (size_t)rows*t->row_bytes;
        std::vector<uint8_t> raw(size), tiles(size), back(size, 0xa5);
        std::vector<float> expected((size_t)rows*k), actual(256);
        if (qx_weights_raw(owner, t, (uint64_t)sample[1]*size, raw.data(), size) ||
            qx_weights_f32(owner, t, sample[1], 0, rows, expected.data(), expected.size())) return 1;
        qx_k_tile_rows(base, rows, k, tiles.data(), raw.data(), 1);
        qx_k_tile_rows(base, rows, k, tiles.data(), back.data(), 0);
        bool same = raw == back;
        size_t mismatched = 0;
        const size_t tile_bytes = 32*(base == 10 ? 84 : 144);
        for (unsigned r = 0; r < rows; ++r) for (unsigned b = 0; b < k/256; ++b) {
            tile_decode(base, tiles.data() + ((size_t)(r/32)*(k/256) + b)*tile_bytes, r%32, actual.data());
            mismatched += memcmp(actual.data(), expected.data() + (size_t)r*k + 256*b, 256*sizeof(float)) != 0;
        }
        printf("k_tile layer=%u expert=%u %s type=%u rows=%u k=%u bytes_equal_after_inverse=%u blocks_not_bit_equal=%zu\n",
               sample[0], sample[1], names[i], base, rows, k, same, mismatched);
        failures += !same || mismatched;
        weights += (size_t)rows*k;
        bytes += size;
    }
    printf("k_tile failures=%u weights=%zu bytes=%zu\n", failures, weights, bytes);
    for (auto *shard : shards) qx_weights_close(shard);
    return failures != 0;
}
