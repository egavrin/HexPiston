#pragma once
// Q3_K, Q4_K and Q5_K block quantizers for the pack tool. They follow the reference K-quant method of GGUF:
// a weighted search of each 32-value scale and minimum (weights |x| plus the block RMS), then 6-bit
// sub-scales and minimums under the FP16 d and dmin of the 256-value block.
// The output has the GGUF block layout, so the vendor decoder reads it.
#include <cmath>
#include <cstdint>
#include <cstring>

// The pack bytes must not depend on the compiler or the CPU: no fused multiply-add in these quantizers.
// lrintf, sqrtf, fabsf, fminf and fmaxf round exactly as IEEE 754 requires.
#if defined(__clang__)
#pragma float_control(push)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
namespace qx_k_quant {
inline int nearest(float x) { return (int)lrintf(x); }

// Fit scale * L + min to x (min <= 0) with L in 0..nmax. Returns the scale and writes -min.
inline float fit(int n, int nmax, const float *x, const float *w, uint8_t *L, float *neg_min,
                 float rmin, float rdelta, int steps) {
    float lo = x[0], hi = x[0], sum_w = w[0], sum_x = w[0] * x[0];
    for (int i = 1; i < n; ++i) {
        lo = fminf(lo, x[i]); hi = fmaxf(hi, x[i]);
        sum_w += w[i]; sum_x += w[i] * x[i];
    }
    if (lo > 0) lo = 0;
    if (hi == lo) {
        memset(L, 0, n);
        *neg_min = -lo;
        return 0;
    }
    float iscale = nmax / (hi - lo), scale = 1 / iscale, best = 0;
    for (int i = 0; i < n; ++i) {
        int l = nearest(iscale * (x[i] - lo));
        L[i] = (uint8_t)(l < 0 ? 0 : l > nmax ? nmax : l);
        float diff = scale * L[i] + lo - x[i];
        best += w[i] * diff * diff;
    }
    uint8_t aux[32];
    for (int s = 0; s <= steps; ++s) {
        iscale = (rmin + rdelta * s + nmax) / (hi - lo);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest(iscale * (x[i] - lo));
            l = l < 0 ? 0 : l > nmax ? nmax : l;
            aux[i] = (uint8_t)l;
            sum_l += w[i] * l; sum_l2 += w[i] * l * l; sum_xl += w[i] * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D <= 0) continue;
        float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D, this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
        if (this_min > 0) {
            this_min = 0;
            this_scale = sum_xl / sum_l2;
        }
        float error = 0;
        for (int i = 0; i < n; ++i) {
            float diff = this_scale * aux[i] + this_min - x[i];
            error += w[i] * diff * diff;
        }
        if (error < best) {
            memcpy(L, aux, n);
            best = error;
            scale = this_scale;
            lo = this_min;
        }
    }
    *neg_min = -lo;
    return scale;
}

#if defined(__aarch64__) || defined(__arm__)
using half = __fp16;
#else
using half = _Float16; // x86-64 hosts: a compiler with _Float16, such as GCC 14.
#endif
inline float half_float(uint16_t bits) { half h; memcpy(&h, &bits, 2); return (float)h; }
inline uint16_t half_bits(float f) { half h = (half)f; uint16_t bits; memcpy(&bits, &h, 2); return bits; }

// 256 values to d, dmin, the 12 packed 6-bit scale bytes and codes L (0..nmax). Returns d and dmin as floats.
inline void scales(const float *x, int nmax, float rmin, int steps, uint8_t *block, uint8_t L[256]) {
    float scale[8], minimum[8], w[32], max_scale = 0, max_min = 0;
    for (int j = 0; j < 8; ++j) {
        float sum = 0;
        for (int i = 0; i < 32; ++i) sum += x[32 * j + i] * x[32 * j + i];
        float rms = sqrtf(sum / 32);
        for (int i = 0; i < 32; ++i) w[i] = rms + fabsf(x[32 * j + i]);
        scale[j] = fit(32, nmax, x + 32 * j, w, L + 32 * j, minimum + j, rmin, 0.1f, steps);
        max_scale = fmaxf(max_scale, scale[j]);
        max_min = fmaxf(max_min, minimum[j]);
    }
    float inv_scale = max_scale > 0 ? 63 / max_scale : 0, inv_min = max_min > 0 ? 63 / max_min : 0;
    uint8_t *sc = block + 4;
    memset(sc, 0, 12);
    for (int j = 0; j < 8; ++j) {
        int ls = nearest(inv_scale * scale[j]), lm = nearest(inv_min * minimum[j]);
        ls = ls > 63 ? 63 : ls; lm = lm > 63 ? 63 : lm;
        if (j < 4) {
            sc[j] = (uint8_t)ls;
            sc[j + 4] = (uint8_t)lm;
        } else {
            sc[j + 4] = (uint8_t)((ls & 15) | ((lm & 15) << 4));
            sc[j - 4] |= (uint8_t)((ls >> 4) << 6);
            sc[j] |= (uint8_t)((lm >> 4) << 6);
        }
    }
    uint16_t d = half_bits(max_scale / 63), dmin = half_bits(max_min / 63);
    memcpy(block, &d, 2);
    memcpy(block + 2, &dmin, 2);
    for (int j = 0; j < 8; ++j) {
        int s = j < 4 ? sc[j] & 63 : (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4);
        int m = j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        float dl = half_float(d) * s, ml = half_float(dmin) * m;
        if (dl == 0) continue;
        for (int i = 0; i < 32; ++i) {
            int l = nearest((x[32 * j + i] + ml) / dl);
            L[32 * j + i] = (uint8_t)(l < 0 ? 0 : l > nmax ? nmax : l);
        }
    }
}

// One 256-value GGUF Q2_K block (84 bytes): 16 bytes of 4-bit scale | 4-bit minimum << 4, qs[64], FP16 d and dmin.
// Each 16-value group takes the weighted scale and minimum search (weights |x|), then the 4-bit fields.
inline void q2_k(const float *x, uint8_t *block) {
    float scale[16], minimum[16], w[16], max_scale = 0, max_min = 0;
    uint8_t L[256];
    for (int j = 0; j < 16; ++j) {
        for (int i = 0; i < 16; ++i) w[i] = fabsf(x[16 * j + i]);
        scale[j] = fit(16, 3, x + 16 * j, w, L + 16 * j, minimum + j, -0.5f, 0.1f, 15);
        max_scale = fmaxf(max_scale, scale[j]);
        max_min = fmaxf(max_min, minimum[j]);
    }
    uint8_t *sc = block, *qs = block + 16;
    memset(block, 0, 84);
    for (int j = 0; j < 16; ++j) {
        int ls = max_scale > 0 ? nearest(15 / max_scale * scale[j]) : 0, lm = max_min > 0 ? nearest(15 / max_min * minimum[j]) : 0;
        sc[j] = (uint8_t)((ls > 15 ? 15 : ls) | (lm > 15 ? 15 : lm) << 4);
    }
    uint16_t d = half_bits(max_scale / 15), dmin = half_bits(max_min / 15);
    memcpy(block + 80, &d, 2);
    memcpy(block + 82, &dmin, 2);
    for (int j = 0; j < 16; ++j) {
        float dl = half_float(d) * (sc[j] & 15), ml = half_float(dmin) * (sc[j] >> 4);
        for (int i = 0; i < 16; ++i) {
            int l = dl ? nearest((x[16 * j + i] + ml) / dl) : 0;
            L[16 * j + i] = (uint8_t)(l < 0 ? 0 : l > 3 ? 3 : l);
        }
    }
    for (int h = 0; h < 2; ++h)
        for (int l = 0; l < 32; ++l)
            qs[32 * h + l] = (uint8_t)(L[128 * h + l] | L[128 * h + l + 32] << 2 | L[128 * h + l + 64] << 4 | L[128 * h + l + 96] << 6);
}

// Fit x to scale * L with L in -nmax..nmax-1 (the weighted search of the GGUF symmetric K-quants).
// Writes L + nmax and returns the scale.
inline float fit_symmetric(int n, int nmax, const float *x, const float *w, uint8_t *L) {
    float peak = 0, amax = 0;
    for (int i = 0; i < n; ++i)
        if (fabsf(x[i]) > amax) amax = fabsf(x[i]), peak = x[i];
    if (amax < 1e-30f) {
        memset(L, nmax, n);
        return 0;
    }
    float scale = 0, best = -1;
    int8_t aux[32];
    for (int step = -9; step <= 9; ++step) {
        float iscale = -(nmax + 0.1f * step) / peak, sum_lx = 0, sum_l2 = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest(iscale * x[i]);
            l = l < -nmax ? -nmax : l > nmax - 1 ? nmax - 1 : l;
            aux[i] = (int8_t)l;
            sum_lx += w[i] * x[i] * l; sum_l2 += w[i] * l * l;
        }
        // The scale sum_lx / sum_l2 removes sum_lx^2 / sum_l2 from the weighted error.
        if (sum_l2 > 0 && sum_lx * sum_lx > best * sum_l2) {
            best = sum_lx * sum_lx / sum_l2;
            scale = sum_lx / sum_l2;
            for (int i = 0; i < n; ++i) L[i] = (uint8_t)(aux[i] + nmax);
        }
    }
    return scale;
}

// One 256-value GGUF Q3_K block (110 bytes): hmask[32], qs[64], 12 scale bytes, FP16 d.
// Value i is d * (s - 32) * (c - 4): s is the 6-bit scale of 16-value group i/16, c the 3-bit code.
// Codes and group scales are weighted fits (weight sqrt(2 * block mean square + x^2), as GGUF), the
// 16 group scales a weighted 6-bit fit, then the codes are fitted again to the stored scales.
inline void q3_k(const float *x, uint8_t *block) {
    float sum = 0, w[256], scale[16], group_weight[16];
    for (int i = 0; i < 256; ++i) sum += x[i] * x[i];
    const float sigma2 = 2 * sum / 256;
    uint8_t L[256], Ls[16];
    for (int i = 0; i < 256; ++i) w[i] = sqrtf(sigma2 + x[i] * x[i]);
    for (int j = 0; j < 16; ++j) {
        scale[j] = fit_symmetric(16, 4, x + 16 * j, w + 16 * j, L + 16 * j);
        group_weight[j] = 0;
        for (int i = 0; i < 16; ++i) group_weight[j] += w[16 * j + i];
    }
    float d = fit_symmetric(16, 32, scale, group_weight, Ls);
    uint16_t bits = half_bits(d);
    d = half_float(bits);
    memset(block, 0, 110);
    uint8_t *hmask = block, *qs = block + 32, *sc = block + 96;
    for (int j = 0; j < 16; ++j) {
        const int s = Ls[j];
        sc[j % 8] |= (uint8_t)((s & 15) << (j < 8 ? 0 : 4));
        sc[8 + j % 4] |= (uint8_t)((s >> 4) << (2 * (j / 4)));
        const float dl = d * (s - 32);
        for (int i = 0; i < 16; ++i) {
            int l = dl ? nearest(x[16 * j + i] / dl) : 0;
            L[16 * j + i] = (uint8_t)((l < -4 ? -4 : l > 3 ? 3 : l) + 4);
        }
    }
    for (int i = 0; i < 256; ++i) {
        const int l = i % 32, half = i / 128, pair = i % 128 / 32;
        qs[32 * half + l] |= (uint8_t)((L[i] & 3) << (2 * pair));
        if (L[i] & 4) hmask[l] |= (uint8_t)(1 << (4 * half + pair));
    }
    memcpy(block + 108, &bits, 2);
}

// One 256-value Q4_K block (144 bytes).
inline void q4_k(const float *x, uint8_t *block) {
    uint8_t L[256];
    scales(x, 15, -1.0f, 20, block, L);
    uint8_t *q = block + 16;
    for (int j = 0; j < 256; j += 64, q += 32)
        for (int l = 0; l < 32; ++l) q[l] = (uint8_t)(L[j + l] | (L[j + l + 32] << 4));
}

// One 256-value Q5_K block (176 bytes).
inline void q5_k(const float *x, uint8_t *block) {
    uint8_t L[256];
    scales(x, 31, -0.5f, 15, block, L);
    uint8_t *qh = block + 16, *ql = block + 48;
    memset(qh, 0, 32);
    uint8_t m1 = 1, m2 = 2;
    for (int n = 0; n < 256; n += 64, ql += 32, m1 <<= 2, m2 <<= 2)
        for (int j = 0; j < 32; ++j) {
            int l1 = L[n + j], l2 = L[n + j + 32];
            if (l1 > 15) { l1 -= 16; qh[j] |= m1; }
            if (l2 > 15) { l2 -= 16; qh[j] |= m2; }
            ql[j] = (uint8_t)(l1 | (l2 << 4));
        }
}
}
#if defined(__clang__)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
