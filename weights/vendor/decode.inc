// From gguf-org/quantizer, 3d3eed86bf7c2f3f82b0bdf5d87adcdd73b0fb60. See QUANTIZER-LICENSE.


typedef uint16_t qz_fp16_t;

#define QZ_STATIC_ASSERT static_assert

#define QZ_K 256

#define QZ_QK8_0 32

#define QZ_K_SCALE_SIZE 12  // packed 6-bit scale+min pairs of q4_K / q5_K

#define QZ_IQ3S_N_SCALE (QZ_K / 64)

#define QZ_IQ1_DELTA 0.125f

typedef struct {
    qz_fp16_t d;
    int8_t    qs[QZ_QK8_0];
} qz_blk_q8_0;
QZ_STATIC_ASSERT(sizeof(qz_blk_q8_0) == 2 + QZ_QK8_0, "q8_0 block layout");

typedef struct {
    uint8_t   scales[QZ_K / 16];
    uint8_t   qs[QZ_K / 4];
    qz_fp16_t d;
    qz_fp16_t dmin;
} qz_blk_q2_k;
QZ_STATIC_ASSERT(sizeof(qz_blk_q2_k) == 4 + QZ_K / 16 + QZ_K / 4, "q2_K block layout");

typedef struct {
    qz_fp16_t d;
    qz_fp16_t dmin;
    uint8_t   scales[QZ_K_SCALE_SIZE];
    uint8_t   qs[QZ_K / 2];
} qz_blk_q4_k;
QZ_STATIC_ASSERT(sizeof(qz_blk_q4_k) == 4 + QZ_K_SCALE_SIZE + QZ_K / 2, "q4_K block layout");

typedef struct {
    qz_fp16_t d;
    qz_fp16_t dmin;
    uint8_t   scales[QZ_K_SCALE_SIZE];
    uint8_t   qh[QZ_K / 8];
    uint8_t   qs[QZ_K / 2];
} qz_blk_q5_k;
QZ_STATIC_ASSERT(sizeof(qz_blk_q5_k) == 4 + QZ_K_SCALE_SIZE + QZ_K / 2 + QZ_K / 8, "q5_K block layout");

typedef struct {
    uint8_t   ql[QZ_K / 2];
    uint8_t   qh[QZ_K / 4];
    int8_t    scales[QZ_K / 16];
    qz_fp16_t d;
} qz_blk_q6_k;
QZ_STATIC_ASSERT(sizeof(qz_blk_q6_k) == 2 + QZ_K / 16 + 3 * QZ_K / 4, "q6_K block layout");

typedef struct {
    qz_fp16_t d;
    uint16_t  qs[QZ_K / 8];
} qz_blk_iq2_xxs;
QZ_STATIC_ASSERT(sizeof(qz_blk_iq2_xxs) == 2 + QZ_K / 8 * 2, "iq2_xxs block layout");

typedef struct {
    qz_fp16_t d;
    uint16_t  qs[QZ_K / 8];
    uint8_t   scales[QZ_K / 32];
} qz_blk_iq2_xs;
QZ_STATIC_ASSERT(sizeof(qz_blk_iq2_xs) == 2 + QZ_K / 8 * 2 + QZ_K / 32, "iq2_xs block layout");

typedef struct {
    qz_fp16_t d;
    uint8_t   qs[QZ_K / 4];      // first half indices, second half sign masks
    uint8_t   qh[QZ_K / 32];
    uint8_t   scales[QZ_K / 32];
} qz_blk_iq2_s;
QZ_STATIC_ASSERT(sizeof(qz_blk_iq2_s) == 2 + QZ_K / 4 + QZ_K / 16, "iq2_s block layout");

typedef struct {
    qz_fp16_t d;
    uint8_t   qs[3 * QZ_K / 8];  // first QZ_K/4 bytes indices, rest signs+scales
} qz_blk_iq3_xxs;
QZ_STATIC_ASSERT(sizeof(qz_blk_iq3_xxs) == 2 + 3 * (QZ_K / 8), "iq3_xxs block layout");

typedef struct {
    qz_fp16_t d;
    uint8_t   qs[QZ_K / 4];
    uint8_t   qh[QZ_K / 32];
    uint8_t   signs[QZ_K / 8];
    uint8_t   scales[QZ_IQ3S_N_SCALE];
} qz_blk_iq3_s;
QZ_STATIC_ASSERT(sizeof(qz_blk_iq3_s) == 2 + 13 * (QZ_K / 32) + QZ_IQ3S_N_SCALE, "iq3_s block layout");

typedef struct {
    qz_fp16_t d;
    uint8_t   qs[QZ_K / 8];
    uint16_t  qh[QZ_K / 32];
} qz_blk_iq1_s;
QZ_STATIC_ASSERT(sizeof(qz_blk_iq1_s) == 2 + QZ_K / 8 + QZ_K / 16, "iq1_s block layout");

typedef struct {
    uint8_t qs[QZ_K / 8];
    uint8_t qh[QZ_K / 16];
    uint8_t scales[QZ_K / 32];
} qz_blk_iq1_m;
QZ_STATIC_ASSERT(sizeof(qz_blk_iq1_m) == QZ_K / 8 + QZ_K / 16 + QZ_K / 32, "iq1_m block layout");

typedef struct {
    qz_fp16_t d;
    uint16_t  scales_h;
    uint8_t   scales_l[QZ_K / 64];
    uint8_t   qs[QZ_K / 2];
} qz_blk_iq4_xs;
QZ_STATIC_ASSERT(sizeof(qz_blk_iq4_xs) == 2 + 2 + QZ_K / 64 + QZ_K / 2, "iq4_xs block layout");

typedef struct {
    qz_fp16_t d;
    uint8_t   qs[QZ_QK8_0 / 2];
} qz_blk_iq4_nl;
QZ_STATIC_ASSERT(sizeof(qz_blk_iq4_nl) == 2 + QZ_QK8_0 / 2, "iq4_nl block layout");

static inline float qz_float_of(uint32_t b) {
    float f;
    memcpy(&f, &b, sizeof(f));
    return f;
}

static inline uint32_t qz_bits_of(float f) {
    uint32_t b;
    memcpy(&b, &f, sizeof(b));
    return b;
}

static inline float qz_h2f(qz_fp16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t man  = h & 0x3ffu;

    if (exp == 0) {
        if (man == 0) {
            return qz_float_of(sign); // +-0
        }
        // subnormal: value = man * 2^-24, exact in f32
        const float v = (float) man * 5.9604644775390625e-8f;
        return sign ? -v : v;
    }

    if (exp == 0x1f) {
        // inf / nan - keep the payload so a NaN stays a NaN
        return qz_float_of(sign | 0x7f800000u | (man << 13));
    }

    return qz_float_of(sign | ((exp + 112u) << 23) | (man << 13));
}

static inline qz_fp16_t qz_f2h(float f) {
    const uint32_t b    = qz_bits_of(f);
    const uint16_t sign = (uint16_t) ((b >> 16) & 0x8000u);
    const uint32_t mag  = b & 0x7fffffffu;

    if (mag > 0x7f800000u) {
        return (uint16_t) (sign | 0x7e00u); // nan, forced quiet
    }
    if (mag >= 0x477ff000u) {
        // >= 65520 rounds up past the largest finite half, and infinities land
        // here too
        return (uint16_t) (sign | 0x7c00u);
    }
    if (mag <= 0x33000000u) {
        // <= 2^-25: rounds to zero (the tie at exactly 2^-25 goes to even)
        return sign;
    }

    const int32_t  e = (int32_t) (mag >> 23) - 127;
    const uint32_t m = (mag & 0x7fffffu) | 0x800000u; // 24-bit significand

    // number of low bits of `m` that do not survive; 13 for a normal result,
    // more when the result lands in the subnormal range
    const int shift = e < -14 ? 13 + (-14 - e) : 13;

    // round to nearest, ties to even
    const uint32_t half = 1u << (shift - 1);
    const uint32_t r    = (m + half - 1u + ((m >> shift) & 1u)) >> shift;

    if (e < -14) {
        return (uint16_t) (sign | r); // r == 0x400 carries into the smallest normal
    }
    // r == 0x800 carries into the next exponent, which this sum absorbs
    return (uint16_t) (sign | (uint16_t) (((uint32_t) (e + 15) << 10) + r - 0x400u));
}

static inline uint8_t qz_sign_mask_from_bits(uint8_t low7) {
    uint8_t m = (uint8_t) (low7 & 0x7f);
    uint8_t p = m;
    p ^= (uint8_t) (p >> 4);
    p ^= (uint8_t) (p >> 2);
    p ^= (uint8_t) (p >> 1);
    return (uint8_t) (p & 1 ? m | 0x80 : m);
}

#include "iq_tables.inc"

void qz_unpack_scale_min_6bit(const uint8_t * src, int group, uint8_t * scale, uint8_t * min) {
    if (group < 4) {
        *scale = src[group] & 63;
        *min   = src[group + 4] & 63;
    } else {
        *scale = (uint8_t) ((src[group + 4] & 0xf) | ((src[group - 4] >> 6) << 4));
        *min   = (uint8_t) ((src[group + 4] >> 4)  | ((src[group]     >> 6) << 4));
    }
}

static inline void qz_expand_signs(const uint8_t * mag, uint8_t signs, float scale, int n, float * y) {
    for (int i = 0; i < n; ++i) {
        const float v = scale * (float) mag[i];
        y[i] = (signs & (1u << i)) ? -v : v;
    }
}

void qz_decode_q8_0(const void * src, float * dst, int64_t k) {
    const auto *encoded = static_cast<const uint8_t *>(src);

    for (int64_t b = 0; b < k / QZ_QK8_0; ++b) {
        qz_blk_q8_0 block;
        memcpy(&block, encoded + b * sizeof(block), sizeof(block));
        const float d = qz_h2f(block.d);
        for (int i = 0; i < QZ_QK8_0; ++i) {
            dst[b * QZ_QK8_0 + i] = d * (float) block.qs[i];
        }
    }
}

void qz_decode_q2_k(const void * src, float * dst, int64_t k) {
    const auto *encoded = static_cast<const uint8_t *>(src);

    for (int64_t b = 0; b < k / QZ_K; ++b) {
        qz_blk_q2_k block;
        memcpy(&block, encoded + b * sizeof(block), sizeof(block));
        const float d    = qz_h2f(block.d);
        const float dmin = qz_h2f(block.dmin);

        for (int g = 0; g < QZ_K / 16; ++g) {
            const float dl = d * (float) (block.scales[g] & 0xf);
            const float ml = dmin * (float) (block.scales[g] >> 4);
            const uint8_t * q = block.qs + (g / 8) * 32 + (g % 2) * 16;
            const int shift = 2 * ((g % 8) / 2);

            for (int i = 0; i < 16; ++i) {
                *dst++ = dl * (float) ((q[i] >> shift) & 3) - ml;
            }
        }
    }
}

void qz_decode_q4_k(const void * src, float * dst, int64_t k) {
    const auto *encoded = static_cast<const uint8_t *>(src);

    for (int64_t b = 0; b < k / QZ_K; ++b) {
        qz_blk_q4_k block;
        memcpy(&block, encoded + b * sizeof(block), sizeof(block));
        const float d    = qz_h2f(block.d);
        const float dmin = qz_h2f(block.dmin);

        for (int g = 0; g < QZ_K / 32; ++g) {
            uint8_t sc, mn;
            qz_unpack_scale_min_6bit(block.scales, g, &sc, &mn);
            const float dl = d * (float) sc;
            const float ml = dmin * (float) mn;
            const uint8_t * q = block.qs + (g / 2) * 32;
            const int shift = (g % 2) * 4;

            for (int i = 0; i < 32; ++i) {
                *dst++ = dl * (float) ((q[i] >> shift) & 0xf) - ml;
            }
        }
    }
}

void qz_decode_q5_k(const void * src, float * dst, int64_t k) {
    const auto *encoded = static_cast<const uint8_t *>(src);

    for (int64_t b = 0; b < k / QZ_K; ++b) {
        qz_blk_q5_k block;
        memcpy(&block, encoded + b * sizeof(block), sizeof(block));
        const float d    = qz_h2f(block.d);
        const float dmin = qz_h2f(block.dmin);

        for (int g = 0; g < QZ_K / 32; ++g) {
            uint8_t sc, mn;
            qz_unpack_scale_min_6bit(block.scales, g, &sc, &mn);
            const float dl = d * (float) sc;
            const float ml = dmin * (float) mn;
            const uint8_t * q = block.qs + (g / 2) * 32;
            const int shift = (g % 2) * 4;
            const uint8_t hmask = (uint8_t) (1u << g);

            for (int i = 0; i < 32; ++i) {
                const int v = ((q[i] >> shift) & 0xf) | ((block.qh[i] & hmask) ? 16 : 0);
                *dst++ = dl * (float) v - ml;
            }
        }
    }
}

void qz_decode_q6_k(const void * src, float * dst, int64_t k) {
    const auto *encoded = static_cast<const uint8_t *>(src);

    for (int64_t b = 0; b < k / QZ_K; ++b) {
        qz_blk_q6_k block;
        memcpy(&block, encoded + b * sizeof(block), sizeof(block));
        const float d = qz_h2f(block.d);

        for (int half = 0; half < 2; ++half) {
            const uint8_t * ql = block.ql + half * 64;
            const uint8_t * qh = block.qh + half * 32;
            const int8_t  * sc = block.scales + half * 8;
            float * y = dst + half * 128;

            for (int i = 0; i < 32; ++i) {
                const int is = i / 16;
                const int q1 = (int) ((ql[i]      & 0xf) | (((qh[i] >> 0) & 3) << 4)) - 32;
                const int q2 = (int) ((ql[i + 32] & 0xf) | (((qh[i] >> 2) & 3) << 4)) - 32;
                const int q3 = (int) ((ql[i]      >> 4)  | (((qh[i] >> 4) & 3) << 4)) - 32;
                const int q4 = (int) ((ql[i + 32] >> 4)  | (((qh[i] >> 6) & 3) << 4)) - 32;

                y[i]      = d * (float) sc[is]     * (float) q1;
                y[i + 32] = d * (float) sc[is + 2] * (float) q2;
                y[i + 64] = d * (float) sc[is + 4] * (float) q3;
                y[i + 96] = d * (float) sc[is + 6] * (float) q4;
            }
        }
        dst += QZ_K;
    }
}

void qz_decode_iq2_xxs(const void * src, float * dst, int64_t k) {
    const auto *encoded = static_cast<const uint8_t *>(src);

    for (int64_t b = 0; b < k / QZ_K; ++b) {
        qz_blk_iq2_xxs block;
        memcpy(&block, encoded + b * sizeof(block), sizeof(block));
        const float d = qz_h2f(block.d);

        for (int g = 0; g < QZ_K / 32; ++g) {
            uint32_t w[2];
            memcpy(w, block.qs + 4 * g, sizeof(w));

            // top nibble of the second word is the group scale
            const float dl = d * (0.5f + (float) (w[1] >> 28)) * 0.25f;
            const uint8_t * idx = (const uint8_t *) w;

            for (int s = 0; s < 4; ++s) {
                const uint8_t * mag = (const uint8_t *) (qz_grid_iq2_xxs + idx[s]);
                const uint8_t signs = qz_sign_mask_from_bits((uint8_t) ((w[1] >> (7 * s)) & 127));
                qz_expand_signs(mag, signs, dl, 8, dst);
                dst += 8;
            }
        }
    }
}

void qz_decode_iq2_xs(const void * src, float * dst, int64_t k) {
    const auto *encoded = static_cast<const uint8_t *>(src);

    for (int64_t b = 0; b < k / QZ_K; ++b) {
        qz_blk_iq2_xs block;
        memcpy(&block, encoded + b * sizeof(block), sizeof(block));
        const float d = qz_h2f(block.d);

        for (int g = 0; g < QZ_K / 32; ++g) {
            const float dl[2] = {
                d * (0.5f + (float) (block.scales[g] & 0xf)) * 0.25f,
                d * (0.5f + (float) (block.scales[g] >> 4))  * 0.25f,
            };

            for (int s = 0; s < 4; ++s) {
                const uint16_t q = block.qs[4 * g + s];
                const uint8_t * mag = (const uint8_t *) (qz_grid_iq2_xs + (q & 511));
                const uint8_t signs = qz_sign_mask_from_bits((uint8_t) (q >> 9));
                qz_expand_signs(mag, signs, dl[s / 2], 8, dst);
                dst += 8;
            }
        }
    }
}

void qz_decode_iq2_s(const void * src, float * dst, int64_t k) {
    const auto *encoded = static_cast<const uint8_t *>(src);

    for (int64_t b = 0; b < k / QZ_K; ++b) {
        qz_blk_iq2_s block;
        memcpy(&block, encoded + b * sizeof(block), sizeof(block));
        const float d = qz_h2f(block.d);
        const uint8_t * qs    = block.qs;
        const uint8_t * signs = block.qs + QZ_K / 8;

        for (int g = 0; g < QZ_K / 32; ++g) {
            const float dl[2] = {
                d * (0.5f + (float) (block.scales[g] & 0xf)) * 0.25f,
                d * (0.5f + (float) (block.scales[g] >> 4))  * 0.25f,
            };

            for (int s = 0; s < 4; ++s) {
                // two extra index bits per sub-group live in qh
                const int idx = qs[s] | (((block.qh[g] >> (2 * s)) & 3) << 8);
                const uint8_t * mag = (const uint8_t *) (qz_grid_iq2_s + idx);
                qz_expand_signs(mag, signs[s], dl[s / 2], 8, dst);
                dst += 8;
            }
            qs    += 4;
            signs += 4;
        }
    }
}

void qz_decode_iq3_xxs(const void * src, float * dst, int64_t k) {
    const auto *encoded = static_cast<const uint8_t *>(src);

    for (int64_t b = 0; b < k / QZ_K; ++b) {
        qz_blk_iq3_xxs block;
        memcpy(&block, encoded + b * sizeof(block), sizeof(block));
        const float d = qz_h2f(block.d);
        const uint8_t * qs   = block.qs;
        const uint8_t * tail = block.qs + QZ_K / 4;

        for (int g = 0; g < QZ_K / 32; ++g) {
            uint32_t w;
            memcpy(&w, tail + 4 * g, sizeof(w));
            const float dl = d * (0.5f + (float) (w >> 28)) * 0.5f;

            for (int s = 0; s < 4; ++s) {
                const uint8_t signs = qz_sign_mask_from_bits((uint8_t) ((w >> (7 * s)) & 127));
                const uint8_t * m0 = (const uint8_t *) (qz_grid_iq3_xxs + qs[2 * s + 0]);
                const uint8_t * m1 = (const uint8_t *) (qz_grid_iq3_xxs + qs[2 * s + 1]);

                for (int i = 0; i < 4; ++i) {
                    const float v0 = dl * (float) m0[i];
                    const float v1 = dl * (float) m1[i];
                    dst[i]     = (signs & (1u << i))       ? -v0 : v0;
                    dst[i + 4] = (signs & (1u << (i + 4))) ? -v1 : v1;
                }
                dst += 8;
            }
            qs += 8;
        }
    }
}

void qz_decode_iq3_s(const void * src, float * dst, int64_t k) {
    const auto *encoded = static_cast<const uint8_t *>(src);

    for (int64_t b = 0; b < k / QZ_K; ++b) {
        qz_blk_iq3_s block;
        memcpy(&block, encoded + b * sizeof(block), sizeof(block));
        const float d = qz_h2f(block.d);
        const uint8_t * qs    = block.qs;
        const uint8_t * signs = block.signs;

        for (int g = 0; g < QZ_K / 32; ++g) {
            // one 4-bit scale per two groups
            const int sc = (block.scales[g / 2] >> (4 * (g % 2))) & 0xf;
            const float dl = d * (float) (1 + 2 * sc);
            const uint8_t qh = block.qh[g];

            for (int s = 0; s < 4; ++s) {
                const int i0 = qs[2 * s + 0] | (((qh >> (2 * s + 0)) & 1) << 8);
                const int i1 = qs[2 * s + 1] | (((qh >> (2 * s + 1)) & 1) << 8);
                const uint8_t * m0 = (const uint8_t *) (qz_grid_iq3_s + i0);
                const uint8_t * m1 = (const uint8_t *) (qz_grid_iq3_s + i1);

                for (int i = 0; i < 4; ++i) {
                    const float v0 = dl * (float) m0[i];
                    const float v1 = dl * (float) m1[i];
                    dst[i]     = (signs[s] & (1u << i))       ? -v0 : v0;
                    dst[i + 4] = (signs[s] & (1u << (i + 4))) ? -v1 : v1;
                }
                dst += 8;
            }
            qs    += 8;
            signs += 4;
        }
    }
}

void qz_decode_iq1_s(const void * src, float * dst, int64_t k) {
    const auto *encoded = static_cast<const uint8_t *>(src);

    for (int64_t b = 0; b < k / QZ_K; ++b) {
        qz_blk_iq1_s block;
        memcpy(&block, encoded + b * sizeof(block), sizeof(block));
        const float d = qz_h2f(block.d);

        for (int g = 0; g < QZ_K / 32; ++g) {
            const uint16_t qh = block.qh[g];
            const float dl = d * (float) (2 * ((qh >> 12) & 7) + 1);
            const float delta = (qh & 0x8000) ? -QZ_IQ1_DELTA : QZ_IQ1_DELTA;

            for (int s = 0; s < 4; ++s) {
                const int idx = block.qs[4 * g + s] | (int) (((qh >> (3 * s)) & 7) << 8);
                const int8_t * v = (const int8_t *) (qz_grid_iq1 + idx);

                for (int i = 0; i < 8; ++i) {
                    *dst++ = dl * ((float) v[i] + delta);
                }
            }
        }
    }
}

void qz_decode_iq1_m(const void * src, float * dst, int64_t k) {
    const auto *encoded = static_cast<const uint8_t *>(src);

    for (int64_t b = 0; b < k / QZ_K; ++b) {
        qz_blk_iq1_m block;
        memcpy(&block, encoded + b * sizeof(block), sizeof(block));
        uint16_t sc[4];
        memcpy(sc, block.scales, sizeof(sc));

        // the block delta is spread over the top nibble of each scale word
        const qz_fp16_t dh = (qz_fp16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                          ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        const float d = qz_h2f(dh);

        const uint8_t * qs = block.qs;
        const uint8_t * qh = block.qh;

        for (int g = 0; g < QZ_K / 32; ++g) {
            // two 3-bit scales per group of 32, one per half
            const float dl0 = d * (float) (2 * ((sc[g / 2] >> (6 * (g % 2) + 0)) & 7) + 1);
            const float dl1 = d * (float) (2 * ((sc[g / 2] >> (6 * (g % 2) + 3)) & 7) + 1);

            for (int s = 0; s < 4; ++s) {
                const int idx = qs[s] | (int) (((qh[s / 2] >> (4 * (s % 2))) & 7) << 8);
                const float delta = (qh[s / 2] & (0x08u << (4 * (s % 2)))) ? -QZ_IQ1_DELTA : QZ_IQ1_DELTA;
                const int8_t * v = (const int8_t *) (qz_grid_iq1 + idx);
                const float dl = s < 2 ? dl0 : dl1;

                for (int i = 0; i < 8; ++i) {
                    *dst++ = dl * ((float) v[i] + delta);
                }
            }
            qs += 4;
            qh += 2;
        }
    }
}

void qz_decode_iq4_xs(const void * src, float * dst, int64_t k) {
    const auto *encoded = static_cast<const uint8_t *>(src);

    for (int64_t b = 0; b < k / QZ_K; ++b) {
        qz_blk_iq4_xs block;
        memcpy(&block, encoded + b * sizeof(block), sizeof(block));
        const float d = qz_h2f(block.d);

        for (int g = 0; g < QZ_K / 32; ++g) {
            const int ls = ((block.scales_l[g / 2] >> (4 * (g % 2))) & 0xf) |
                           (int) (((block.scales_h >> (2 * g)) & 3) << 4);
            const float dl = d * (float) (ls - 32);
            const uint8_t * q = block.qs + g * 16;

            for (int i = 0; i < 16; ++i) {
                dst[i]      = dl * (float) qz_iq4_values[q[i] & 0xf];
                dst[i + 16] = dl * (float) qz_iq4_values[q[i] >> 4];
            }
            dst += 32;
        }
    }
}

void qz_decode_iq4_nl(const void * src, float * dst, int64_t k) {
    const auto *encoded = static_cast<const uint8_t *>(src);

    for (int64_t b = 0; b < k / QZ_QK8_0; ++b) {
        qz_blk_iq4_nl block;
        memcpy(&block, encoded + b * sizeof(block), sizeof(block));
        const float d = qz_h2f(block.d);

        for (int i = 0; i < QZ_QK8_0 / 2; ++i) {
            dst[i]      = d * (float) qz_iq4_values[block.qs[i] & 0xf];
            dst[i + 16] = d * (float) qz_iq4_values[block.qs[i] >> 4];
        }
        dst += QZ_QK8_0;
    }
}
