/* The HVX activation loops of activation.h against their scalar references on the v81 simulator.
   qx_half_rows: bit-equal to the __fp16 conversion (NaN only needs to stay NaN) on random bit patterns and edges.
   qx_sigmoid_hvx: absolute error against a double reference at most 1e-6, relative at most 1e-5 above 1e-30.
   qx_silu_hvx: relative error at most 1e-5 above 1e-30.
   qx_swiglu_half: at most 1 binary16 unit in the last place from the scalar loop, or an absolute error at most 1e-4.
   Run: QX_TOOLS_ROOT=... bash tests/hx/activation-hvx.sh */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "activation.h"

static uint32_t state = 2463534242u;
static uint32_t next(void) { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state; }
static float from_bits(uint32_t b) { float x; memcpy(&x, &b, 4); return x; }
static unsigned failures;

enum { N = 4096 };
static float x[N] __attribute__((aligned(128))), y[N] __attribute__((aligned(128)));
static float out[N] __attribute__((aligned(128)));
static uint16_t half[N], expected[N];

static const float edges[] = {0.0f, -0.0f, 1e-45f, -1e-45f, 1e-38f, -1e-38f, 5.96e-8f, 2.98e-8f, 2.9802322e-8f, 6.1e-5f,
    65504.0f, -65504.0f, 65519.0f, 65520.0f, -65520.0f, 70000.0f, 1e30f, -1e30f, INFINITY, -INFINITY, NAN, -NAN,
    86.0f, -86.0f, 87.0f, -87.0f, 87.5f, -87.5f, 88.0f, -88.0f, 104.0f, -104.0f, 105.0f, -105.0f, 112.0f, -112.0f, 113.0f,
    -113.0f, 0.5f, -0.5f, 1.0f, -1.0f, 2.5f, -2.5f, 16.0f, -16.0f, 1.00048828125f, 1.000732421875f, 3.4028235e38f};
enum { EDGES = sizeof(edges)/sizeof(*edges) };

static int half_nan(uint16_t h) { return (h & 0x7c00) == 0x7c00 && (h & 0x3ff); }

static void check_half(void) {
    unsigned bad = 0;
    for (unsigned round = 0; round < 64; ++round) {
        for (unsigned i = 0; i < N; ++i) {
            uint32_t b = next();
            /* Half of the values in the binary16 range, so that rounding ties and subnormals occur. */
            if (i % 2) b = (b & 0x80000000u) | (0x33000000u + (b & 0x0fffffffu) % 0x0c800000u);
            x[i] = from_bits(b);
        }
        if (!round) for (unsigned i = 0; i < EDGES; ++i) x[i] = edges[i];
        unsigned n = N - round % 64;
        qx_half_rows(x, n, half);
        for (unsigned i = 0; i < n; ++i) {
            uint16_t e = qx_half_bits(x[i]);
            if (half[i] != e && !(half_nan(half[i]) && half_nan(e))) {
                if (bad++ < 8) printf("half x=%a got=%04x want=%04x\n", (double)x[i], half[i], e);
            }
        }
    }
    printf("half: %u mismatches of %u values\n", bad, 64*N);
    failures += bad != 0;
}

static double sigmoid_ref(double v) { return 1/(1+exp(-v)); }

static void check_sigmoid(void) {
    double worst_abs = 0, worst_rel = 0, worst_silu = 0, worst_silu_rel = 0, worst_old = 0;
    for (unsigned round = 0; round < 16; ++round) {
        for (unsigned i = 0; i < N; ++i) x[i] = ((int32_t)next() / 2147483648.0f) * (round < 8 ? 20.0f : 130.0f);
        if (!round) for (unsigned i = 0; i < EDGES; ++i) x[i] = edges[i];
        for (unsigned i = 0; i < N; i += 32) {
            qx_hvx_store(out + i, qx_sigmoid_hvx(qx_hvx_load(x + i)));
            qx_hvx_store(y + i, qx_silu_hvx(qx_hvx_load(x + i)));
        }
        for (unsigned i = 0; i < N; ++i) {
            double v = x[i];
            if (isnan(v)) {
                if (!isnan(out[i]) || !isnan(y[i])) { ++failures; printf("NaN lost\n"); }
                continue;
            }
            double s = sigmoid_ref(v), e = fabs(out[i] - s);
            double silu = isinf(v) && v < 0 ? 0 : v*s;
            double es = isinf(v) ? (v > 0 ? (y[i] == v ? 0 : 1) : fabs(y[i])) : fabs(y[i] - silu);
            if (e > worst_abs) worst_abs = e;
            if (s > 1e-30 && e/s > worst_rel) worst_rel = e/s;
            if (es > worst_silu) worst_silu = es;
            if (fabs(silu) > 1e-30 && es/fabs(silu) > worst_silu_rel) worst_silu_rel = es/fabs(silu);
            double old = fabs(out[i] - qx_sigmoid(x[i]));
            if (old > worst_old) worst_old = old;
        }
    }
    printf("sigmoid: max abs %.3g, max rel %.3g (against qx_sigmoid: max abs %.3g)\n", worst_abs, worst_rel, worst_old);
    printf("silu: max abs %.3g, max rel %.3g\n", worst_silu, worst_silu_rel);
    failures += !(worst_abs <= 1e-6 && worst_rel <= 1e-5 && worst_silu_rel <= 1e-5 && worst_old <= 1e-6);
}

static void check_swiglu(void) {
    unsigned differ = 0, worst = 0;
    double worst_abs = 0;
    for (unsigned round = 0; round < 8; ++round) {
        for (unsigned i = 0; i < N; ++i) {
            x[i] = ((int32_t)next() / 2147483648.0f) * (round < 4 ? 8.0f : 120.0f);
            y[i] = ((int32_t)next() / 2147483648.0f) * (round % 2 ? 4.0f : 3000.0f);
        }
        if (!round) for (unsigned i = 0; i < EDGES; ++i) { x[i] = edges[i]; y[EDGES-1-i] = edges[i]; }
        unsigned n = N - 7*round;
        qx_swiglu_half(x, y, n, half);
        for (unsigned i = 0; i < n; ++i) expected[i] = qx_half_bits(qx_expert_silu(x[i])*y[i]);
        for (unsigned i = 0; i < n; ++i) {
            if (half[i] == expected[i] || (half_nan(half[i]) && half_nan(expected[i]))) continue;
            ++differ;
            /* Same sign: the distance in units in the last place. A signed zero counts as zero. */
            unsigned d = ((half[i] ^ expected[i]) & 0x8000) ? ((half[i] & 0x7fff) + (expected[i] & 0x7fff))
                                                            : (unsigned)abs((int)(half[i] & 0x7fff) - (int)(expected[i] & 0x7fff));
            if (d > worst) worst = d;
            /* Beyond 1 unit, the clamp of |gate| at 86 must keep the absolute error at most 1e-4. */
            __fp16 a, b;
            memcpy(&a, half + i, 2); memcpy(&b, expected + i, 2);
            double abs_error = fabs((double)a - (double)b);
            if (d > 1 && abs_error > worst_abs) worst_abs = abs_error;
            if (d > 1 && abs_error > 1e-4) printf("swiglu gate=%a up=%a got=%04x want=%04x\n", (double)x[i], (double)y[i], half[i], expected[i]);
        }
    }
    printf("swiglu: %u values differ, at most %u binary16 ulp; beyond 1 ulp, max abs %.3g\n", differ, worst, worst_abs);
    failures += worst_abs > 1e-4;
}

int main(void) {
    check_half();
    check_sigmoid();
    check_swiglu();
    puts(failures ? "FAIL" : "PASS activation hvx");
    return failures != 0;
}
