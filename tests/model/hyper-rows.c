/* The HVX hyperconnection loops of hyper_rows.h against the scalar loops that they replace, on the v81 simulator.
   Inputs: random rows, large magnitudes, zeros, subnormals, and gate values beyond the sigmoid clamp.
   Limit: the largest error of each output is at most 1e-5 of the largest reference value of its row
   (an RMS output, a mixed value), and 1e-6 for the injected residual.
   Run: QX_TOOLS_ROOT=... bash tests/model/hyper-rows.sh */
#include <math.h>
#include <stdio.h>
#include "../../model/hyper_rows.h"

enum { H = 2048, X = 4*H };
static float hyper[X], expected_hyper[X], result[H], weight[X], up[X], norm[X], out[X], expected[X];
static float down[260], expected_down[260];
static unsigned failures;
static uint32_t state = 88172645u;
static float sample(float scale) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return (int32_t)state / 2147483648.0f * scale;
}

/* The scalar loops before the HVX change (graph_dsp.c dot, rms_finish, inject_norm and HC_MIX). */
static void old_rms_finish(const float *in, float *o, const float *w, unsigned n, float sum) {
    float scale = 1.0f / sqrtf(sum/n + 1e-6f);
    for (unsigned i = 0; i < n; ++i) o[i] = in[i]*scale*w[i];
}

static double row_error(const float *a, const float *b, unsigned n) {
    double peak = 0, worst = 0;
    for (unsigned i = 0; i < n; ++i) {
        if (fabs(b[i]) > peak) peak = fabs(b[i]);
        if (fabs((double)a[i] - b[i]) > worst) worst = fabs((double)a[i] - b[i]);
    }
    return peak ? worst/peak : worst;
}

static void fill(unsigned c) {
    static const float scales[] = {1.0f, 1e4f, 1e-3f, 30.0f};
    float s = scales[c % 4];
    for (unsigned i = 0; i < X; ++i) {
        hyper[i] = sample(s); weight[i] = sample(2); up[i] = sample(c == 3 ? 120 : 12); norm[i] = sample(s);
    }
    for (unsigned i = 0; i < H; ++i) result[i] = sample(s);
    if (c == 2) {
        for (unsigned i = 0; i < H; ++i) hyper[H+i] = 0x1p-140f*(float)(i%7);
        for (unsigned i = 0; i < 64; ++i) { hyper[i] = 0; result[i] = 0; up[i] = i%2 ? 88.0f : -105.0f; }
    }
}

int main(void) {
    double worst_residual = 0, worst_rms = 0, worst_inject = 0, worst_mix = 0, worst_silu = 0;
    for (unsigned c = 0; c < 8; ++c) {
        fill(c);
        float injection[4] = {0.375f, 0.75f, sample(2), 0x1p-127f};
        /* HC_NORM */
        for (unsigned h = 0; h < 4; ++h) {
            float sum = 0;
            for (unsigned i = 0; i < H; ++i) sum += hyper[h*H+i]*hyper[h*H+i];
            old_rms_finish(hyper + h*H, expected + h*H, weight + h*H, H, sum);
            hyper_rms_finish(hyper + h*H, out + h*H, weight + h*H, H, hyper_squares(hyper + h*H, H));
            double e = row_error(out + h*H, expected + h*H, H);
            if (e > worst_rms) worst_rms = e;
        }
        /* INJECT and RMS */
        memcpy(expected_hyper, hyper, sizeof(hyper));
        for (unsigned h = 0; h < 4; ++h) {
            float sum = 0, *in = expected_hyper + h*H;
            for (unsigned i = 0; i < H; ++i) { in[i] = in[i] + injection[h]*result[i]; sum += in[i]*in[i]; }
            old_rms_finish(in, expected + h*H, weight + h*H, H, sum);
            float got = hyper_inject(hyper + h*H, injection[h], result, H);
            hyper_rms_finish(hyper + h*H, out + h*H, weight + h*H, H, got);
            /* The scalar loop can contract the residual into a fused multiply-add. HVX has none. */
            double e = row_error(hyper + h*H, in, H);
            if (e > worst_residual) worst_residual = e;
            e = row_error(out + h*H, expected + h*H, H);
            if (e > worst_inject) worst_inject = e;
        }
        /* HC_MIX */
        for (unsigned i = 0; i < H; ++i) {
            expected[i] = 0;
            for (unsigned h = 0; h < 4; ++h) expected[i] += 0.25f*qx_sigmoid(up[h*H+i])*norm[h*H+i];
        }
        hyper_mix(up, norm, out, H);
        double e = row_error(out, expected, H);
        if (e > worst_mix) worst_mix = e;
        /* HC_DOWN */
        for (unsigned i = 0; i < 260; ++i) down[i] = up[i];
        for (unsigned i = 0; i < 256; ++i) expected_down[i] = qx_silu(down[i]*0.25f);
        hyper_silu_quarter(down, 256);
        e = row_error(down, expected_down, 256);
        if (e > worst_silu) worst_silu = e;
    }
    printf("max error over row peak: rms %.3g, residual %.3g, inject rms %.3g, mix %.3g, silu %.3g\n",
           worst_rms, worst_residual, worst_inject, worst_mix, worst_silu);
    failures += !(worst_residual <= 1e-6 && worst_rms <= 1e-5 && worst_inject <= 1e-5 && worst_mix <= 1e-5 && worst_silu <= 1e-5);
    puts(failures ? "FAIL" : "PASS hyper rows");
    return failures != 0;
}
