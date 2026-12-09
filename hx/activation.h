#ifndef QX_ACTIVATION_H
#define QX_ACTIVATION_H
#include <math.h>

/* Beyond 87, exp(-x) can require a subnormal reciprocal on Hexagon. */
static inline float qx_sigmoid(float x) {
    if (x < -87.0f) return x < -104.0f ? 0.0f : expf(x);
    if (x > 87.0f) return 1.0f;
    return 1.0f/(1.0f+expf(-x));
}
static inline float qx_silu_negative(float x) {
    if (x < -112.0f) return -0.0f;
    float e=expf(0.5f*x);
    return (x*e)*e;
}
static inline float qx_silu(float x) {
    return x < -87.0f ? qx_silu_negative(x) : x*qx_sigmoid(x);
}
static inline float qx_expert_silu(float x) {
    if (x < -87.0f) return qx_silu_negative(x);
    if (x > 87.0f) return x;
    return x/(1.0f+expf(-x));
}
#endif
