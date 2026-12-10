#ifndef QX_Q5_HEAD_TILE_H
#define QX_Q5_HEAD_TILE_H
#include <stdint.h>
#include <string.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

typedef uint32_t q5_words __attribute__((ext_vector_type(32)));
typedef struct { HVX_Vector d, dmin; q5_words scales[12]; } q5_tile_params;

static inline HVX_Vector q5_load(const uint8_t *p) {
    HVX_Vector v;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* Separate four byte planes of 32 output channels into four word vectors. */
static inline void q5_widen(HVX_Vector bytes, q5_words *dest) {
    HVX_VectorPair halves = Q6_Wuh_vunpack_Vub(bytes);
    HVX_VectorPair a = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(halves));
    HVX_VectorPair b = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(halves));
    dest[0] = (q5_words)Q6_V_lo_W(a);
    dest[1] = (q5_words)Q6_V_hi_W(a);
    dest[2] = (q5_words)Q6_V_lo_W(b);
    dest[3] = (q5_words)Q6_V_hi_W(b);
}

static inline void q5_load_params(const uint8_t *tile, q5_tile_params *p) {
    HVX_VectorPair scales = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(q5_load(tile)));
    p->d = Q6_V_lo_W(scales);
    p->dmin = Q6_V_hi_W(scales);
    for (unsigned i = 0; i < 12; i += 4) q5_widen(q5_load(tile + 128 + 32*i), p->scales+i);
}

static inline HVX_Vector q5_value(q5_words quant, HVX_Vector factor, HVX_Vector minimum) {
    HVX_Vector q = Q6_Vsf_equals_Vw((HVX_Vector)quant);
    return Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(factor, q), minimum);
}

static inline void q5_store_codes(q5_words codes, HVX_Vector factor, HVX_Vector minimum,
                                  HVX_Vector *out) {
    q5_words q[4];
    q5_widen((HVX_Vector)codes, q);
    out[0] = Q6_Vhf_vcvt_VsfVsf(q5_value(q[0],factor,minimum), q5_value(q[1],factor,minimum));
    out[1] = Q6_Vhf_vcvt_VsfVsf(q5_value(q[2],factor,minimum), q5_value(q[3],factor,minimum));
}

static inline void q5_direct_pair(const uint8_t *tile, const q5_tile_params *p,
                                  unsigned group, HVX_Vector *restrict even,
                                  HVX_Vector *restrict odd) {
    q5_words scales[2], mins[2];
#pragma clang loop unroll(full)
    for (unsigned lane = 0; lane < 2; ++lane) {
        unsigned g = group + lane;
        scales[lane] = group < 4 ? p->scales[g] & 63u :
            (p->scales[g+4] & 15u) | ((p->scales[g-4] >> 6) << 4);
        mins[lane] = group < 4 ? p->scales[g+4] & 63u :
            (p->scales[g+4] >> 4) | ((p->scales[g] >> 6) << 4);
    }
    HVX_Vector factor0 = Q6_Vsf_vmpy_VsfVsf(p->d, Q6_Vsf_equals_Vw((HVX_Vector)scales[0]));
    HVX_Vector factor1 = Q6_Vsf_vmpy_VsfVsf(p->d, Q6_Vsf_equals_Vw((HVX_Vector)scales[1]));
    HVX_Vector minimum0 = Q6_Vsf_vmpy_VsfVsf(p->dmin, Q6_Vsf_equals_Vw((HVX_Vector)mins[0]));
    HVX_Vector minimum1 = Q6_Vsf_vmpy_VsfVsf(p->dmin, Q6_Vsf_equals_Vw((HVX_Vector)mins[1]));
    /* The groups share the high-bit plane and the two nibbles of the low plane. */
    const uint8_t *low_plane = tile + 32*(48+16*group);
    /* Hexagon 19.0.02 can miscompile the epilogue for the last paired lanes. */
#pragma clang loop pipeline(disable)
    for (unsigned depth = 0; depth < 32; depth += 4) {
        q5_words high_bits = (q5_words)q5_load(tile + 32*(16+depth)) >> group;
        q5_words low = (q5_words)q5_load(low_plane + 32*depth);
        q5_words codes0 = (low & 0x0f0f0f0fu) | ((high_bits << 4) & 0x10101010u);
        q5_words codes1 = ((low >> 4) & 0x0f0f0f0fu) | ((high_bits << 3) & 0x10101010u);
        q5_store_codes(codes0, factor0, minimum0, even + depth/2);
        q5_store_codes(codes1, factor1, minimum1, odd + depth/2);
    }
}
#endif
