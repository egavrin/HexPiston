#ifndef QX_INT_ROW_H
#define QX_INT_ROW_H
#include <math.h>
#include <stdint.h>
#include <string.h>
#if defined(__hexagon__)
#include <hexagon_protos.h>
#endif

/* The integer kernels take one to QX_INT_MAX_ROWS activation rows in one weight pass. */
enum { QX_INT_ROW_K = 8192, QX_INT_MAX_ROWS = 6 };

/* Expand call(M) for a constant M equal to m (1 to QX_INT_MAX_ROWS), so that the compiler keeps
   the accumulators of each row count in registers. */
#define QX_INT_ROWS(m, call) do { switch (m) { \
    case 1: call(1); break; case 2: call(2); break; case 3: call(3); break; \
    case 4: call(4); break; case 5: call(5); break; default: call(6); break; } } while (0)

/* One activation row as one 8-bit pass. Value i of group g in 256-value block b is
   scale[b]*u*code, with u = unit of group g, 1 to QX_INT_UNIT. scale[b] is the peak of the block over
   127*QX_INT_UNIT, so that a group of small values keeps the resolution of a scale for each 32 values,
   and the kernels still sum the 8 groups of a block in integers. In a host model of heavy-tailed rows,
   one scale for each 256 values gave 1.6e-2 to 3.3e-2 rel_l2, the unit 0.9e-2 to 1.2e-2, as a scale for each 32. */
enum { QX_INT_UNIT = 8 };
typedef struct {
    int32_t q[QX_INT_ROW_K/4];
    float scale[QX_INT_ROW_K/256];
    /* Word 0 of each pair holds u in each of its four bytes, for a vmpyi by a scalar byte. Word 1 holds a code
       sum term, so that a kernel loads both with one 64-bit load:
       usum: u times the sum of the 32 codes of the group in both halfwords (at most 8*4064).
       uhalf: u times the sum of codes 0 to 15 (low halfword) and 16 to 31 (high halfword), for the Q2_K minimums.
       bias: -128 times the sum of the codes. A kernel that multiplies signed weights plus 128 adds it. */
    int32_t usum[QX_INT_ROW_K/32][2] __attribute__((aligned(8)));
    int32_t uhalf[QX_INT_ROW_K/32][2] __attribute__((aligned(8)));
    int32_t bias[QX_INT_ROW_K/32][2] __attribute__((aligned(8)));
    /* Working space of the HVX qx_int_quantize. */
    float work[1024+256+64] __attribute__((aligned(128)));
    /* The codes in plane order: for each 8 values, word 0 holds values 0, 2, 4 and 6, word 1 values 1, 3, 5 and 7.
       The plane-major kernels (Q8_0, Q5_K head) transpose two code vectors with one pair shuffle into this order. */
    int32_t qp[QX_INT_ROW_K/4];
} qx_int_row;

/* Set the unit, the inverse step and the scale of each group of block b from the group peaks.
   Both quantizers use it, so that they agree bit for bit. */
static inline void qx_int_units(const float *peaks, unsigned b, unsigned groups, qx_int_row *row, float *inverses) {
#pragma clang fp contract(off)
    float peak = 0;
    for (unsigned g = 0; g < groups; ++g) peak = fmaxf(peak, peaks[g]);
    row->scale[b] = peak*(1.0f/(127*QX_INT_UNIT));
    for (unsigned g = 0; g < groups; ++g) {
        float ratio = peak ? peaks[g]*QX_INT_UNIT/peak : 0;
        int u = (int)ratio;
        u += (float)u < ratio;
        u = u < 1 ? 1 : u > QX_INT_UNIT ? QX_INT_UNIT : u;
        row->usum[8*b+g][0] = row->uhalf[8*b+g][0] = row->bias[8*b+g][0] = u*0x01010101;
        inverses[g] = peak ? 127.0f*QX_INT_UNIT/(peak*(float)u) : 0;
    }
}

static inline int32_t qx_int_unit(const qx_int_row *row, unsigned g) { return row->usum[g][0] & 255; }

/* Set the integer sums of group g from its code sums. */
static inline void qx_int_sums(qx_int_row *row, unsigned g, int32_t low, int32_t high) {
    int32_t u = qx_int_unit(row, g);
    row->usum[g][1] = (int32_t)(((uint32_t)(u*(low+high)) & 0xffff) * 0x10001u);
    row->uhalf[g][1] = (int32_t)(((uint32_t)(u*low) & 0xffff) | (uint32_t)(u*high) << 16);
    row->bias[g][1] = -128*(low+high);
}

/* Write qp from q for words words0 to words0+words-1 (an even count). */
static inline void qx_int_planes(qx_int_row *row, unsigned words0, unsigned words) {
    for (unsigned w = words0; w < words0 + words; w += 2) {
        uint64_t x;
        memcpy(&x, row->q + w, sizeof(x));
#if defined(__hexagon__)
        row->qp[w] = Q6_R_vtrunehb_P(x);
        row->qp[w+1] = Q6_R_vtrunohb_P(x);
#else
        uint32_t even = 0, odd = 0;
        for (unsigned i = 0; i < 4; ++i) {
            even |= (uint32_t)(x >> 16*i & 255) << 8*i;
            odd |= (uint32_t)(x >> (16*i+8) & 255) << 8*i;
        }
        row->qp[w] = (int32_t)even;
        row->qp[w+1] = (int32_t)odd;
#endif
    }
}

/* Round half away from zero and keep the code within -127 to 127. */
static inline int8_t qx_int_code(float q) {
    int c = (int)(q + (q < 0 ? -0.5f : 0.5f));
    return (int8_t)(c < -127 ? -127 : c > 127 ? 127 : c);
}

/* Only the draft FFN contracts 6,144 channels. With these longer
   reductions, activation rounding error can accumulate in Q4_K's affine
   term. Refit the common scale once before packing the final bytes. For
   fixed units u and rounded codes q the least-squares scale is
   sum(x*u*q)/sum((u*q)^2). Each group sums 32 products in lane order.
   This path leaves every target projection on its original quantizer. */
enum { QX_INT_DRAFT_FFN = 6144 };
static inline void qx_int_refit(qx_int_row *row,unsigned block,const float *products,
                                const float *squares,float *inverses) {
#pragma clang fp contract(off)
    float sum=0,norm=0;
    for (unsigned g=0;g<8;++g) {
        float u=(float)qx_int_unit(row,8*block+g);
        sum+=products[g]*u;
        norm+=squares[g]*(u*u);
    }
    if (!norm) return;
    float step=sum/norm;
    row->scale[block]=step;
    for (unsigned g=0;g<8;++g)
        inverses[g]=1.0f/(step*(float)qx_int_unit(row,8*block+g));
}

/* k is a multiple of 32, at most QX_INT_ROW_K. Returns nonzero for a non-finite input.
   The caller then uses the FP16 path. This is the reference of qx_int_quantize. */
static inline int qx_int_quantize_scalar(const uint16_t *input, unsigned k, qx_int_row *row) {
#pragma clang fp contract(off)
    for (unsigned b = 0; b < (k+255)/256; ++b) {
        unsigned groups = k/32 - 8*b < 8 ? k/32 - 8*b : 8;
        float values[256], peaks[8], inverses[8];
        for (unsigned g = 0; g < groups; ++g) {
            peaks[g] = 0;
            for (unsigned i = 0; i < 32; ++i) {
                __fp16 half;
                memcpy(&half, input + 256*b + 32*g + i, sizeof(half));
                values[32*g+i] = (float)half;
                if (!isfinite(values[32*g+i])) return 1;
                peaks[g] = fmaxf(peaks[g], fabsf(values[32*g+i]));
            }
        }
        qx_int_units(peaks, b, groups, row, inverses);
        if (k==QX_INT_DRAFT_FFN) {
            float products[8]={0},squares[8]={0};
            for (unsigned g=0;g<8;++g) for (unsigned i=0;i<32;++i) {
                float x=values[32*g+i],q=(float)qx_int_code(x*inverses[g]);
                products[g]+=x*q;
                squares[g]+=q*q;
            }
            qx_int_refit(row,b,products,squares,inverses);
        }
        for (unsigned g = 0; g < groups; ++g) {
            int8_t bytes[32];
            int32_t half[2] = {0, 0};
            for (unsigned i = 0; i < 32; ++i) {
                bytes[i] = qx_int_code(values[32*g+i]*inverses[g]);
                half[i/16] += bytes[i];
            }
            memcpy(row->q + 8*(8*b+g), bytes, sizeof(bytes));
            qx_int_planes(row, 8*(8*b+g), 8);
            qx_int_sums(row, 8*b+g, half[0], half[1]);
        }
    }
    return 0;
}

#if defined(__HVX__)
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

static inline HVX_Vector qx_int_load(const void *p) {
    HVX_Vector v;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* A load that the caller knows is 128-byte aligned: one vmem, no valign. */
static inline HVX_Vector qx_int_load_at(const void *p, int aligned) {
    return aligned ? *(const HVX_Vector *)p : qx_int_load(p);
}

/* Code word v of group G of a row, from qp for plane order: the kernels read the words of a group with 64-bit loads. */
static inline int32_t qx_int_word(const qx_int_row *row, unsigned G, unsigned v, int planes) {
    const uint64_t *words = (const uint64_t *)__builtin_assume_aligned((planes ? row->qp : row->q) + 8*G, 32);
    return (int32_t)(words[v/2] >> 32*(v%2));
}

/* qx_int_lanes for two consecutive vectors of four planes (depths 0 to 7) in plane order: word c of lanes[0]
   holds depths 0, 2, 4 and 6 of channel c, lanes[1] depths 1, 3, 5 and 7. Two pair shuffles do the work of four. */
static inline void qx_int_plane_pair(const uint8_t *planes, int aligned, HVX_Vector *lanes) {
    HVX_VectorPair w = Q6_W_vshuff_VVR(qx_int_load_at(planes + 128, aligned), qx_int_load_at(planes, aligned), -1);
    w = Q6_W_vshuff_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), -1);
    lanes[0] = Q6_V_lo_W(w);
    lanes[1] = Q6_V_hi_W(w);
}

static inline HVX_Vector qx_int_splat(float value) {
    int32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return Q6_V_vsplat_R(bits);
}

/* Rotate the bits of an index below rows = 2^bits one place to the right. */
static inline __attribute__((always_inline)) unsigned qx_int_rotate(unsigned index, unsigned bits, unsigned times) {
#pragma clang loop unroll(full)
    for (unsigned t = 0; t < times; ++t) index = index >> 1 | (index & 1) << (bits-1);
    return index;
}

/* Transpose in place rows = 2^bits vectors of 32 words, bits 3 or 5: word w of row r goes to word r of row w.
   Each stage interleaves rows L and L+rows/2 into rows 2L and 2L+1. Row L of stage s is in vector
   rotate(L, s), so the result is in order after bits stages. */
static inline __attribute__((always_inline)) void qx_int_transpose(HVX_Vector *v, unsigned bits) {
    unsigned rows = 1u << bits;
#pragma clang loop unroll(full)
    for (unsigned s = 0; s < bits; ++s) {
#pragma clang loop unroll(full)
        for (unsigned r = 0; r < rows/2; ++r) {
            unsigned a = qx_int_rotate(r, bits, s), b = qx_int_rotate(r + rows/2, bits, s);
            HVX_VectorPair w = Q6_W_vshuff_VVR(v[b], v[a], -4);
            v[a] = Q6_V_lo_W(w);
            v[b] = Q6_V_hi_W(w);
        }
    }
}

/* qx_int_quantize_scalar for 32 groups (four blocks) at a time, bit for bit: lane g holds group g.
   The units and divisions stay scalar. The values live in row->work: the RPC thread has a small stack. */
static inline int qx_int_quantize(const uint16_t *input, unsigned k, qx_int_row *row) {
    const HVX_Vector zero = Q6_V_vzero(), magnitude = Q6_V_vsplat_R(0x7fffffff), byte = Q6_V_vsplat_R(255);
    const HVX_Vector exponent = Q6_Vh_vsplat_R(0x7c00), most = Q6_V_vsplat_R(127), least = Q6_V_vsplat_R(-127);
    const HVX_Vector up = qx_int_splat(0.5f), down = qx_int_splat(-0.5f);
    HVX_Vector *x = (HVX_Vector *)row->work, *words = x + 32;
    float *peaks = row->work + 1280, *inverses = peaks + 32;
    for (unsigned g0 = 0; g0 < k/32; g0 += 32) {
        unsigned groups = k/32 - g0 < 32 ? k/32 - g0 : 32;
        HVX_Vector bad = zero;
        for (unsigned v = 0; v < 16; ++v) {
            /* Lanes past the last group hold zeros. */
            HVX_Vector h = zero;
            if (2*v < groups) memcpy(&h, input + 32*(g0 + 2*v), 2*v + 1 < groups ? 128 : 64);
            bad = Q6_V_vor_VV(bad, Q6_V_vand_QR(Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(h, exponent), exponent), -1));
            HVX_VectorPair f = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(h));
            x[2*v] = Q6_V_lo_W(f);
            x[2*v+1] = Q6_V_hi_W(f);
        }
        for (unsigned step = 64; step >= 4; step /= 2) bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, step));
        if (Q6_R_vextract_VR(bad, 0)) return 1;
        qx_int_transpose(x, 5);
        HVX_Vector peak = zero, low = zero, high = zero;
        for (unsigned i = 0; i < 32; ++i) peak = Q6_Vw_vmax_VwVw(peak, Q6_V_vand_VV(x[i], magnitude));
        memcpy(peaks, &peak, 128);
        for (unsigned g = 0; g < groups; g += 8) qx_int_units(peaks + g, (g0+g)/8, groups-g < 8 ? groups-g : 8, row, inverses + g);
        HVX_Vector inverse = qx_int_load(inverses);
        if (k==QX_INT_DRAFT_FFN) {
            HVX_Vector products=zero,squares=zero;
            for (unsigned i=0;i<32;++i) {
                HVX_Vector scaled=Q6_Vsf_vmpy_VsfVsf(x[i],inverse);
                HVX_Vector round=Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(zero,scaled),down,up);
                HVX_Vector code=Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(scaled,round));
                HVX_Vector q=Q6_Vsf_equals_Vw(Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(code,least),most));
                products=Q6_Vsf_vadd_VsfVsf(products,Q6_Vsf_vmpy_VsfVsf(q,x[i]));
                squares=Q6_Vsf_vadd_VsfVsf(squares,Q6_Vsf_vmpy_VsfVsf(q,q));
            }
            // Final codes have not been packed yet. Reuse two scratch vectors.
            float *p=row->work+1024;
            memcpy(p,&products,128);
            memcpy(p+32,&squares,128);
            for (unsigned g=0;g<32;g+=8) qx_int_refit(row,(g0+g)/8,p+g,p+32+g,inverses+g);
            inverse=qx_int_load(inverses);
        }
        /* Word c of group g holds values 4c to 4c+3. */
        for (unsigned i = 0; i < 32; ++i) {
            HVX_Vector q = Q6_Vsf_vmpy_VsfVsf(x[i], inverse);
            HVX_Vector b = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(q, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(zero, q), down, up)));
            b = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(b, least), most);
            if (i < 16) low = Q6_Vw_vadd_VwVw(low, b);
            else high = Q6_Vw_vadd_VwVw(high, b);
            HVX_Vector part = Q6_Vw_vasl_VwR(Q6_V_vand_VV(b, byte), 8*(i%4));
            words[i/4] = i%4 ? Q6_V_vor_VV(words[i/4], part) : part;
        }
        qx_int_transpose(words, 3);
        memcpy(row->q + 8*g0, words, 32*groups);
        qx_int_planes(row, 8*g0, 8*groups);
        int32_t *lows = (int32_t *)peaks, *highs = lows + 32;
        memcpy(lows, &low, 128);
        memcpy(highs, &high, 128);
        for (unsigned g = 0; g < groups; ++g) qx_int_sums(row, g0+g, lows[g], highs[g]);
    }
    return 0;
}
#else
static inline int qx_int_quantize(const uint16_t *input, unsigned k, qx_int_row *row) {
    return qx_int_quantize_scalar(input, k, row);
}
#endif

#if defined(__HVX__)

/* Move four byte planes of 32 channels so that each word holds one channel. */
static inline HVX_Vector qx_int_lanes(const uint8_t *planes) {
    return Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(qx_int_load(planes)));
}


/* The DSP has no hardware prefetch. Ask for the next bytes of a weight stream before their use. */
static inline void qx_int_fetch(const uint8_t *next, size_t bytes) {
    uint32_t width = bytes < 16384 ? (uint32_t)bytes : 16384;
    if (bytes) Q6_l2fetch_AP((void *)next, Q6_P_combine_RR(width, Q6_R_combine_RlRl(width, (bytes+width-1)/width)));
}

/* Returns the sum of the 32 float lanes. */
static inline float qx_int_total(HVX_Vector sum) {
    for (unsigned step = 64; step >= 4; step /= 2) sum = Q6_Vsf_vadd_VsfVsf(sum, Q6_V_vror_VR(sum, step));
    int32_t word = Q6_R_vextract_VR(sum, 0);
    float value;
    memcpy(&value, &word, sizeof(value));
    return value;
}
#endif
#endif
