#include "../weights/vendor/decode.inc"
#include "qx_k_panel.h"

struct Format {
    unsigned block;
    void (*decode)(const void *,float *,int64_t);
};

void decode_f32(const void *src,float *out,int64_t count) { memcpy(out,src,count*4); }
void decode_bf16(const void *src,float *out,int64_t count) {
    const auto *raw=(const uint8_t *)src;
    for (int64_t i=0;i<count;++i) {
        uint16_t bits;
        memcpy(&bits,raw+2*i,2);
        out[i]=qz_float_of((uint32_t)bits<<16);
    }
}

Format format(unsigned type) {
    switch (type) {
    case 0: return {1024,decode_f32};
    case 8: return {8*sizeof(qz_blk_q8_0),qz_decode_q8_0};
    case 10: return {sizeof(qz_blk_q2_k),qz_decode_q2_k};
    case 11: return {110,qx_q3_k_decode};
    case 12: return {sizeof(qz_blk_q4_k),qz_decode_q4_k};
    case 13: return {sizeof(qz_blk_q5_k),qz_decode_q5_k};
    case 14: return {sizeof(qz_blk_q6_k),qz_decode_q6_k};
    case 16: return {sizeof(qz_blk_iq2_xxs),qz_decode_iq2_xxs};
    case 17: return {sizeof(qz_blk_iq2_xs),qz_decode_iq2_xs};
    case 18: return {sizeof(qz_blk_iq3_xxs),qz_decode_iq3_xxs};
    case 19: return {sizeof(qz_blk_iq1_s),qz_decode_iq1_s};
    case 20: return {8*sizeof(qz_blk_iq4_nl),qz_decode_iq4_nl};
    case 21: return {sizeof(qz_blk_iq3_s),qz_decode_iq3_s};
    case 22: return {sizeof(qz_blk_iq2_s),qz_decode_iq2_s};
    case 23: return {sizeof(qz_blk_iq4_xs),qz_decode_iq4_xs};
    case 29: return {sizeof(qz_blk_iq1_m),qz_decode_iq1_m};
    case 30: return {512,decode_bf16};
    default: return {0,nullptr};
    }
}

using WordLanes=uint32_t __attribute__((ext_vector_type(32)));
using HalfLanes=uint16_t __attribute__((ext_vector_type(32)));

// Apply the vendor binary16 round-to-nearest-even rule to 32 decoded values per HVX vector.
WordLanes half_words(WordLanes bits) {
    using U=WordLanes;
    U magnitude=bits & 0x7fffffffu;
    U exponent=magnitude>>23;
    U shift=exponent<113u ? 126u-exponent : (U)13u;
    shift=shift>24u ? (U)24u : shift;
    U mantissa=(magnitude & 0x7fffffu) | 0x800000u;
    U rounded=(mantissa+(((U)1u<<(shift-1u))-1u)+((mantissa>>shift)&1u))>>shift;
    U half=exponent<113u ? rounded : (((exponent-112u)<<10)+rounded-0x400u);
    half=magnitude<=0x33000000u ? (U)0u : half;
    half=magnitude>=0x477ff000u ? (U)0x7c00u : half;
    half=magnitude>0x7f800000u ? (U)0x7e00u : half;
    return half|((bits>>16)&0x8000u);
}

void pack_half(const float *values,uint16_t *out) {
    WordLanes bits;
    memcpy(&bits,values,sizeof(bits));
    HalfLanes packed=__builtin_convertvector(half_words(bits),HalfLanes);
    memcpy(out,&packed,sizeof(packed));
}

using ByteBlock=uint8_t __attribute__((ext_vector_type(128)));

WordLanes q5_bytes(ByteBlock bytes,unsigned offset) {
#if defined(__HVX__)
    HVX_Vector group=Q6_V_vror_VR((HVX_Vector)bytes,offset);
    HVX_Vector halves=Q6_V_lo_W(Q6_Wuh_vunpack_Vub(group));
    return (WordLanes)Q6_V_lo_W(Q6_Wuw_vunpack_Vuh(halves));
#else
    WordLanes words;
    for (unsigned i=0;i<32;++i) words[i]=bytes[offset+i];
    return words;
#endif
}

WordLanes q5_half_words(WordLanes codes,float scale,float minimum) {
#if defined(__HVX__)
    HVX_Vector values=Q6_Vsf_equals_Vw((HVX_Vector)codes);
    HVX_Vector product=Q6_Vsf_vmpy_VsfVsf(values,Q6_V_vsplat_R(qz_bits_of(scale)));
    return half_words((WordLanes)Q6_Vsf_vsub_VsfVsf(product,Q6_V_vsplat_R(qz_bits_of(minimum))));
#else
    using Floats=float __attribute__((ext_vector_type(32)));
    Floats values=__builtin_convertvector(codes,Floats)*scale-minimum;
    WordLanes bits;
    memcpy(&bits,&values,sizeof(bits));
    return half_words(bits);
#endif
}

bool decode_q5_half(const uint8_t *raw,uint16_t *out) {
    uint16_t scale[2];
    memcpy(scale,raw,sizeof(scale));
    // Preserve the scalar decoder's NaN propagation for nonfinite model data.
    if ((scale[0]&0x7c00)==0x7c00 || (scale[1]&0x7c00)==0x7c00) return false;
    const float d=qz_h2f(scale[0]), dmin=qz_h2f(scale[1]);
    ByteBlock high_bytes,low_bytes;
    // The high-bit table and the following low-bit table both lie within this block.
    memcpy(&high_bytes,raw+offsetof(qz_blk_q5_k,qh),sizeof(high_bytes));
    memcpy(&low_bytes,raw+offsetof(qz_blk_q5_k,qs),sizeof(low_bytes));
    const WordLanes high=q5_bytes(high_bytes,0);
    for (unsigned group=0;group<8;group+=2) {
        WordLanes low=q5_bytes(low_bytes,16*group), halves[2];
        for (unsigned nibble=0;nibble<2;++nibble) {
            unsigned g=group+nibble;
            uint8_t sc,mn;
            qz_unpack_scale_min_6bit(raw+offsetof(qz_blk_q5_k,scales),g,&sc,&mn);
            WordLanes codes=((low>>(4*nibble))&15u) | (((high>>g)&1u)<<4);
            halves[nibble]=q5_half_words(codes,d*(float)sc,dmin*(float)mn);
        }
#if defined(__HVX__)
        HVX_Vector both=Q6_Vh_vpacke_VwVw((HVX_Vector)halves[1],(HVX_Vector)halves[0]);
        memcpy(out+group*32,&both,sizeof(both));
#else
        for (unsigned i=0;i<2;++i) {
            HalfLanes packed=__builtin_convertvector(halves[i],HalfLanes);
            memcpy(out+(group+i)*32,&packed,sizeof(packed));
        }
#endif
    }
    return true;
}

#include "compact_iq.hpp"

void decode_row(Format f,const uint8_t *raw,unsigned k,uint16_t *out) {
    float block[256];
    for (unsigned i=0;i<k;i+=256, raw+=f.block) {
        if (f.decode==qz_decode_q5_k && decode_q5_half(raw,out+i)) continue;
        if (f.decode==qz_decode_iq2_xxs && decode_iq_half<true>(raw,out+i)) continue;
        if (f.decode==qz_decode_iq3_s && decode_iq_half<false>(raw,out+i)) continue;
        if (f.decode==qz_decode_iq1_m && decode_iq1_m_half(raw,out+i)) continue;
        if (f.decode==qz_decode_iq2_xs && decode_iq2_xs_half(raw,out+i)) continue;
        f.decode(raw,block,256);
        for (unsigned j=0;j<256;j+=32) pack_half(block+j,out+i+j);
    }
}

