#include <stdint.h>
#include <string.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

typedef uint32_t qsa_words __attribute__((ext_vector_type(32)));

static inline HVX_Vector qsa_half_payload(HVX_Vector decoded,HVX_Vector original) {
    qsa_words half=(qsa_words)original;
    HVX_Vector magnitude=(HVX_Vector)(half&0x7fffu);
    HVX_Vector payload=(HVX_Vector)(((half&0x8000u)<<16)|((half&0x03ffu)<<13)|0x7f800000u);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VuwVuw(magnitude,Q6_V_vsplat_R(0x7c00)),payload,decoded);
}

static inline void qsa_widen_values(float *decoded,const uint16_t *input) {
    for (unsigned d=0;d<256;d+=64) {
        HVX_Vector half;
        memcpy(&half,input+d,sizeof(half));
        HVX_VectorPair expanded=Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(half));
        /* HVX canonicalizes NaNs. Keep the payload and sign from the stored half. */
        HVX_VectorPair original=Q6_Wuw_vunpack_Vuh(half);
        HVX_Vector lo=qsa_half_payload(Q6_V_lo_W(expanded),Q6_V_lo_W(original));
        HVX_Vector hi=qsa_half_payload(Q6_V_hi_W(expanded),Q6_V_hi_W(original));
        memcpy(decoded+d,&lo,sizeof(lo));
        memcpy(decoded+d+32,&hi,sizeof(hi));
    }
}
