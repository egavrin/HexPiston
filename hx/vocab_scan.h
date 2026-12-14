#ifndef QX_VOCAB_SCAN_H
#define QX_VOCAB_SCAN_H
#include "activation.h"
#include "qx_dflash.h"

/* Fifteen out of sixteen candidates usually survive many whole windows.
   Reject a block only if all scores are finite and none can enter the
   running list. Integer order also handles subnormals. +0 following -0
   may request a harmless extra scalar scan. */
static inline int qx_vocab_skip(const float *scores,unsigned n,float cutoff) {
#if defined(__HVX__)
    if (n && !(n%32)) {
        const HVX_Vector magnitude=Q6_V_vsplat_R(INT32_MAX);
        HVX_Vector large=Q6_V_vzero(),top=Q6_V_vsplat_R(INT32_MIN);
        for (unsigned i=0;i<n;i+=32) {
            HVX_Vector v=qx_hvx_load(scores+i);
            HVX_Vector mask=Q6_V_vand_VV(Q6_Vw_vasr_VwR(v,31),magnitude);
            top=Q6_Vw_vmax_VwVw(top,Q6_V_vxor_VV(v,mask));
            large=Q6_Vw_vmax_VwVw(large,Q6_V_vand_VV(v,magnitude));
        }
        int32_t bits;
        memcpy(&bits,&cutoff,sizeof(bits));
        if (bits<0) bits^=INT32_MAX;
        HVX_Vector possible=Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(top,Q6_V_vsplat_R(bits)),-1);
        HVX_Vector bad=Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(large,Q6_V_vsplat_R(0x7f7fffff)),-1);
        HVX_Vector flags=Q6_V_vor_VV(possible,bad);
        for (unsigned step=64;step>=4;step/=2) flags=Q6_V_vor_VV(flags,Q6_V_vror_VR(flags,step));
        return !Q6_R_vextract_VR(flags,0);
    }
#else
    (void)scores;(void)n;(void)cutoff;
#endif
    return 0;
}

static inline int qx_vocab_argmax(float *best,uint32_t *token,unsigned first,const float *scores,unsigned count) {
    if (!first) *best=-INFINITY;
    if (qx_vocab_skip(scores,count,*best)) return 0;
    for (unsigned j=0;j<count;++j) {
        float v=scores[j];
        if (!isfinite(v)) return -1;
        if (v>*best) { *best=v;*token=first+j; }
    }
    return 0;
}

/* Scan in vocabulary order so equal scores keep the lower token ID. */
static inline int df_top(qx_df_candidates *row,unsigned first,const float *scores,unsigned count) {
    if (!first) for (unsigned k=0;k<QX_DF_TOP;++k) row->logits[k]=-INFINITY;
    for (unsigned at=0;at<count;at+=256) {
        unsigned end=count-at<256?count:at+256;
        if (qx_vocab_skip(scores+at,end-at,row->logits[QX_DF_TOP-1])) continue;
        for (unsigned j=at;j<end;++j) {
            float score=scores[j];
            if (!isfinite(score)) return -1;
            if (score<=row->logits[QX_DF_TOP-1]) continue;
            unsigned k=QX_DF_TOP-1;
            while (k && score>row->logits[k-1]) {
                row->logits[k]=row->logits[k-1];row->ids[k]=row->ids[k-1];--k;
            }
            row->logits[k]=score;row->ids[k]=first+j;
        }
    }
    return 0;
}
#endif
