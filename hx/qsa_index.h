#ifndef QX_QSA_INDEX_H
#define QX_QSA_INDEX_H
#include "activation.h"

#if defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ >= 81 && defined(__HVX__)
/* Score 32 complete four-token groups together. The last vector can contain
   padding or old speculative keys. Only the committed prefix is emitted.
   Unlike reducing across d, vectorizing across groups preserves dot order. */
static inline unsigned qx_qsa_index_floats(unsigned limit) {
    return ((limit+127)/128)*32*128;
}
static inline void qx_qsa_index_store(float *keys,unsigned group,const float *key) {
    float *column=keys+(group/32)*128*32+group%32;
    for (unsigned d=0;d<128;++d) column[d*32]=key[d];
}
static inline float qx_qsa_index_scores(const float *query,const float *keys,
                                       float *groups,unsigned full) {
    HVX_Vector largest=Q6_V_vzero();
    for (unsigned b=0;b<full;b+=32) {
        HVX_Vector zero=Q6_V_vzero(),a=zero,c=zero,e=zero,f=zero,norm=zero;
        const float *tile=keys+b*128;
        for (unsigned d=0;d<128;++d) {
            HVX_Vector k=qx_hvx_load(tile+d*32);
            norm=Q6_Vsf_vadd_VsfVsf(norm,Q6_Vsf_vmpy_VsfVsf(k,k));
            a=Q6_Vsf_vadd_VsfVsf(a,Q6_Vsf_vmpy_VsfVsf(qx_hvx_float(query[d]),k));
            c=Q6_Vsf_vadd_VsfVsf(c,Q6_Vsf_vmpy_VsfVsf(qx_hvx_float(query[128+d]),k));
            e=Q6_Vsf_vadd_VsfVsf(e,Q6_Vsf_vmpy_VsfVsf(qx_hvx_float(query[256+d]),k));
            f=Q6_Vsf_vadd_VsfVsf(f,Q6_Vsf_vmpy_VsfVsf(qx_hvx_float(query[384+d]),k));
        }
        largest=Q6_Vsf_vmax_VsfVsf(largest,norm);
        HVX_Vector sum=Q6_Vsf_vmax_VsfVsf(zero,a);
        sum=Q6_Vsf_vadd_VsfVsf(sum,Q6_Vsf_vmax_VsfVsf(zero,c));
        sum=Q6_Vsf_vadd_VsfVsf(sum,Q6_Vsf_vmax_VsfVsf(zero,e));
        sum=Q6_Vsf_vadd_VsfVsf(sum,Q6_Vsf_vmax_VsfVsf(zero,f));
        unsigned n=full-b<32?full-b:32;
        memcpy(groups+b,&sum,n*sizeof(float));
    }
    /* Bound the search band by Cauchy-Schwarz. Allow 1e-4 of the
       absolute-product sum for 128 separately rounded vector products
       and additions versus scalar FMAs, including the four-head sum.
       Padding or old suffixes can only widen the band. */
    for (unsigned step=64;step>=4;step>>=1)
        largest=Q6_Vsf_vmax_VsfVsf(largest,Q6_V_vror_VR(largest,step));
    float k2,q2=0;
    memcpy(&k2,&largest,4);
    for (unsigned i=0;i<512;++i) q2+=query[i]*query[i];
    float error=0.0002f*sqrtf(q2)*sqrtf(k2)+1e-30f;
    return isfinite(error)?error:INFINITY;
}
static inline unsigned qx_qsa_index_refine(const float *query,const float *keys,
                                           float *groups,unsigned full,
                                           float cutoff,float band) {
    unsigned changed=0;
    for (unsigned b=0;b<full;++b) {
        if (fabsf(groups[b]-cutoff)>band) continue;
        const float *column=keys+(b/32)*128*32+b%32;
        float dots[4]={0},sum=0;
        for (unsigned d=0;d<128;++d)
            for (unsigned h=0;h<4;++h) dots[h]+=query[h*128+d]*column[d*32];
        for (unsigned h=0;h<4;++h) sum+=fmaxf(0,dots[h]);
        if (groups[b]!=sum) { groups[b]=sum; changed=1; }
    }
    return changed;
}
#else
static inline unsigned qx_qsa_index_floats(unsigned limit) { return (limit+3)/4*128; }
static inline void qx_qsa_index_store(float *keys,unsigned group,const float *key) {
    memcpy(keys+group*128,key,128*sizeof(*key));
}
#endif

static uint32_t group_score_key(float score) {
    uint32_t bits;
    memcpy(&bits,&score,sizeof(bits));
    /* QSA sums nonnegative scores. Both signed zeros have the same rank. */
    return bits & UINT32_C(0x7fffffff);
}
static float select_groups(const float *groups,unsigned full,uint8_t *keep) {
    unsigned ordered=1;
    while (ordered<full && groups[ordered-1]>=groups[ordered]) ++ordered;
    if (ordered==full) {
        memset(keep,1,512);
        memset(keep+512,0,full-512);
        return groups[511];
    }
    uint32_t cutoff=0;
    unsigned rank=512;
#if defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ >= 81 && defined(__HVX__)
    const HVX_Vector one=Q6_V_vsplat_R(1),positive=Q6_V_vsplat_R(0x7fffffff);
    unsigned tiles=full/32;
    HVX_Vector tail=Q6_V_vzero();
    memcpy(&tail,groups+tiles*32,(full%32)*sizeof(*groups));
    tail=Q6_V_vand_VV(tail,positive);
#endif
    /* Find the largest nonnegative FP32 key with at least 512 scores at or
       above it. The last rejected key is cutoff+1, so its count tells
       us how many of the 512 places are already taken before ties. */
    for (unsigned bit=1u<<30;bit;bit>>=1) {
        uint32_t trial=cutoff|bit;
#if defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ >= 81 && defined(__HVX__)
        HVX_Vector limit=Q6_V_vsplat_R(trial-1);
        HVX_Vector count=Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(tail,limit),1);
        for (unsigned i=0;i<tiles;++i) {
            HVX_Vector v=Q6_V_vand_VV(qx_hvx_load(groups+i*32),positive);
            count=Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VuwVuw(v,limit),count,one);
        }
        for (unsigned step=64;step>=4;step>>=1)
            count=Q6_Vw_vadd_VwVw(count,Q6_V_vror_VR(count,step));
        unsigned n=Q6_R_vextract_VR(count,0);
#else
        unsigned n=0;
        for (unsigned i=0;i<full;++i) n+=group_score_key(groups[i])>=trial;
#endif
        if (n>=512) cutoff=trial;
        else rank=512-n;
    }
    /* The original group order gives priority to lower IDs at the cutoff. */
    for (unsigned b=0;b<full;++b) {
        uint32_t score=group_score_key(groups[b]);
        if (score==cutoff && rank) { keep[b]=1; --rank; }
        else keep[b]=score>cutoff;
    }
    float threshold;
    memcpy(&threshold,&cutoff,sizeof(threshold));
    return threshold;
}

static void qsa_keep_groups(const float *query,const float *index,unsigned full,
                            float *groups,uint8_t *keep) {
    if (full<=512) { memset(keep,1,full); return; }
#if defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ >= 81 && defined(__HVX__)
    float error=qx_qsa_index_scores(query,index,groups,full);
    float cutoff=select_groups(groups,full,keep);
    /* A score outside this band cannot exchange rank with one across
       the cutoff. Re-evaluate ambiguous scores using the scalar FMAs. */
    if (qx_qsa_index_refine(query,index,groups,full,cutoff,2*error))
        select_groups(groups,full,keep);
#else
    for (unsigned b=0;b<full;++b) {
        float sum=0;
        for (unsigned h=0;h<4;++h) {
            float dot=0;
            for (unsigned d=0;d<128;++d) dot+=query[h*128+d]*index[b*128+d];
            sum+=fmaxf(0,dot);
        }
        groups[b]=sum;
    }
    select_groups(groups,full,keep);
#endif
}
#endif
