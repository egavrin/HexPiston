#ifndef QX_QSA_INDEX_H
#define QX_QSA_INDEX_H
#include "activation.h"

typedef struct { float score; unsigned group; } ranked_group;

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
                                       ranked_group *groups,unsigned full) {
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
        float scores[32] __attribute__((aligned(128)));
        qx_hvx_store(scores,sum);
        for (unsigned i=0;i<32 && b+i<full;++i)
            groups[b+i]=(ranked_group){scores[i],b+i};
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
                                           ranked_group *groups,unsigned full,
                                           float cutoff,float band) {
    unsigned changed=0;
    for (unsigned b=0;b<full;++b) {
        if (fabsf(groups[b].score-cutoff)>band) continue;
        const float *column=keys+(b/32)*128*32+b%32;
        float dots[4]={0},sum=0;
        for (unsigned d=0;d<128;++d)
            for (unsigned h=0;h<4;++h) dots[h]+=query[h*128+d]*column[d*32];
        for (unsigned h=0;h<4;++h) sum+=fmaxf(0,dots[h]);
        if (groups[b].score!=sum) { groups[b].score=sum; changed=1; }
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
static float select_groups(const ranked_group *groups,unsigned full,uint8_t *keep) {
    unsigned ordered=1;
    while (ordered<full && groups[ordered-1].score>=groups[ordered].score) ++ordered;
    if (ordered==full) {
        memset(keep,1,512);
        memset(keep+512,0,full-512);
        return groups[511].score;
    }
    uint32_t cutoff=0;
    unsigned rank=512;
    /* Find the cutoff score one byte at a time, from the highest byte. */
    for (unsigned shift=32;shift;) {
        shift-=8;
        unsigned counts[256]={0};
        for (unsigned b=0;b<full;++b) {
            uint32_t byte=(group_score_key(groups[b].score)^cutoff)>>shift;
            if (byte<256) ++counts[byte];
        }
        unsigned byte=255;
        while (rank>counts[byte]) rank-=counts[byte--];
        cutoff|=(uint32_t)byte<<shift;
    }
    /* The original group order gives priority to lower IDs at the cutoff. */
    for (unsigned b=0;b<full;++b) {
        uint32_t score=group_score_key(groups[b].score);
        if (score==cutoff && rank) { keep[b]=1; --rank; }
        else keep[b]=score>cutoff;
    }
    float threshold;
    memcpy(&threshold,&cutoff,sizeof(threshold));
    return threshold;
}

static void qsa_keep_groups(const float *query,const float *index,unsigned full,
                            ranked_group *groups,uint8_t *keep) {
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
        groups[b]=(ranked_group){sum,b};
    }
    select_groups(groups,full,keep);
#endif
}
#endif
