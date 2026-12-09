// One byte plane holds one GGUF block byte for each output channel.
static WordLanes dense_plane(const uint8_t *block,unsigned lanes,unsigned byte) {
    using Bytes=uint8_t __attribute__((ext_vector_type(32)));
    Bytes values={};
    const uint8_t *src=block+byte*lanes;
    if (lanes==32) memcpy(&values,src,32);
    else memcpy(&values,src,lanes);
    return __builtin_convertvector(values,WordLanes);
}
using DenseInts=int32_t __attribute__((ext_vector_type(32)));


static DenseInts dense_iq4(WordLanes code) {
    // Four consecutive signed table entries fit in one word.
    uint32_t table[4];
    memcpy(table,qz_iq4_values,sizeof(table));
    WordLanes selected=code<8u ? (code<4u ? (WordLanes)table[0] : (WordLanes)table[1]) :
                                 (code<12u ? (WordLanes)table[2] : (WordLanes)table[3]);
    return (DenseInts)((selected>>((code&3u)*8u))<<24)>>24;
}

// A finite binary16 scale times the integer quant is an exact multiple of 2^-24.
static WordLanes dense_half(WordLanes product,WordLanes exponent) {
#if defined(__HVX__)
    WordLanes leading=(WordLanes)Q6_Vuw_vcl0_Vuw((HVX_Vector)(product|1u));
#else
    WordLanes leading;
    for (unsigned i=0;i<32;++i) leading[i]=__builtin_clz(product[i]|1u);
#endif
    WordLanes normalized=product<<leading;
    WordLanes rounded=(normalized>>21)+((normalized&0x1fffffu)>0x100000u?1u:
                        ((normalized&0x1fffffu)==0x100000u ? ((normalized>>21)&1u) : 0u));
    WordLanes bias=exponent+31u-leading;
    WordLanes normal=((bias-11u)<<10)+rounded;
    normal=normal>0x7c00u ? (WordLanes)0x7c00u : normal;
    WordLanes half=bias<=10u ? product<<(exponent-1u) : normal;
    return product!=0u ? half : (WordLanes)0;
}
template<class Consumer>
static inline void dense_pairs(unsigned type,const uint8_t *block,unsigned lanes,unsigned group,Consumer consume) {
    WordLanes scale=dense_plane(block,lanes,0)|(dense_plane(block,lanes,1)<<8);
    WordLanes exp=(scale>>10)&31u,mant=scale&1023u;
    WordLanes significand=exp!=0u ? mant|1024u : mant;
    exp=exp!=0u ? exp : (WordLanes)1u;
    DenseInts multiplier=(DenseInts)1;
    if (type==23) {
        WordLanes hi=dense_plane(block,lanes,2+group/4);
        WordLanes lo=dense_plane(block,lanes,4+group/2);
        multiplier=(DenseInts)(((lo>>(4*(group%2)))&15u)|(((hi>>(2*(group%4)))&3u)<<4))-32;
    }
    WordLanes sgn=(scale&0x8000u)^((WordLanes)(multiplier>>31)&0x8000u);
    WordLanes factor=significand*(WordLanes)(multiplier<0?-multiplier:multiplier);
    for (unsigned d=0;d<32;d+=2) {
        WordLanes pair={};
        for (unsigned j=0;j<2;++j) {
            unsigned x=d+j;
            WordLanes q=dense_plane(block,lanes,type==8?2+x:8+16*group+x%16);
            DenseInts code=type==8 ? (DenseInts)(q<<24)>>24 : dense_iq4((q>>(4*(x/16)))&15u);
            WordLanes product=factor*(WordLanes)(code<0?-code:code);
            // The quant sign can cancel the scale sign, including for a zero product.
            WordLanes bits=dense_half(product,exp)|(sgn^((WordLanes)(code>>31)&0x8000u));
            pair|=bits<<(16*j);
        }
        consume(d,pair);
    }
}
#if defined(__HVX__) && QX_DENSE_Q8_HF_FAST == 1
static void dense_q8_half_tile(const uint8_t *block,uint16_t *out) {
    WordLanes scale=dense_plane(block,32,0)|(dense_plane(block,32,1)<<8);
    HVX_Vector scales=(HVX_Vector)(scale|(scale<<16));
    for (unsigned d=0;d<32;d+=4) {
        HVX_Vector codes;
        memcpy(&codes,block+32*(2+d),sizeof(codes));
        HVX_VectorPair expanded=Q6_Wh_vunpack_Vb(codes);
        for (unsigned half=0;half<2;++half) {
            HVX_Vector integers=half?Q6_V_hi_W(expanded):Q6_V_lo_W(expanded);
            HVX_Vector quant=Q6_Vh_vshuff_Vh(Q6_Vhf_vcvt_Vh(integers));
            HVX_Vector pair=Q6_Vhf_vmpy_VhfVhf(scales,quant);
            memcpy(out+32*(d+2*half),&pair,sizeof(pair));
        }
    }
}
#endif
static void dense_tile(unsigned type,const uint8_t *block,unsigned lanes,unsigned group,uint16_t *out) {
#if defined(__HVX__) && QX_DENSE_Q8_HF_FAST == 1
    if (type==8 && lanes==32) {
        dense_q8_half_tile(block,out);
        return;
    }
#endif
    dense_pairs(type,block,lanes,group,[&](unsigned d,WordLanes pair) {
        memcpy(out+32*d,&pair,sizeof(pair));
        if (lanes<32) memset(out+32*d+lanes*2,0,(32-lanes)*4);
    });
}
