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

struct DenseScale { WordLanes significand, exponent, sign; };

static DenseScale dense_scale(const uint8_t *block,unsigned lanes) {
    WordLanes scale=dense_plane(block,lanes,0)|(dense_plane(block,lanes,1)<<8);
    WordLanes exp=(scale>>10)&31u,mant=scale&1023u;
    return {exp!=0u ? mant|1024u : mant,exp!=0u ? exp : (WordLanes)1u,scale&0x8000u};
}

static DenseInts dense_iq4_multiplier(WordLanes hi,WordLanes lo) {
    return (DenseInts)((lo&15u)|((hi&3u)<<4))-32;
}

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

static auto dense_quant_bits(DenseScale scale,DenseInts multiplier) {
    WordLanes sign=scale.sign^((WordLanes)(multiplier>>31)&0x8000u);
    WordLanes factor=scale.significand*(WordLanes)(multiplier<0?-multiplier:multiplier);
    return [=](DenseInts code) {
        WordLanes product=factor*(WordLanes)(code<0?-code:code);
        // The quant sign can cancel the scale sign, including for a zero product.
        return dense_half(product,scale.exponent)|(sign^((WordLanes)(code>>31)&0x8000u));
    };
}

#if defined(__HVX__)
static HVX_Vector dense_iq4_table() {
    // Selector zero reads the even bytes of the table vector.
    alignas(128) int8_t entries[128]={};
    for (unsigned i=0;i<16;++i) entries[2*i]=qz_iq4_values[i];
    HVX_Vector table;
    memcpy(&table,entries,sizeof(table));
    return table;
}

template<class Bits,class Consumer>
static inline void dense_iq4_pairs(const uint8_t *quants,HVX_Vector table,HVX_Vector mask,
                                   Bits bits,Consumer consume) {
    for (unsigned d=0;d<16;d+=4) {
        HVX_Vector bytes;
        memcpy(&bytes,quants+32*d,sizeof(bytes));
        for (unsigned nibble=0;nibble<2;++nibble) {
            HVX_Vector indices=nibble?Q6_Vub_vlsr_VubR(bytes,4):Q6_V_vand_VV(bytes,mask);
            HVX_VectorPair codes=Q6_Wh_vunpack_Vb(Q6_Vb_vlut32_VbVbI(indices,table,0));
            HVX_VectorPair first=Q6_Ww_vunpack_Vh(Q6_V_lo_W(codes));
            consume(d+16*nibble,bits((DenseInts)Q6_V_lo_W(first))|(bits((DenseInts)Q6_V_hi_W(first))<<16));
            HVX_VectorPair second=Q6_Ww_vunpack_Vh(Q6_V_hi_W(codes));
            consume(d+16*nibble+2,bits((DenseInts)Q6_V_lo_W(second))|(bits((DenseInts)Q6_V_hi_W(second))<<16));
        }
    }
}

static void dense_iq4_block(const uint8_t *block,uint16_t *out) {
    DenseScale scale=dense_scale(block,32);
    HVX_Vector table=dense_iq4_table(),mask=Q6_V_vsplat_R(0x0f0f0f0f);
    const uint8_t *quants=block+32*8;
    out=(uint16_t *)__builtin_assume_aligned(out,128);
    for (unsigned h=0;h<2;++h) {
        WordLanes hi=dense_plane(block,32,2+h);
        for (unsigned l=0;l<2;++l) {
            WordLanes lo=dense_plane(block,32,4+2*h+l);
            for (unsigned g=0;g<2;++g) {
                auto bits=dense_quant_bits(scale,dense_iq4_multiplier(hi,lo));
                dense_iq4_pairs(quants,table,mask,bits,
                                [&](unsigned d,WordLanes pair) { memcpy(out+32*d,&pair,sizeof(pair)); });
                quants+=32*16;
                out+=1024;
                hi>>=2;
                lo>>=4;
            }
        }
    }
}
#endif

template<bool StoreTile=false,class Consumer>
static inline void dense_pairs(unsigned type,const uint8_t *block,unsigned lanes,unsigned group,Consumer consume) {
    DenseInts multiplier=(DenseInts)1;
    if (type==23) {
        WordLanes hi=dense_plane(block,lanes,2+group/4);
        WordLanes lo=dense_plane(block,lanes,4+group/2);
        multiplier=dense_iq4_multiplier(hi>>(2*(group%4)),lo>>(4*(group%2)));
    }
    auto bits=dense_quant_bits(dense_scale(block,lanes),multiplier);
#if defined(__HVX__)
    // Tile stores can visit the paired depths out of order.
    if (StoreTile && type==23 && lanes==32) {
        dense_iq4_pairs(block+32*(8+16*group),dense_iq4_table(),Q6_V_vsplat_R(0x0f0f0f0f),bits,consume);
        return;
    }
#endif
    for (unsigned d=0;d<32;d+=2) {
        WordLanes pair={};
        for (unsigned j=0;j<2;++j) {
            unsigned x=d+j;
            WordLanes q=dense_plane(block,lanes,type==8?2+x:8+16*group+x%16);
            DenseInts code=type==8 ? (DenseInts)(q<<24)>>24 : dense_iq4((q>>(4*(x/16)))&15u);
            pair|=bits(code)<<(16*j);
        }
        consume(d,pair);
    }
}
#if defined(__HVX__)
template<bool Narrow=false>
static void dense_q8_half_tile(const uint8_t *block,uint16_t *out) {
    HVX_Vector scales;
    if (Narrow) {
        HVX_Vector bytes;
        memcpy(&bytes,block,sizeof(bytes));
        // Duplicate each scale byte, then interleave the low and high byte planes.
        scales=Q6_Vb_vshuff_Vb(Q6_V_lo_W(Q6_W_vshuff_VVR(bytes,bytes,-1)));
        out=(uint16_t *)__builtin_assume_aligned(out,128);
    } else {
        WordLanes scale=dense_plane(block,32,0)|(dense_plane(block,32,1)<<8);
        scales=(HVX_Vector)(scale|(scale<<16));
    }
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
#if defined(__HVX__)
    if (type==8 && lanes==32) {
        dense_q8_half_tile(block,out);
        return;
    }
#endif
    dense_pairs<true>(type,block,lanes,group,[&](unsigned d,WordLanes pair) {
        memcpy(out+32*d,&pair,sizeof(pair));
        if (lanes<32) memset(out+32*d+lanes*2,0,(32-lanes)*4);
    });
}
