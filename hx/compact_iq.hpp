// Lookup index bit 3 selects the sign. One byte holds the index for each weight.
struct IqSignIndices {
    uint64_t bits[256]={};
    constexpr IqSignIndices() {
        for (unsigned mask=0;mask<256;++mask)
            for (unsigned i=0;i<8;++i)
                bits[mask]|=(uint64_t)((mask>>i)&1u)<<(8*i+3);
    }
};
constexpr IqSignIndices iq_sign_indices;

void lookup_iq_half(const uint64_t (&indices)[16],const uint16_t (&table)[64],uint16_t *out) {
#if defined(__HVX__)
    HVX_Vector code,palette;
    memcpy(&code,indices,sizeof(code));
    memcpy(&palette,table,sizeof(palette));
    HVX_VectorPair result=Q6_Wh_vlut16_VbVhI(code,palette,0);
    result=Q6_Wh_vlut16or_WhVbVhI(result,code,palette,1);
    result=Q6_Wh_vlut16or_WhVbVhI(result,code,palette,2);
    result=Q6_Wh_vlut16or_WhVbVhI(result,code,palette,3);
    HVX_VectorPair ordered=Q6_W_vshuff_VVR(Q6_V_hi_W(result),Q6_V_lo_W(result),-2);
    HVX_Vector lo=Q6_V_lo_W(ordered),hi=Q6_V_hi_W(ordered);
    memcpy(out,&lo,sizeof(lo));
    memcpy(out+64,&hi,sizeof(hi));
#else
    for (unsigned i=0;i<128;++i) {
        unsigned idx=((const uint8_t *)indices)[i];
        out[i]=table[2*(idx&31)+(idx>>5)];
    }
#endif
}

template<bool iq2>
bool decode_iq_half(const uint8_t *raw,uint16_t *out) {
    uint16_t scale;
    memcpy(&scale,raw,sizeof(scale));
    if ((scale&0x7c00)==0x7c00) return false;
    float d=qz_h2f(scale);
    const uint64_t byte_ones=UINT64_C(0x0101010101010101);
    for (unsigned first=0;first<8;first+=4) {
        alignas(128) uint64_t indices[16];
        alignas(128) uint16_t table[64]={};
        for (unsigned local=0;local<4;++local) {
            unsigned group=first+local;
            const uint8_t *codes=raw+2+8*group;
            uint32_t meta;
            memcpy(&meta,codes+4,4);
            unsigned quant_scale=iq2 ? meta>>28 :
                (raw[offsetof(qz_blk_iq3_s,scales)+group/2]>>(4*(group%2)))&15u;
            float dl=iq2 ? d*(0.5f+(float)quant_scale)*0.25f : d*(float)(1+2*quant_scale);
            // vlut16 interleaves entries 0..31 with 32..63 in the table vector.
            unsigned base=(local%2)*32+local/2;
            for (unsigned i=0;i<(iq2?3u:8u);++i) {
                unsigned magnitude=iq2 ? (i==0?8u:i==1?25u:43u) : 1+2*i;
                uint16_t half=qz_f2h(dl*(float)magnitude);
                table[base+2*i]=half;
                table[base+2*i+16]=half^0x8000u;
            }
            for (unsigned s=0;s<4;++s) {
                uint64_t magnitudes;
                uint8_t signs;
                if (iq2) {
                    magnitudes=qz_grid_iq2_xxs[codes[s]];
                    signs=qz_sign_mask_from_bits((meta>>(7*s))&127u);
                } else {
                    unsigned hi=raw[offsetof(qz_blk_iq3_s,qh)+group]>>(2*s);
                    unsigned a=codes[2*s]|((hi&1u)<<8),b=codes[2*s+1]|((hi&2u)<<7);
                    magnitudes=qz_grid_iq3_s[a]|((uint64_t)qz_grid_iq3_s[b]<<32);
                    signs=raw[offsetof(qz_blk_iq3_s,signs)+4*group+s];
                }
                // IQ2 grid bytes are 8,25,43. IQ3 grid bytes are odd integers 1..15.
                uint64_t index=(magnitudes>>(iq2?4:1))&((iq2?3u:7u)*byte_ones);
                indices[4*local+s]=index|iq_sign_indices.bits[signs]|(local*16*byte_ones);
            }
        }
        lookup_iq_half(indices,table,out+first*32);
    }
    return true;
}

bool decode_iq2_xs_half(const uint8_t *raw,uint16_t *out) {
    uint16_t scale;
    memcpy(&scale,raw,sizeof(scale));
    if ((scale&0x7c00u)==0x7c00u) return false;
    const float d=qz_h2f(scale);
    const uint8_t *qs=raw+offsetof(qz_blk_iq2_xs,qs);
    const uint8_t *scales=raw+offsetof(qz_blk_iq2_xs,scales);
    const uint64_t byte_ones=UINT64_C(0x0101010101010101);
    for (unsigned first=0;first<16;first+=8) {
        alignas(128) uint64_t indices[16];
        alignas(128) uint16_t table[64]={};
        for (unsigned local=0;local<8;++local) {
            unsigned group=first+local;
            unsigned quant_scale=(scales[group/2]>>(4*(group&1u)))&15u;
            float dl=d*(0.5f+(float)quant_scale)*0.25f;
            // Each subgroup uses eight lookup entries. Bit 2 selects the sign.
            unsigned base=16*(local&3u)+(local>>2);
            const float magnitudes[]={8.0f,25.0f,43.0f};
            for (unsigned m=0;m<3;++m) {
                uint16_t half=qz_f2h(dl*magnitudes[m]);
                table[base+2*m]=half;
                table[base+2*m+8]=half^0x8000u;
            }
            uint16_t codes[2];
            memcpy(codes,qs+group*sizeof(codes),sizeof(codes));
            for (unsigned s=0;s<2;++s) {
                unsigned code=codes[s];
                uint64_t grid=qz_grid_iq2_xs[code&511u];
                uint8_t signs=qz_sign_mask_from_bits(code>>9);
                indices[2*local+s]=((grid>>4)&(3u*byte_ones))|
                                   (iq_sign_indices.bits[signs]>>1)|(8*local*byte_ones);
            }
        }
        lookup_iq_half(indices,table,out+first*16);
    }
    return true;
}

bool decode_iq1_m_half(const uint8_t *raw,uint16_t *out) {
    uint16_t scales[4];
    memcpy(scales,raw+offsetof(qz_blk_iq1_m,scales),sizeof(scales));
    uint16_t dh=(scales[0]>>12)|((scales[1]>>8)&0x00f0u)|
                ((scales[2]>>4)&0x0f00u)|(scales[3]&0xf000u);
    if ((dh&0x7c00u)==0x7c00u) return false;
    float d=qz_h2f(dh);
    alignas(128) uint16_t table[64]={};
    for (unsigned scale=0;scale<8;++scale) {
        float dl=d*(float)(2*scale+1);
        uint16_t small=qz_f2h(dl*0.125f);
        uint16_t lower=qz_f2h(dl*0.875f);
        uint16_t upper=qz_f2h(dl*1.125f);
        unsigned base=16*(scale&3u)+(scale>>2);
        // Grid bytes 0, 1, and -1 select entries 0, 1, and 3. Bit 2 selects negative delta.
        table[base]=small;
        table[base+2]=upper;
        table[base+6]=lower^0x8000u;
        table[base+8]=small^0x8000u;
        table[base+10]=lower;
        table[base+14]=upper^0x8000u;
    }
    const uint8_t *qs=raw+offsetof(qz_blk_iq1_m,qs);
    const uint8_t *qh=raw+offsetof(qz_blk_iq1_m,qh);
    const uint64_t byte_ones=UINT64_C(0x0101010101010101);
    for (unsigned first=0;first<4;first+=2) {
        alignas(128) uint64_t indices[16];
        for (unsigned local=0;local<8;++local) {
            unsigned scale=(scales[first+local/4]>>(3*(local%4)))&7u;
            unsigned high=*qh++;
            unsigned a=qs[0]|((high&7u)<<8);
            unsigned b=qs[1]|((high&0x70u)<<4);
            indices[2*local]=(qz_grid_iq1[a]&(3u*byte_ones))|((8*scale+((high>>1)&4u))*byte_ones);
            indices[2*local+1]=(qz_grid_iq1[b]&(3u*byte_ones))|((8*scale+((high>>5)&4u))*byte_ones);
            qs+=2;
        }
        lookup_iq_half(indices,table,out+first*64);
    }
    return true;
}
