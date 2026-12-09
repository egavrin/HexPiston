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
        memcpy(out+first*32,&lo,sizeof(lo));
        memcpy(out+first*32+64,&hi,sizeof(hi));
#else
        for (unsigned i=0;i<128;++i) {
            unsigned idx=((const uint8_t *)indices)[i];
            out[first*32+i]=table[2*(idx&31)+(idx>>5)];
        }
#endif
    }
    return true;
}
