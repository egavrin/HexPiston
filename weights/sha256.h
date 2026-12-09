#pragma once
#include "vendor/picosha2.h"
#include <array>
#include <cstdint>
#include <cstring>

#if defined(__clang__) && defined(__aarch64__) && (defined(__linux__) || defined(__APPLE__))
#include <arm_neon.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#else
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#define QX_ARM_SHA256 1
#endif

namespace qx_sha256 {
inline bool available() {
#if defined(QX_ARM_SHA256) && defined(__APPLE__)
    int enabled = 0;
    size_t size = sizeof(enabled);
    return sysctlbyname("hw.optional.arm.FEAT_SHA256", &enabled, &size, nullptr, 0) == 0 && enabled;
#elif defined(QX_ARM_SHA256)
    return (getauxval(AT_HWCAP) & HWCAP_SHA2) != 0;
#else
    return false;
#endif
}

#ifdef QX_ARM_SHA256
// Keep SHA instructions inside this function. Baseline callers also run on CPUs without SHA2.
__attribute__((target("sha2"),noinline))
inline void blocks(std::array<uint32_t,8> &state, const uint8_t *data, size_t count) {
    static const auto constants = [] {
        std::array<uint32_t,64> k{};
        std::copy_n(picosha2::detail::add_constant,k.size(),k.begin());
        return k;
    }();
    uint32x4_t abcd = vld1q_u32(state.data()), efgh = vld1q_u32(state.data()+4);
    for (size_t b=0; b<count; ++b, data+=64) {
        uint32x4_t start_abcd=abcd, start_efgh=efgh, w[4];
        for (unsigned i=0; i<4; ++i)
            w[i]=vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data+16*i)));
        #pragma clang loop unroll(full)
        for (unsigned g=0; g<16; ++g) {
            unsigned i=g%4;
            uint32x4_t wk=vaddq_u32(w[i],vld1q_u32(constants.data()+4*g));
            uint32x4_t previous=abcd;
            abcd=vsha256hq_u32(abcd,efgh,wk);
            efgh=vsha256h2q_u32(efgh,previous,wk);
            if (g<12)
                w[i]=vsha256su1q_u32(vsha256su0q_u32(w[i],w[(i+1)%4]),w[(i+2)%4],w[(i+3)%4]);
        }
        abcd=vaddq_u32(abcd,start_abcd);
        efgh=vaddq_u32(efgh,start_efgh);
    }
    vst1q_u32(state.data(),abcd);
    vst1q_u32(state.data()+4,efgh);
}
#endif

// The caller reads exactly n bytes or throws. Each nonfinal chunk contains whole blocks.
template<class Read>
std::string digest(uint64_t size, Read read, bool hardware) {
    constexpr size_t chunk=1024*1024;
    std::vector<uint8_t> buffer(std::min<uint64_t>(size,chunk));
#ifdef QX_ARM_SHA256
    if (hardware) {
        std::array<uint32_t,8> state{};
        std::copy_n(picosha2::detail::initial_message_digest,state.size(),state.begin());
        size_t tail=size%64;
        std::array<uint8_t,128> padding{};
        for (uint64_t pos=0; pos<size;) {
            size_t n=std::min<uint64_t>(size-pos,chunk);
            read(pos,buffer.data(),n);
            blocks(state,buffer.data(),n/64);
            if (n%64) memcpy(padding.data(),buffer.data()+n-tail,tail);
            pos+=n;
        }
        padding[tail]=0x80;
        size_t final_bytes=tail<56 ? 64 : 128;
        uint64_t bits=__builtin_bswap64(size*8);
        memcpy(padding.data()+final_bytes-8,&bits,8);
        blocks(state,padding.data(),final_bytes/64);
        for (auto &word : state) word=__builtin_bswap32(word);
        auto *bytes=reinterpret_cast<const uint8_t *>(state.data());
        return picosha2::bytes_to_hex_string(bytes,bytes+32);
    }
#else
    (void)hardware;
#endif
    picosha2::hash256_one_by_one hash;
    for (uint64_t pos=0; pos<size;) {
        size_t n=std::min<uint64_t>(size-pos,chunk);
        read(pos,buffer.data(),n);
        hash.process(buffer.begin(),buffer.begin()+n);
        pos+=n;
    }
    hash.finish();
    return picosha2::get_hash_hex_string(hash);
}
}

#undef QX_ARM_SHA256
