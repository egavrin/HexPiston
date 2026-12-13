/* qx_int_quantize (HVX) against qx_int_quantize_scalar, bit for bit, on random, edge and non-finite rows.
   qx_rows_same against memcmp with one changed byte at each position.
   Also prints the simulator packets of both for k=512, k=2048 and the draft FFN width. */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_sim_timer.h>
#include "int_row.h"
#include "row_cache.h"

static qx_int_row actual, expected;
static uint16_t input[QX_INT_ROW_K+64];
static unsigned failures;

/* The simulator without --timing runs one thread and counts three processor cycles per packet. */
static uint64_t packets(void) { return hexagon_sim_read_pcycles()/3; }

static uint32_t state = 12345;
static uint32_t next(void) { state = state*1664525u + 1013904223u; return state; }

/* Compare the fields that k values write. */
static void check(const uint16_t *in, unsigned k, const char *name) {
    memset(&actual, 0x5a, sizeof(actual));
    memset(&expected, 0xa5, sizeof(expected));
    int a = qx_int_quantize(in, k, &actual), e = qx_int_quantize_scalar(in, k, &expected);
    int same = a == e;
    if (same && !e) {
        same &= !memcmp(actual.q, expected.q, k);
        same &= !memcmp(actual.qp, expected.qp, k);
        same &= !memcmp(actual.scale, expected.scale, (k+255)/256*4);
        same &= !memcmp(actual.usum, expected.usum, k/32*8);
        same &= !memcmp(actual.uhalf, expected.uhalf, k/32*8);
        same &= !memcmp(actual.bias, expected.bias, k/32*8);
    }
    if (!same) {
        ++failures;
        printf("FAIL %s k=%u rc=%d/%d\n", name, k, a, e);
    }
}

static uint16_t finite_bits(void) {
    for (;;) {
        uint16_t h = next() >> 16;
        if ((h & 0x7c00) != 0x7c00) return h;
    }
}

/* Every denominator the v81 common scale can encounter, including
   half subnormals and all eight units. Use scalar division as oracle. */
static void check_inverses(void) {
    unsigned checked=0;
    for (unsigned u=1;u<=8;++u) for (unsigned base=0;base<0x7c00;base+=32) {
        float d[32],ref[32],out[32];
        for (unsigned i=0;i<32;++i) {
            uint16_t bits=base+i;
            __fp16 h;
            memcpy(&h,&bits,2);
            d[i]=(float)h*(float)u;
            ref[i]=bits?1016.0f/d[i]:0.0f;
        }
        HVX_Vector v=qx_int_inverse_hvx(qx_int_load(d));
        memcpy(out,&v,sizeof(out));
        if (memcmp(ref,out,sizeof(out))) {
            if (!failures) printf("FAIL inverse base=0x%04x unit=%u\\n",base,u);
            ++failures;
        }
        checked+=32;
    }
    printf("inverse denominators=%u failures=%u\\n",checked,failures);
}
static void check_units(void) {
    /* The last group sets the peak. Seven preceding groups sit exactly
       on, one half step below or one half step above an eighth of it. */
    for (unsigned e=0;e<=30;++e) for (int shift=-1;shift<=1;++shift) {
        for (unsigned b=0;b<4;++b) {
            uint16_t peak=(e<<10)+(e==0?8:8*33*b);
            __fp16 h;
            memcpy(&h,&peak,2);
            for (unsigned g=0;g<8;++g) {
                __fp16 x=(__fp16)((float)h*((g+1)*0.125f));
                uint16_t v;
                memcpy(&v,&x,2);
                if (g!=7) v=(uint16_t)(v+shift);
                for (unsigned i=0;i<32;++i) input[256*b+32*g+i]=(i&1)?v:(v|0x8000u);
            }
        }
        check(input,1024,"eighth boundary");
    }
    for (unsigned groups=1;groups<=32;++groups) {
        for (unsigned i=0;i<32*groups;++i) input[1+i]=(i*73+groups*17)%0x7c00;
        input[1+32*groups]=0x7c00;
        check(input+1,32*groups,"unaligned tail");
    }
}

int main(void) {
    check_inverses();
    check_units();
    static const unsigned ks[] = {32, 64, 96, 512, 992, 1024, 1056, 2048, 3072, 4096, 8192, 6144};
    unsigned rows = 0;
    for (unsigned t = 0; t < sizeof(ks)/sizeof(ks[0]); ++t) {
        unsigned k = ks[t];
        for (unsigned r = 0; r < 6; ++r, ++rows) {
            /* Any finite bits, activations near one, wide ranges by group, and one large value per group. */
            for (unsigned i = 0; i < k; ++i) {
                uint16_t h = finite_bits();
                if (r == 1) h = (h & 0x83ff) | 0x3800;
                if (r == 2) h = (h & 0x83ff) | ((i/32 % 30 + 1) << 10);
                if (r == 3) h = i % 32 == 7 ? 0x7bff : (h & 0x83ff) | 0x0400;
                if (r == 4) h = i % 32 < 31 ? (uint16_t)(h & 0x83ff) : 0x3c00;
                if (r == 5) h = (h & 0x83ff) | ((next() >> 28) + 8) << 10;
                input[i] = h;
            }
            /* Unaligned input on odd rows. */
            uint16_t *at = r % 2 ? input + 1 : input;
            if (r % 2) memmove(at, input, 2*k);
            check(at, k, "random");
        }
    }
    /* Zero groups, negative zeros, subnormals, the largest values, equal values. */
    for (unsigned i = 0; i < 2048; ++i) {
        unsigned g = i/32;
        input[i] = g % 6 == 0 ? 0 : g % 6 == 1 ? 0x8000 : g % 6 == 2 ? (uint16_t)(i % 3) : g % 6 == 3 ? 0x7bff :
                   g % 6 == 4 ? 0xfbff : 0x3c00 ^ (i & 0x8000);
    }
    check(input, 2048, "edge");
    /* Every finite binary16 value in some group. */
    for (unsigned base = 0; base < 65536; base += 8192) {
        unsigned n = 0;
        for (unsigned h = base; h < base+8192; ++h)
            if ((h & 0x7c00) != 0x7c00) input[n++] = (uint16_t)h;
        while (n % 32) input[n++] = 0;
        check(input, n, "all");
    }
    /* A non-finite value in the first, a middle and the last block. */
    static const uint16_t bad[] = {0x7c00, 0xfc00, 0x7e00, 0xfd01};
    for (unsigned b = 0; b < 4; ++b) {
        for (unsigned at = 0; at < 4096; at += 1365) {
            for (unsigned i = 0; i < 4096; ++i) input[i] = finite_bits() & 0xbfff;
            input[at] = bad[b];
            check(input, 4096, "non-finite");
        }
    }
    // Collapse, saturation and a zero block in the draft down projection.
    for (unsigned i=0; i<6144; ++i)
        input[i]=i<256 ? 0 : i<512 ? 0x8000 : (i&1) ? 1 : 0x7bff;
    check(input, 6144, "draft");
    input[6143]=0x7c00;
    check(input, 6144, "draft non-finite");
    for (unsigned t = 0; t < 3; ++t) {
        unsigned k = t==0 ? 512 : t==1 ? 2048 : 6144;
        for (unsigned i = 0; i < k; ++i) input[i] = (finite_bits() & 0x83ff) | 0x3400;
        uint64_t s0 = packets();
        qx_int_quantize_scalar(input, k, &expected);
        uint64_t s1 = packets();
        qx_int_quantize(input, k, &actual);
        uint64_t s2 = packets();
        printf("quantize k=%u scalar_packets=%llu hvx_packets=%llu\n", k, (unsigned long long)(s1-s0),
               (unsigned long long)(s2-s1));
    }
    static uint8_t a[4224], b[4224];
    for (unsigned i = 0; i < sizeof(a); ++i) a[i] = b[i] = next() >> 24;
    unsigned compares = 0;
    for (unsigned size = 1000; size <= 4097; size += 3097)
        for (unsigned skew = 0; skew < 2; ++skew)
            for (unsigned at = 0; at < size; ++at, ++compares) {
                failures += !qx_rows_same(a + skew, b + skew, size);
                b[skew + at] ^= 0x10;
                failures += qx_rows_same(a + skew, b + skew, size);
                b[skew + at] ^= 0x10;
            }
    printf("rows_same compares=%u\n", compares);
    printf("int-quantize rows=%u failures=%u\n", rows, failures);
    return failures != 0;
}
