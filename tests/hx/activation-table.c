/* Check both half lanes against the existing vector arithmetic. A full
   permutation reaches the last offset, all finite values and NaN payloads. */
#define QX_SIM_HMX
#include "standalone.inc"
#include "activation_table.h"

static uint16_t pairs[65536] __attribute__((aligned(128)));
static HVX_Vector expected[2048];
int main(void) {
    sim_enable_hmx();
    HVX_Vector *table=(HVX_Vector *)(vtcm+1048576);
    HVX_Vector *scratch=(HVX_Vector *)(vtcm+524288);
    for (unsigned i=0;i<65536;++i) pairs[i]=(uint16_t)(i*37129+551);
    for (int silu=0;silu<=1;++silu) {
        HVX_Vector quarter=qx_hvx_float(0.25f);
        for (unsigned i=0;i<1024;++i) {
            HVX_VectorPair z=Q6_Wsf_vcvt_Vhf(((HVX_Vector *)pairs)[i]);
            expected[2*i]=silu?qx_silu_hvx(Q6_V_lo_W(z)):Q6_Vsf_vmpy_VsfVsf(quarter,qx_sigmoid_hvx(Q6_V_lo_W(z)));
            expected[2*i+1]=silu?qx_silu_hvx(Q6_V_hi_W(z)):Q6_Vsf_vmpy_VsfVsf(quarter,qx_sigmoid_hvx(Q6_V_hi_W(z)));
        }
        for (unsigned workers=1;workers<=8;workers=workers==1?3:workers+5) {
            memset(table-1,0xa7,2050*sizeof(*table));
            memset(scratch-1,0xdb,34*sizeof(*scratch));
            unsigned long long t=hexagon_sim_read_pcycles();
            for (unsigned i=workers;i;--i) qx_gate_table(table,i-1,workers,silu);
            unsigned long long filled=hexagon_sim_read_pcycles()-t,total=0;
            for (unsigned i=0;i<1024;i+=16) {
                t=hexagon_sim_read_pcycles();
                for (unsigned j=0;j<16;++j)
                    qx_gate_pair(table,((HVX_Vector *)pairs)[i+j],scratch+2*j);
                __asm__ volatile("" ::: "memory");
                total+=hexagon_sim_read_pcycles()-t;
                assert(!memcmp(scratch,expected+2*i,32*sizeof(*scratch)));
            }
            for (unsigned i=0;i<128;++i) {
                assert(((uint8_t *)(table-1))[i]==0xa7 && ((uint8_t *)(table+2048))[i]==0xa7);
                assert(((uint8_t *)(scratch-1))[i]==0xdb && ((uint8_t *)(scratch+32))[i]==0xdb);
            }
            printf("PASS gate lookup silu=%d half_patterns=65536 workers=%u build=%llu gather=%llu\n",silu,workers,filled,total);
        }
    }
    return 0;
}
