#ifndef QX_INT_FIXTURE_H
#define QX_INT_FIXTURE_H
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "int_row.h"

/* Shared parts of the integer kernel tests: six FP16 input rows and the row error check. */
enum { INT_INPUTS=6 };
/* Bounds against the FP16 input. One 8-bit pass (the second residual pass is gone) measured 3e-3 to 5.3e-3
   on the uniform rows (0, 1, 5), the Q5_K head the highest. Rows 3 (heavy-tailed) and 4 (one outlier in each
   group, so a scale for each 32 gives the same codes) have more 8-bit noise. Row 2 is exact in 8 bits. */
static const double int_limit[INT_INPUTS]={0.006,0.006,0.00001,0.015,0.015,0.006};
/* Bound against the quantized activations: only the float epilogue rounds. */
static const double int_exact_limit=0.00001;

static inline uint32_t lcg(uint32_t *state) { return *state=*state*1664525u+1013904223u; }

static inline uint16_t half(float value) {
    __fp16 h=(__fp16)value;
    uint16_t bits;
    memcpy(&bits,&h,sizeof(bits));
    return bits;
}

static inline float single(uint16_t bits) {
    __fp16 h;
    memcpy(&h,&bits,sizeof(h));
    return (float)h;
}

static inline void int_inputs(uint32_t *state,unsigned k,uint16_t *input) {
    for (unsigned i=0;i<k;++i) {
        float random=((int)(lcg(state)>>16)-32768)/4096.0f;
        /* Row 1 has a zero group and a group with one nonzero value. */
        float sparse=i/32==2 ? 0 : i==5*32+7 ? 3.0f : i/32==5 ? 0 : random;
        input[i]=half(random);
        input[k+i]=half(sparse);
        /* Row 2 has only full-scale values. */
        input[2*k+i]=half(i/32==8 ? 1.5f : i%3 ? 1.5f : -1.5f);
    }
    /* Rows 3 to 5 use their own sequence, so that rows 0 to 2 and the caller sequence stay unchanged. */
    uint32_t extra=*state^0x9e3779b9u;
    for (unsigned i=0;i<k;++i) {
        float random=((int)(lcg(&extra)>>16)-32768)/16384.0f;
        float spread=(float)(lcg(&extra)>>16)/65536.0f;
        /* Row 3 is heavy-tailed: a ratio of uniform values, with one outlier channel in each 512 values.
           Row 4 is row 0 negated with one large value in each group. Row 5 mixes small and large groups. */
        input[3*k+i]=half(i%512==37 ? 40.0f : random/(0.05f+spread));
        input[4*k+i]=half(i%32==17 ? 24.0f : -single(input[i]));
        input[5*k+i]=half(i/32%2 ? random*0.001f : random*4.0f);
    }
}

static inline void int_reference(const float *weights,unsigned rows,unsigned k,const uint16_t *input,float *expected) {
    for (unsigned n=0;n<INT_INPUTS;++n) for (unsigned r=0;r<rows;++r) {
        double sum=0;
        for (unsigned i=0;i<k;++i) sum+=(double)weights[r*k+i]*single(input[n*k+i]);
        expected[n*rows+r]=(float)sum;
    }
}

/* The values of the INT_INPUTS rows after qx_int_quantize_scalar, which the HVX quantizer equals bit for bit. */
static inline void int_quantized(unsigned k,const uint16_t *input,float *values) {
    static qx_int_row row;
    for (unsigned n=0;n<INT_INPUTS;++n) {
        if (qx_int_quantize_scalar(input+n*k,k,&row)) { memset(values+n*k,0,k*sizeof(float)); continue; }
        const int8_t *q=(const int8_t *)row.q;
        for (unsigned i=0;i<k;++i) values[n*k+i]=row.scale[i/256]*(float)qx_int_unit(&row,i/32)*(float)q[i];
    }
}

/* int_reference with the quantized activations, for the tight check of the kernel arithmetic. */
static inline void int_quantized_reference(const float *weights,unsigned rows,unsigned k,const uint16_t *input,float *expected) {
    static float values[INT_INPUTS*QX_INT_ROW_K];
    int_quantized(k,input,values);
    for (unsigned n=0;n<INT_INPUTS;++n) for (unsigned r=0;r<rows;++r) {
        double sum=0;
        for (unsigned i=0;i<k;++i) sum+=(double)weights[r*k+i]*values[n*k+i];
        expected[n*rows+r]=(float)sum;
    }
}

/* Returns 1 when the relative L2 error of one output row exceeds limit. */
static inline unsigned row_failed(const char *name,unsigned type,unsigned input,const float *actual,
                                  const float *expected,unsigned rows,double limit) {
    double error=0,norm=0;
    for (unsigned r=0;r<rows;++r) {
        double d=(double)actual[r]-expected[r];
        error+=d*d;
        norm+=(double)expected[r]*expected[r];
    }
    error=sqrt(error/norm);
    printf("%s type=%u input=%u rel_l2=%g limit=%g\n",name,type,input,error,limit);
    return !(error<=limit);
}

static inline unsigned int_exact_failed(const char *name,unsigned type,unsigned input,const float *actual,
                                        const float *expected,unsigned rows) {
    char label[64];
    snprintf(label,sizeof(label),"%s_quantized",name);
    return row_failed(label,type,input,actual,expected,rows,int_exact_limit);
}

static inline unsigned int_failed(const char *name,unsigned type,unsigned input,const float *actual,
                                  const float *expected,unsigned rows) {
    return row_failed(name,type,input,actual,expected,rows,int_limit[input]);
}
#endif
