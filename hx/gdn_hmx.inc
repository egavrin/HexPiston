#ifdef __hexagon__
static HVX_Vector gdn_splat(float value) {
    int bits;
    memcpy(&bits,&value,sizeof(bits));
    return Q6_V_vsplat_R(bits);
}
#endif

static void gdn_pack_pair(const float *even,const float *odd,float scale,__fp16 *high,__fp16 *low) {
#ifdef __hexagon__
    const HVX_Vector factor=gdn_splat(scale),lift=gdn_splat(2048);
    HVX_Vector a=Q6_Vsf_vmpy_VsfVsf(*(const HVX_UVector *)even,factor);
    HVX_Vector b=Q6_Vsf_vmpy_VsfVsf(*(const HVX_UVector *)odd,factor);
    HVX_Vector packed_high=Q6_Vhf_vcvt_VsfVsf(a,b);
    HVX_VectorPair rounded=Q6_Wsf_vcvt_Vhf(packed_high);
    HVX_Vector da=Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(a,Q6_V_lo_W(rounded)),lift);
    HVX_Vector db=Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(b,Q6_V_hi_W(rounded)),lift);
    *(HVX_Vector *)high=packed_high;
    *(HVX_Vector *)low=Q6_Vhf_vcvt_VsfVsf(da,db);
#else
    for (unsigned j=0;j<WIDTH;++j) {
        float a=even[j]*scale,b=odd[j]*scale;
        high[2*j]=a; high[2*j+1]=b;
        low[2*j]=(a-(float)high[2*j])*2048; low[2*j+1]=(b-(float)high[2*j+1])*2048;
    }
#endif
}

static void gdn_unpack_pair(const __fp16 *high,const __fp16 *correction,const __fp16 *cross,
                            float scale,float *even,float *odd) {
#ifdef __hexagon__
    const HVX_Vector factor=gdn_splat(scale),lower=gdn_splat(0x1p-11f);
    HVX_VectorPair h=Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)high);
    HVX_VectorPair r=Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)correction);
    HVX_VectorPair c=Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)cross);
    HVX_Vector a=Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(r),Q6_V_lo_W(c)),lower);
    HVX_Vector b=Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(r),Q6_V_hi_W(c)),lower);
    *(HVX_UVector *)even=Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(h),a),factor);
    *(HVX_UVector *)odd=Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(h),b),factor);
#else
    for (unsigned j=0;j<WIDTH;++j) {
        even[j]=((float)high[2*j]+((float)correction[2*j]+(float)cross[2*j])*0x1p-11f)*scale;
        odd[j]=((float)high[2*j+1]+((float)correction[2*j+1]+(float)cross[2*j+1])*0x1p-11f)*scale;
    }
#endif
}

static float gdn_max_abs(const float *src,unsigned count) {
    float largest=0;
#ifdef __hexagon__
    const HVX_Vector sign_mask=Q6_V_vsplat_R(INT32_MAX);
    HVX_Vector lanes=Q6_V_vzero();
    for (unsigned i=0;i<count;i+=WIDTH) {
        HVX_Vector abs=Q6_V_vand_VV(*(const HVX_UVector *)(src+i),sign_mask);
        lanes=Q6_Vsf_vmax_VsfVsf(lanes,abs);
    }
    float values[WIDTH];
    memcpy(values,&lanes,sizeof(values));
    src=values;
    count=WIDTH;
#endif
    for (unsigned i=0;i<count;++i) largest=fmaxf(largest,fabsf(src[i]));
    return largest;
}

/* Split each input into two FP16 values. Scale the residual before conversion. */
static float gdn_pack(const float *src,unsigned rows,unsigned cols,__fp16 *high,__fp16 *low) {
    int exponent=0;
    frexpf(gdn_max_abs(src,rows*cols),&exponent);
    if (exponent < -124) exponent=-124;
    float scale=ldexpf(1,2-exponent);
    for (unsigned r=0;r<rows;r+=WIDTH) for (unsigned c=0;c<cols;c+=WIDTH) {
        unsigned offset=r*cols+c*WIDTH;
        for (unsigned i=0;i<WIDTH;i+=2) {
            unsigned p=offset+i*WIDTH;
            const float *even=src+(r+i)*cols+c;
            gdn_pack_pair(even,even+cols,scale,high+p,low+p);
        }
    }
    return ldexpf(1,exponent-2);
}

static void gdn_hmx_init(qx_dsp_context *ctx) {
    uint32_t *bias=(void *)(ctx->vtcm+3*TILE);
    uint16_t *identity=(void *)(ctx->vtcm+4*TILE);
    memset(identity,0,TILE);
    for (unsigned j=0;j<WIDTH;++j) {
        bias[j]=0x6800; /* 2048 */
        bias[WIDTH+j]=0;
        identity[packed(j,j)]=0xbc00;
    }
}

/* The retained accumulator supplies the rounding residual of the high product.
   Add both cross products at the same scale before the final FP32 sum. */
static void gdn_hmx_matmul(qx_dsp_context *ctx,unsigned m,unsigned n,unsigned k,
                          const __fp16 *ah,const __fp16 *bh,float scale,float *dst) {
    __fp16 *out=(void *)ctx->vtcm,*correction=(void *)(ctx->vtcm+TILE);
    const uint16_t *identity=(const void *)(ctx->vtcm+4*TILE);
    const __fp16 *al=ah+m*k,*bl=bh+k*n;
    for (unsigned i=0;i<m;i+=WIDTH) for (unsigned j=0;j<n;j+=WIDTH) {
        gdn_hmx_clear();
        for (unsigned d=0;d<k;d+=WIDTH) {
            unsigned ai=i*k+d*WIDTH,bi=d*n+j*WIDTH;
            hmx_mac((const uint16_t *)(ah+ai),(const uint16_t *)(bh+bi));
        }
        gdn_hmx_store(ctx,0,2,1);
        hmx_mac((const uint16_t *)out,identity);
        gdn_hmx_store(ctx,1,3,0);
        gdn_hmx_clear();
        for (unsigned d=0;d<k;d+=WIDTH) {
            unsigned ai=i*k+d*WIDTH,bi=d*n+j*WIDTH;
            hmx_mac((const uint16_t *)(al+ai),(const uint16_t *)(bh+bi));
            hmx_mac((const uint16_t *)(ah+ai),(const uint16_t *)(bl+bi));
        }
        gdn_hmx_store(ctx,5,2,0);
        const __fp16 *cross=(const void *)(ctx->vtcm+5*TILE);
        for (unsigned r=0;r<WIDTH;r+=2) {
            unsigned p=r*WIDTH;
            float *even=dst+(i+r)*n+j;
            gdn_unpack_pair(out+p,correction+p,cross+p,scale,even,even+n);
        }
        ctx->tiles+=3*(k/WIDTH)+1;
    }
}

static void gdn_matmul(qx_dsp_context *ctx,unsigned m,unsigned n,unsigned k,
                       const float *a,const float *b,float *dst,const float *next_a,float *next_dst) {
    __fp16 *ah=(void *)(ctx->vtcm+6*TILE),*al=ah+m*k,*bh=al+m*k,*bl=bh+k*n;
    float a_scale=gdn_pack(a,m,k,ah,al),b_scale=gdn_pack(b,k,n,bh,bl);
    gdn_hmx_matmul(ctx,m,n,k,ah,bh,a_scale*b_scale,dst);
    if (next_a) {
        a_scale=gdn_pack(next_a,m,k,ah,al);
        gdn_hmx_matmul(ctx,m,n,k,ah,bh,a_scale*b_scale,next_dst);
    }
}

void qx_dsp_gdn_matmul(qx_dsp_context *ctx,unsigned m,unsigned n,unsigned k,
                       const float *a,const float *b,float *dst) {
    gdn_matmul(ctx,m,n,k,a,b,dst,NULL,NULL);
}

void qx_dsp_gdn_matmul_pair(qx_dsp_context *ctx,unsigned m,unsigned n,unsigned k,
                            const float *a0,const float *a1,const float *b,float *dst0,float *dst1) {
    gdn_matmul(ctx,m,n,k,a0,b,dst0,a1,dst1);
}
