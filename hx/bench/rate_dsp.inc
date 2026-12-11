// Kernel rate: one production integer kernel over a DDR-sized buffer, or many passes over a slice that fits L2.
// The weight bytes are synthetic. The kernels take the same time for any bytes.
struct RateJob {
    qb_rate_request q;
    const uint8_t *weights;
    size_t slice;
    unsigned units,passes;
    const void *rows;
    float *out;
    uint64_t busy[8];
    unsigned ran;
};

static const unsigned rate_unit_rows[QB_RATE_KERNELS]={32,32,1,1,32,32};
static const unsigned rate_k[QB_RATE_KERNELS]={2048,2048,2048,512,2048,512};
static size_t rate_unit_bytes(unsigned kernel) {
    switch (kernel) {
    case QB_RATE_HEAD: return 32*QX_Q5_HEAD_ROW_BYTES;
    case QB_RATE_DENSE: return qx_dense_bytes(QX_DENSE_V1,8,32,2048);
    case QB_RATE_Q2K: return 2048/256*84;
    case QB_RATE_Q4K: return 512/256*144;
    case QB_RATE_Q2K_TILED: return 32*2048/256*84;
    default: return 32*512/256*144;
    }
}

static void rate_kernel(const RateJob &j,const uint8_t *at,unsigned units,float *out) {
    unsigned n=units*rate_unit_rows[j.q.kernel],m=j.q.m;
    switch (j.q.kernel) {
    case QB_RATE_HEAD: q5_int_window(at,n,(const qx_int_row *)j.rows,m,out,n); break;
    case QB_RATE_DENSE: dense_int_matmul(8,n,2048,at,(const qx_int_row *)j.rows,m,out,n); break;
    case QB_RATE_Q2K: k_int_matmul(10,n,2048,at,(const qx_k_int_row *)j.rows,m,out,n); break;
    case QB_RATE_Q4K: k_int_matmul(12,n,512,at,(const qx_k_int_row *)j.rows,m,out,n); break;
    case QB_RATE_Q2K_TILED: k_tile_matmul(10,n,2048,at,(const qx_int_row *)j.rows,m,out,n); break;
    default: k_tile_matmul(12,n,512,at,(const qx_int_row *)j.rows,m,out,n); break;
    }
}

static void rate_job(void *arg,unsigned index,unsigned count) {
    auto &j=*(RateJob *)arg;
    if (index>=j.q.workers || index>=8) return;
    __atomic_fetch_add(&j.ran,1,__ATOMIC_RELAXED);
    uint64_t start=HAP_perf_get_qtimer_count();
    const uint8_t *at=j.weights+index*j.slice;
    float *out=j.out+(size_t)index*j.units*rate_unit_rows[j.q.kernel]*QX_INT_MAX_ROWS;
    for (unsigned pass=0;pass<j.passes;++pass) rate_kernel(j,at,j.units,out);
    j.busy[index]=HAP_perf_get_qtimer_count()-start;
    (void)count;
}

static int rate_probe(qx_dsp_context *ctx,const void *in,size_t ni,void *out,size_t no) {
    qb_rate_request q;
    if (ni!=sizeof(q) || no!=sizeof(qb_rate_result)) return AEE_EBADPARM;
    memcpy(&q,in,sizeof(q));
    if (q.kernel>=QB_RATE_KERNELS || !q.workers || q.workers>8 || q.cached>1 || !q.m || q.m>QX_INT_MAX_ROWS) return AEE_EBADPARM;
    qb_rate_result r={};
    size_t unit=rate_unit_bytes(q.kernel);
    unsigned k=rate_k[q.kernel];
    // A cached slice is near 64 KiB for each worker, so that eight slices fit L2 together.
    unsigned cached_units=unit>32768?1:(unsigned)(65536/unit);
    unsigned ddr_units=(unsigned)(QB_RATE_DDR_BYTES/q.workers/unit);
    RateJob j={};
    j.q=q;
    j.units=q.cached?cached_units:ddr_units;
    j.slice=(size_t)j.units*unit;
    j.passes=q.cached?ddr_units/cached_units:1;
    size_t bytes=(size_t)q.workers*j.slice+256;
    auto *weights=(uint8_t *)memalign(128,bytes);
    auto *outputs=(float *)memalign(128,(size_t)q.workers*j.units*rate_unit_rows[q.kernel]*QX_INT_MAX_ROWS*sizeof(float));
    bool krows=q.kernel==QB_RATE_Q2K || q.kernel==QB_RATE_Q4K;
    void *rows=memalign(128,q.m*(krows?sizeof(qx_k_int_row):sizeof(qx_int_row)));
    auto *row=(qx_int_row *)memalign(128,sizeof(qx_int_row));
    auto *input=(uint16_t *)malloc(k*sizeof(uint16_t));
    if (!weights || !outputs || !rows || !row || !input) r.status=AEE_ENOMEMORY;
    if (!r.status) {
        for (size_t i=0;i<bytes/4;++i) {
            // Small positive binary16 values in every 16-bit field keep the scales finite.
            uint32_t word=(uint32_t)i*2654435761u;
            word=(word&0x03ff03ffu)|0x2c002c00u;
            memcpy(weights+4*i,&word,4);
        }
        for (unsigned row_index=0;row_index<q.m && !r.status;++row_index) {
            for (unsigned i=0;i<k;++i) {
                uint32_t bits=(i+row_index*k)*2654435761u+1013904223u;
                input[i]=(uint16_t)((bits>>16&0x8000u)|0x2800u|(bits>>18&0x7ffu));
            }
            if (!krows && !(r.status=qx_int_quantize(input,k,(qx_int_row *)rows+row_index)))
                qx_int_half_sums((qx_int_row *)rows+row_index,k);
            else if (!(r.status=qx_int_quantize(input,k,row)))
                qx_k_int_prepare(q.kernel==QB_RATE_Q2K?10:12,row,k,(qx_k_int_row *)rows+row_index);
        }
    }
    if (!r.status) {
        j.weights=weights; j.rows=rows; j.out=outputs;
        uint64_t start=HAP_perf_get_qtimer_count();
        qx_workers_run(ctx,rate_job,&j);
        r.wall_us=HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count()-start);
        for (unsigned i=0;i<8;++i) {
            uint64_t busy=HAP_perf_qtimer_count_to_us(j.busy[i]);
            if (busy>r.slowest_us) r.slowest_us=busy;
        }
        r.bytes=(uint64_t)q.workers*j.slice*j.passes;
        r.ran=j.ran;
        r.slice=(uint32_t)j.slice;
        float sum=0;
        for (unsigned i=0;i<j.units*rate_unit_rows[q.kernel];++i) sum+=outputs[i];
        r.checksum=sum;
        if (r.ran!=q.workers) r.status=AEE_EUNSUPPORTED;
    }
    memcpy(out,&r,sizeof(r));
    free(weights); free(outputs); free(rows); free(row); free(input);
    return 0;
}
