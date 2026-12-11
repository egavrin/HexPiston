#ifndef QX_BENCH_WIRE_H
#define QX_BENCH_WIRE_H
#include <stdint.h>
#include <stddef.h>
#include "qx_hmx.h"
/* Version 1 uses separate opcodes so an empty call has no payload. */
enum { QB_EMPTY=160, QB_COPY, QB_DDR, QB_VTCM, QB_DECODE, QB_FP16, QB_PACKED, QB_HVX, QB_DDR_FLUSH,
       QB_DIAG_MEMCPY, QB_DIAG_WORD, QB_DIAG_WORD_FLUSH, QB_MAP_READ, QB_MAP_OWNED, QB_DMA, QB_PROD_SERIAL, QB_PROD_WORKERS, QB_DENSE_DIRECT, QB_DENSE_HVX, QB_EXPERT_REFERENCE, QB_EXPERT_PIPELINE,
       QB_DENSE64_REFERENCE, QB_DENSE64, QB_POISON_REFERENCE, QB_POISON_CANDIDATE, QB_EXPERT_AUTO,
       QB_EXPERT_WIDE_REFERENCE, QB_EXPERT_WIDE, QB_EXPERT_WIDE_FALLBACK, QB_DENSE64_PAIR, QB_KERNEL_RATE, QB_DMA64, QB_CONVERTED_EXPERT, QB_END };
static inline int qb_valid_opcode(unsigned op) { return op>=QB_EMPTY && op<QB_END; }
enum { QB_DMA_BYTES=2u<<20 };
typedef struct { uint32_t tile,buffers,seed; } qb_dma_request;
typedef struct {
    uint64_t pipeline_us,wait_us,transfer_us,checksum;
    uint32_t stage,status,grant,checked_words,engine_status,retained,release_status;
} qb_dma_result;
/* QB_DMA64 maps an FD in the extended DSP address space and moves windows of it to VTCM with 40-bit descriptors. */
enum { QB_D64_MAP=1, QB_D64_VERIFY, QB_D64_HASH, QB_D64_RATE, QB_D64_RATE32, QB_D64_UNMAP };
typedef struct { int32_t fd; uint32_t mode,workers,chunk,seed,reps; uint64_t bytes,offset,length; } qb_dma64_request;
typedef struct {
    uint64_t va,us,map_us,hash;
    uint32_t status,stage,bad_word,observed,words,engine_status,retained,mappings,ran;
} qb_dma64_result;
static inline uint64_t qb_d64_mix(uint32_t word,uint64_t index) { return (uint64_t)(word^(uint32_t)(index*2654435761u))*((index|1)&0xffff); }
typedef struct { uint32_t type, m, n, k; } qb_shape;
/* QB_KERNEL_RATE runs one integer kernel on synthetic weights: a DDR-sized buffer once, or an L2-sized slice many times. */
enum { QB_RATE_HEAD, QB_RATE_DENSE, QB_RATE_Q2K, QB_RATE_Q4K, QB_RATE_Q2K_TILED, QB_RATE_Q4K_TILED, QB_RATE_KERNELS };
enum { QB_RATE_DDR_BYTES=64u<<20 };
typedef struct { uint32_t kernel, workers, cached, m; } qb_rate_request;
typedef struct { uint64_t wall_us, slowest_us, bytes; uint32_t status, ran, slice; float checksum; } qb_rate_result;
typedef struct { uint32_t types[3],m; } qb_expert_shape;
/* QB_CONVERTED_EXPERT: random tiled Q2_K/Q2_K/Q4_K experts, each converted on the DSP and read by staged DMA,
   against the same expert from a published GGUF copy. */
typedef struct { uint32_t m, iterations, seed; } qb_converted_request;
typedef struct { uint32_t status, done, mismatches, first_bad, panels; } qb_converted_result;
typedef struct { qb_expert_shape expert; uint32_t shared; } qb_wide_expert_shape;
typedef struct { uint32_t bytes, seed; } qb_memory;
enum { QB_PAGE=4096, QB_PAR_DDR_BYTES=128u<<20, QB_PAR_COLUMNS=128 };
typedef struct {
    uint32_t version,workers,seed,flushed,kind,overlap,verify,reserved;
} qb_parallel_request;
typedef struct {
    uint64_t wall_us,work_us,owner_hmx_us,checksum[8],start_us[8],end_us[8];
    uint32_t status,stage,created,completed,thread_status[8],panels,checked_weights,join_rc;
} qb_parallel_result;
/* The longer QB_MAP_OWNED request uses a production bank slice from this session. */
typedef struct { qx_bank_span span; uint32_t seed,version; } qb_pool_request;
typedef struct { uint32_t acquire_status,release_status,words,checksum,observed; } qb_pool_result;
typedef struct { int32_t fd; uint32_t bytes, seed; } qb_map_request;
enum { QB_MAP_GET=1,QB_MAP_REGION,QB_MAP_ATTR,QB_MAP_EXTENT,QB_MAP_INVALIDATE,QB_MAP_CHECK,QB_MAP_DONE,QB_MAP_GUARD };
typedef struct {
    uint32_t stage,status,put_status,extent_stage,extent_status,region_bytes,tested_bytes,checked_words,observed;
    int32_t pd;
    uint32_t first_page_ok,page_marker_hash,cache_status;
} qb_map_result;
#define QB_MAP_V1_RESULT_BYTES offsetof(qb_map_result,first_page_ok)
static inline uint32_t qb_map_word(uint32_t index,uint32_t seed) {
    return index*2654435761u ^ seed;
}
/* Only the private probe writes this header after its exact-length FD mapping succeeds. */
static inline uint32_t qb_owned_word(uint32_t index,const qb_map_request *q) {
    switch (index) {
    case 0: return 0x51424d31u;
    case 1: return q->bytes;
    case 2: return (uint32_t)q->fd;
    case 3: return q->seed;
    default: return qb_map_word(index,q->seed);
    }
}
typedef struct {
    uint32_t magic, seed, source_4096, destination_4096;
    uint32_t first_bad_source_page, first_bad_destination_page, flush_status;
} qb_copy_report;
typedef struct { uint64_t loop_us; uint32_t value, status; } qb_result;
typedef struct { uint64_t loop_us; uint32_t prep_tiles,grant_bytes; } qb_dense64_result;
/* Repeating either byte gives a finite float outside the binary16 range. */
enum { QB_REFERENCE_BYTE=0x7f, QB_CANDIDATE_BYTE=0xfe };
typedef struct { uint64_t loop_us; uint32_t panels,grant_bytes,workers,prep_tiles; } qb_expert_result;
#endif
