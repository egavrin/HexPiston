#ifndef QX_DFLASH_H
#define QX_DFLASH_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* QXDFL2 v1 (Q8) and v2 (Q4_K layers). Both use the same Q8 global
   window and host codebooks. Each format has a fixed layout and digest. */
enum {
    QX_DF_H=2048, QX_DF_F=6144, QX_DF_LAYERS=5, QX_DF_SECTIONS=1+QX_DF_LAYERS,
    QX_DF_WINDOW=2048, QX_DF_HEAD=128, QX_DF_KV=256, QX_DF_RANK=256,
    QX_DF_VOCAB=248320, QX_DF_MASK=248077, QX_DF_BLOCK=8, QX_DF_TOP=16,
    /* The neural draft takes six rows. A history match can supply four such groups. */
    QX_DF_PROPOSE=6, QX_DF_VERIFY=4*QX_DF_PROPOSE,
    QX_DF_HEADER=128, QX_DF_CODE_BYTES=QX_DF_RANK/32*34,
    QX_DF_GLOBAL_BYTES=2*QX_DF_H*4+(5*QX_DF_H+QX_DF_RANK)*(QX_DF_H/32*34),
    QX_DF_LAYER_FIXED=(10*QX_DF_H+2*QX_DF_HEAD)*4,
    QX_DF_LAYER_ROWS=2*512+2*QX_DF_H+2*QX_DF_KV+3*QX_DF_F,
    QX_DF_LAYER_BYTES=QX_DF_LAYER_FIXED+QX_DF_LAYER_ROWS*(QX_DF_H/32*34),
    QX_DF_Q4_LAYER_BYTES=QX_DF_LAYER_FIXED+QX_DF_LAYER_ROWS*(QX_DF_H/256*144),
    QX_DF_BOOKS=QX_DF_HEADER+QX_DF_GLOBAL_BYTES+QX_DF_LAYERS*QX_DF_LAYER_BYTES,
    QX_DF_Q4_BOOKS=QX_DF_HEADER+QX_DF_GLOBAL_BYTES+QX_DF_LAYERS*QX_DF_Q4_LAYER_BYTES,
    QX_DF_BYTES=QX_DF_BOOKS+2*QX_DF_VOCAB*QX_DF_CODE_BYTES,
    QX_DF_Q4_BYTES=QX_DF_Q4_BOOKS+2*QX_DF_VOCAB*QX_DF_CODE_BYTES
};
typedef struct {
    float feature[QX_DF_RANK];
    uint32_t ids[QX_DF_TOP];
    float logits[QX_DF_TOP];
} qx_df_candidates;
typedef struct qx_df_pack qx_df_pack;
int qx_df_open(const char *path,qx_df_pack **out,char *error,size_t capacity);
void qx_df_close(qx_df_pack *pack);
unsigned qx_df_layer_bytes(const qx_df_pack *pack);
const uint8_t *qx_df_section(const qx_df_pack *pack,unsigned section);
/* Always fill count predicted IDs. If requested, also choose a prefix
   length in [1,count+1] including the anchor. One skips speculation. */
int qx_df_select(const qx_df_pack *pack,uint32_t anchor,const qx_df_candidates *rows,
                 unsigned count,uint32_t *path,unsigned *verify_rows);

#ifdef __cplusplus
}
#endif
#endif
