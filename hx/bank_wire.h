#ifndef QX_BANK_WIRE_H
#define QX_BANK_WIRE_H
#include "qx_hmx.h"
enum { QX_BANK_PAGE=4096, QX_BANK_MAGIC=0x51425831 };
/* Private registration metadata. Model and index bytes start on the next page. */
typedef struct {
    uint32_t magic,version;
    int32_t fd;
    uint32_t extent;
    uint64_t identity,generation;
    uint32_t capacity,used;
} qx_bank_header;
_Static_assert(sizeof(qx_bank_header)==40 && sizeof(qx_bank_span)==32,"bank ABI");
#endif
