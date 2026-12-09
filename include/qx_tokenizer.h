#ifndef QX_TOKENIZER_H
#define QX_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qx_tokenizer qx_tokenizer;

/* Open the released Qwen4 tiktoken.model. Return NULL on file or checksum error. */
qx_tokenizer *qx_tokenizer_open(const char *vocab_path);
void qx_tokenizer_close(qx_tokenizer *tokenizer);

/* Return the required element count, or -1 on invalid input. Both functions
 * write only when output is non-NULL and capacity covers the entire result.
 * Use allow_special=0 for raw UTF-8 data and 1 for explicit control segments. */
int64_t qx_tokenizer_encode(const qx_tokenizer *tokenizer, const char *utf8,
                            size_t length, int allow_special, uint32_t *ids,
                            size_t capacity);

/* Concatenate token bytes before UTF-8 interpretation. A token can end inside
 * a UTF-8 character. The output has no NUL terminator. */
int64_t qx_tokenizer_decode_token(const qx_tokenizer *tokenizer, uint32_t id,
                                  char *bytes, size_t capacity);

/* Test both stop IDs from the released generation_config.json. */
int qx_tokenizer_is_eos(uint32_t id);

#ifdef __cplusplus
}
#endif
#endif
