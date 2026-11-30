#ifndef NEONCODER_TOKENIZER_H
#define NEONCODER_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#include "gguf.h"

/*
 * Byte-level BPE tokenizer for GGUF files with tokenizer.ggml.model "gpt2"
 * and pre-tokenizer "qwen2". Matches the Hugging Face tokenizer: added
 * tokens are matched on the raw text, the rest is NFC-normalized, split by
 * the Qwen2 pre-tokenizer, byte-mapped and merged by rank. Invalid UTF-8 is
 * kept as raw bytes. The tokenizer copies what it needs, so the gguf_t may
 * be closed after tok_load.
 */
typedef struct tok tok_t;

tok_t *tok_load(const gguf_t *g, char *err, size_t errlen);
void tok_free(tok_t *t);

int32_t tok_n_vocab(const tok_t *t);
/* -1 when the file does not define them. */
int32_t tok_bos(const tok_t *t);
int32_t tok_eos(const tok_t *t);
/* Id of the added token (e.g. "<|im_end|>") with exactly this text, or -1. */
int32_t tok_special(const tok_t *t, const char *text);
int tok_is_special(const tok_t *t, int32_t id);

/*
 * Encodes len bytes of text. With parse_special, added tokens in the text
 * become their ids; without, they are tokenized as plain text. Writes up to
 * max_out ids and returns the total count (call again with a bigger buffer
 * if it exceeds max_out), or SIZE_MAX if memory runs out.
 */
size_t tok_encode(const tok_t *t, const char *text, size_t len, int parse_special,
                  int32_t *out, size_t max_out);

/* Raw bytes of one token (may be a partial UTF-8 sequence); NULL for an invalid id. */
const char *tok_piece(const tok_t *t, int32_t id, size_t *len);
/* Copies the token's bytes into buf (up to cap) and returns their full length. */
size_t tok_decode(const tok_t *t, int32_t id, char *buf, size_t cap);

/*
 * NFC-normalizes text the same way tok_encode does (invalid bytes pass
 * through). Writes up to cap bytes, returns the full length or SIZE_MAX.
 */
size_t tok_nfc(const char *text, size_t len, char *out, size_t cap);

#endif
