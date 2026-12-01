#ifndef NEONCODER_CHAT_H
#define NEONCODER_CHAT_H

#include <stddef.h>
#include <stdint.h>

#include "gguf.h"
#include "json.h"
#include "tokenizer.h"

/* Prompt formats, matching each model's Hugging Face chat template. */
typedef enum { CHAT_CHATML, CHAT_DEEPSEEK, CHAT_GLM4 } chat_format_t;

typedef struct {
    const char *role; /* "system", "user" or "assistant" */
    const char *text;
    size_t len;
} chat_msg_t;

/* Picks the format from the model's tokenizer (qwen2 -> ChatML, deepseek-coder -> DeepSeek, glm4 -> GLM-4). */
chat_format_t chat_format(const gguf_t *g);

/*
 * Appends the rendered conversation plus the assistant generation prompt to
 * out. Each format's default system message is used when none is given.
 * Special tokens appear as text; encode the result with parse_special.
 */
void chat_render(chat_format_t f, const chat_msg_t *msgs, int n, sb_t *out);

/* Writes the ids that end a reply (end-of-turn / end-of-text tokens the vocabulary has); returns the count. */
int chat_stop_ids(const tok_t *t, int32_t *out, int max);

#endif
