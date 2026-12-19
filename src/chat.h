#ifndef NEONCODER_CHAT_H
#define NEONCODER_CHAT_H

#include <stddef.h>
#include <stdint.h>

#include "gguf.h"
#include "json.h"
#include "tokenizer.h"

/*
 * Prompt formats, matching each model's Hugging Face chat template.
 * CHAT_CHATML is Qwen2.5's ChatML (adds its default system message);
 * CHAT_QWEN3 is Qwen3's ChatML (no default system message, <think> handling).
 */
typedef enum { CHAT_CHATML, CHAT_DEEPSEEK, CHAT_GLM4, CHAT_QWEN3, CHAT_PHI3 } chat_format_t;

typedef struct {
    const char *role; /* "system", "user" or "assistant" */
    const char *text;
    size_t len;
} chat_msg_t;

/*
 * Picks the format from the model's tokenizer (deepseek-coder -> DeepSeek, glm4 -> GLM-4,
 * otherwise ChatML). Qwen2.5 and Qwen3 share the qwen2 tokenizer, so ChatML is
 * split by the GGUF chat template: Qwen2.5's names its default system message,
 * Qwen3's does not. Without a template, Qwen2.5's ChatML is used.
 */
chat_format_t chat_format(const gguf_t *g);

/*
 * Appends the rendered conversation plus the assistant generation prompt to
 * out. Each format's default system message, if it has one, is used when none
 * is given. With no_think != 0, Qwen3 appends an empty <think> block after the
 * generation prompt to disable thinking; other formats ignore no_think.
 * Special tokens appear as text; encode the result with parse_special.
 */
void chat_render_opts(chat_format_t f, const chat_msg_t *msgs, int n, int no_think, sb_t *out);

/* Equivalent to chat_render_opts(f, msgs, n, 0, out). */
void chat_render(chat_format_t f, const chat_msg_t *msgs, int n, sb_t *out);

/* Writes the ids that end a reply (end-of-turn / end-of-text tokens the vocabulary has); returns the count. */
int chat_stop_ids(const tok_t *t, int32_t *out, int max);

#endif
