#include <string.h>

#include "chat.h"

#define QWEN_SYSTEM "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
#define DEEPSEEK_SYSTEM                                                                            \
    "You are an AI programming assistant, utilizing the Deepseek Coder model, developed by "      \
    "Deepseek Company, and you only answer questions related to computer science. For "           \
    "politically sensitive questions, security and privacy issues, and other non-computer "       \
    "science questions, you will refuse to answer"

/* Offset of the first (or last) occurrence of needle in p[0, n), or -1. */
static long find(const char *p, size_t n, const char *needle, int last) {
    size_t k = strlen(needle);
    long at = -1;
    for (size_t i = 0; k <= n && i <= n - k; i++)
        if (!memcmp(p + i, needle, k)) {
            at = (long)i;
            if (!last) break;
        }
    return at;
}

chat_format_t chat_format(const gguf_t *g) {
    gguf_str_t arch, pre, tmpl;
    if (gguf_get_str(g, "general.architecture", &arch) && gguf_str_eq(arch, "phi3")) return CHAT_PHI3;
    if (gguf_get_str(g, "tokenizer.ggml.pre", &pre) && gguf_str_eq(pre, "gpt-4o")) return CHAT_PHI3;
    if (gguf_get_str(g, "tokenizer.ggml.pre", &pre) && gguf_str_eq(pre, "deepseek-coder")) return CHAT_DEEPSEEK;
    if (gguf_get_str(g, "tokenizer.ggml.pre", &pre) && gguf_str_eq(pre, "glm4")) return CHAT_GLM4;
    /* Qwen2.5's template inserts its default system message; Qwen3's has none. */
    if (gguf_get_str(g, "tokenizer.chat_template", &tmpl) && find(tmpl.ptr, tmpl.len, QWEN_SYSTEM, 0) < 0)
        return CHAT_QWEN3;
    return CHAT_CHATML;
}

static int is_role(const chat_msg_t *m, const char *r) { return !strcmp(m->role, r); }

static int has(const chat_msg_t *m, const char *needle) { return find(m->text, m->len, needle, 0) >= 0; }

/* Python's str.lstrip('\n') / rstrip('\n') on the span [*p, *p + *n). */
static void lstrip_nl(const char **p, size_t *n) {
    while (*n && **p == '\n') (*p)++, (*n)--;
}
static void rstrip_nl(const char **p, size_t *n) {
    while (*n && (*p)[*n - 1] == '\n') (*n)--;
}

/*
 * Qwen3's template: no default system message. An assistant turn whose text
 * holds "</think>" is split into reasoning and answer; turns before the last
 * user query keep only the answer, later ones (and a final one) are written
 * with a <think> block. When no_think is zero, the generation prompt is the
 * template's default (enable_thinking unset: no empty think block, so the model
 * may think); otherwise it appends "<think>\n\n</think>\n\n" to match
 * enable_thinking=False.
 */
static void render_qwen3(const chat_msg_t *msgs, int n, int no_think, sb_t *out) {
    int last_query = n - 1;
    for (int i = n - 1; i >= 0; i--)
        if (is_role(&msgs[i], "user") && !(has(&msgs[i], "<tool_response>") && has(&msgs[i], "</tool_response>"))) {
            last_query = i;
            break;
        }
    for (int i = 0; i < n; i++) {
        const chat_msg_t *m = &msgs[i];
        if (!is_role(m, "assistant")) {
            sb_printf(out, "<|im_start|>%s\n", m->role);
            sb_put(out, m->text, m->len);
            sb_puts(out, "<|im_end|>\n");
            continue;
        }
        const char *content = m->text, *reason = "";
        size_t content_len = m->len, reason_len = 0;
        long close = find(m->text, m->len, "</think>", 0);
        if (close >= 0) {
            /* content: after the last "</think>"; reasoning: before the first, after the last "<think>" there. */
            size_t end = (size_t)find(m->text, m->len, "</think>", 1) + 8;
            content = m->text + end;
            content_len = m->len - end;
            lstrip_nl(&content, &content_len);
            reason = m->text;
            reason_len = (size_t)close;
            rstrip_nl(&reason, &reason_len);
            long open = find(reason, reason_len, "<think>", 1);
            if (open >= 0) reason += open + 7, reason_len -= (size_t)open + 7;
            lstrip_nl(&reason, &reason_len);
        }
        sb_puts(out, "<|im_start|>assistant\n");
        if (i > last_query && (i == n - 1 || reason_len)) {
            rstrip_nl(&reason, &reason_len);
            lstrip_nl(&content, &content_len);
            sb_puts(out, "<think>\n");
            sb_put(out, reason, reason_len);
            sb_puts(out, "\n</think>\n\n");
        }
        sb_put(out, content, content_len);
        sb_puts(out, "<|im_end|>\n");
    }
    sb_puts(out, "<|im_start|>assistant\n");
    if (no_think) sb_puts(out, "<think>\n\n</think>\n\n");
}

void chat_render_opts(chat_format_t f, const chat_msg_t *msgs, int n, int no_think, sb_t *out) {
    if (f == CHAT_QWEN3) {
        render_qwen3(msgs, n, no_think, out);
        return;
    }
    if (f == CHAT_PHI3) {
        for (int i = 0; i < n; i++) {
            sb_printf(out, "<|%s|>", msgs[i].role);
            sb_put(out, msgs[i].text, msgs[i].len);
            sb_puts(out, "<|end|>");
        }
        sb_puts(out, "<|assistant|>");
        return;
    }
    if (f == CHAT_GLM4) {
        /* System messages first (in order), then the other turns; no default system message. */
        sb_puts(out, "[gMASK]<sop>");
        for (int i = 0; i < n; i++)
            if (is_role(&msgs[i], "system")) {
                sb_puts(out, "<|system|>\n");
                sb_put(out, msgs[i].text, msgs[i].len);
            }
        for (int i = 0; i < n; i++) {
            if (is_role(&msgs[i], "system")) continue;
            sb_puts(out, is_role(&msgs[i], "user") ? "<|user|>\n" : "<|assistant|>\n");
            sb_put(out, msgs[i].text, msgs[i].len);
        }
        sb_puts(out, "<|assistant|>");
        return;
    }
    if (f == CHAT_DEEPSEEK) {
        /* Rendered as Hugging Face renders the model's template (trim_blocks, lstrip_blocks). */
        int has_system = 0;
        for (int i = 0; i < n; i++) has_system |= is_role(&msgs[i], "system");
        sb_puts(out, "<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>");
        if (!has_system) sb_puts(out, DEEPSEEK_SYSTEM "\n");
        for (int i = 0; i < n; i++) {
            const chat_msg_t *m = &msgs[i];
            if (is_role(m, "system")) {
                sb_put(out, m->text, m->len);
            } else if (is_role(m, "user")) {
                sb_puts(out, "### Instruction:\n");
                sb_put(out, m->text, m->len);
                sb_puts(out, "\n");
            } else {
                sb_puts(out, "### Response:\n");
                sb_put(out, m->text, m->len);
                sb_puts(out, "\n<|EOT|>\n");
            }
        }
        sb_puts(out, "### Response:\n");
        return;
    }
    for (int i = 0; i < n; i++) {
        if (i == 0 && !is_role(&msgs[i], "system")) sb_puts(out, "<|im_start|>system\n" QWEN_SYSTEM "<|im_end|>\n");
        sb_printf(out, "<|im_start|>%s\n", msgs[i].role);
        sb_put(out, msgs[i].text, msgs[i].len);
        sb_puts(out, "<|im_end|>\n");
    }
    if (n == 0) sb_puts(out, "<|im_start|>system\n" QWEN_SYSTEM "<|im_end|>\n");
    sb_puts(out, "<|im_start|>assistant\n");
}

void chat_render(chat_format_t f, const chat_msg_t *msgs, int n, sb_t *out) {
    chat_render_opts(f, msgs, n, 0, out);
}

int chat_stop_ids(const tok_t *t, int32_t *out, int max) {
    static const char *names[] = {"<|im_end|>", "<|endoftext|>", "<|EOT|>",
                                  ("<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"),
                                  "<|user|>", "<|observation|>", "<|end|>"};
    enum { NNAMES = sizeof(names) / sizeof(names[0]) };
    int n = 0;
    int32_t cand[NNAMES + 1];
    cand[0] = tok_eos(t);
    for (int i = 0; i < NNAMES; i++) cand[i + 1] = tok_special(t, names[i]);
    for (int i = 0; i < NNAMES + 1 && n < max; i++) {
        int dup = cand[i] < 0;
        for (int k = 0; k < n && !dup; k++) dup = out[k] == cand[i];
        if (!dup) out[n++] = cand[i];
    }
    return n;
}
