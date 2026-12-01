#include <string.h>

#include "chat.h"

#define QWEN_SYSTEM "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
#define DEEPSEEK_SYSTEM                                                                            \
    "You are an AI programming assistant, utilizing the Deepseek Coder model, developed by "      \
    "Deepseek Company, and you only answer questions related to computer science. For "           \
    "politically sensitive questions, security and privacy issues, and other non-computer "       \
    "science questions, you will refuse to answer"

chat_format_t chat_format(const gguf_t *g) {
    gguf_str_t pre;
    if (gguf_get_str(g, "tokenizer.ggml.pre", &pre) && gguf_str_eq(pre, "deepseek-coder")) return CHAT_DEEPSEEK;
    if (gguf_get_str(g, "tokenizer.ggml.pre", &pre) && gguf_str_eq(pre, "glm4")) return CHAT_GLM4;
    return CHAT_CHATML;
}

static int is_role(const chat_msg_t *m, const char *r) { return !strcmp(m->role, r); }

void chat_render(chat_format_t f, const chat_msg_t *msgs, int n, sb_t *out) {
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

int chat_stop_ids(const tok_t *t, int32_t *out, int max) {
    static const char *names[] = {"<|im_end|>", "<|endoftext|>", "<|EOT|>",
                                  ("<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"),
                                  "<|user|>", "<|observation|>"};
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
