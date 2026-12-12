/*
 * Renders conversations with neoncoder's chat_render_opts for tools/verify/chat_check.py.
 * Usage: chat_dump [--no-think] model.gguf cases.json out.json
 * cases.json: [[{"role": ..., "content": ...}, ...], ...];
 * out.json: {"format": n, "rendered": [...]} (plus "rendered_no_think": [...] for CHAT_QWEN3).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat.h"

static char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *p = malloc((size_t)sz + 1);
    *n = p ? fread(p, 1, (size_t)sz, f) : 0;
    fclose(f);
    return p;
}

static void dump_cases(chat_format_t fmt, const json_t *cases, int no_think, sb_t *out) {
    sb_puts(out, "[");
    for (size_t c = 0; c < cases->count; c++) {
        const json_t *conv = &cases->items[c];
        chat_msg_t *msgs = calloc(conv->count + 1, sizeof(chat_msg_t));
        for (size_t i = 0; i < conv->count; i++) {
            const json_t *role = json_get(&conv->items[i], "role"), *content = json_get(&conv->items[i], "content");
            msgs[i] = (chat_msg_t){role->str, content->str, content->len};
        }
        sb_t r = {0};
        chat_render_opts(fmt, msgs, (int)conv->count, no_think, &r);
        if (c) sb_puts(out, ", ");
        sb_json_str(out, r.p ? r.p : "", r.len);
        sb_free(&r);
        free(msgs);
    }
    sb_puts(out, "]");
}

int main(int argc, char **argv) {
    int only_no_think = 0, arg = 1;
    if (argc > 1 && !strcmp(argv[1], "--no-think")) {
        only_no_think = 1;
        arg = 2;
    }
    if (argc - arg != 3) {
        fprintf(stderr, "usage: chat_dump [--no-think] model.gguf cases.json out.json\n");
        return 2;
    }
    char err[512];
    gguf_t *g = gguf_open(argv[arg], err, sizeof err);
    if (!g) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    size_t n;
    char *text = slurp(argv[arg + 1], &n);
    json_doc_t *doc = text ? json_parse(text, n, err, sizeof err) : NULL;
    if (!doc) {
        fprintf(stderr, "cannot read %s: %s\n", argv[arg + 1], text ? err : "open failed");
        return 1;
    }
    const json_t *cases = json_root(doc);
    chat_format_t fmt = chat_format(g);
    sb_t out = {0};
    sb_printf(&out, "{\"format\": %d, \"rendered\": ", (int)fmt);
    dump_cases(fmt, cases, only_no_think, &out);
    if (!only_no_think && fmt == CHAT_QWEN3) {
        sb_puts(&out, ", \"rendered_no_think\": ");
        dump_cases(fmt, cases, 1, &out);
    }
    sb_puts(&out, "}\n");
    FILE *f = fopen(argv[arg + 2], "wb");
    if (!f || out.oom || fwrite(out.p, 1, out.len, f) != out.len) return 1;
    fclose(f);
    sb_free(&out);
    json_free(doc);
    free(text);
    gguf_close(g);
    return 0;
}
