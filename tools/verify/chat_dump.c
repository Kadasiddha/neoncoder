/*
 * Renders conversations with neoncoder's chat_render for tools/verify/chat_check.py.
 * Usage: chat_dump model.gguf cases.json out.json
 * cases.json: [[{"role": ..., "content": ...}, ...], ...]; out.json: {"format": n, "rendered": [...]}.
 */
#include <stdio.h>
#include <stdlib.h>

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

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: chat_dump model.gguf cases.json out.json\n");
        return 2;
    }
    char err[512];
    gguf_t *g = gguf_open(argv[1], err, sizeof err);
    if (!g) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    size_t n;
    char *text = slurp(argv[2], &n);
    json_doc_t *doc = text ? json_parse(text, n, err, sizeof err) : NULL;
    if (!doc) {
        fprintf(stderr, "cannot read %s: %s\n", argv[2], text ? err : "open failed");
        return 1;
    }
    const json_t *cases = json_root(doc);
    chat_format_t fmt = chat_format(g);
    sb_t out = {0};
    sb_printf(&out, "{\"format\": %d, \"rendered\": [", (int)fmt);
    for (size_t c = 0; c < cases->count; c++) {
        const json_t *conv = &cases->items[c];
        chat_msg_t *msgs = calloc(conv->count + 1, sizeof(chat_msg_t));
        for (size_t i = 0; i < conv->count; i++) {
            const json_t *role = json_get(&conv->items[i], "role"), *content = json_get(&conv->items[i], "content");
            msgs[i] = (chat_msg_t){role->str, content->str, content->len};
        }
        sb_t r = {0};
        chat_render(fmt, msgs, (int)conv->count, &r);
        if (c) sb_puts(&out, ", ");
        sb_json_str(&out, r.p ? r.p : "", r.len);
        sb_free(&r);
        free(msgs);
    }
    sb_puts(&out, "]}\n");
    FILE *f = fopen(argv[3], "wb");
    if (!f || out.oom || fwrite(out.p, 1, out.len, f) != out.len) return 1;
    fclose(f);
    sb_free(&out);
    json_free(doc);
    free(text);
    gguf_close(g);
    return 0;
}
