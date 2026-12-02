/*
 * llama.cpp reference harness for tools/compare_llamacpp.py (uses only llama.h).
 * Build against a llama.cpp checkout L (CPU build):
 *   cc -O2 -IL/include -IL/ggml/include -o llama_ref tools/llama_ref.c \
 *      L/build/src/libllama.a L/build/ggml/src/libggml.a L/build/ggml/src/libggml-cpu.a \
 *      L/build/ggml/src/libggml-base.a -lc++ -lm -lpthread
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "llama.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static int argmax(const float *l, int n) { int b = 0; for (int i = 1; i < n; i++) if (l[i] > l[b]) b = i; return b; }

int main(int argc, char **argv) {
    const char *model = NULL, *ids_path = NULL, *out = NULL, *text_path = NULL;
    int threads = 4, gen = 0, exact = 0, add_special = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m")) model = argv[++i];
        else if (!strcmp(argv[i], "-i")) ids_path = argv[++i];
        else if (!strcmp(argv[i], "-o")) out = argv[++i];
        else if (!strcmp(argv[i], "--text")) text_path = argv[++i];
        else if (!strcmp(argv[i], "-t")) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gen")) gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--exact")) exact = 1;
        else if (!strcmp(argv[i], "--add-special")) add_special = 1;
    }
    /* Any number of ids; the context below is sized to fit them. */
    int cap = 4096, n = 0, v;
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)cap);
    if (ids_path) {
        FILE *f = fopen(ids_path, "r");
        if (!f) { fprintf(stderr, "cannot read %s\n", ids_path); return 1; }
        while (fscanf(f, "%d", &v) == 1) {
            if (n == cap) { cap *= 2; ids = realloc(ids, sizeof(int32_t) * (size_t)cap); }
            ids[n++] = v;
        }
        fclose(f);
    }

    llama_backend_init();
    double t0 = now();
    struct llama_model *m = llama_model_load_from_file(model, llama_model_default_params());
    if (!m) { fprintf(stderr, "load failed\n"); return 1; }
    const struct llama_vocab *vocab = llama_model_get_vocab(m);
    int nv = llama_vocab_n_tokens(vocab);
    /* Tokenize before creating the context, so the context can be sized to the prompt. */
    if (text_path) {
        static char text[1 << 20];
        FILE *f = fopen(text_path, "rb");
        if (!f) { fprintf(stderr, "cannot read %s\n", text_path); return 1; }
        size_t len = fread(text, 1, sizeof(text), f);
        fclose(f);
        n = llama_tokenize(vocab, text, (int32_t)len, ids, cap, add_special, 1);
        if (n < 0) {
            cap = -n;
            ids = realloc(ids, sizeof(int32_t) * (size_t)cap);
            n = llama_tokenize(vocab, text, (int32_t)len, ids, cap, add_special, 1);
        }
        printf("prompt_ids");
        for (int i = 0; i < n; i++) printf(" %d", ids[i]);
        printf("\n");
    }
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + gen > 2048 ? (uint32_t)(n + gen) : 2048;
    cp.n_batch = cp.n_ubatch = n > 512 ? n : 512;
    cp.n_threads = cp.n_threads_batch = threads;
    if (exact) {
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k = cp.type_v = GGML_TYPE_F32;
    }
    struct llama_context *ctx = llama_init_from_model(m, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
    double t_load = now() - t0;
    struct llama_batch_ext *b = llama_batch_ext_init(ctx);
    for (int i = 0; i < n; i++) {
        int idx = llama_batch_ext_add_token(b, 0, ids[i]);
        llama_pos p = i;
        llama_batch_ext_set_pos(b, idx, &p);
        llama_batch_ext_set_output_logits(b, idx, 1);
    }
    double t1 = now();
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b)) { fprintf(stderr, "decode failed\n"); return 1; }
    double t_prompt = now() - t1;
    if (out) {
        FILE *o = fopen(out, "wb");
        for (int i = 0; i < n; i++) fwrite(llama_get_logits_ith(ctx, i), sizeof(float), nv, o);
        fclose(o);
    }
    printf("n_vocab %d\nload_s %.3f\nprompt_s %.3f\n", nv, t_load, t_prompt);
    if (gen) {
        int tok = argmax(llama_get_logits_ith(ctx, n - 1), nv);
        printf("gen_ids");
        for (int k = 0; k < gen; k++) {
            if (llama_vocab_is_eog(vocab, tok)) break;
            printf(" %d", tok);
            llama_batch_ext_clear(b);
            int idx = llama_batch_ext_add_token(b, 0, tok);
            llama_pos p = n + k;
            llama_batch_ext_set_pos(b, idx, &p);
            llama_batch_ext_set_output_logits(b, idx, 1);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b)) break;
            tok = argmax(llama_get_logits_ith(ctx, 0), nv);
        }
        printf("\n");
    }
    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(m);
    free(ids);
    return 0;
}
