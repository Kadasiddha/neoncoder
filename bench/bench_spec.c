#define _POSIX_C_SOURCE 200809L
/*
 * Speculative decoding settings compared in one process: both models are
 * loaded once and every (prompt, setting) pair is run in turn, several
 * rounds, so start-up paging and slow drift affect all settings alike.
 *
 *   ./bench_spec target.gguf draft.gguf [rounds=3] [n_gen=128] [threads=4]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/chat.h"
#include "../src/model.h"
#include "../src/spec.h"
#include "../src/tokenizer.h"

static const char *PROMPTS[] = {
    "Write a C function that reverses a string in place.",
    "Explain what a mutex is in two sentences.",
    "Write a Python function to check if a number is prime.",
    "Write a bash one-liner that counts lines in all .py files.",
};
#define N_PROMPTS (int)(sizeof(PROMPTS) / sizeof(PROMPTS[0]))

/* k = 0 means plain greedy decoding without the draft. */
static const struct { int k; float p; } SETTINGS[] = {
    {0, 0}, {4, 0}, {4, 0.3f}, {4, 0.5f}, {4, 0.7f}, {6, 0.5f}, {6, 0.7f}, {8, 0.7f}, {8, 0.8f},
};
#define N_SETTINGS (int)(sizeof(SETTINGS) / sizeof(SETTINGS[0]))

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    int32_t ids[1024];
    int n;
} collect_t;

static int collect(void *user, int32_t id) {
    collect_t *c = user;
    if (c->n < 1024) c->ids[c->n++] = id;
    return 0;
}

static int32_t argmax(const float *v, int n) {
    int32_t b = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[b]) b = i;
    return b;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s target.gguf draft.gguf [rounds=3] [n_gen=128] [threads=4]\n", argv[0]);
        return 1;
    }
    int rounds = argc > 3 ? atoi(argv[3]) : 3, n_gen = argc > 4 ? atoi(argv[4]) : 128;
    int threads = argc > 5 ? atoi(argv[5]) : 4, n_ctx = 1024;
    char err[256];
    nc_model_t *tm = nc_model_load(argv[1], err, sizeof(err));
    nc_model_t *dm = tm ? nc_model_load(argv[2], err, sizeof(err)) : NULL;
    tok_t *tok = dm ? tok_load(tm->gguf, err, sizeof(err)) : NULL;
    nc_ctx_t *tc = tok ? nc_ctx_create(tm, n_ctx, threads, 0, err, sizeof(err)) : NULL;
    nc_ctx_t *dc = tc ? nc_ctx_create(dm, n_ctx, threads, 0, err, sizeof(err)) : NULL;
    if (!dc) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    int32_t stop[8];
    int n_stop = chat_stop_ids(tok, stop, 8);

    int32_t *prompt_ids[N_PROMPTS];
    int prompt_n[N_PROMPTS], ref_n[N_PROMPTS];
    int32_t ref[N_PROMPTS][1024];
    for (int p = 0; p < N_PROMPTS; p++) {
        sb_t text = {0};
        chat_msg_t msg = {"user", PROMPTS[p], strlen(PROMPTS[p])};
        chat_render(chat_format(tm->gguf), &msg, 1, &text);
        size_t n = tok_encode(tok, text.p, text.len, 1, NULL, 0);
        prompt_ids[p] = malloc(sizeof(int32_t) * n);
        tok_encode(tok, text.p, text.len, 1, prompt_ids[p], n);
        prompt_n[p] = (int)n;
        ref_n[p] = -1;
        free(text.p);
    }

    double best[N_SETTINGS][N_PROMPTS];
    int count[N_PROMPTS] = {0};
    for (int s = 0; s < N_SETTINGS; s++)
        for (int p = 0; p < N_PROMPTS; p++) best[s][p] = 0;
    int mismatches = 0;

    for (int r = 0; r < rounds; r++) {
        for (int p = 0; p < N_PROMPTS; p++) {
            for (int s = 0; s < N_SETTINGS; s++) {
                nc_truncate(tc, 0);
                nc_truncate(dc, 0);
                if (nc_eval(tc, prompt_ids[p], prompt_n[p], 0)) return 1;
                collect_t got = {{0}, 0};
                double t0 = now_sec();
                if (SETTINGS[s].k == 0) {
                    int32_t id = argmax(nc_logits(tc), tm->n_vocab);
                    for (;;) {
                        int is_stop = 0;
                        for (int i = 0; i < n_stop; i++) is_stop |= id == stop[i];
                        if (is_stop) break;
                        collect(&got, id);
                        if (got.n == n_gen || nc_eval(tc, &id, 1, 0)) break;
                        id = argmax(nc_logits(tc), tm->n_vocab);
                    }
                } else {
                    /* The draft's prompt is part of the cost of drafting. */
                    if (nc_eval(dc, prompt_ids[p], prompt_n[p], 0)) return 1;
                    if (nc_spec_generate(tc, dc, SETTINGS[s].k, SETTINGS[s].p, n_gen, stop, n_stop, collect, &got,
                                         NULL) < 0)
                        return 1;
                }
                double tps = got.n / (now_sec() - t0);
                if (ref_n[p] < 0) {
                    ref_n[p] = got.n;
                    memcpy(ref[p], got.ids, sizeof(int32_t) * (size_t)got.n);
                    count[p] = got.n;
                } else if (got.n != ref_n[p] || memcmp(got.ids, ref[p], sizeof(int32_t) * (size_t)got.n)) {
                    mismatches++;
                }
                if (tps > best[s][p]) best[s][p] = tps;
            }
        }
        fprintf(stderr, "round %d of %d done\n", r + 1, rounds);
    }

    printf("tok/s, best of %d rounds (%d threads); tokens per prompt:", rounds, threads);
    for (int p = 0; p < N_PROMPTS; p++) printf(" %d", count[p]);
    printf("\n%-14s", "setting");
    for (int p = 0; p < N_PROMPTS; p++) printf("  prompt %d", p + 1);
    printf("  all prompts\n");
    for (int s = 0; s < N_SETTINGS; s++) {
        char name[32];
        if (SETTINGS[s].k) snprintf(name, sizeof(name), "k=%d p=%.1f", SETTINGS[s].k, SETTINGS[s].p);
        else snprintf(name, sizeof(name), "plain");
        double total_t = 0;
        int total_n = 0;
        printf("%-14s", name);
        for (int p = 0; p < N_PROMPTS; p++) {
            printf("  %8.1f", best[s][p]);
            total_t += count[p] / best[s][p];
            total_n += count[p];
        }
        printf("  %8.1f\n", total_n / total_t);
    }
    printf("outputs differing from plain greedy: %d\n", mismatches);
    return mismatches != 0;
}
