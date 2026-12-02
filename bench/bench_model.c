#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/model.h"

/*
 * Same methodology as llama-bench: pp = one batch of n_prompt tokens from an
 * empty context; tg = n_gen single-token evaluations from an empty context.
 * Each test is warmed up once and then repeated; reports mean and stddev.
 */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void report(const char *name, const double *tps, int reps, int threads, int precise) {
    double mean = 0, var = 0;
    for (int i = 0; i < reps; i++) mean += tps[i];
    mean /= reps;
    for (int i = 0; i < reps; i++) var += (tps[i] - mean) * (tps[i] - mean);
    double sd = reps > 1 ? sqrt(var / (reps - 1)) : 0;
    printf("| neoncoder | %-7s | %2d | %-7s | %8.2f ± %.2f |\n", precise ? "precise" : "int8", threads, name,
           mean, sd);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.gguf [threads=4] [reps=3] [n_prompt=512] [n_gen=128] [precise=0] [depth=0]\n", argv[0]);
        return 2;
    }
    int threads = argc > 2 ? atoi(argv[2]) : 4, reps = argc > 3 ? atoi(argv[3]) : 3;
    int n_prompt = argc > 4 ? atoi(argv[4]) : 512, n_gen = argc > 5 ? atoi(argv[5]) : 128;
    int precise = argc > 6 ? atoi(argv[6]) : 0;
    /* Like llama-bench -d: both tests run after `depth` tokens already in the context. */
    int depth = argc > 7 ? atoi(argv[7]) : 0;
    if (reps < 1 || n_prompt < 1 || n_gen < 1) return 2;

    char err[512];
    nc_model_t *m = nc_model_load(argv[1], err, sizeof(err));
    if (!m) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    nc_ctx_t *c = nc_ctx_create(m, depth + (n_prompt > n_gen ? n_prompt : n_gen), threads, precise, err, sizeof(err));
    if (!c) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)n_prompt);
    srand(1);
    for (int i = 0; i < n_prompt; i++) ids[i] = rand() % m->n_vocab;
    double *tps = malloc(sizeof(double) * (size_t)reps);
    int32_t *ctx_ids = malloc(sizeof(int32_t) * (size_t)(depth > 0 ? depth : 1));
    for (int i = 0; i < depth; i++) ctx_ids[i] = rand() % m->n_vocab;
    if (depth > 0 && nc_eval(c, ctx_ids, depth, 0)) return 1;

    for (int r = -1; r < reps; r++) {
        nc_truncate(c, depth);
        double t0 = now_sec();
        if (nc_eval(c, ids, n_prompt, 0)) return 1;
        if (r >= 0) tps[r] = n_prompt / (now_sec() - t0);
    }
    char name[32];
    if (depth) snprintf(name, sizeof(name), "pp%d @ d%d", n_prompt, depth);
    else snprintf(name, sizeof(name), "pp%d", n_prompt);
    report(name, tps, reps, threads, precise);

    for (int r = -1; r < reps; r++) {
        nc_truncate(c, depth);
        int32_t tok = ids[0];
        double t0 = now_sec();
        for (int i = 0; i < n_gen; i++) {
            if (nc_eval(c, &tok, 1, 0)) return 1;
            tok = ids[(i + 1) % n_prompt];
        }
        if (r >= 0) tps[r] = n_gen / (now_sec() - t0);
    }
    if (depth) snprintf(name, sizeof(name), "tg%d @ d%d", n_gen, depth);
    else snprintf(name, sizeof(name), "tg%d", n_gen);
    report(name, tps, reps, threads, precise);

    free(tps);
    free(ctx_ids);
    free(ids);
    nc_ctx_free(c);
    nc_model_free(m);
    return 0;
}
