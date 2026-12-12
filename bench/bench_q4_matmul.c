#define _POSIX_C_SOURCE 200809L
/* _SC_NPROCESSORS_ONLN is an extension on both macOS and glibc. */
#define _DARWIN_C_SOURCE
#define _DEFAULT_SOURCE

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#include "../src/kernels/q4_matmul.h"
#include "../src/kernels/q4q8.h"
#include "../src/kernels/q8q8.h"
#include "../src/kernels/q4x4.h"
#include "../src/kernels/q6k.h"
#include "../src/kernels/qk.h"
#include "../src/kernels/qkx4.h"
#include <string.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Qwen2.5-7B MLP up/gate projection: hidden 3584 -> intermediate 18944. */
#define ROWS 18944
#define COLS 3584
/* Qwen2.5-7B K/V projection (3584 -> 512): small enough that dispatch overhead shows. */
#define KV_ROWS 512

static double run(const q4_block_t *w, int rows, const float *x, int n, float *y,
                  q4_pool_t *pool, int iters) {
    q4_matmul_neon(w, rows, COLS, x, n, y, pool);
    double t0 = now_sec();
    for (int i = 0; i < iters; i++) q4_matmul_neon(w, rows, COLS, x, n, y, pool);
    return (now_sec() - t0) / iters;
}

/* Includes quantizing the activations, which a real forward pass pays once per input. */
/* Same as run_q8 on weights repacked into 4-row groups (what the model uses for Q4_0). */
static double run_x4(const q4x4_block_t *w, int rows, const float *x, q8_block_t *xq, int n,
                     float *y, q4_pool_t *pool, int iters) {
    q8_quantize_neon(x, n, COLS, xq);
    q4x4q8_matmul_neon(w, rows, COLS, xq, n, y, pool);
    double t0 = now_sec();
    for (int i = 0; i < iters; i++) {
        q8_quantize_neon(x, n, COLS, xq);
        q4x4q8_matmul_neon(w, rows, COLS, xq, n, y, pool);
    }
    return (now_sec() - t0) / iters;
}

static double run_q8(const q4_block_t *w, int rows, const float *x, q8_block_t *xq, int n,
                     float *y, q4_pool_t *pool, int iters) {
    q8_quantize_neon(x, n, COLS, xq);
    q4q8_matmul_neon(w, rows, COLS, xq, n, y, pool);
    double t0 = now_sec();
    for (int i = 0; i < iters; i++) {
        q8_quantize_neon(x, n, COLS, xq);
        q4q8_matmul_neon(w, rows, COLS, xq, n, y, pool);
    }
    return (now_sec() - t0) / iters;
}

/* Multi-token sweep at 7B shapes, int8 path: `bench_q4_matmul sweep [threads=4]`. */
static int sweep(int threads) {
    const int ns[] = {1, 4, 16, 64}, shapes[][2] = {{18944, 3584}, {3584, 18944}, {512, 3584}};
    q4_pool_t *pool = q4_pool_create(threads);
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        int rows = shapes[s][0], cols = shapes[s][1], nb = cols / 32;
        q4_block_t *w4 = malloc(sizeof(q4_block_t) * (size_t)rows * nb);
        q8_0_block_t *w8 = malloc(sizeof(q8_0_block_t) * (size_t)rows * nb);
        float *x = malloc(sizeof(float) * 64 * (size_t)cols), *y = malloc(sizeof(float) * 64 * (size_t)rows);
        q8_block_t *xq = malloc(sizeof(q8_block_t) * 64 * (size_t)nb);
        for (size_t b = 0; b < (size_t)rows * nb; b++) {
            for (int i = 0; i < 16; i++) w4[b].qs[i] = (uint8_t)rand();
            for (int i = 0; i < 32; i++) w8[b].qs[i] = (int8_t)rand();
            w4[b].scale = w8[b].scale = 0.01f;
        }
        for (int i = 0; i < 64 * cols; i++) x[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        q8_quantize_neon(x, 64, cols, xq);
        for (size_t k = 0; k < sizeof(ns) / sizeof(ns[0]); k++) {
            int n = ns[k], iters = (n == 1 ? 50 : n == 4 ? 20 : 5) / (threads < 4 ? 4 / threads : 1);
            if (iters < 1) iters = 1;
            double best4 = 1e9, best8 = 1e9;
            for (int rep = 0; rep < 3; rep++) {
                double t0 = now_sec();
                for (int i = 0; i < iters; i++) q4q8_matmul_neon(w4, rows, cols, xq, n, y, pool);
                double t1 = now_sec();
                for (int i = 0; i < iters; i++) q8q8_matmul_neon(w8, rows, cols, xq, n, y, pool);
                double t2 = now_sec();
                if ((t1 - t0) / iters < best4) best4 = (t1 - t0) / iters;
                if ((t2 - t1) / iters < best8) best8 = (t2 - t1) / iters;
            }
            double ops = 2.0 * rows * cols * n;
            printf("%5dx%-5d n=%-2d  Q4_0 %9.1f us %6.0f GFLOP/s   Q8_0 %9.1f us %6.0f GFLOP/s\n", rows,
                   cols, n, best4 * 1e6, ops / best4 / 1e9, best8 * 1e6, ops / best8 / 1e9);
        }
        free(w4); free(w8); free(x); free(y); free(xq);
    }
    q4_pool_destroy(pool);
    return 0;
}

/*
 * Weight formats side by side at 18944 x 3584, int8 activations (quantizing
 * them included), 4 threads: `bench_q4_matmul kquant [rounds=9]`. The formats
 * run in turn within each round so machine noise hits them alike; prints the
 * median over rounds.
 */
enum { KQ_Q4_0, KQ_Q4_0X4, KQ_Q4_K, KQ_Q4_KX4, KQ_Q5_K, KQ_Q5_KX4, KQ_Q6_K, KQ_Q6_KX4, KQ_COUNT };
static const char *kq_name[KQ_COUNT] = {"Q4_0", "Q4_0 repacked", "Q4_K", "Q4_K repacked",
                                        "Q5_K", "Q5_K repacked", "Q6_K", "Q6_K repacked"};

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static int kquant(int rounds) {
    const int nsb = COLS / 256, nb = COLS / 32, ns[] = {1, 4, 8};
    size_t n32 = (size_t)ROWS * nb, nk = (size_t)ROWS * nsb;
    q4_block_t *w4 = malloc(sizeof(q4_block_t) * n32);
    q4x4_block_t *wx = malloc(q4x4_bytes(ROWS, COLS));
    q4k_block_t *wk4 = malloc(sizeof(q4k_block_t) * nk);
    q5k_block_t *wk5 = malloc(sizeof(q5k_block_t) * nk);
    q6k_block_t *wk6 = malloc(sizeof(q6k_block_t) * nk);
    q4kx4_block_t *wk4x = malloc(q4kx4_bytes(ROWS, COLS));
    q5kx4_block_t *wk5x = malloc(q5kx4_bytes(ROWS, COLS));
    q6kx4_block_t *wk6x = malloc(q6kx4_bytes(ROWS, COLS));
    float *xs = malloc(sizeof(float) * 8 * (size_t)nb);
    float *x = malloc(sizeof(float) * 8 * COLS), *y = malloc(sizeof(float) * 8 * ROWS);
    q8_block_t *xq = malloc(sizeof(q8_block_t) * 8 * (size_t)nb);
    double *t = malloc(sizeof(double) * KQ_COUNT * (size_t)rounds);
    if (!w4 || !wx || !wk4 || !wk5 || !wk6 || !wk4x || !wk5x || !wk6x || !xs || !x || !y || !xq || !t) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }
    unsigned char *bufs[] = {(unsigned char *)w4, (unsigned char *)wk4, (unsigned char *)wk5, (unsigned char *)wk6};
    size_t lens[] = {sizeof(q4_block_t) * n32, sizeof(q4k_block_t) * nk, sizeof(q5k_block_t) * nk,
                     sizeof(q6k_block_t) * nk};
    for (int k = 0; k < 4; k++)
        for (size_t i = 0; i < lens[k]; i++) bufs[k][i] = (unsigned char)rand();
    /* Finite fp16 scales: random bytes could be NaN / inf. */
    for (size_t b = 0; b < n32; b++) w4[b].scale = 0.01f;
    for (size_t b = 0; b < nk; b++) {
        wk4[b].d = wk5[b].d = 0.001f;
        wk4[b].dmin = wk5[b].dmin = 0.002f;
        wk6[b].scale = 0.001f;
    }
    q4x4_repack(w4, ROWS, COLS, wx, 0, ROWS);
    q4kx4_repack(wk4, ROWS, COLS, wk4x, 0, ROWS);
    q5kx4_repack(wk5, ROWS, COLS, wk5x, 0, ROWS);
    q6kx4_repack(wk6, ROWS, COLS, wk6x, 0, ROWS);
    const q4kx4_block_t *pk4 = wk4x;
    const q5kx4_block_t *pk5 = wk5x;
    const q6kx4_block_t *pk6 = wk6x;
    int rows1 = ROWS;
    for (int i = 0; i < 8 * COLS; i++) x[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
    double bytes[KQ_COUNT] = {(double)lens[0], (double)lens[0], (double)lens[1], (double)lens[1],
                              (double)lens[2], (double)lens[2], (double)lens[3], (double)lens[3]};
    q4_pool_t *pool = q4_pool_create(4);
    printf("shape %d x %d, int8 activations, 4 threads, median of %d alternating rounds\n", ROWS, COLS, rounds);
    printf("%-14s %3s %10s %8s %9s %10s\n", "format", "n", "us", "GB/s", "GFLOP/s", "weights");
    for (size_t k = 0; k < sizeof(ns) / sizeof(ns[0]); k++) {
        int n = ns[k], iters = n == 1 ? 40 : n == 4 ? 20 : 10;
        for (int r = -1; r < rounds; r++) /* round -1 warms up */
            for (int f = 0; f < KQ_COUNT; f++) {
                double t0 = now_sec();
                for (int i = 0; i < iters; i++) {
                    q8_quantize_neon(x, n, COLS, xq);
                    switch (f) {
                    case KQ_Q4_0: q4q8_matmul_neon(w4, ROWS, COLS, xq, n, y, pool); break;
                    case KQ_Q4_0X4: q4x4q8_matmul_neon(wx, ROWS, COLS, xq, n, y, pool); break;
                    case KQ_Q4_K: q4k8_matmul_neon(wk4, ROWS, COLS, xq, n, y, pool); break;
                    case KQ_Q4_KX4: /* the block sums are part of the cost */
                        q8_block_sums(xq, (size_t)n * nb, xs);
                        q4kx4q8_matmul_multi(1, &pk4, &rows1, COLS, xq, xs, n, &y, pool);
                        break;
                    case KQ_Q6_KX4: q6kx4q8_matmul_multi(1, &pk6, &rows1, COLS, xq, n, &y, pool); break;
                    case KQ_Q5_K: q5k8_matmul_neon(wk5, ROWS, COLS, xq, n, y, pool); break;
                    case KQ_Q5_KX4:
                        q8_block_sums(xq, (size_t)n * nb, xs);
                        q5kx4q8_matmul_multi(1, &pk5, &rows1, COLS, xq, xs, n, &y, pool);
                        break;
                    default: q6k8_matmul_neon(wk6, ROWS, COLS, xq, n, y, pool); break;
                    }
                }
                if (r >= 0) t[f * rounds + r] = (now_sec() - t0) / iters;
            }
        for (int f = 0; f < KQ_COUNT; f++) {
            qsort(t + f * rounds, (size_t)rounds, sizeof(double), cmp_double);
            double med = t[f * rounds + rounds / 2];
            printf("%-14s %3d %10.1f %8.1f %9.0f %7.1f MB\n", kq_name[f], n, med * 1e6, bytes[f] / med / 1e9,
                   2.0 * ROWS * COLS * n / med / 1e9, bytes[f] / 1e6);
        }
    }
    q4_pool_destroy(pool);
    free(w4); free(wx); free(wk4); free(wk5); free(wk6); free(wk4x); free(wk5x); free(wk6x); free(xs);
    free(x); free(y); free(xq); free(t);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "sweep")) return sweep(argc > 2 ? atoi(argv[2]) : 4);
    if (argc > 1 && !strcmp(argv[1], "kquant")) return kquant(argc > 2 && atoi(argv[2]) > 0 ? atoi(argv[2]) : 9);
    srand(7);
    int nblocks = COLS / Q4_BLOCK_WEIGHTS;
    size_t wblocks = (size_t)ROWS * nblocks;
    const int max_n = 8;
    q4_block_t *w = malloc(sizeof(q4_block_t) * wblocks);
    float *x = malloc(sizeof(float) * (size_t)max_n * COLS);
    float *y = malloc(sizeof(float) * (size_t)max_n * ROWS);
    if (!w || !x || !y) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }
    for (size_t b = 0; b < wblocks; b++) {
        for (int i = 0; i < Q4_BLOCK_BYTES; i++) w[b].qs[i] = (uint8_t)(rand() & 0xFF);
        w[b].scale = 0.01f;
    }
    for (int i = 0; i < max_n * COLS; i++) x[i] = (float)(rand() % 2000 - 1000) / 1000.0f;

    double wbytes = (double)sizeof(q4_block_t) * wblocks;
    int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
    printf("shape %d x %d, weights %.1f MB\n", ROWS, COLS, wbytes / 1e6);

    const int thread_counts[] = {1, 2, 4, ncpu};
    const int nconf = sizeof(thread_counts) / sizeof(thread_counts[0]);
    q4_pool_t *pools[4];
    for (int i = 0; i < nconf; i++) pools[i] = q4_pool_create(thread_counts[i]);

    q8_block_t *xq = malloc(sizeof(q8_block_t) * (size_t)max_n * nblocks);
    double kv_bytes = wbytes * KV_ROWS / ROWS;
    printf("%-26s %-8s %12s %12s %8s\n", "", "", "fp32 acts", "int8 acts", "speedup");
    for (int i = 0; i < nconf; i++) {
        double f = run(w, ROWS, x, 1, y, pools[i], 50);
        double q = run_q8(w, ROWS, x, xq, 1, y, pools[i], 50);
        printf("matvec %5dx%d n=1   threads=%-2d %9.1f us %9.1f us %7.2fx   (%.1f GB/s int8)\n",
               ROWS, COLS, thread_counts[i], f * 1e6, q * 1e6, f / q, wbytes / q / 1e9);
    }
    for (int i = 0; i < nconf; i++) {
        double f = run(w, KV_ROWS, x, 1, y, pools[i], 2000);
        double q = run_q8(w, KV_ROWS, x, xq, 1, y, pools[i], 2000);
        printf("matvec %5dx%d n=1   threads=%-2d %9.1f us %9.1f us %7.2fx   (%.1f GB/s int8)\n",
               KV_ROWS, COLS, thread_counts[i], f * 1e6, q * 1e6, f / q, kv_bytes / q / 1e9);
    }
    double f = run(w, ROWS, x, max_n, y, pools[nconf - 1], 20);
    double q = run_q8(w, ROWS, x, xq, max_n, y, pools[nconf - 1], 20);
    printf("matmul %5dx%d n=%d   threads=%-2d %9.1f us %9.1f us %7.2fx   (%.0f GFLOP/s int8)\n",
           ROWS, COLS, max_n, ncpu, f * 1e6, q * 1e6, f / q,
           2.0 * ROWS * COLS * max_n / q / 1e9);

    /* Repacked weights (the model's int8 path) on 4 threads, for every token count up to 8. */
    q4x4_block_t *wx = malloc(q4x4_bytes(ROWS, COLS));
    if (wx) {
        q4x4_repack(w, ROWS, COLS, wx, 0, ROWS);
        printf("repacked 4-row groups, int8 acts, threads=4:\n");
        for (int n = 1; n <= max_n; n++) {
            double r = run_x4(wx, ROWS, x, xq, n, y, pools[2], n == 1 ? 50 : 20);
            double ru = run_q8(w, ROWS, x, xq, n, y, pools[2], n == 1 ? 50 : 20);
            printf("matmul %5dx%d n=%d   %9.1f us (unpacked %9.1f us)  %6.0f GFLOP/s  %5.1f GB/s\n", ROWS, COLS,
                   n, r * 1e6, ru * 1e6, 2.0 * ROWS * COLS * n / r / 1e9, wbytes / r / 1e9);
        }
        free(wx);
    }
    free(xq);

    for (int i = 0; i < nconf; i++) q4_pool_destroy(pools[i]);

    free(w); free(x); free(y);
    return 0;
}
