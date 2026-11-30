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

int main(void) {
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
    free(xq);

    for (int i = 0; i < nconf; i++) q4_pool_destroy(pools[i]);

    free(w); free(x); free(y);
    return 0;
}
