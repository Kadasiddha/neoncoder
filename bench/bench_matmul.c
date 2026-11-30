#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "../src/kernels/q4_dot.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void) {
    srand(42);
    const int NUM_BLOCKS = 1 << 16;
    const int ITERS = 2000;

    q4_block_t *blocks = malloc(sizeof(q4_block_t) * (size_t)NUM_BLOCKS);
    float *acts = malloc(sizeof(float) * Q4_BLOCK_WEIGHTS);
    if (!blocks || !acts) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }

    for (int b = 0; b < NUM_BLOCKS; b++) {
        for (int i = 0; i < Q4_BLOCK_BYTES; i++) {
            blocks[b].qs[i] = (uint8_t)(rand() & 0xFF);
        }
        blocks[b].scale = 0.01f + (float)(rand() % 100) / 1000.0f;
    }
    for (int i = 0; i < Q4_BLOCK_WEIGHTS; i++) {
        acts[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
    }

    double max_diff = 0.0;
    for (int b = 0; b < NUM_BLOCKS; b++) {
        float s = q4_dot_scalar(&blocks[b], acts);
        float n = q4_dot_neon(&blocks[b], acts);
        double diff = fabs((double)s - (double)n);
        if (diff > max_diff) max_diff = diff;
    }
    printf("correctness: max |scalar - neon| = %g\n", max_diff);

    volatile float sink = 0.0f;

    double t0 = now_sec();
    for (int it = 0; it < ITERS; it++) {
        for (int b = 0; b < NUM_BLOCKS; b++) {
            sink += q4_dot_scalar(&blocks[b], acts);
        }
    }
    double t1 = now_sec();
    for (int it = 0; it < ITERS; it++) {
        for (int b = 0; b < NUM_BLOCKS; b++) {
            sink += q4_dot_neon(&blocks[b], acts);
        }
    }
    double t2 = now_sec();

    double scalar_time = t1 - t0;
    double neon_time = t2 - t1;
    long long total_dots = (long long)NUM_BLOCKS * ITERS;

    printf("scalar: %.3f s  (%.1f M dots/s)\n", scalar_time,
           (double)total_dots / scalar_time / 1e6);
    printf("neon:   %.3f s  (%.1f M dots/s)\n", neon_time,
           (double)total_dots / neon_time / 1e6);
    printf("speedup: %.2fx\n", scalar_time / neon_time);
    printf("(sink=%f, ignore)\n", sink);

    free(blocks);
    free(acts);
    return 0;
}
