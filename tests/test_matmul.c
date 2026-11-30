#define _POSIX_C_SOURCE 200809L

#include <float.h>
#include <stdatomic.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/kernels/q4_matmul.h"

static int failures = 0;
static int checks = 0;

/* Shared pools reused across every check, as an engine would. -1 and 0 clamp to 1. */
static const int pool_sizes[] = {-1, 0, 2, 3, 7, 8, 16};
#define NPOOLS (sizeof(pool_sizes) / sizeof(pool_sizes[0]))
static q4_pool_t *pools[NPOOLS];

#define EXPECT(cond, ...)                      \
    do {                                       \
        checks++;                              \
        if (!(cond)) {                         \
            failures++;                        \
            printf("FAIL: " __VA_ARGS__);      \
            printf("\n");                      \
        }                                      \
    } while (0)

/* Dequantizes straight from the format spec in q4_dot.h, independent of both kernels. */
static double ref_weight(const q4_block_t *b, int j) {
    int q = j < Q4_BLOCK_BYTES ? (b->qs[j] & 0x0F) : (b->qs[j - Q4_BLOCK_BYTES] >> 4);
    return (double)(q - 8) * (double)b->scale;
}

static void ref_matmul(const q4_block_t *w, int rows, int cols, const float *x, int n,
                       double *y, double *abs_y) {
    int nb = cols / Q4_BLOCK_WEIGHTS;
    for (int t = 0; t < n; t++) {
        for (int r = 0; r < rows; r++) {
            double s = 0.0, a = 0.0;
            for (int c = 0; c < cols; c++) {
                const q4_block_t *blk = &w[(size_t)r * nb + c / Q4_BLOCK_WEIGHTS];
                double p = ref_weight(blk, c % Q4_BLOCK_WEIGHTS) * (double)x[(size_t)t * cols + c];
                s += p;
                a += fabs(p);
            }
            y[(size_t)t * rows + r] = s;
            abs_y[(size_t)t * rows + r] = a;
        }
    }
}

typedef enum { FILL_RANDOM, FILL_MIN, FILL_MAX, FILL_ZERO_SCALE, FILL_NEG_SCALE, FILL_BIG } fill_t;

static const char *fill_name[] = {"random", "all -8", "all +7", "scale 0", "neg scale", "big acts"};

static void fill(q4_block_t *w, size_t nblk, float *x, size_t nx, fill_t mode) {
    for (size_t b = 0; b < nblk; b++) {
        for (int i = 0; i < Q4_BLOCK_BYTES; i++) {
            uint8_t v = (uint8_t)(rand() & 0xFF);
            if (mode == FILL_MIN) v = 0x00;
            if (mode == FILL_MAX) v = 0xFF;
            w[b].qs[i] = v;
        }
        float s = 0.01f + (float)(rand() % 100) / 1000.0f;
        if (mode == FILL_ZERO_SCALE) s = 0.0f;
        if (mode == FILL_NEG_SCALE) s = -s;
        w[b].scale = s;
    }
    for (size_t i = 0; i < nx; i++) {
        float v = (float)(rand() % 2000 - 1000) / 1000.0f;
        x[i] = mode == FILL_BIG ? v * 1e4f : v;
    }
}

/*
 * Bound for float summation of `cols` terms: cols * eps * sum|terms|, plus a
 * small absolute floor for exact-zero sums.
 */
static int within_bound(double got, double want, double abs_sum, int cols) {
    double bound = (double)cols * FLT_EPSILON * abs_sum + 1e-30;
    return fabs(got - want) <= bound;
}

static void check_case(int rows, int cols, int n, fill_t mode) {
    int nb = cols / Q4_BLOCK_WEIGHTS;
    size_t ny = (size_t)n * rows;
    q4_block_t *w = malloc(sizeof(q4_block_t) * (size_t)rows * nb);
    float *x = malloc(sizeof(float) * (size_t)n * cols);
    double *ref = malloc(sizeof(double) * ny);
    double *abs_ref = malloc(sizeof(double) * ny);
    float *ys = malloc(sizeof(float) * ny);
    float *y1 = malloc(sizeof(float) * ny);
    float *yt = malloc(sizeof(float) * ny);
    fill(w, (size_t)rows * nb, x, (size_t)n * cols, mode);
    ref_matmul(w, rows, cols, x, n, ref, abs_ref);

    for (size_t i = 0; i < ny; i++) ys[i] = y1[i] = NAN;
    q4_matmul_scalar(w, rows, cols, x, n, ys);
    q4_matmul_neon(w, rows, cols, x, n, y1, NULL);

    double worst_s = 0.0, worst_n = 0.0;
    int bad_s = 0, bad_n = 0;
    for (size_t i = 0; i < ny; i++) {
        double scale = abs_ref[i] > 0 ? (double)cols * FLT_EPSILON * abs_ref[i] : 1.0;
        if (!within_bound(ys[i], ref[i], abs_ref[i], cols)) bad_s++;
        if (!within_bound(y1[i], ref[i], abs_ref[i], cols)) bad_n++;
        double es = fabs(ys[i] - ref[i]) / scale, en = fabs(y1[i] - ref[i]) / scale;
        if (es > worst_s) worst_s = es;
        if (en > worst_n) worst_n = en;
    }
    EXPECT(bad_s == 0, "scalar vs ref  rows=%d cols=%d n=%d %s: %d outputs out of bound",
           rows, cols, n, fill_name[mode], bad_s);
    EXPECT(bad_n == 0, "neon vs ref    rows=%d cols=%d n=%d %s: %d outputs out of bound",
           rows, cols, n, fill_name[mode], bad_n);

    /* Every row is computed by the same code regardless of split, so results must be bitwise equal. */
    for (size_t k = 0; k < NPOOLS; k++) {
        for (size_t i = 0; i < ny; i++) yt[i] = NAN;
        q4_matmul_neon(w, rows, cols, x, n, yt, pools[k]);
        EXPECT(memcmp(yt, y1, sizeof(float) * ny) == 0,
               "pool size %d not bitwise equal to single-threaded (rows=%d cols=%d n=%d %s)",
               q4_pool_size(pools[k]), rows, cols, n, fill_name[mode]);
    }

    printf("rows=%-5d cols=%-5d n=%-2d %-9s  worst err / bound: scalar %.4f  neon %.4f\n",
           rows, cols, n, fill_name[mode], worst_s, worst_n);
    free(w); free(x); free(ref); free(abs_ref); free(ys); free(y1); free(yt);
}

static void check_exact_values(void) {
    /* Single block, all weights +7 (0xFF), scale 0.5, acts all 1 -> 32 * 7 * 0.5 = 112. */
    q4_block_t b;
    memset(b.qs, 0xFF, sizeof(b.qs));
    b.scale = 0.5f;
    float x[Q4_BLOCK_WEIGHTS];
    for (int i = 0; i < Q4_BLOCK_WEIGHTS; i++) x[i] = 1.0f;
    float y = 0;
    q4_matmul_neon(&b, 1, Q4_BLOCK_WEIGHTS, x, 1, &y, NULL);
    EXPECT(y == 112.0f, "all +7: expected 112, got %g", y);

    /* Nibble ordering: only byte 3 low nibble = 9 (+1) and byte 5 high nibble = 10 (+2). */
    memset(b.qs, 0x88, sizeof(b.qs));
    b.qs[3] = 0x89;
    b.qs[5] = 0xA8;
    b.scale = 1.0f;
    for (int i = 0; i < Q4_BLOCK_WEIGHTS; i++) x[i] = (float)(i + 1);
    q4_matmul_neon(&b, 1, Q4_BLOCK_WEIGHTS, x, 1, &y, NULL);
    /* weight index 3 -> x=4, weight index 16+5 -> x=22: 1*4 + 2*22 = 48. */
    EXPECT(y == 48.0f, "nibble order: expected 48, got %g", y);
    float ys = 0;
    q4_matmul_scalar(&b, 1, Q4_BLOCK_WEIGHTS, x, 1, &ys);
    EXPECT(ys == 48.0f, "nibble order (scalar): expected 48, got %g", ys);

    /* NaN in activations must propagate, not be silently dropped. */
    memset(b.qs, 0x99, sizeof(b.qs));
    for (int i = 0; i < Q4_BLOCK_WEIGHTS; i++) x[i] = 1.0f;
    x[17] = NAN;
    q4_matmul_neon(&b, 1, Q4_BLOCK_WEIGHTS, x, 1, &y, NULL);
    EXPECT(isnan(y), "NaN activation: expected NaN, got %g", y);
}

static void check_no_overwrite(void) {
    /* Output buffer with guard words on both sides: only the n*rows outputs may change. */
    const int rows = 37, cols = 96, n = 3, guard = 16;
    int nb = cols / Q4_BLOCK_WEIGHTS;
    q4_block_t *w = malloc(sizeof(q4_block_t) * rows * nb);
    float *x = malloc(sizeof(float) * n * cols);
    float *buf = malloc(sizeof(float) * (n * rows + 2 * guard));
    fill(w, (size_t)rows * nb, x, (size_t)n * cols, FILL_RANDOM);
    for (size_t k = 0; k < NPOOLS; k++) {
        int threads = q4_pool_size(pools[k]);
        for (int i = 0; i < n * rows + 2 * guard; i++) buf[i] = -12345.0f;
        q4_matmul_neon(w, rows, cols, x, n, buf + guard, pools[k]);
        int clobbered = 0, unwritten = 0;
        for (int i = 0; i < guard; i++) {
            clobbered += buf[i] != -12345.0f;
            clobbered += buf[guard + n * rows + i] != -12345.0f;
        }
        for (int i = 0; i < n * rows; i++) unwritten += buf[guard + i] == -12345.0f;
        EXPECT(clobbered == 0 && unwritten == 0,
               "threads=%d: %d guard words clobbered, %d outputs unwritten", threads,
               clobbered, unwritten);
    }
    free(w); free(x); free(buf);
}

static void check_repeated_calls(void) {
    /* Many back-to-back threaded calls: catches races or leaked thread state between calls. */
    const int rows = 512, cols = 256, n = 2;
    int nb = cols / Q4_BLOCK_WEIGHTS;
    q4_block_t *w = malloc(sizeof(q4_block_t) * rows * nb);
    float *x = malloc(sizeof(float) * n * cols);
    float *first = malloc(sizeof(float) * n * rows);
    float *y = malloc(sizeof(float) * n * rows);
    fill(w, (size_t)rows * nb, x, (size_t)n * cols, FILL_RANDOM);
    q4_matmul_neon(w, rows, cols, x, n, first, NULL);
    int mismatches = 0;
    for (int it = 0; it < 5000; it++) {
        q4_matmul_neon(w, rows, cols, x, n, y, pools[it % NPOOLS]);
        mismatches += memcmp(y, first, sizeof(float) * n * rows) != 0;
    }
    EXPECT(mismatches == 0, "repeated calls: %d of 5000 differed", mismatches);
    free(w); free(x); free(first); free(y);
}

typedef struct {
    atomic_int calls[256];
    atomic_int bad_nth;
    int expect_nth;
} coverage_t;

static void count_call(void *arg, int ith, int nth) {
    coverage_t *c = arg;
    if (nth != c->expect_nth) atomic_fetch_add(&c->bad_nth, 1);
    atomic_fetch_add(&c->calls[ith], 1);
}

static void check_pool_coverage(void) {
    /* Each run must call fn exactly once per worker index, with the right nth. */
    for (size_t k = 0; k < NPOOLS; k++) {
        int nth = q4_pool_size(pools[k]);
        coverage_t c;
        for (int i = 0; i < 256; i++) atomic_init(&c.calls[i], 0);
        atomic_init(&c.bad_nth, 0);
        c.expect_nth = nth;
        const int runs = 2000;
        for (int r = 0; r < runs; r++) q4_pool_run(pools[k], count_call, &c);
        int wrong = 0;
        for (int i = 0; i < 256; i++) wrong += atomic_load(&c.calls[i]) != (i < nth ? runs : 0);
        EXPECT(wrong == 0 && atomic_load(&c.bad_nth) == 0,
               "pool size %d: %d worker indices had the wrong call count, %d wrong nth", nth,
               wrong, atomic_load(&c.bad_nth));
    }
    /* Oversized request clamps to 256; checked once since it oversubscribes the machine. */
    q4_pool_t *big = q4_pool_create(1000);
    coverage_t c;
    for (int i = 0; i < 256; i++) atomic_init(&c.calls[i], 0);
    atomic_init(&c.bad_nth, 0);
    c.expect_nth = 256;
    for (int r = 0; r < 20; r++) q4_pool_run(big, count_call, &c);
    int wrong = 0;
    for (int i = 0; i < 256; i++) wrong += atomic_load(&c.calls[i]) != 20;
    EXPECT(q4_pool_size(pools[0]) == 1 && q4_pool_size(big) == 256 && wrong == 0,
           "clamping: size(-1)=%d size(1000)=%d, %d workers with wrong call count",
           q4_pool_size(pools[0]), q4_pool_size(big), wrong);
    q4_pool_destroy(big);
}

static void check_pool_after_sleep(void) {
    /* Idle long enough for workers to stop spinning and block, then make sure they wake. */
    q4_pool_t *p = q4_pool_create(8);
    coverage_t c;
    for (int i = 0; i < 256; i++) atomic_init(&c.calls[i], 0);
    atomic_init(&c.bad_nth, 0);
    c.expect_nth = q4_pool_size(p);
    const int rounds = 20;
    for (int r = 0; r < rounds; r++) {
        struct timespec ts = {0, (r % 2 ? 20 : 1) * 1000000L};
        nanosleep(&ts, NULL);
        q4_pool_run(p, count_call, &c);
    }
    int wrong = 0;
    for (int i = 0; i < c.expect_nth; i++) wrong += atomic_load(&c.calls[i]) != rounds;
    EXPECT(wrong == 0, "after sleeping: %d workers missed a wakeup", wrong);
    q4_pool_destroy(p);
}

static void check_pool_churn(void) {
    /* Create/destroy repeatedly, including destroying a pool that was never used. */
    for (int i = 0; i < 200; i++) {
        q4_pool_t *p = q4_pool_create(1 + i % 9);
        if (i % 3) {
            coverage_t c;
            for (int k = 0; k < 256; k++) atomic_init(&c.calls[k], 0);
            atomic_init(&c.bad_nth, 0);
            c.expect_nth = q4_pool_size(p);
            q4_pool_run(p, count_call, &c);
        }
        q4_pool_destroy(p);
    }
    q4_pool_destroy(NULL);
    EXPECT(q4_pool_size(NULL) == 1, "size(NULL) should be 1");
}

int main(void) {
    srand(1234);
    for (size_t k = 0; k < NPOOLS; k++) pools[k] = q4_pool_create(pool_sizes[k]);

    check_pool_coverage();
    check_pool_after_sleep();
    check_pool_churn();
    check_exact_values();
    check_no_overwrite();
    check_repeated_calls();

    /* nblocks 1, 2, 3, 5, 32, 112 (Qwen 7B hidden), plus rows below and above thread counts. */
    const int shapes[][2] = {{1, 32},   {2, 64},    {7, 96},     {33, 160},
                             {17, 1024}, {300, 3584}, {1000, 512}};
    const int ns[] = {1, 3, 8};
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++)
        for (size_t a = 0; a < sizeof(ns) / sizeof(ns[0]); a++)
            check_case(shapes[s][0], shapes[s][1], ns[a], FILL_RANDOM);

    for (int mode = FILL_MIN; mode <= FILL_BIG; mode++) check_case(64, 3584, 2, (fill_t)mode);

    for (size_t k = 0; k < NPOOLS; k++) q4_pool_destroy(pools[k]);
    printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
