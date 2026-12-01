#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/kernels/q4_matmul.h"
#include "../src/kernels/q4q8.h"
#include "../src/kernels/q8q8.h"
#include "../src/kernels/q6k.h"
#include "../src/kernels/q41.h"
#include "../src/kernels/q4x4.h"

static int failures = 0;
static int checks = 0;

#define EXPECT(cond, ...)                 \
    do {                                  \
        checks++;                         \
        if (!(cond)) {                    \
            failures++;                   \
            printf("FAIL: " __VA_ARGS__); \
            printf("\n");                 \
        }                                 \
    } while (0)

static double ref_weight(const q4_block_t *b, int j) {
    int q = j < Q4_BLOCK_BYTES ? (b->qs[j] & 0x0F) : (b->qs[j - Q4_BLOCK_BYTES] >> 4);
    return (double)(q - 8) * (double)b->scale;
}

static float frand(void) { return (float)(rand() % 2000 - 1000) / 1000.0f; }

typedef enum { ACTS_UNIFORM, ACTS_OUTLIERS, ACTS_TINY } acts_t;
static const char *acts_name[] = {"uniform", "outliers", "tiny"};

static void fill(q4_block_t *w, size_t nblk, float *x, size_t nx, acts_t mode) {
    for (size_t b = 0; b < nblk; b++) {
        for (int i = 0; i < Q4_BLOCK_BYTES; i++) w[b].qs[i] = (uint8_t)(rand() & 0xFF);
        w[b].scale = (__fp16)(0.01f + (float)(rand() % 100) / 1000.0f);
    }
    for (size_t i = 0; i < nx; i++) {
        float v = frand();
        /* Transformer activations carry rare large outliers; 1 in 64 here, 40x larger. */
        if (mode == ACTS_OUTLIERS && rand() % 64 == 0) v *= 40.0f;
        if (mode == ACTS_TINY) v *= 1e-6f;
        x[i] = v;
    }
}

static void check_quantize(acts_t mode) {
    const int n = 3, cols = 4096, nb = cols / Q4_BLOCK_WEIGHTS;
    float *x = malloc(sizeof(float) * n * cols);
    q8_block_t *qs = malloc(sizeof(q8_block_t) * n * nb);
    q8_block_t *qn = malloc(sizeof(q8_block_t) * n * nb);
    q4_block_t dummy;
    fill(&dummy, 1, x, (size_t)n * cols, mode);
    q8_quantize_scalar(x, n, cols, qs);
    q8_quantize_neon(x, n, cols, qn);
    EXPECT(memcmp(qs, qn, sizeof(q8_block_t) * n * nb) == 0,
           "quantize %s: scalar and NEON blocks differ", acts_name[mode]);

    /* Round-to-nearest: each element is within half a step of its original value. */
    int over = 0;
    for (int b = 0; b < n * nb; b++)
        for (int i = 0; i < Q4_BLOCK_WEIGHTS; i++) {
            double err = fabs((double)qn[b].qs[i] * qn[b].scale - x[b * Q4_BLOCK_WEIGHTS + i]);
            if (err > 0.5 * qn[b].scale * (1 + 1e-5) + 1e-30) over++;
        }
    EXPECT(over == 0, "quantize %s: %d elements off by more than half a step", acts_name[mode],
           over);
    free(x); free(qs); free(qn);
}

static void check_special_quantize(void) {
    float x[Q4_BLOCK_WEIGHTS] = {0};
    q8_block_t a, b;
    q8_quantize_scalar(x, 1, Q4_BLOCK_WEIGHTS, &a);
    q8_quantize_neon(x, 1, Q4_BLOCK_WEIGHTS, &b);
    int zeros = a.scale == 0.0f && b.scale == 0.0f;
    for (int i = 0; i < Q4_BLOCK_WEIGHTS; i++) zeros &= a.qs[i] == 0 && b.qs[i] == 0;
    EXPECT(zeros, "all-zero block should quantize to scale 0, all zeros");

    for (int i = 0; i < Q4_BLOCK_WEIGHTS; i++) x[i] = (float)(i - 16) / 16.0f;
    x[5] = 1.0f;
    q8_quantize_neon(x, 1, Q4_BLOCK_WEIGHTS, &b);
    EXPECT(b.qs[5] == 127 && b.qs[0] == -127, "max element should map to +/-127 (got %d, %d)",
           b.qs[5], b.qs[0]);

    x[9] = NAN;
    q8_quantize_scalar(x, 1, Q4_BLOCK_WEIGHTS, &a);
    q8_quantize_neon(x, 1, Q4_BLOCK_WEIGHTS, &b);
    EXPECT(isnan(a.scale) && isnan(b.scale), "NaN input should give NaN scale (%g, %g)",
           a.scale, b.scale);
}

/*
 * Exact result in double, plus two error budgets for the int8 path:
 * activation rounding (sum over blocks of half a step times sum|w|) and fp32
 * accumulation (cols * eps * sum|w*x|).
 */
static void reference(const q4_block_t *w, int rows, int cols, const float *x,
                      const q8_block_t *xq, int n, double *exact, double *bound) {
    int nb = cols / Q4_BLOCK_WEIGHTS;
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++) {
            double s = 0, abs_wx = 0, quant = 0;
            for (int b = 0; b < nb; b++) {
                const q4_block_t *blk = &w[(size_t)r * nb + b];
                double abs_w = 0;
                for (int j = 0; j < Q4_BLOCK_WEIGHTS; j++) {
                    double wv = ref_weight(blk, j);
                    double xv = x[(size_t)t * cols + b * Q4_BLOCK_WEIGHTS + j];
                    s += wv * xv;
                    abs_wx += fabs(wv * xv);
                    abs_w += fabs(wv);
                }
                quant += 0.5 * xq[(size_t)t * nb + b].scale * abs_w;
            }
            exact[(size_t)t * rows + r] = s;
            bound[(size_t)t * rows + r] = quant * (1 + 1e-5) + 2.0 * cols * FLT_EPSILON * (abs_wx + quant) + 1e-30;
        }
}

static q4_pool_t *pool8;

static void check_matmul(int rows, int cols, int n, acts_t mode) {
    int nb = cols / Q4_BLOCK_WEIGHTS;
    size_t ny = (size_t)n * rows;
    q4_block_t *w = malloc(sizeof(q4_block_t) * (size_t)rows * nb);
    float *x = malloc(sizeof(float) * (size_t)n * cols);
    q8_block_t *xq = malloc(sizeof(q8_block_t) * (size_t)n * nb);
    double *exact = malloc(sizeof(double) * ny), *bound = malloc(sizeof(double) * ny);
    float *yf = malloc(sizeof(float) * ny), *ys = malloc(sizeof(float) * ny);
    float *yn = malloc(sizeof(float) * ny), *yp = malloc(sizeof(float) * ny);
    fill(w, (size_t)rows * nb, x, (size_t)n * cols, mode);
    q8_quantize_neon(x, n, cols, xq);
    reference(w, rows, cols, x, xq, n, exact, bound);

    q4_matmul_neon(w, rows, cols, x, n, yf, NULL);
    q4q8_matmul_scalar(w, rows, cols, xq, n, ys);
    q4q8_matmul_neon(w, rows, cols, xq, n, yn, NULL);
    q4q8_matmul_neon(w, rows, cols, xq, n, yp, pool8);

    int out_s = 0, out_n = 0;
    double se_f = 0, se_q = 0, ss = 0, worst_frac = 0;
    for (size_t i = 0; i < ny; i++) {
        out_s += fabs(ys[i] - exact[i]) > bound[i];
        out_n += fabs(yn[i] - exact[i]) > bound[i];
        double frac = fabs(yn[i] - exact[i]) / bound[i];
        if (frac > worst_frac) worst_frac = frac;
        se_f += (yf[i] - exact[i]) * (yf[i] - exact[i]);
        se_q += (yn[i] - exact[i]) * (yn[i] - exact[i]);
        ss += exact[i] * exact[i];
    }
    EXPECT(out_s == 0, "q4q8 scalar %dx%d n=%d %s: %d outputs outside error budget", rows, cols,
           n, acts_name[mode], out_s);
    EXPECT(out_n == 0, "q4q8 neon %dx%d n=%d %s: %d outputs outside error budget", rows, cols, n,
           acts_name[mode], out_n);
    EXPECT(memcmp(yn, yp, sizeof(float) * ny) == 0,
           "q4q8 neon %dx%d n=%d %s: pooled result not bitwise equal to single-threaded", rows,
           cols, n, acts_name[mode]);
    double rel_f = sqrt(se_f / ss), rel_q = sqrt(se_q / ss);
    printf("%5dx%-5d n=%d %-8s  relative RMS error vs exact: fp32 path %.2e  int8 path %.2e"
           "  (worst %.0f%% of budget)\n",
           rows, cols, n, acts_name[mode], rel_f, rel_q, 100 * worst_frac);
    /*
     * Regression guard, set from measurement with ~1.5x headroom: int8 activations cost
     * ~0.35-0.5% RMS on uniform data and ~1.1-1.2% with outliers. Skipped for tiny
     * outputs where RMS over a handful of values is noise.
     */
    double limit = mode == ACTS_OUTLIERS ? 2e-2 : 7.5e-3;
    if (ny >= 64)
        EXPECT(rel_q < limit, "%s: int8 path RMS error %.2e above %.1e", acts_name[mode], rel_q,
               limit);
    free(w); free(x); free(xq); free(exact); free(bound); free(yf); free(ys); free(yn); free(yp);
}

/* Q8_0 weights x int8 activations, against an exact double reference with the same budget. */
static void check_q8_weights(int rows, int cols, int n, acts_t mode) {
    int nb = cols / Q4_BLOCK_WEIGHTS;
    size_t ny = (size_t)n * rows;
    q8_0_block_t *w = malloc(sizeof(q8_0_block_t) * (size_t)rows * nb);
    float *x = malloc(sizeof(float) * (size_t)n * cols);
    q8_block_t *xq = malloc(sizeof(q8_block_t) * (size_t)n * nb);
    float *ys = malloc(sizeof(float) * ny), *yn = malloc(sizeof(float) * ny), *yp = malloc(sizeof(float) * ny);
    float *yfs = malloc(sizeof(float) * ny), *yfn = malloc(sizeof(float) * ny), *yfp = malloc(sizeof(float) * ny);
    for (size_t b = 0; b < (size_t)rows * nb; b++) {
        for (int i = 0; i < Q4_BLOCK_WEIGHTS; i++) w[b].qs[i] = (int8_t)(rand() % 255 - 127);
        w[b].scale = (__fp16)(1e-4f + (float)(rand() % 100) / 1e5f);
    }
    q4_block_t dummy;
    fill(&dummy, 1, x, (size_t)n * cols, mode);
    q8_quantize_neon(x, n, cols, xq);
    q8q8_matmul_scalar(w, rows, cols, xq, n, ys);
    q8q8_matmul_neon(w, rows, cols, xq, n, yn, NULL);
    q8q8_matmul_neon(w, rows, cols, xq, n, yp, pool8);
    q8f_matmul_scalar(w, rows, cols, x, n, yfs);
    q8f_matmul_neon(w, rows, cols, x, n, yfn, NULL);
    q8f_matmul_neon(w, rows, cols, x, n, yfp, pool8);

    int out_s = 0, out_n = 0, out_f = 0;
    double se = 0, sef = 0, ss = 0;
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++) {
            double exact = 0, abs_wx = 0, quant = 0;
            for (int b = 0; b < nb; b++) {
                const q8_0_block_t *blk = &w[(size_t)r * nb + b];
                double abs_w = 0;
                for (int j = 0; j < Q4_BLOCK_WEIGHTS; j++) {
                    double wv = (double)blk->qs[j] * (double)blk->scale;
                    double xv = x[(size_t)t * cols + b * Q4_BLOCK_WEIGHTS + j];
                    exact += wv * xv;
                    abs_wx += fabs(wv * xv);
                    abs_w += fabs(wv);
                }
                quant += 0.5 * xq[(size_t)t * nb + b].scale * abs_w;
            }
            double bound = quant * (1 + 1e-5) + 2.0 * cols * FLT_EPSILON * (abs_wx + quant) + 1e-30;
            size_t i = (size_t)t * rows + r;
            out_s += fabs(ys[i] - exact) > bound;
            out_n += fabs(yn[i] - exact) > bound;
            double fbound = (double)cols * FLT_EPSILON * abs_wx + 1e-30;
            out_f += fabs(yfs[i] - exact) > fbound || fabs(yfn[i] - exact) > fbound;
            se += (yn[i] - exact) * (yn[i] - exact);
            sef += (yfn[i] - exact) * (yfn[i] - exact);
            ss += exact * exact;
        }
    EXPECT(out_s == 0 && out_n == 0, "q8q8 %dx%d n=%d %s: %d scalar / %d neon outputs outside budget",
           rows, cols, n, acts_name[mode], out_s, out_n);
    EXPECT(memcmp(yn, yp, sizeof(float) * ny) == 0, "q8q8 %dx%d: pooled not bitwise equal", rows, cols);
    EXPECT(out_f == 0, "q8f %dx%d n=%d %s: %d fp32-path outputs outside fp32 rounding bound", rows,
           cols, n, acts_name[mode], out_f);
    EXPECT(memcmp(yfn, yfp, sizeof(float) * ny) == 0, "q8f %dx%d: pooled not bitwise equal", rows, cols);
    printf("%5dx%-5d n=%d %-8s  Q8_0 weights, rel RMS error vs exact: fp32 path %.2e  int8 path %.2e\n",
           rows, cols, n, acts_name[mode], sqrt(sef / ss), sqrt(se / ss));
    free(w); free(x); free(xq); free(ys); free(yn); free(yp); free(yfs); free(yfn); free(yfp);
}

/* Q6_K weights: int8 and fp32 activation paths vs an exact double reference from the dequantized weights. */
static void check_q6k(int rows, int cols, int n, acts_t mode) {
    int nb = cols / Q6K_WEIGHTS, n32 = cols / 32;
    size_t ny = (size_t)n * rows;
    q6k_block_t *w = malloc(sizeof(q6k_block_t) * (size_t)rows * nb);
    float *x = malloc(sizeof(float) * (size_t)n * cols), *wd = malloc(sizeof(float) * (size_t)cols);
    q8_block_t *xq = malloc(sizeof(q8_block_t) * (size_t)n * n32);
    float *y8s = malloc(sizeof(float) * ny), *y8n = malloc(sizeof(float) * ny), *y8p = malloc(sizeof(float) * ny);
    float *yfs = malloc(sizeof(float) * ny), *yfn = malloc(sizeof(float) * ny);
    for (size_t b = 0; b < (size_t)rows * nb; b++) {
        for (int i = 0; i < 128; i++) w[b].ql[i] = (uint8_t)rand();
        for (int i = 0; i < 64; i++) w[b].qh[i] = (uint8_t)rand();
        for (int i = 0; i < 16; i++) w[b].scales[i] = (int8_t)(rand() % 255 - 127);
        w[b].scale = (__fp16)(1e-4f + (float)(rand() % 100) / 1e6f);
    }
    q4_block_t dummy;
    fill(&dummy, 1, x, (size_t)n * cols, mode);
    q8_quantize_neon(x, n, cols, xq);
    q6k8_matmul_scalar(w, rows, cols, xq, n, y8s);
    q6k8_matmul_neon(w, rows, cols, xq, n, y8n, NULL);
    q6k8_matmul_neon(w, rows, cols, xq, n, y8p, pool8);
    q6kf_matmul_scalar(w, rows, cols, x, n, yfs);
    q6kf_matmul_neon(w, rows, cols, x, n, yfn, pool8);

    int out8 = 0, outf = 0;
    double se8 = 0, sef = 0, ss = 0;
    for (int r = 0; r < rows; r++) {
        q6k_dequant_row(&w[(size_t)r * nb], cols, wd);
        for (int t = 0; t < n; t++) {
            double exact = 0, abs_wx = 0, quant = 0;
            for (int k = 0; k < n32; k++) {
                double abs_w = 0;
                for (int j = 0; j < 32; j++) {
                    double wv = wd[k * 32 + j], xv = x[(size_t)t * cols + k * 32 + j];
                    exact += wv * xv;
                    abs_wx += fabs(wv * xv);
                    abs_w += fabs(wv);
                }
                quant += 0.5 * xq[(size_t)t * n32 + k].scale * abs_w;
            }
            /* Dequantized weights are themselves fp32-rounded products, hence the extra eps term. */
            double fb = (double)cols * FLT_EPSILON * abs_wx * 2 + 1e-30;
            double b8 = quant * (1 + 1e-5) + fb + 2.0 * cols * FLT_EPSILON * quant;
            size_t i = (size_t)t * rows + r;
            out8 += fabs(y8s[i] - exact) > b8 || fabs(y8n[i] - exact) > b8;
            outf += fabs(yfs[i] - exact) > fb || fabs(yfn[i] - exact) > fb;
            se8 += (y8n[i] - exact) * (y8n[i] - exact);
            sef += (yfn[i] - exact) * (yfn[i] - exact);
            ss += exact * exact;
        }
    }
    EXPECT(out8 == 0, "q6k8 %dx%d n=%d %s: %d outputs outside budget", rows, cols, n, acts_name[mode], out8);
    EXPECT(outf == 0, "q6kf %dx%d n=%d %s: %d outputs outside fp32 bound", rows, cols, n, acts_name[mode], outf);
    EXPECT(memcmp(y8n, y8p, sizeof(float) * ny) == 0, "q6k8 %dx%d: pooled not bitwise equal", rows, cols);
    printf("%5dx%-5d n=%d %-8s  Q6_K weights, rel RMS error vs exact: fp32 path %.2e  int8 path %.2e\n",
           rows, cols, n, acts_name[mode], sqrt(sef / ss), sqrt(se8 / ss));
    free(w); free(x); free(wd); free(xq); free(y8s); free(y8n); free(y8p); free(yfs); free(yfn);
}

/*
 * Multi-token (tiled) kernels: every batched output must be bitwise equal to the
 * single-token result for that token, pooled or not; Q4_0 is also checked against
 * the exact reference. Covers token counts below, at and above the tile width,
 * odd row counts and block counts that leave a partial last group.
 */
static void check_batched(int rows, int cols, int n, q4_pool_t *pool) {
    int nb = cols / Q4_BLOCK_WEIGHTS;
    size_t ny = (size_t)n * rows;
    q4_block_t *w4 = malloc(sizeof(q4_block_t) * (size_t)rows * nb);
    q8_0_block_t *w8 = malloc(sizeof(q8_0_block_t) * (size_t)rows * nb);
    float *x = malloc(sizeof(float) * (size_t)n * cols);
    q8_block_t *xq = malloc(sizeof(q8_block_t) * (size_t)n * nb);
    float *yb = malloc(sizeof(float) * ny), *ys = malloc(sizeof(float) * ny);
    double *exact = malloc(sizeof(double) * ny), *bound = malloc(sizeof(double) * ny);
    fill(w4, (size_t)rows * nb, x, (size_t)n * cols, ACTS_OUTLIERS);
    for (size_t b = 0; b < (size_t)rows * nb; b++) {
        for (int i = 0; i < 32; i++) w8[b].qs[i] = (int8_t)(rand() % 255 - 127);
        w8[b].scale = (__fp16)(1e-4f + (float)(rand() % 100) / 1e5f);
    }
    q8_quantize_neon(x, n, cols, xq);

    q4q8_matmul_neon(w4, rows, cols, xq, n, yb, pool);
    for (int t = 0; t < n; t++) q4q8_matmul_neon(w4, rows, cols, xq + (size_t)t * nb, 1, ys + (size_t)t * rows, NULL);
    EXPECT(memcmp(yb, ys, sizeof(float) * ny) == 0, "q4q8 batched %dx%d n=%d pool %d: differs from single-token",
           rows, cols, n, q4_pool_size(pool));
    reference(w4, rows, cols, x, xq, n, exact, bound);
    int out = 0;
    for (size_t i = 0; i < ny; i++) out += fabs(yb[i] - exact[i]) > bound[i];
    EXPECT(out == 0, "q4q8 batched %dx%d n=%d: %d outputs outside budget", rows, cols, n, out);

    q8q8_matmul_neon(w8, rows, cols, xq, n, yb, pool);
    for (int t = 0; t < n; t++) q8q8_matmul_neon(w8, rows, cols, xq + (size_t)t * nb, 1, ys + (size_t)t * rows, NULL);
    EXPECT(memcmp(yb, ys, sizeof(float) * ny) == 0, "q8q8 batched %dx%d n=%d pool %d: differs from single-token",
           rows, cols, n, q4_pool_size(pool));

    if (cols % Q6K_WEIGHTS == 0) {
        q6k_block_t *w6 = malloc(sizeof(q6k_block_t) * (size_t)rows * (cols / Q6K_WEIGHTS));
        for (size_t b = 0; b < (size_t)rows * (cols / Q6K_WEIGHTS); b++) {
            for (int i = 0; i < 128; i++) w6[b].ql[i] = (uint8_t)rand();
            for (int i = 0; i < 64; i++) w6[b].qh[i] = (uint8_t)rand();
            for (int i = 0; i < 16; i++) w6[b].scales[i] = (int8_t)(rand() % 255 - 127);
            w6[b].scale = (__fp16)(1e-4f + (float)(rand() % 100) / 1e6f);
        }
        q6k8_matmul_neon(w6, rows, cols, xq, n, yb, pool);
        for (int t = 0; t < n; t++) q6k8_matmul_neon(w6, rows, cols, xq + (size_t)t * nb, 1, ys + (size_t)t * rows, NULL);
        EXPECT(memcmp(yb, ys, sizeof(float) * ny) == 0, "q6k8 batched %dx%d n=%d pool %d: differs from single-token",
               rows, cols, n, q4_pool_size(pool));
        float *wd = malloc(sizeof(float) * (size_t)cols);
        int out6 = 0;
        for (int r = 0; r < rows; r++) {
            q6k_dequant_row(&w6[(size_t)r * (cols / Q6K_WEIGHTS)], cols, wd);
            for (int t = 0; t < n; t++) {
                double ex = 0, abs_wx = 0, quant = 0;
                for (int k = 0; k < nb; k++) {
                    double abs_w = 0;
                    for (int j = 0; j < 32; j++) {
                        double wv = wd[k * 32 + j], xv = x[(size_t)t * cols + k * 32 + j];
                        ex += wv * xv;
                        abs_wx += fabs(wv * xv);
                        abs_w += fabs(wv);
                    }
                    quant += 0.5 * xq[(size_t)t * nb + k].scale * abs_w;
                }
                double b8 = quant * (1 + 1e-5) + 2.0 * cols * FLT_EPSILON * (2 * abs_wx + quant) + 1e-30;
                out6 += fabs(yb[(size_t)t * rows + r] - ex) > b8;
            }
        }
        EXPECT(out6 == 0, "q6k8 batched %dx%d n=%d: %d outputs outside budget", rows, cols, n, out6);
        free(wd);
        free(w6);
    }
    free(w4); free(w8); free(x); free(xq); free(yb); free(ys); free(exact); free(bound);
}

/* Q4_1 weights (q * d + m): fp32 and int8 paths vs an exact double reference built from the block fields. */
static void check_q41(int rows, int cols, int n, acts_t mode) {
    int nb = cols / 32;
    size_t ny = (size_t)n * rows;
    q41_block_t *w = malloc(sizeof(q41_block_t) * (size_t)rows * nb);
    float *x = malloc(sizeof(float) * (size_t)n * cols);
    q8_block_t *xq = malloc(sizeof(q8_block_t) * (size_t)n * nb);
    float *y8s = malloc(sizeof(float) * ny), *y8n = malloc(sizeof(float) * ny), *y8p = malloc(sizeof(float) * ny);
    float *yfs = malloc(sizeof(float) * ny), *yfn = malloc(sizeof(float) * ny), *yfp = malloc(sizeof(float) * ny);
    for (size_t b = 0; b < (size_t)rows * nb; b++) {
        for (int i = 0; i < 16; i++) w[b].qs[i] = (uint8_t)rand();
        w[b].scale = (__fp16)(1e-3f + (float)(rand() % 100) / 1e4f);
        w[b].min = (__fp16)(-(float)(rand() % 100) / 1e3f);
    }
    q4_block_t dummy;
    fill(&dummy, 1, x, (size_t)n * cols, mode);
    q8_quantize_neon(x, n, cols, xq);
    q41q8_matmul_scalar(w, rows, cols, xq, n, y8s);
    q41q8_matmul_neon(w, rows, cols, xq, n, y8n, NULL);
    q41q8_matmul_neon(w, rows, cols, xq, n, y8p, pool8);
    q41f_matmul_scalar(w, rows, cols, x, n, yfs);
    q41f_matmul_neon(w, rows, cols, x, n, yfn, NULL);
    q41f_matmul_neon(w, rows, cols, x, n, yfp, pool8);

    int out8 = 0, outf = 0;
    double se8 = 0, sef = 0, ss = 0;
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++) {
            double exact = 0, abs_wx = 0, quant = 0, abs_x = 0;
            for (int b = 0; b < nb; b++) {
                const q41_block_t *blk = &w[(size_t)r * nb + b];
                double abs_w = 0;
                for (int j = 0; j < 32; j++) {
                    int q = j < 16 ? (blk->qs[j] & 0x0F) : (blk->qs[j - 16] >> 4);
                    double wv = q * (double)blk->scale + (double)blk->min;
                    double xv = x[(size_t)t * cols + b * 32 + j];
                    exact += wv * xv;
                    abs_wx += fabs(wv * xv);
                    abs_w += fabs(wv);
                    abs_x += fabs(xv) * (15 * fabs((double)blk->scale) + fabs((double)blk->min));
                }
                quant += 0.5 * xq[(size_t)t * nb + b].scale * abs_w;
            }
            /* The two-sum form (d*sum(qx) + m*sum(x)) rounds terms whose size is bounded by abs_x, not abs_wx. */
            double fb = 2.0 * cols * FLT_EPSILON * (abs_wx + abs_x) + 1e-30;
            double b8 = quant * (1 + 1e-5) + fb + 2.0 * cols * FLT_EPSILON * quant;
            size_t i = (size_t)t * rows + r;
            out8 += fabs(y8s[i] - exact) > b8 || fabs(y8n[i] - exact) > b8;
            outf += fabs(yfs[i] - exact) > fb || fabs(yfn[i] - exact) > fb;
            se8 += (y8n[i] - exact) * (y8n[i] - exact);
            sef += (yfn[i] - exact) * (yfn[i] - exact);
            ss += exact * exact;
        }
    EXPECT(out8 == 0, "q41q8 %dx%d n=%d %s: %d outputs outside budget", rows, cols, n, acts_name[mode], out8);
    EXPECT(outf == 0, "q41f %dx%d n=%d %s: %d outputs outside fp32 bound", rows, cols, n, acts_name[mode], outf);
    EXPECT(memcmp(y8n, y8p, sizeof(float) * ny) == 0 && memcmp(yfn, yfp, sizeof(float) * ny) == 0,
           "q41 %dx%d: pooled not bitwise equal", rows, cols);
    printf("%5dx%-5d n=%d %-8s  Q4_1 weights, rel RMS error vs exact: fp32 path %.2e  int8 path %.2e\n",
           rows, cols, n, acts_name[mode], sqrt(sef / ss), sqrt(se8 / ss));
    free(w); free(x); free(xq); free(y8s); free(y8n); free(y8p); free(yfs); free(yfn); free(yfp);
}

/* Repacked Q4_0 (4-row groups): exact-reference budget, and bitwise equal batched vs one token at a time. */
static void check_q4x4(int rows, int cols, int n, acts_t mode) {
    int nb = cols / 32;
    size_t ny = (size_t)n * rows;
    q4_block_t *w = malloc(sizeof(q4_block_t) * (size_t)rows * nb);
    float *x = malloc(sizeof(float) * (size_t)n * cols);
    q8_block_t *xq = malloc(sizeof(q8_block_t) * (size_t)n * nb);
    double *exact = malloc(sizeof(double) * ny), *bound = malloc(sizeof(double) * ny);
    q4x4_block_t *pk = malloc(q4x4_bytes(rows, cols));
    float *y1 = malloc(sizeof(float) * ny), *yp = malloc(sizeof(float) * ny), *yt = malloc(sizeof(float) * ny);
    fill(w, (size_t)rows * nb, x, (size_t)n * cols, mode);
    q8_quantize_neon(x, n, cols, xq);
    reference(w, rows, cols, x, xq, n, exact, bound);
    q4x4_repack(w, rows, cols, pk, 0, rows / 2 / 4 * 4);
    q4x4_repack(w, rows, cols, pk, rows / 2 / 4 * 4, rows);
    q4x4q8_matmul_neon(pk, rows, cols, xq, n, y1, NULL);
    q4x4q8_matmul_neon(pk, rows, cols, xq, n, yp, pool8);
    for (int t = 0; t < n; t++) q4x4q8_matmul_neon(pk, rows, cols, xq + (size_t)t * nb, 1, yt + (size_t)t * rows, pool8);
    int out = 0;
    for (size_t i = 0; i < ny; i++) out += fabs(y1[i] - exact[i]) > bound[i];
    EXPECT(out == 0, "q4x4 %dx%d n=%d %s: %d outputs outside budget", rows, cols, n, acts_name[mode], out);
    EXPECT(!memcmp(y1, yp, sizeof(float) * ny) && !memcmp(y1, yt, sizeof(float) * ny),
           "q4x4 %dx%d n=%d: pooled / token-by-token not bitwise equal", rows, cols, n);
    free(w); free(x); free(xq); free(exact); free(bound); free(pk); free(y1); free(yp); free(yt);
}

/* Repacked Q8_0: matches the row kernel's exact-reference budget; bitwise equal batched vs token-by-token. */
static void check_q8x4(int rows, int cols, int n) {
    int nb = cols / 32;
    size_t ny = (size_t)n * rows;
    q8_0_block_t *w = malloc(sizeof(q8_0_block_t) * (size_t)rows * nb);
    float *x = malloc(sizeof(float) * (size_t)n * cols);
    q8_block_t *xq = malloc(sizeof(q8_block_t) * (size_t)n * nb);
    q8x4_block_t *pk = malloc(q8x4_bytes(rows, cols));
    float *ys = malloc(sizeof(float) * ny), *y1 = malloc(sizeof(float) * ny), *yt = malloc(sizeof(float) * ny);
    for (size_t b = 0; b < (size_t)rows * nb; b++) {
        for (int i = 0; i < 32; i++) w[b].qs[i] = (int8_t)(rand() % 255 - 127);
        w[b].scale = (__fp16)(1e-4f + (float)(rand() % 100) / 1e5f);
    }
    q4_block_t dummy;
    fill(&dummy, 1, x, (size_t)n * cols, ACTS_UNIFORM);
    q8_quantize_neon(x, n, cols, xq);
    q8x4_repack(w, rows, cols, pk, 0, rows);
    q8q8_matmul_scalar(w, rows, cols, xq, n, ys);
    const q8x4_block_t *pw = pk;
    q8x4q8_matmul_multi(1, &pw, &rows, cols, xq, n, &y1, pool8);
    for (int t = 0; t < n; t++) {
        float *yr = yt + (size_t)t * rows;
        q8x4q8_matmul_multi(1, &pw, &rows, cols, xq + (size_t)t * nb, 1, &yr, NULL);
    }
    /* Same integer sums as the scalar kernel; only fp32 summation order differs. */
    double worst = 0;
    for (size_t i = 0; i < ny; i++) {
        double e = fabs(ys[i] - y1[i]) / (fabs(ys[i]) + 1e-3);
        if (e > worst) worst = e;
    }
    EXPECT(worst < 1e-4, "q8x4 %dx%d n=%d: differs from scalar by %.2e", rows, cols, n, worst);
    EXPECT(!memcmp(y1, yt, sizeof(float) * ny), "q8x4 %dx%d n=%d: batched vs token-by-token not bitwise equal", rows, cols, n);
    free(w); free(x); free(xq); free(pk); free(ys); free(y1); free(yt);
}

int main(void) {
    srand(99);
    pool8 = q4_pool_create(8);
#if defined(__ARM_FEATURE_DOTPROD)
    printf("integer kernel: SDOT\n");
#else
    printf("integer kernel: widening multiply (no SDOT)\n");
#endif
    for (int m = ACTS_UNIFORM; m <= ACTS_TINY; m++) check_quantize((acts_t)m);
    check_special_quantize();

    const int shapes[][2] = {{1, 32}, {5, 96}, {33, 160}, {300, 3584}, {64, 18944}};
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++)
        for (int m = ACTS_UNIFORM; m <= ACTS_TINY; m++)
            check_matmul(shapes[s][0], shapes[s][1], s % 2 ? 3 : 1, (acts_t)m);
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++)
        for (int m = ACTS_UNIFORM; m <= ACTS_TINY; m++)
            check_q8_weights(shapes[s][0], shapes[s][1], s % 2 ? 3 : 1, (acts_t)m);

    const int q6shapes[][2] = {{1, 256}, {7, 512}, {33, 1024}, {64, 3584}};
    for (size_t s = 0; s < sizeof(q6shapes) / sizeof(q6shapes[0]); s++)
        for (int m = ACTS_UNIFORM; m <= ACTS_TINY; m++)
            check_q6k(q6shapes[s][0], q6shapes[s][1], s % 2 ? 3 : 1, (acts_t)m);

    /* cols: 32 (1 block), 96 (3), 160 (5: one group + tail), 256 (8, Q6_K), 1280 (40, Q6_K x5) */
    const int bshapes[][2] = {{1, 32}, {3, 96}, {7, 160}, {17, 256}, {33, 1280}, {130, 896}};
    const int bns[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 67, 130};
    q4_pool_t *pool3 = q4_pool_create(3);
    int nbatched = 0;
    for (size_t s = 0; s < sizeof(bshapes) / sizeof(bshapes[0]); s++)
        for (size_t k = 0; k < sizeof(bns) / sizeof(bns[0]); k++) {
            q4_pool_t *p = k % 3 == 0 ? NULL : k % 3 == 1 ? pool3 : pool8;
            check_batched(bshapes[s][0], bshapes[s][1], bns[k], p);
            nbatched++;
        }
    printf("batched kernels: %d shape/token-count combinations checked against single-token and exact\n", nbatched);
    q4_pool_destroy(pool3);

    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++)
        for (int m = ACTS_UNIFORM; m <= ACTS_TINY; m++)
            check_q41(shapes[s][0], shapes[s][1], s % 2 ? 3 : 1, (acts_t)m);

    const int q4x4shapes[][3] = {{4, 32, 1}, {8, 96, 9}, {36, 160, 8}, {300, 3584, 17}, {512, 3584, 64}, {128, 18944, 3}};
    for (size_t s = 0; s < sizeof(q4x4shapes) / sizeof(q4x4shapes[0]); s++)
        for (int m = ACTS_UNIFORM; m <= ACTS_TINY; m++)
            check_q4x4(q4x4shapes[s][0], q4x4shapes[s][1], q4x4shapes[s][2], (acts_t)m);

    check_q8x4(4, 32, 1);
    check_q8x4(8, 96, 9);
    check_q8x4(36, 160, 8);
    check_q8x4(512, 2048, 17);

    q4_pool_destroy(pool8);
    printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
