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
#include "../src/kernels/qk.h"
#include "../src/kernels/qkx4.h"
#include "kquant_golden.h"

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
    q8_block_t *qf = malloc(sizeof(q8_block_t) * n * nb);
    float *sr = malloc(sizeof(float) * n * nb);
    float *sf = malloc(sizeof(float) * n * nb);
    q4_block_t dummy;
    fill(&dummy, 1, x, (size_t)n * cols, mode);
    q8_quantize_scalar(x, n, cols, qs);
    q8_quantize_neon(x, n, cols, qn);
    q8_block_sums(qn, (size_t)n * nb, sr);
    q8_quantize_sums_neon(x, n, cols, qf, sf);
    EXPECT(memcmp(qs, qn, sizeof(q8_block_t) * n * nb) == 0,
           "quantize %s: scalar and NEON blocks differ", acts_name[mode]);
    EXPECT(memcmp(qn, qf, sizeof(q8_block_t) * n * nb) == 0,
           "quantize %s: NEON and fused-sum blocks differ", acts_name[mode]);
    EXPECT(memcmp(sr, sf, sizeof(float) * n * nb) == 0,
           "quantize %s: q8_block_sums and fused sums differ", acts_name[mode]);

    /* Round-to-nearest: each element is within half a step of its original value. */
    int over = 0;
    for (int b = 0; b < n * nb; b++)
        for (int i = 0; i < Q4_BLOCK_WEIGHTS; i++) {
            double err = fabs((double)qn[b].qs[i] * qn[b].scale - x[b * Q4_BLOCK_WEIGHTS + i]);
            if (err > 0.5 * qn[b].scale * (1 + 1e-5) + 1e-30) over++;
        }
    EXPECT(over == 0, "quantize %s: %d elements off by more than half a step", acts_name[mode],
           over);
    free(x); free(qs); free(qn); free(qf); free(sr); free(sf);
}

static void check_special_quantize(void) {
    float x[Q4_BLOCK_WEIGHTS] = {0};
    q8_block_t a, b, f;
    float sr, sf;
    q8_quantize_scalar(x, 1, Q4_BLOCK_WEIGHTS, &a);
    q8_quantize_neon(x, 1, Q4_BLOCK_WEIGHTS, &b);
    q8_block_sums(&b, 1, &sr);
    q8_quantize_sums_neon(x, 1, Q4_BLOCK_WEIGHTS, &f, &sf);
    int zeros = a.scale == 0.0f && b.scale == 0.0f;
    for (int i = 0; i < Q4_BLOCK_WEIGHTS; i++) zeros &= a.qs[i] == 0 && b.qs[i] == 0;
    EXPECT(zeros, "all-zero block should quantize to scale 0, all zeros");
    EXPECT(memcmp(&b, &f, sizeof(b)) == 0 && memcmp(&sr, &sf, sizeof(sr)) == 0,
           "all-zero block: fused quantize/sum differs from reference");

    for (int i = 0; i < Q4_BLOCK_WEIGHTS; i++) x[i] = (float)(i - 16) / 16.0f;
    x[5] = 1.0f;
    q8_quantize_neon(x, 1, Q4_BLOCK_WEIGHTS, &b);
    q8_block_sums(&b, 1, &sr);
    q8_quantize_sums_neon(x, 1, Q4_BLOCK_WEIGHTS, &f, &sf);
    EXPECT(b.qs[5] == 127 && b.qs[0] == -127, "max element should map to +/-127 (got %d, %d)",
           b.qs[5], b.qs[0]);
    EXPECT(memcmp(&b, &f, sizeof(b)) == 0 && memcmp(&sr, &sf, sizeof(sr)) == 0,
           "ramp block: fused quantize/sum differs from reference");

    x[9] = NAN;
    q8_quantize_scalar(x, 1, Q4_BLOCK_WEIGHTS, &a);
    q8_quantize_neon(x, 1, Q4_BLOCK_WEIGHTS, &b);
    q8_block_sums(&b, 1, &sr);
    q8_quantize_sums_neon(x, 1, Q4_BLOCK_WEIGHTS, &f, &sf);
    EXPECT(isnan(a.scale) && isnan(b.scale), "NaN input should give NaN scale (%g, %g)",
           a.scale, b.scale);
    EXPECT(isnan(f.scale) && isnan(sf) && memcmp(&b, &f, sizeof(b)) == 0 && memcmp(&sr, &sf, sizeof(sr)) == 0,
           "NaN block: fused quantize/sum differs from reference");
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
    /* Repacked (4-row groups; other row counts stay unpacked in the model): batched, pooled, token by token. */
    int packed = rows % 4 == 0, packed_same = 1, outx = 0;
    double sex = 0;
    float *y8x = malloc(sizeof(float) * ny), *y8xt = malloc(sizeof(float) * ny);
    if (packed) {
        q6kx4_block_t *pk = malloc(q6kx4_bytes(rows, cols));
        q6kx4_repack(w, rows, cols, pk, 0, rows / 2 / 4 * 4);
        q6kx4_repack(w, rows, cols, pk, rows / 2 / 4 * 4, rows);
        const q6kx4_block_t *pw = pk;
        q6kx4q8_matmul_multi(1, &pw, &rows, cols, xq, n, &y8x, NULL);
        q6kx4q8_matmul_multi(1, &pw, &rows, cols, xq, n, &y8xt, pool8);
        packed_same &= !memcmp(y8x, y8xt, sizeof(float) * ny);
        for (int t = 0; t < n; t++) {
            float *yt = y8xt + (size_t)t * rows;
            q6kx4q8_matmul_multi(1, &pw, &rows, cols, xq + (size_t)t * n32, 1, &yt, pool8);
        }
        packed_same &= !memcmp(y8x, y8xt, sizeof(float) * ny);
        free(pk);
    }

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
            if (packed) {
                outx += fabs(y8x[i] - exact) > b8;
                sex += (y8x[i] - exact) * (y8x[i] - exact);
            }
        }
    }
    if (packed) {
        EXPECT(outx == 0, "q6kx4 %dx%d n=%d %s: %d outputs outside budget", rows, cols, n, acts_name[mode], outx);
        EXPECT(packed_same, "q6kx4 %dx%d n=%d: pooled / token-by-token not bitwise equal", rows, cols, n);
        printf("%5dx%-5d n=%d %-8s  Q6_K repacked, rel RMS error vs exact: int8 path %.2e\n", rows, cols, n,
               acts_name[mode], sqrt(sex / ss));
    }
    free(y8x);
    free(y8xt);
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

static void check_q41x4(int rows, int cols, int n, acts_t mode) {
    int nb = cols / 32;
    size_t ny = (size_t)n * rows;
    q41_block_t *w = malloc(sizeof(q41_block_t) * (size_t)rows * nb);
    q41x4_block_t *pk = malloc(q41x4_bytes(rows, cols));
    float *x = malloc(sizeof(float) * (size_t)n * cols);
    q8_block_t *xq = malloc(sizeof(q8_block_t) * (size_t)n * nb);
    float *xs = malloc(sizeof(float) * (size_t)n * nb);
    float *y8s = malloc(sizeof(float) * ny), *y1 = malloc(sizeof(float) * ny);
    float *yp = malloc(sizeof(float) * ny), *yt = malloc(sizeof(float) * ny);
    for (size_t b = 0; b < (size_t)rows * nb; b++) {
        for (int i = 0; i < 16; i++) w[b].qs[i] = (uint8_t)rand();
        w[b].scale = (__fp16)(1e-3f + (float)(rand() % 100) / 1e4f);
        w[b].min = (__fp16)(-(float)(rand() % 100) / 1e3f);
    }
    q4_block_t dummy;
    fill(&dummy, 1, x, (size_t)n * cols, mode);
    q8_quantize_sums_neon(x, n, cols, xq, xs);
    int mid = rows / 2 / 4 * 4;
    q41x4_repack(w, rows, cols, pk, 0, mid);
    q41x4_repack(w, rows, cols, pk, mid, rows);
    q41q8_matmul_scalar(w, rows, cols, xq, n, y8s);
    const q41x4_block_t *pw = pk;
    q41x4q8_matmul_multi(1, &pw, &rows, cols, xq, xs, n, &y1, NULL);
    q41x4q8_matmul_multi(1, &pw, &rows, cols, xq, xs, n, &yp, pool8);
    for (int t = 0; t < n; t++) {
        float *y1t = yt + (size_t)t * rows;
        q41x4q8_matmul_multi(1, &pw, &rows, cols, xq + (size_t)t * nb, xs + (size_t)t * nb, 1, &y1t, pool8);
    }

    int out = 0;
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
            double fb = 2.0 * cols * FLT_EPSILON * (abs_wx + abs_x) + 1e-30;
            double b8 = quant * (1 + 1e-5) + fb + 2.0 * cols * FLT_EPSILON * quant;
            size_t i = (size_t)t * rows + r;
            out += fabs(y1[i] - exact) > b8 || fabs(y1[i] - y8s[i]) > b8;
        }
    EXPECT(out == 0, "q41x4 %dx%d n=%d %s: %d outputs outside budget", rows, cols, n, acts_name[mode], out);
    EXPECT(memcmp(y1, yp, sizeof(float) * ny) == 0 && memcmp(y1, yt, sizeof(float) * ny) == 0,
           "q41x4 %dx%d n=%d: pooled / token-by-token not bitwise equal", rows, cols, n);
    free(w); free(pk); free(x); free(xq); free(xs); free(y8s); free(y1); free(yp); free(yt);
}

/* Scalar Q4_K / Q5_K dequantizers vs fp32 values gguf-py produced (tests/kquant_golden.h), bit for bit. */
static void check_qk_golden(void) {
    float out[QK_WEIGHTS];
    int bad4 = 0, bad5 = 0;
    for (int b = 0; b < Q4_K_GOLDEN_BLOCKS; b++) {
        q4k_block_t blk;
        memcpy(&blk, q4_k_golden_raw + b * sizeof(q4k_block_t), sizeof(blk));
        q4k_dequant_row(&blk, QK_WEIGHTS, out);
        for (int i = 0; i < QK_WEIGHTS; i++) {
            uint32_t bits;
            memcpy(&bits, &out[i], 4);
            bad4 += bits != q4_k_golden_bits[b * QK_WEIGHTS + i];
        }
    }
    for (int b = 0; b < Q5_K_GOLDEN_BLOCKS; b++) {
        q5k_block_t blk;
        memcpy(&blk, q5_k_golden_raw + b * sizeof(q5k_block_t), sizeof(blk));
        q5k_dequant_row(&blk, QK_WEIGHTS, out);
        for (int i = 0; i < QK_WEIGHTS; i++) {
            uint32_t bits;
            memcpy(&bits, &out[i], 4);
            bad5 += bits != q5_k_golden_bits[b * QK_WEIGHTS + i];
        }
    }
    EXPECT(bad4 == 0, "Q4_K dequant: %d of %d values differ from gguf-py", bad4, Q4_K_GOLDEN_BLOCKS * QK_WEIGHTS);
    EXPECT(bad5 == 0, "Q5_K dequant: %d of %d values differ from gguf-py", bad5, Q5_K_GOLDEN_BLOCKS * QK_WEIGHTS);
}

/* Random Q4_K (five = 0) or Q5_K (five = 1) weights; dmin mostly positive, as in real files. */
static unsigned char *qk_random(int five, size_t nblk) {
    size_t bytes = five ? sizeof(q5k_block_t) : sizeof(q4k_block_t);
    unsigned char *w = malloc(bytes * nblk);
    for (size_t b = 0; b < nblk; b++) {
        unsigned char *p = w + b * bytes;
        for (size_t i = 4; i < bytes; i++) p[i] = (uint8_t)rand();
        __fp16 d = (__fp16)(1e-4f + (float)(rand() % 100) / 1e5f);
        __fp16 dmin = (__fp16)((float)(rand() % 120 - 20) / 1e5f);
        memcpy(p, &d, 2);
        memcpy(p + 2, &dmin, 2);
    }
    return w;
}

static void qk_mm8(int five, const void *w, int rows, int cols, const q8_block_t *xq, int n, float *y, q4_pool_t *p) {
    if (five) q5k8_matmul_neon(w, rows, cols, xq, n, y, p);
    else q4k8_matmul_neon(w, rows, cols, xq, n, y, p);
}

static void qk_mmf(int five, const void *w, int rows, int cols, const float *x, int n, float *y, q4_pool_t *p) {
    if (five) q5kf_matmul_neon(w, rows, cols, x, n, y, p);
    else q4kf_matmul_neon(w, rows, cols, x, n, y, p);
}

/*
 * Q4_K / Q5_K: scalar and NEON, fp32 and int8 activations, vs an exact double
 * reference built directly from the block fields (independent of the C
 * unpacking code); NEON results on 1-4 thread pools must be bitwise equal to
 * the unpooled run, and a batch bitwise equal to its tokens run one at a time.
 */
static void check_qk(int five, int rows, int cols, int n, acts_t mode, q4_pool_t *const pools[4]) {
    const char *name = five ? "Q5_K" : "Q4_K";
    int nb = cols / QK_WEIGHTS, n32 = cols / 32, qmax = five ? 31 : 15;
    size_t ny = (size_t)n * rows, bytes = five ? sizeof(q5k_block_t) : sizeof(q4k_block_t);
    unsigned char *w = qk_random(five, (size_t)rows * nb);
    float *x = malloc(sizeof(float) * (size_t)n * cols);
    q8_block_t *xq = malloc(sizeof(q8_block_t) * (size_t)n * n32);
    float *y8s = malloc(sizeof(float) * ny), *y8n = malloc(sizeof(float) * ny), *y8p = malloc(sizeof(float) * ny);
    float *yfs = malloc(sizeof(float) * ny), *yfn = malloc(sizeof(float) * ny), *yfp = malloc(sizeof(float) * ny);
    q4_block_t dummy;
    fill(&dummy, 1, x, (size_t)n * cols, mode);
    q8_quantize_neon(x, n, cols, xq);
    if (five) {
        q5k8_matmul_scalar((const q5k_block_t *)w, rows, cols, xq, n, y8s);
        q5kf_matmul_scalar((const q5k_block_t *)w, rows, cols, x, n, yfs);
    } else {
        q4k8_matmul_scalar((const q4k_block_t *)w, rows, cols, xq, n, y8s);
        q4kf_matmul_scalar((const q4k_block_t *)w, rows, cols, x, n, yfs);
    }
    qk_mm8(five, w, rows, cols, xq, n, y8n, NULL);
    qk_mmf(five, w, rows, cols, x, n, yfn, NULL);

    int pooled_same = 1;
    for (int k = 0; k < 4; k++) {
        qk_mm8(five, w, rows, cols, xq, n, y8p, pools[k]);
        qk_mmf(five, w, rows, cols, x, n, yfp, pools[k]);
        pooled_same &= !memcmp(y8n, y8p, sizeof(float) * ny) && !memcmp(yfn, yfp, sizeof(float) * ny);
    }
    for (int t = 0; t < n; t++) qk_mm8(five, w, rows, cols, xq + (size_t)t * n32, 1, y8p + (size_t)t * rows, pools[1]);
    int single_same = !memcmp(y8n, y8p, sizeof(float) * ny);

    /*
     * Repacked Q4_K / Q5_K (4-row groups; other row counts stay unpacked in the
     * model): repacked in two halves, run batched on every pool and token by token.
     */
    int packed = rows % 4 == 0, packed_same = 1;
    float *y8x = malloc(sizeof(float) * ny), *y8xt = malloc(sizeof(float) * ny);
    if (packed) {
        size_t pbytes = five ? q5kx4_bytes(rows, cols) : q4kx4_bytes(rows, cols);
        void *pk = malloc(pbytes);
        float *xs = malloc(sizeof(float) * (size_t)n * n32);
        int mid = rows / 2 / 4 * 4;
        if (five) {
            q5kx4_repack((const q5k_block_t *)w, rows, cols, pk, 0, mid);
            q5kx4_repack((const q5k_block_t *)w, rows, cols, pk, mid, rows);
        } else {
            q4kx4_repack((const q4k_block_t *)w, rows, cols, pk, 0, mid);
            q4kx4_repack((const q4k_block_t *)w, rows, cols, pk, mid, rows);
        }
        q8_block_sums(xq, (size_t)n * n32, xs);
        const q4kx4_block_t *pw4 = pk;
        const q5kx4_block_t *pw5 = pk;
        if (five) q5kx4q8_matmul_multi(1, &pw5, &rows, cols, xq, xs, n, &y8x, NULL);
        else q4kx4q8_matmul_multi(1, &pw4, &rows, cols, xq, xs, n, &y8x, NULL);
        for (int k = 0; k < 4; k++) {
            if (five) q5kx4q8_matmul_multi(1, &pw5, &rows, cols, xq, xs, n, &y8xt, pools[k]);
            else q4kx4q8_matmul_multi(1, &pw4, &rows, cols, xq, xs, n, &y8xt, pools[k]);
            packed_same &= !memcmp(y8x, y8xt, sizeof(float) * ny);
        }
        for (int t = 0; t < n; t++) {
            float *yt = y8xt + (size_t)t * rows;
            if (five)
                q5kx4q8_matmul_multi(1, &pw5, &rows, cols, xq + (size_t)t * n32, xs + (size_t)t * n32, 1, &yt, pools[2]);
            else
                q4kx4q8_matmul_multi(1, &pw4, &rows, cols, xq + (size_t)t * n32, xs + (size_t)t * n32, 1, &yt, pools[2]);
        }
        packed_same &= !memcmp(y8x, y8xt, sizeof(float) * ny);
        free(pk);
        free(xs);
    }

    int out8 = 0, outf = 0, outx = 0, outxs = 0;
    double se8 = 0, sef = 0, ss = 0, sex = 0;
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++) {
            double exact = 0, abs_wx = 0, quant = 0, abs_x = 0, abs_x8 = 0;
            for (int b = 0; b < nb; b++) {
                /* Layout from the format description: d, dmin, scales[12], (qh[32],) qs[128]. */
                const unsigned char *blk = w + ((size_t)r * nb + b) * bytes;
                const unsigned char *s = blk + 4, *qh = blk + 16, *qs = blk + (five ? 48 : 16);
                __fp16 dh, mh;
                memcpy(&dh, blk, 2);
                memcpy(&mh, blk + 2, 2);
                double d = (double)dh, dmin = (double)mh;
                for (int j = 0; j < 8; j++) {
                    int sc = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
                    int m = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
                    const q8_block_t *a = &xq[(size_t)t * n32 + b * 8 + j];
                    double abs_w = 0, mag = qmax * fabs(d) * sc + fabs(dmin) * m;
                    for (int i = 0; i < 32; i++) {
                        int widx = 32 * j + i, g = widx / 64, hi = widx % 64 >= 32;
                        int q = hi ? qs[32 * g + i] >> 4 : qs[32 * g + i] & 15;
                        if (five) q |= ((qh[i] >> (2 * g + hi)) & 1) << 4;
                        double wv = d * sc * q - dmin * m;
                        double xv = x[(size_t)t * cols + b * QK_WEIGHTS + widx];
                        exact += wv * xv;
                        abs_wx += fabs(wv * xv);
                        abs_w += fabs(wv);
                        abs_x += fabs(xv) * mag;
                        abs_x8 += (fabs(xv) + 0.5 * a->scale) * mag;
                    }
                    quant += 0.5 * a->scale * abs_w;
                }
            }
            /* As for Q4_1: the scale and min terms are each rounded at the size of abs_x, not abs_wx. */
            double fb = 2.0 * cols * FLT_EPSILON * (abs_wx + abs_x) + 1e-30;
            double b8 = quant * (1 + 1e-5) + 2.0 * cols * FLT_EPSILON * (abs_wx + abs_x8 + quant) + 1e-30;
            size_t i = (size_t)t * rows + r;
            out8 += fabs(y8s[i] - exact) > b8 || fabs(y8n[i] - exact) > b8;
            outf += fabs(yfs[i] - exact) > fb || fabs(yfn[i] - exact) > fb;
            se8 += (y8n[i] - exact) * (y8n[i] - exact);
            sef += (yfn[i] - exact) * (yfn[i] - exact);
            ss += exact * exact;
            if (packed) {
                outx += fabs(y8x[i] - exact) > b8;
                outxs += fabs(y8x[i] - y8s[i]) > 4.0 * cols * FLT_EPSILON * (abs_wx + abs_x8) + 1e-30;
                sex += (y8x[i] - exact) * (y8x[i] - exact);
            }
        }
    if (packed) {
        EXPECT(outx == 0, "%s repacked %dx%d n=%d %s: %d outputs outside budget", name, rows, cols, n,
               acts_name[mode], outx);
        EXPECT(outxs == 0, "%s repacked %dx%d n=%d %s: %d outputs differ from scalar beyond fp32 rounding", name,
               rows, cols, n, acts_name[mode], outxs);
        EXPECT(packed_same, "%s repacked %dx%d n=%d: pools / token-by-token not bitwise equal", name, rows, cols, n);
        printf("%5dx%-5d n=%d %-8s  %s repacked, rel RMS error vs exact: int8 path %.2e\n", rows, cols, n,
               acts_name[mode], name, sqrt(sex / ss));
        if (ny >= 64)
            EXPECT(sqrt(sex / ss) < (mode == ACTS_OUTLIERS ? 3e-2 : 1e-2), "%s repacked: RMS error too high", name);
    }
    free(y8x);
    free(y8xt);
    EXPECT(out8 == 0, "%s int8 %dx%d n=%d %s: %d outputs outside budget", name, rows, cols, n, acts_name[mode], out8);
    EXPECT(outf == 0, "%s fp32 %dx%d n=%d %s: %d outputs outside fp32 bound", name, rows, cols, n, acts_name[mode], outf);
    EXPECT(pooled_same, "%s %dx%d n=%d: 1-4 thread pools not bitwise equal to unpooled", name, rows, cols, n);
    EXPECT(single_same, "%s int8 %dx%d n=%d: batch not bitwise equal to token-by-token", name, rows, cols, n);
    double rel8 = sqrt(se8 / ss), relf = sqrt(sef / ss);
    printf("%5dx%-5d n=%d %-8s  %s weights, rel RMS error vs exact: fp32 path %.2e  int8 path %.2e\n", rows, cols,
           n, acts_name[mode], name, relf, rel8);
    /* Regression guard from measurement (int8: up to ~0.6% uniform/tiny, ~2% outliers at >= 64 outputs). */
    double limit = mode == ACTS_OUTLIERS ? 3e-2 : 1e-2;
    if (ny >= 64) {
        EXPECT(rel8 < limit, "%s: int8 path RMS error %.2e above %.1e", name, rel8, limit);
        EXPECT(relf < 1e-5, "%s: fp32 path RMS error %.2e above 1e-5", name, relf);
    }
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

static void check_q2k3k(int three, int rows, int cols, int n, acts_t mode, q4_pool_t *const pools[4]) {
    const char *name = three ? "Q3_K" : "Q2_K";
    int nb = cols / QK_WEIGHTS, n32 = cols / 32;
    size_t ny = (size_t)n * rows;
    size_t blk_bytes = three ? sizeof(q3k_block_t) : sizeof(q2k_block_t);
    unsigned char *w = malloc((size_t)rows * nb * blk_bytes);
    for (size_t i = 0; i < (size_t)rows * nb * blk_bytes; i++) w[i] = (unsigned char)(rand() & 0xFF);
    for (size_t b = 0; b < (size_t)rows * nb; b++) {
        __fp16 d = (__fp16)(0.05f + 0.05f * (float)(rand() & 7));
        __fp16 dmin = (__fp16)(0.02f + 0.03f * (float)(rand() & 7));
        if (three) {
            q3k_block_t *blk = (q3k_block_t *)w + b;
            blk->d = d;
        } else {
            q2k_block_t *blk = (q2k_block_t *)w + b;
            blk->d = d;
            blk->dmin = dmin;
        }
    }
    float *x = malloc(sizeof(float) * (size_t)n * cols);
    q8_block_t *xq = malloc(sizeof(q8_block_t) * (size_t)n * n32);
    float *y8s = malloc(sizeof(float) * ny), *y8n = malloc(sizeof(float) * ny), *y8p = malloc(sizeof(float) * ny);
    float *yfs = malloc(sizeof(float) * ny), *yfn = malloc(sizeof(float) * ny), *yfp = malloc(sizeof(float) * ny);
    q4_block_t dummy;
    fill(&dummy, 1, x, (size_t)n * cols, mode);
    q8_quantize_neon(x, n, cols, xq);
    if (three) {
        q3k8_matmul_scalar((const q3k_block_t *)w, rows, cols, xq, n, y8s);
        q3kf_matmul_scalar((const q3k_block_t *)w, rows, cols, x, n, yfs);
        q3k8_matmul_neon((const q3k_block_t *)w, rows, cols, xq, n, y8n, NULL);
        q3kf_matmul_neon((const q3k_block_t *)w, rows, cols, x, n, yfn, NULL);
    } else {
        q2k8_matmul_scalar((const q2k_block_t *)w, rows, cols, xq, n, y8s);
        q2kf_matmul_scalar((const q2k_block_t *)w, rows, cols, x, n, yfs);
        q2k8_matmul_neon((const q2k_block_t *)w, rows, cols, xq, n, y8n, NULL);
        q2kf_matmul_neon((const q2k_block_t *)w, rows, cols, x, n, yfn, NULL);
    }

    int pooled_same = 1;
    for (int k = 0; k < 4; k++) {
        if (three) {
            q3k8_matmul_neon((const q3k_block_t *)w, rows, cols, xq, n, y8p, pools[k]);
            q3kf_matmul_neon((const q3k_block_t *)w, rows, cols, x, n, yfp, pools[k]);
        } else {
            q2k8_matmul_neon((const q2k_block_t *)w, rows, cols, xq, n, y8p, pools[k]);
            q2kf_matmul_neon((const q2k_block_t *)w, rows, cols, x, n, yfp, pools[k]);
        }
        pooled_same &= !memcmp(y8n, y8p, sizeof(float) * ny) && !memcmp(yfn, yfp, sizeof(float) * ny);
    }

    double *ref = malloc(sizeof(double) * ny);
    float *rowbuf = malloc(sizeof(float) * (size_t)cols);
    for (int r = 0; r < rows; r++) {
        if (three) q3k_dequant_row((const q3k_block_t *)w + (size_t)r * nb, cols, rowbuf);
        else q2k_dequant_row((const q2k_block_t *)w + (size_t)r * nb, cols, rowbuf);
        for (int t = 0; t < n; t++) {
            double sum = 0.0;
            for (int c = 0; c < cols; c++) sum += (double)rowbuf[c] * (double)x[(size_t)t * cols + c];
            ref[(size_t)t * rows + r] = sum;
        }
    }
    free(rowbuf);

    double err_f = 0, err_8 = 0, norm = 0, diff_f = 0, diff_8 = 0, max_ref = 1e-30;
    for (size_t i = 0; i < ny; i++) {
        double df = (double)yfn[i] - ref[i];
        double d8 = (double)y8n[i] - ref[i];
        err_f += df * df;
        err_8 += d8 * d8;
        norm += ref[i] * ref[i];
        double ar = fabs(ref[i]);
        if (ar > max_ref) max_ref = ar;
        double sf = fabs((double)yfn[i] - (double)yfs[i]);
        double s8 = fabs((double)y8n[i] - (double)y8s[i]);
        if (sf > diff_f) diff_f = sf;
        if (s8 > diff_8) diff_8 = s8;
    }
    double rel_f = norm > 0 ? sqrt(err_f / norm) : sqrt(err_f);
    double rel_8 = norm > 0 ? sqrt(err_8 / norm) : sqrt(err_8);
    double rel_df = diff_f / max_ref;
    checks++;
    if (!pooled_same || rel_f > 1e-4 || rel_8 > 0.1 || rel_df > 1e-4 || diff_8 > 1e-3) {
        failures++;
        fprintf(stderr, "FAIL %s %dx%d n=%d mode=%d: pooled=%d rel_f=%.3e rel_8=%.3e rel_df=%.3e diff_8=%.3e\n",
                name, rows, cols, n, (int)mode, pooled_same, rel_f, rel_8, rel_df, diff_8);
    }

    free(w); free(x); free(xq);
    free(y8s); free(y8n); free(y8p);
    free(yfs); free(yfn); free(yfp);
    free(ref);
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
    /* Repacked Q6_K: row counts a multiple of 4, token counts around and past the 8-token tile. */
    const int q6xshapes[][3] = {{4, 256, 1}, {8, 512, 9}, {36, 1024, 8}, {64, 3584, 17}, {20, 2560, 5}};
    for (size_t s = 0; s < sizeof(q6xshapes) / sizeof(q6xshapes[0]); s++)
        for (int m = ACTS_UNIFORM; m <= ACTS_TINY; m++)
            check_q6k(q6xshapes[s][0], q6xshapes[s][1], q6xshapes[s][2], (acts_t)m);
    for (int n = 2; n <= 16; n++)
        if (n != 5 && n != 8 && n != 9) check_q6k(12, 768, n, ACTS_OUTLIERS);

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
        for (int m = ACTS_UNIFORM; m <= ACTS_TINY; m++) {
            check_q4x4(q4x4shapes[s][0], q4x4shapes[s][1], q4x4shapes[s][2], (acts_t)m);
            check_q41x4(q4x4shapes[s][0], q4x4shapes[s][1], q4x4shapes[s][2], (acts_t)m);
        }
    for (int n = 1; n <= 17; n++) check_q41x4(12, 96, n, ACTS_OUTLIERS);

    check_q8x4(4, 32, 1);
    check_q8x4(8, 96, 9);
    check_q8x4(36, 160, 8);
    check_q8x4(512, 2048, 17);

    check_qk_golden();
    q4_pool_t *qkpools[4];
    for (int k = 0; k < 4; k++) qkpools[k] = q4_pool_create(k + 1);
    const int qkshapes[][2] = {{1, 256}, {7, 512}, {33, 1024}, {65, 3584}, {17, 18944}, {4, 256}, {36, 1024}, {64, 2560}};
    const int qkns[] = {1, 3, 8};
    for (int five = 0; five <= 1; five++)
        for (size_t s = 0; s < sizeof(qkshapes) / sizeof(qkshapes[0]); s++)
            for (size_t k = 0; k < sizeof(qkns) / sizeof(qkns[0]); k++)
                for (int m = ACTS_UNIFORM; m <= ACTS_TINY; m++)
                    check_qk(five, qkshapes[s][0], qkshapes[s][1], qkns[k], (acts_t)m, qkpools);
    /* The remaining token counts around the 4-token tile width. */
    for (int five = 0; five <= 1; five++)
        for (int n = 2; n <= 13; n++)
            if (n != 3 && n != 8) check_qk(five, 19, 768, n, ACTS_OUTLIERS, qkpools);
    /* Repacked Q4_K and Q5_K around the 8-token tile width. */
    for (int five = 0; five <= 1; five++)
        for (int n = 2; n <= 17; n++)
            if (n != 3 && n != 8) check_qk(five, 20, 768, n, ACTS_OUTLIERS, qkpools);
    for (int three = 0; three <= 1; three++) {
        for (size_t s = 0; s < sizeof(qkshapes) / sizeof(qkshapes[0]); s++)
            for (size_t k = 0; k < sizeof(qkns) / sizeof(qkns[0]); k++)
                for (int m = ACTS_UNIFORM; m <= ACTS_TINY; m++)
                    check_q2k3k(three, qkshapes[s][0], qkshapes[s][1], qkns[k], (acts_t)m, qkpools);
        for (int n = 2; n <= 17; n++)
            if (n != 3 && n != 8) check_q2k3k(three, 19, 768, n, ACTS_OUTLIERS, qkpools);
    }
    for (int k = 0; k < 4; k++) q4_pool_destroy(qkpools[k]);

    q4_pool_destroy(pool8);
    printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
