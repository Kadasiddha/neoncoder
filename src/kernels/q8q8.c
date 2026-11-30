#include <stddef.h>

#include "q8q8.h"
#include "rowmm.h"

void q8q8_matmul_scalar(const q8_0_block_t *w, int rows, int cols,
                        const q8_block_t *xq, int n, float *y) {
    int nb = cols / Q4_BLOCK_WEIGHTS;
    for (int t = 0; t < n; t++) {
        for (int r = 0; r < rows; r++) {
            const q8_0_block_t *row = w + (size_t)r * nb;
            const q8_block_t *xt = xq + (size_t)t * nb;
            float sum = 0.0f;
            for (int b = 0; b < nb; b++) {
                int32_t isum = 0;
                for (int i = 0; i < Q4_BLOCK_WEIGHTS; i++) isum += row[b].qs[i] * xt[b].qs[i];
                sum += (float)isum * ((float)row[b].scale * xt[b].scale);
            }
            y[(size_t)t * rows + r] = sum;
        }
    }
}

static inline int32x4_t block_idot(const q8_0_block_t *wb, const q8_block_t *ab) {
    return idot32(vld1q_s8(wb->qs), vld1q_s8(wb->qs + 16), vld1q_s8(ab->qs), vld1q_s8(ab->qs + 16));
}

static float row_dot_neon(const void *wrow, const void *x, int nblocks) {
    const q8_block_t *xq = x;
    const q8_0_block_t *row = wrow;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int b = 0;
    for (; b + 1 < nblocks; b += 2) {
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(block_idot(&row[b], &xq[b])),
                           (float)row[b].scale * xq[b].scale);
        acc1 = vfmaq_n_f32(acc1, vcvtq_f32_s32(block_idot(&row[b + 1], &xq[b + 1])),
                           (float)row[b + 1].scale * xq[b + 1].scale);
    }
    if (b < nblocks) {
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(block_idot(&row[b], &xq[b])),
                           (float)row[b].scale * xq[b].scale);
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}

void q8q8_matmul_neon(const q8_0_block_t *w, int rows, int cols,
                      const q8_block_t *xq, int n, float *y, q4_pool_t *pool) {
    size_t nb = (size_t)(cols / Q4_BLOCK_WEIGHTS);
    rowmm_run(w, sizeof(q8_0_block_t) * nb, rows, cols, xq, sizeof(q8_block_t) * nb, n, y, pool,
              row_dot_neon);
}

void q8f_matmul_scalar(const q8_0_block_t *w, int rows, int cols, const float *x, int n, float *y) {
    int nb = cols / Q4_BLOCK_WEIGHTS;
    for (int t = 0; t < n; t++) {
        for (int r = 0; r < rows; r++) {
            const q8_0_block_t *row = w + (size_t)r * nb;
            const float *xt = x + (size_t)t * cols;
            float sum = 0.0f;
            for (int b = 0; b < nb; b++) {
                float bs = 0.0f;
                for (int i = 0; i < Q4_BLOCK_WEIGHTS; i++) bs += (float)row[b].qs[i] * xt[b * Q4_BLOCK_WEIGHTS + i];
                sum += bs * (float)row[b].scale;
            }
            y[(size_t)t * rows + r] = sum;
        }
    }
}

static inline float32x4_t widen_fma(float32x4_t acc, int16x4_t w, const float *a) {
    return vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(w)), vld1q_f32(a));
}

static float row_dot_f32(const void *wrow, const void *x, int nblocks) {
    const q8_0_block_t *row = wrow;
    const float *a = x;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < nblocks; b++, a += Q4_BLOCK_WEIGHTS) {
        int8x16_t q0 = vld1q_s8(row[b].qs), q1 = vld1q_s8(row[b].qs + 16);
        int16x8_t h0 = vmovl_s8(vget_low_s8(q0)), h1 = vmovl_s8(vget_high_s8(q0));
        int16x8_t h2 = vmovl_s8(vget_low_s8(q1)), h3 = vmovl_s8(vget_high_s8(q1));
        float32x4_t p0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))), vld1q_f32(a));
        float32x4_t p1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vld1q_f32(a + 4));
        p0 = widen_fma(p0, vget_low_s16(h1), a + 8);
        p1 = widen_fma(p1, vget_high_s16(h1), a + 12);
        p0 = widen_fma(p0, vget_low_s16(h2), a + 16);
        p1 = widen_fma(p1, vget_high_s16(h2), a + 20);
        p0 = widen_fma(p0, vget_low_s16(h3), a + 24);
        p1 = widen_fma(p1, vget_high_s16(h3), a + 28);
        acc = vfmaq_n_f32(acc, vaddq_f32(p0, p1), (float)row[b].scale);
    }
    return vaddvq_f32(acc);
}

void q8f_matmul_neon(const q8_0_block_t *w, int rows, int cols, const float *x, int n, float *y,
                     q4_pool_t *pool) {
    rowmm_run(w, sizeof(q8_0_block_t) * (size_t)(cols / Q4_BLOCK_WEIGHTS), rows, cols, x,
              sizeof(float) * (size_t)cols, n, y, pool, row_dot_f32);
}
