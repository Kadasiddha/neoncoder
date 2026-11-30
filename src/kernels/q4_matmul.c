#include <arm_neon.h>
#include <stddef.h>

#include "q4_matmul.h"
#include "rowmm.h"

float q4_row_dot_scalar(const q4_block_t *row, int nblocks, const float *acts) {
    float sum = 0.0f;
    for (int b = 0; b < nblocks; b++) {
        sum += q4_dot_scalar(&row[b], acts + b * Q4_BLOCK_WEIGHTS);
    }
    return sum;
}

static inline float32x4_t block_partial(const q4_block_t *blk, const float *a) {
    uint8x16_t raw = vld1q_u8(blk->qs);
    int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(0x0F))),
                            vdupq_n_s8(8));
    int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), vdupq_n_s8(8));

    int16x8_t l0 = vmovl_s8(vget_low_s8(lo));
    int16x8_t l1 = vmovl_s8(vget_high_s8(lo));
    int16x8_t h0 = vmovl_s8(vget_low_s8(hi));
    int16x8_t h1 = vmovl_s8(vget_high_s8(hi));

    float32x4_t acc0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))), vld1q_f32(a + 0));
    float32x4_t acc1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vld1q_f32(a + 4));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))), vld1q_f32(a + 8));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vld1q_f32(a + 12));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))), vld1q_f32(a + 16));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vld1q_f32(a + 20));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))), vld1q_f32(a + 24));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vld1q_f32(a + 28));
    return vaddq_f32(acc0, acc1);
}

float q4_row_dot_neon(const q4_block_t *row, int nblocks, const float *acts) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int b = 0;
    /* Two independent accumulators hide FMA latency across blocks. */
    for (; b + 1 < nblocks; b += 2) {
        acc0 = vfmaq_n_f32(acc0, block_partial(&row[b], acts + b * Q4_BLOCK_WEIGHTS),
                           (float)row[b].scale);
        acc1 = vfmaq_n_f32(acc1, block_partial(&row[b + 1], acts + (b + 1) * Q4_BLOCK_WEIGHTS),
                           (float)row[b + 1].scale);
    }
    if (b < nblocks) {
        acc0 = vfmaq_n_f32(acc0, block_partial(&row[b], acts + b * Q4_BLOCK_WEIGHTS),
                           (float)row[b].scale);
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}

void q4_matmul_scalar(const q4_block_t *w, int rows, int cols,
                      const float *x, int n, float *y) {
    int nblocks = cols / Q4_BLOCK_WEIGHTS;
    for (int t = 0; t < n; t++) {
        for (int r = 0; r < rows; r++) {
            y[(size_t)t * rows + r] =
                q4_row_dot_scalar(w + (size_t)r * nblocks, nblocks, x + (size_t)t * cols);
        }
    }
}

static float row_dot_f32(const void *wrow, const void *x, int nblocks) {
    return q4_row_dot_neon(wrow, nblocks, x);
}

void q4_matmul_neon(const q4_block_t *w, int rows, int cols,
                    const float *x, int n, float *y, q4_pool_t *pool) {
    rowmm_run(w, sizeof(q4_block_t) * (size_t)(cols / Q4_BLOCK_WEIGHTS), rows, cols, x,
              sizeof(float) * (size_t)cols, n, y, pool, row_dot_f32);
}
