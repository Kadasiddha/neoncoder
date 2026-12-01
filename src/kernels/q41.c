#include <stddef.h>

#include "q41.h"
#include "rowmm.h"

void q41_dequant_row(const q41_block_t *row, int cols, float *out) {
    for (int b = 0; b < cols / 32; b++) {
        float d = (float)row[b].scale, m = (float)row[b].min;
        for (int i = 0; i < 16; i++) {
            out[b * 32 + i] = (float)(row[b].qs[i] & 0x0F) * d + m;
            out[b * 32 + 16 + i] = (float)(row[b].qs[i] >> 4) * d + m;
        }
    }
}

void q41f_matmul_scalar(const q41_block_t *w, int rows, int cols, const float *x, int n, float *y) {
    int nb = cols / 32;
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++) {
            const q41_block_t *row = w + (size_t)r * nb;
            const float *xt = x + (size_t)t * cols;
            float sum = 0.0f;
            for (int b = 0; b < nb; b++) {
                float qx = 0.0f, sx = 0.0f;
                for (int i = 0; i < 16; i++) {
                    qx += (float)(row[b].qs[i] & 0x0F) * xt[b * 32 + i] + (float)(row[b].qs[i] >> 4) * xt[b * 32 + 16 + i];
                    sx += xt[b * 32 + i] + xt[b * 32 + 16 + i];
                }
                sum += (float)row[b].scale * qx + (float)row[b].min * sx;
            }
            y[(size_t)t * rows + r] = sum;
        }
}

void q41q8_matmul_scalar(const q41_block_t *w, int rows, int cols, const q8_block_t *xq, int n, float *y) {
    int nb = cols / 32;
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++) {
            const q41_block_t *row = w + (size_t)r * nb;
            const q8_block_t *xt = xq + (size_t)t * nb;
            float sum = 0.0f;
            for (int b = 0; b < nb; b++) {
                int32_t qa = 0, sa = 0;
                for (int i = 0; i < 16; i++) {
                    qa += (row[b].qs[i] & 0x0F) * xt[b].qs[i] + (row[b].qs[i] >> 4) * xt[b].qs[16 + i];
                    sa += xt[b].qs[i] + xt[b].qs[16 + i];
                }
                sum += xt[b].scale * ((float)row[b].scale * (float)qa + (float)row[b].min * (float)sa);
            }
            y[(size_t)t * rows + r] = sum;
        }
}

static inline float32x4_t widen_mul(uint8x8_t q, const float *a) {
    uint16x8_t h = vmovl_u8(q);
    float32x4_t lo = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(h))), vld1q_f32(a));
    return vfmaq_f32(lo, vcvtq_f32_u32(vmovl_u16(vget_high_u16(h))), vld1q_f32(a + 4));
}

/* Per block: d * sum(q*x) + m * sum(x), the two sums accumulated separately. */
static float row_dot_f32(const void *wrow, const void *x, int nblocks) {
    const q41_block_t *row = wrow;
    const float *a = x;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < nblocks; b++, a += 32) {
        uint8x16_t raw = vld1q_u8(row[b].qs);
        uint8x16_t lo = vandq_u8(raw, vdupq_n_u8(0x0F)), hi = vshrq_n_u8(raw, 4);
        float32x4_t qx = widen_mul(vget_low_u8(lo), a);
        qx = vaddq_f32(qx, widen_mul(vget_high_u8(lo), a + 8));
        qx = vaddq_f32(qx, widen_mul(vget_low_u8(hi), a + 16));
        qx = vaddq_f32(qx, widen_mul(vget_high_u8(hi), a + 24));
        float32x4_t sx = vaddq_f32(vaddq_f32(vld1q_f32(a), vld1q_f32(a + 4)), vaddq_f32(vld1q_f32(a + 8), vld1q_f32(a + 12)));
        sx = vaddq_f32(sx, vaddq_f32(vaddq_f32(vld1q_f32(a + 16), vld1q_f32(a + 20)), vaddq_f32(vld1q_f32(a + 24), vld1q_f32(a + 28))));
        acc = vfmaq_n_f32(acc, qx, (float)row[b].scale);
        acc = vfmaq_n_f32(acc, sx, (float)row[b].min);
    }
    return vaddvq_f32(acc);
}

static float row_dot_q8(const void *wrow, const void *x, int nblocks) {
    const q41_block_t *row = wrow;
    const q8_block_t *xq = x;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < nblocks; b++) {
        uint8x16_t raw = vld1q_u8(row[b].qs);
        int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(0x0F)));
        int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
        int8x16_t a0 = vld1q_s8(xq[b].qs), a1 = vld1q_s8(xq[b].qs + 16);
        int32x4_t qa = idot32(lo, hi, a0, a1);
        int32x4_t sa = vpaddlq_s16(vaddq_s16(vpaddlq_s8(a0), vpaddlq_s8(a1)));
        float s = xq[b].scale;
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(qa), (float)row[b].scale * s);
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(sa), (float)row[b].min * s);
    }
    return vaddvq_f32(acc);
}

void q41f_matmul_neon(const q41_block_t *w, int rows, int cols, const float *x, int n, float *y,
                      q4_pool_t *pool) {
    rowmm_run(w, sizeof(q41_block_t) * (size_t)(cols / 32), rows, cols, x, sizeof(float) * (size_t)cols, n,
              y, pool, row_dot_f32);
}

void q41q8_matmul_neon(const q41_block_t *w, int rows, int cols, const q8_block_t *xq, int n,
                       float *y, q4_pool_t *pool) {
    rowmm_run(w, sizeof(q41_block_t) * (size_t)(cols / 32), rows, cols, xq, sizeof(q8_block_t) * (size_t)(cols / 32),
              n, y, pool, row_dot_q8);
}
