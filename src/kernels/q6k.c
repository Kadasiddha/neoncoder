#include <arm_neon.h>
#include <stddef.h>

#include "q6k.h"
#include "rowmm.h"

/*
 * Element order within a super-block, per 128-weight half (ql advances 64,
 * qh 32, scales 8): for l in 0..31, weight l uses the low nibble of ql[l] and
 * bits 0-1 of qh[l]; weight 32+l the low nibble of ql[32+l] and bits 2-3;
 * weight 64+l the high nibble of ql[l] and bits 4-5; weight 96+l the high
 * nibble of ql[32+l] and bits 6-7. Sub-scale index is l/16 + {0,2,4,6}.
 */
void q6k_dequant_row(const q6k_block_t *row, int cols, float *out) {
    for (int b = 0; b < cols / Q6K_WEIGHTS; b++) {
        const q6k_block_t *blk = &row[b];
        float d = (float)blk->scale;
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql = blk->ql + 64 * half, *qh = blk->qh + 32 * half;
            const int8_t *sc = blk->scales + 8 * half;
            float *y = out + (size_t)b * Q6K_WEIGHTS + 128 * half;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) - 32;
                int q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l] = d * sc[is] * (float)q1;
                y[l + 32] = d * sc[is + 2] * (float)q2;
                y[l + 64] = d * sc[is + 4] * (float)q3;
                y[l + 96] = d * sc[is + 6] * (float)q4;
            }
        }
    }
}

void q6kf_matmul_scalar(const q6k_block_t *w, int rows, int cols, const float *x, int n, float *y) {
    int nb = cols / Q6K_WEIGHTS;
    float buf[Q6K_WEIGHTS];
    for (int t = 0; t < n; t++) {
        for (int r = 0; r < rows; r++) {
            float sum = 0.0f;
            for (int b = 0; b < nb; b++) {
                q6k_dequant_row(&w[(size_t)r * nb + b], Q6K_WEIGHTS, buf);
                for (int i = 0; i < Q6K_WEIGHTS; i++) sum += buf[i] * x[(size_t)t * cols + b * Q6K_WEIGHTS + i];
            }
            y[(size_t)t * rows + r] = sum;
        }
    }
}

/* 16 int8 weights times 16 floats, as 4 partial lanes. */
static inline float32x4_t dot16(int8x16_t q, const float *a) {
    int16x8_t lo = vmovl_s8(vget_low_s8(q)), hi = vmovl_s8(vget_high_s8(q));
    float32x4_t p = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(a));
    p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vld1q_f32(a + 4));
    p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vld1q_f32(a + 8));
    return vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vld1q_f32(a + 12));
}

static float row_dot_f32(const void *wrow, const void *x, int nblocks32) {
    const q6k_block_t *row = wrow;
    const float *a = x;
    int nb = nblocks32 / (Q6K_WEIGHTS / 32);
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m2 = vdupq_n_u8(0x03);
    const int8x16_t off = vdupq_n_s8(32);
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const q6k_block_t *blk = &row[b];
        float d = (float)blk->scale;
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql = blk->ql + 64 * half, *qh = blk->qh + 32 * half;
            const int8_t *sc = blk->scales + 8 * half;
            const float *ab = a + (size_t)b * Q6K_WEIGHTS + 128 * half;
            for (int l = 0; l < 32; l += 16) {
                int is = l / 16;
                uint8x16_t l0 = vld1q_u8(ql + l), l1 = vld1q_u8(ql + 32 + l), h = vld1q_u8(qh + l);
                int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8(vandq_u8(h, m2), 4))), off);
                int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m2), 4))), off);
                int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m2), 4))), off);
                int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vshrq_n_u8(h, 6), 4))), off);
                acc = vfmaq_n_f32(acc, dot16(q1, ab + l), d * sc[is]);
                acc = vfmaq_n_f32(acc, dot16(q2, ab + 32 + l), d * sc[is + 2]);
                acc = vfmaq_n_f32(acc, dot16(q3, ab + 64 + l), d * sc[is + 4]);
                acc = vfmaq_n_f32(acc, dot16(q4, ab + 96 + l), d * sc[is + 6]);
            }
        }
    }
    return vaddvq_f32(acc);
}

void q6kf_matmul_neon(const q6k_block_t *w, int rows, int cols, const float *x, int n, float *y,
                      q4_pool_t *pool) {
    rowmm_run(w, sizeof(q6k_block_t) * (size_t)(cols / Q6K_WEIGHTS), rows, cols, x,
              sizeof(float) * (size_t)cols, n, y, pool, row_dot_f32);
}

/* Unpacked 6-bit values of one super-block in natural order, minus 32. */
static void unpack_q6(const q6k_block_t *blk, int8_t q[Q6K_WEIGHTS]) {
    for (int half = 0; half < 2; half++) {
        const uint8_t *ql = blk->ql + 64 * half, *qh = blk->qh + 32 * half;
        int8_t *o = q + 128 * half;
        for (int l = 0; l < 32; l++) {
            o[l] = (int8_t)(((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) - 32);
            o[l + 32] = (int8_t)(((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32);
            o[l + 64] = (int8_t)(((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
            o[l + 96] = (int8_t)(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
        }
    }
}

void q6k8_matmul_scalar(const q6k_block_t *w, int rows, int cols, const q8_block_t *xq, int n, float *y) {
    int nb = cols / Q6K_WEIGHTS, n32 = cols / 32;
    int8_t q[Q6K_WEIGHTS];
    for (int t = 0; t < n; t++) {
        for (int r = 0; r < rows; r++) {
            float sum = 0.0f;
            for (int b = 0; b < nb; b++) {
                const q6k_block_t *blk = &w[(size_t)r * nb + b];
                unpack_q6(blk, q);
                /* Sub-block j (16 weights) uses scales[j]; activation block k covers sub-blocks 2k, 2k+1. */
                for (int k = 0; k < 8; k++) {
                    const q8_block_t *a = &xq[(size_t)t * n32 + b * 8 + k];
                    int32_t s0 = 0, s1 = 0;
                    for (int i = 0; i < 16; i++) {
                        s0 += q[k * 32 + i] * a->qs[i];
                        s1 += q[k * 32 + 16 + i] * a->qs[16 + i];
                    }
                    int half = k / 4, kk = k % 4;
                    const int8_t *sc = blk->scales + 8 * half;
                    sum += (float)(sc[2 * kk] * s0 + sc[2 * kk + 1] * s1) * ((float)blk->scale * a->scale);
                }
            }
            y[(size_t)t * rows + r] = sum;
        }
    }
}

static inline int32x4_t sdot16(int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(vdupq_n_s32(0), a, b);
#else
    int32x4_t s = vpaddlq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b)));
    return vpadalq_s16(s, vmull_s8(vget_high_s8(a), vget_high_s8(b)));
#endif
}

static float row_dot_q8(const void *wrow, const void *x, int nblocks32) {
    const q6k_block_t *row = wrow;
    const q8_block_t *xq = x;
    int nb = nblocks32 / 8;
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m2 = vdupq_n_u8(0x03);
    const int8x16_t off = vdupq_n_s8(32);
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const q6k_block_t *blk = &row[b];
        float d = (float)blk->scale;
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql = blk->ql + 64 * half, *qh = blk->qh + 32 * half;
            const int8_t *sc = blk->scales + 8 * half;
            const q8_block_t *a = xq + b * 8 + half * 4;
            int8x16_t q[4][2];
            for (int c = 0; c < 2; c++) {
                uint8x16_t l0 = vld1q_u8(ql + 16 * c), l1 = vld1q_u8(ql + 32 + 16 * c), h = vld1q_u8(qh + 16 * c);
                q[0][c] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8(vandq_u8(h, m2), 4))), off);
                q[1][c] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m2), 4))), off);
                q[2][c] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m2), 4))), off);
                q[3][c] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vshrq_n_u8(h, 6), 4))), off);
            }
            for (int k = 0; k < 4; k++) {
                int32x4_t s = vmulq_n_s32(sdot16(q[k][0], vld1q_s8(a[k].qs)), sc[2 * k]);
                s = vmlaq_n_s32(s, sdot16(q[k][1], vld1q_s8(a[k].qs + 16)), sc[2 * k + 1]);
                acc = vfmaq_n_f32(acc, vcvtq_f32_s32(s), d * a[k].scale);
            }
        }
    }
    return vaddvq_f32(acc);
}

/* 1 row x 4 tokens: the super-block is unpacked once; per-output order matches row_dot_q8. */
static void tile_q8(const void *wrow, const void *x, size_t x_row_bytes, int nblocks32, float *y,
                    size_t y_stride) {
    const q6k_block_t *row = wrow;
    const q8_block_t *xa[4];
    for (int t = 0; t < 4; t++) xa[t] = (const q8_block_t *)((const char *)x + (size_t)t * x_row_bytes);
    int nb = nblocks32 / 8;
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m2 = vdupq_n_u8(0x03);
    const int8x16_t off = vdupq_n_s8(32);
    float32x4_t acc[4];
    for (int t = 0; t < 4; t++) acc[t] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const q6k_block_t *blk = &row[b];
        float d = (float)blk->scale;
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql = blk->ql + 64 * half, *qh = blk->qh + 32 * half;
            const int8_t *sc = blk->scales + 8 * half;
            int8x16_t q[4][2];
            for (int c = 0; c < 2; c++) {
                uint8x16_t l0 = vld1q_u8(ql + 16 * c), l1 = vld1q_u8(ql + 32 + 16 * c), h = vld1q_u8(qh + 16 * c);
                q[0][c] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8(vandq_u8(h, m2), 4))), off);
                q[1][c] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m2), 4))), off);
                q[2][c] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m2), 4))), off);
                q[3][c] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vshrq_n_u8(h, 6), 4))), off);
            }
            for (int k = 0; k < 4; k++) {
                for (int t = 0; t < 4; t++) {
                    const q8_block_t *a = xa[t] + b * 8 + half * 4 + k;
                    int32x4_t s = vmulq_n_s32(sdot16(q[k][0], vld1q_s8(a->qs)), sc[2 * k]);
                    s = vmlaq_n_s32(s, sdot16(q[k][1], vld1q_s8(a->qs + 16)), sc[2 * k + 1]);
                    acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(s), d * a->scale);
                }
            }
        }
    }
    for (int t = 0; t < 4; t++) y[(size_t)t * y_stride] = vaddvq_f32(acc[t]);
}

void q6k8_matmul_neon(const q6k_block_t *w, int rows, int cols, const q8_block_t *xq, int n,
                      float *y, q4_pool_t *pool) {
    rowmm_run_tiled(w, sizeof(q6k_block_t) * (size_t)(cols / Q6K_WEIGHTS), rows, cols, xq,
                    sizeof(q8_block_t) * (size_t)(cols / 32), n, y, pool, row_dot_q8, tile_q8, 4);
}
