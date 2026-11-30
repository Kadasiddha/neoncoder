#include <arm_neon.h>
#include <math.h>
#include <stddef.h>

#include "q4q8.h"
#include "rowmm.h"

static void quantize_block_scalar(const float *x, q8_block_t *out) {
    float amax = 0.0f;
    for (int i = 0; i < Q4_BLOCK_WEIGHTS; i++) {
        float a = fabsf(x[i]);
        /* NaN must win, as with NEON FMAX, so it reaches the output via the scale. */
        if (a > amax || isnan(a)) amax = a;
        if (isnan(amax)) break;
    }
    float scale = amax / 127.0f;
    float inv = scale != 0.0f ? 1.0f / scale : 0.0f;
    out->scale = scale;
    for (int i = 0; i < Q4_BLOCK_WEIGHTS; i++) {
        float v = x[i] * inv;
        /* Non-finite lanes become 0 like vcvtnq; casting NaN to int is undefined. */
        out->qs[i] = isnan(v) ? 0 : (int8_t)nearbyintf(v);
    }
}

void q8_quantize_scalar(const float *x, int n, int cols, q8_block_t *xq) {
    int total = n * (cols / Q4_BLOCK_WEIGHTS);
    for (int b = 0; b < total; b++) quantize_block_scalar(x + (size_t)b * Q4_BLOCK_WEIGHTS, &xq[b]);
}

void q8_quantize_neon(const float *x, int n, int cols, q8_block_t *xq) {
    int total = n * (cols / Q4_BLOCK_WEIGHTS);
    for (int b = 0; b < total; b++) {
        const float *p = x + (size_t)b * Q4_BLOCK_WEIGHTS;
        float32x4_t v[8];
        float32x4_t m = vdupq_n_f32(0.0f);
        for (int k = 0; k < 8; k++) {
            v[k] = vld1q_f32(p + 4 * k);
            m = vmaxq_f32(m, vabsq_f32(v[k]));
        }
        float scale = vmaxvq_f32(m) / 127.0f;
        float inv = scale != 0.0f ? 1.0f / scale : 0.0f;
        xq[b].scale = scale;
        int16x8_t h[4];
        for (int k = 0; k < 4; k++) {
            /* vcvtnq rounds to nearest even, matching nearbyintf in the reference. */
            int32x4_t a = vcvtnq_s32_f32(vmulq_n_f32(v[2 * k], inv));
            int32x4_t c = vcvtnq_s32_f32(vmulq_n_f32(v[2 * k + 1], inv));
            h[k] = vcombine_s16(vmovn_s32(a), vmovn_s32(c));
        }
        vst1q_s8(xq[b].qs, vcombine_s8(vmovn_s16(h[0]), vmovn_s16(h[1])));
        vst1q_s8(xq[b].qs + 16, vcombine_s8(vmovn_s16(h[2]), vmovn_s16(h[3])));
    }
}

static float row_dot_scalar(const q4_block_t *row, const q8_block_t *xq, int nblocks) {
    float sum = 0.0f;
    for (int b = 0; b < nblocks; b++) {
        int32_t isum = 0;
        for (int i = 0; i < Q4_BLOCK_BYTES; i++) {
            isum += ((row[b].qs[i] & 0x0F) - 8) * xq[b].qs[i];
            isum += ((row[b].qs[i] >> 4) - 8) * xq[b].qs[Q4_BLOCK_BYTES + i];
        }
        sum += (float)isum * ((float)row[b].scale * xq[b].scale);
    }
    return sum;
}

void q4q8_matmul_scalar(const q4_block_t *w, int rows, int cols,
                        const q8_block_t *xq, int n, float *y) {
    int nb = cols / Q4_BLOCK_WEIGHTS;
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++)
            y[(size_t)t * rows + r] = row_dot_scalar(w + (size_t)r * nb, xq + (size_t)t * nb, nb);
}

static inline int32x4_t block_idot(const q4_block_t *wb, const q8_block_t *ab) {
    uint8x16_t raw = vld1q_u8(wb->qs);
    int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(0x0F))), vdupq_n_s8(8));
    int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), vdupq_n_s8(8));
    return idot32(lo, hi, vld1q_s8(ab->qs), vld1q_s8(ab->qs + 16));
}

static float row_dot_neon(const void *wrow, const void *x, int nblocks) {
    const q8_block_t *xq = x;
    const q4_block_t *row = wrow;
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

void q4q8_matmul_neon(const q4_block_t *w, int rows, int cols,
                      const q8_block_t *xq, int n, float *y, q4_pool_t *pool) {
    size_t nb = (size_t)(cols / Q4_BLOCK_WEIGHTS);
    rowmm_run(w, sizeof(q4_block_t) * nb, rows, cols, xq, sizeof(q8_block_t) * nb, n, y, pool,
              row_dot_neon);
}
