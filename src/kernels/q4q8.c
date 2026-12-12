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

static inline void quantize_block_neon(const float *p, q8_block_t *out, int want_sum, float *sum_out) {
    float32x4_t v[8];
    float32x4_t m = vdupq_n_f32(0.0f);
    for (int k = 0; k < 8; k++) {
        v[k] = vld1q_f32(p + 4 * k);
        m = vmaxq_f32(m, vabsq_f32(v[k]));
    }
    float scale = vmaxvq_f32(m) / 127.0f;
    float inv = scale != 0.0f ? 1.0f / scale : 0.0f;
    out->scale = scale;
    int16x8_t h[4];
    for (int k = 0; k < 4; k++) {
        /* vcvtnq rounds to nearest even, matching nearbyintf in the reference. */
        int32x4_t a = vcvtnq_s32_f32(vmulq_n_f32(v[2 * k], inv));
        int32x4_t c = vcvtnq_s32_f32(vmulq_n_f32(v[2 * k + 1], inv));
        h[k] = vcombine_s16(vmovn_s32(a), vmovn_s32(c));
    }
    int8x16_t q0 = vcombine_s8(vmovn_s16(h[0]), vmovn_s16(h[1]));
    int8x16_t q1 = vcombine_s8(vmovn_s16(h[2]), vmovn_s16(h[3]));
    vst1q_s8(out->qs, q0);
    vst1q_s8(out->qs + 16, q1);
    if (want_sum) {
        int16x8_t s = vpadalq_s8(vpaddlq_s8(q0), q1);
        *sum_out = scale * (float)vaddlvq_s16(s);
    }
}

void q8_quantize_neon(const float *x, int n, int cols, q8_block_t *xq) {
    int total = n * (cols / Q4_BLOCK_WEIGHTS);
    for (int b = 0; b < total; b++) quantize_block_neon(x + (size_t)b * Q4_BLOCK_WEIGHTS, &xq[b], 0, NULL);
}

void q8_quantize_sums_neon(const float *x, int n, int cols, q8_block_t *xq, float *xsum) {
    int total = n * (cols / Q4_BLOCK_WEIGHTS);
    for (int b = 0; b < total; b++) quantize_block_neon(x + (size_t)b * Q4_BLOCK_WEIGHTS, &xq[b], 1, &xsum[b]);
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

static inline void q4_unpack(const q4_block_t *wb, int8x16_t *lo, int8x16_t *hi) {
    uint8x16_t raw = vld1q_u8(wb->qs);
    *lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(0x0F))), vdupq_n_s8(8));
    *hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), vdupq_n_s8(8));
}

#define QX_BLOCK_T q4_block_t
#define QX_UNPACK(wb, lo, hi) q4_unpack((wb), (lo), (hi))
#define QX_PREFIX q4q8_
#include "qxq8_common.h"

void q4q8_matmul_neon(const q4_block_t *w, int rows, int cols,
                      const q8_block_t *xq, int n, float *y, q4_pool_t *pool) {
    size_t nb = (size_t)(cols / Q4_BLOCK_WEIGHTS);
    rowmm_run_tiled(w, sizeof(q4_block_t) * nb, rows, cols, xq, sizeof(q8_block_t) * nb, n, y, pool,
                    q4q8_row_dot_neon, q4q8_tile_neon, TILE_TOKENS);
}
