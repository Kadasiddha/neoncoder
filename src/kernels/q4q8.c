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

/*
 * Canonical per-output order, shared by row_dot_neon and tile_neon so batched and
 * single-token results are bitwise equal: blocks go in groups of 4, each group's exact
 * integer block sums form one int32x4, converted once and multiplied lane-wise by the
 * 4 (weight scale * activation scale) products; missing blocks in the last group
 * contribute 0.
 */
static inline void unpack(const q4_block_t *wb, int8x16_t *lo, int8x16_t *hi) {
    uint8x16_t raw = vld1q_u8(wb->qs);
    *lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(0x0F))), vdupq_n_s8(8));
    *hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), vdupq_n_s8(8));
}

#define TILE_TOKENS 8

static inline float32x4_t wscales(const q4_block_t *w, int k) {
    float s[4];
    for (int i = 0; i < 4; i++) s[i] = i < k ? (float)w[i].scale : 0.0f;
    return vld1q_f32(s);
}

static inline float32x4_t ascales(const q8_block_t *a, int k) {
    float32x4_t v = vdupq_n_f32(0.0f);
    v = vld1q_lane_f32(&a[0].scale, v, 0);
    if (k > 1) v = vld1q_lane_f32(&a[1].scale, v, 1);
    if (k > 2) v = vld1q_lane_f32(&a[2].scale, v, 2);
    if (k > 3) v = vld1q_lane_f32(&a[3].scale, v, 3);
    return v;
}

static inline int32x4_t group_dot(const int8x16_t *l, const int8x16_t *h, const q8_block_t *a, int k) {
    int32x4_t d[4];
    for (int i = 0; i < 4; i++)
        d[i] = i < k ? idot32(l[i], h[i], vld1q_s8(a[i].qs), vld1q_s8(a[i].qs + 16)) : vdupq_n_s32(0);
    return hsum4(d[0], d[1], d[2], d[3]);
}

static inline void unpack_group(const q4_block_t *w, int k, int8x16_t *l, int8x16_t *h) {
    for (int i = 0; i < 4; i++) {
        if (i < k) unpack(&w[i], &l[i], &h[i]);
        else l[i] = h[i] = vdupq_n_s8(0);
    }
}

/* Full group of 4 blocks against one token: same arithmetic as group_dot(k = 4), branch-free. */
static inline int32x4_t full_dot(int8x16_t l0, int8x16_t h0, int8x16_t l1, int8x16_t h1,
                                 int8x16_t l2, int8x16_t h2, int8x16_t l3, int8x16_t h3,
                                 const q8_block_t *a) {
    return hsum4(idot32(l0, h0, vld1q_s8(a[0].qs), vld1q_s8(a[0].qs + 16)),
                 idot32(l1, h1, vld1q_s8(a[1].qs), vld1q_s8(a[1].qs + 16)),
                 idot32(l2, h2, vld1q_s8(a[2].qs), vld1q_s8(a[2].qs + 16)),
                 idot32(l3, h3, vld1q_s8(a[3].qs), vld1q_s8(a[3].qs + 16)));
}

static inline float32x4_t full_ascales(const q8_block_t *a) {
    float32x4_t v = vld1q_dup_f32(&a[0].scale);
    v = vld1q_lane_f32(&a[1].scale, v, 1);
    v = vld1q_lane_f32(&a[2].scale, v, 2);
    return vld1q_lane_f32(&a[3].scale, v, 3);
}

static float row_dot_neon(const void *wrow, const void *x, int nblocks) {
    const q4_block_t *row = wrow;
    const q8_block_t *xq = x;
    float32x4_t acc = vdupq_n_f32(0.0f);
    int b = 0;
    for (; b + 4 <= nblocks; b += 4) {
        int8x16_t l0, h0, l1, h1, l2, h2, l3, h3;
        unpack(&row[b], &l0, &h0);
        unpack(&row[b + 1], &l1, &h1);
        unpack(&row[b + 2], &l2, &h2);
        unpack(&row[b + 3], &l3, &h3);
        float32x4_t sc = vmulq_f32(wscales(&row[b], 4), full_ascales(&xq[b]));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(full_dot(l0, h0, l1, h1, l2, h2, l3, h3, &xq[b])), sc);
    }
    if (b < nblocks) {
        int k = nblocks - b;
        int8x16_t l[4], h[4];
        unpack_group(&row[b], k, l, h);
        float32x4_t sc = vmulq_f32(wscales(&row[b], k), ascales(&xq[b], k));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(group_dot(l, h, &xq[b], k)), sc);
    }
    return vaddvq_f32(acc);
}

/* Partial last group, kept out of line so it doesn't cost the hot loop registers. */
__attribute__((noinline)) static void tail_group(const q4_block_t *w, int k, const q8_block_t *const *a,
                                                 int b, float32x4_t *acc) {
    int8x16_t l[4], h[4];
    unpack_group(w, k, l, h);
    float32x4_t ws = wscales(w, k);
    for (int t = 0; t < TILE_TOKENS; t++) {
        float32x4_t sc = vmulq_f32(ws, ascales(a[t] + b, k));
        acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(group_dot(l, h, a[t] + b, k)), sc);
    }
}

/* 1 row x TILE_TOKENS tokens: each weight group is unpacked once and reused for every token. */
static void tile_neon(const void *wrow, const void *x, size_t x_row_bytes, int nblocks, float *y,
                      size_t y_stride) {
    const q4_block_t *row = wrow;
    const q8_block_t *a[TILE_TOKENS];
    float32x4_t acc[TILE_TOKENS];
    for (int t = 0; t < TILE_TOKENS; t++) {
        a[t] = (const q8_block_t *)((const char *)x + (size_t)t * x_row_bytes);
        acc[t] = vdupq_n_f32(0.0f);
    }
    int b = 0;
    for (; b + 4 <= nblocks; b += 4) {
        int8x16_t l0, h0, l1, h1, l2, h2, l3, h3;
        unpack(&row[b], &l0, &h0);
        unpack(&row[b + 1], &l1, &h1);
        unpack(&row[b + 2], &l2, &h2);
        unpack(&row[b + 3], &l3, &h3);
        float32x4_t ws = wscales(&row[b], 4);
        for (int t = 0; t < TILE_TOKENS; t++) {
            float32x4_t sc = vmulq_f32(ws, full_ascales(a[t] + b));
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(full_dot(l0, h0, l1, h1, l2, h2, l3, h3, a[t] + b)), sc);
        }
    }
    if (b < nblocks) tail_group(&row[b], nblocks - b, a, b, acc);
    for (int t = 0; t < TILE_TOKENS; t++) y[(size_t)t * y_stride] = vaddvq_f32(acc[t]);
}

void q4q8_matmul_neon(const q4_block_t *w, int rows, int cols,
                      const q8_block_t *xq, int n, float *y, q4_pool_t *pool) {
    size_t nb = (size_t)(cols / Q4_BLOCK_WEIGHTS);
    rowmm_run_tiled(w, sizeof(q4_block_t) * nb, rows, cols, xq, sizeof(q8_block_t) * nb, n, y, pool,
                    row_dot_neon, tile_neon, TILE_TOKENS);
}
