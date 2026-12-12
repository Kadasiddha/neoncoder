#if !defined(QX_BLOCK_T) || !defined(QX_UNPACK) || !defined(QX_PREFIX)
#error "qxq8_common.h requires QX_BLOCK_T, QX_UNPACK(wb, lo, hi), and QX_PREFIX"
#endif

#include <arm_neon.h>
#include <stddef.h>

#include "q4q8.h"
#include "rowmm.h"

#define QX_CAT2(a, b) a##b
#define QX_CAT(a, b) QX_CAT2(a, b)
#define QX_FN(name) QX_CAT(QX_PREFIX, name)

#ifndef TILE_TOKENS
#define TILE_TOKENS 8
#endif

/*
 * Canonical per-output order, shared by row_dot_neon and tile_neon so batched and
 * single-token results are bitwise equal: blocks go in groups of 4, each group's exact
 * integer block sums form one int32x4, converted once and multiplied lane-wise by the
 * 4 (weight scale * activation scale) products; missing blocks in the last group
 * contribute 0.
 */

static inline float32x4_t QX_FN(wscales)(const QX_BLOCK_T *w, int k) {
    float s[4];
    for (int i = 0; i < 4; i++) s[i] = i < k ? (float)w[i].scale : 0.0f;
    return vld1q_f32(s);
}

static inline float32x4_t QX_FN(ascales)(const q8_block_t *a, int k) {
    float32x4_t v = vdupq_n_f32(0.0f);
    v = vld1q_lane_f32(&a[0].scale, v, 0);
    if (k > 1) v = vld1q_lane_f32(&a[1].scale, v, 1);
    if (k > 2) v = vld1q_lane_f32(&a[2].scale, v, 2);
    if (k > 3) v = vld1q_lane_f32(&a[3].scale, v, 3);
    return v;
}

static inline int32x4_t QX_FN(group_dot)(const int8x16_t *l, const int8x16_t *h, const q8_block_t *a, int k) {
    int32x4_t d[4];
    for (int i = 0; i < 4; i++)
        d[i] = i < k ? idot32(l[i], h[i], vld1q_s8(a[i].qs), vld1q_s8(a[i].qs + 16)) : vdupq_n_s32(0);
    return hsum4(d[0], d[1], d[2], d[3]);
}

static inline void QX_FN(unpack_group)(const QX_BLOCK_T *w, int k, int8x16_t *l, int8x16_t *h) {
    for (int i = 0; i < 4; i++) {
        if (i < k) QX_UNPACK(&w[i], &l[i], &h[i]);
        else l[i] = h[i] = vdupq_n_s8(0);
    }
}

/* Full group of 4 blocks against one token: same arithmetic as group_dot(k = 4), branch-free. */
static inline int32x4_t QX_FN(full_dot)(int8x16_t l0, int8x16_t h0, int8x16_t l1, int8x16_t h1,
                                        int8x16_t l2, int8x16_t h2, int8x16_t l3, int8x16_t h3,
                                        const q8_block_t *a) {
    return hsum4(idot32(l0, h0, vld1q_s8(a[0].qs), vld1q_s8(a[0].qs + 16)),
                 idot32(l1, h1, vld1q_s8(a[1].qs), vld1q_s8(a[1].qs + 16)),
                 idot32(l2, h2, vld1q_s8(a[2].qs), vld1q_s8(a[2].qs + 16)),
                 idot32(l3, h3, vld1q_s8(a[3].qs), vld1q_s8(a[3].qs + 16)));
}

static inline float32x4_t QX_FN(full_ascales)(const q8_block_t *a) {
    float32x4_t v = vld1q_dup_f32(&a[0].scale);
    v = vld1q_lane_f32(&a[1].scale, v, 1);
    v = vld1q_lane_f32(&a[2].scale, v, 2);
    return vld1q_lane_f32(&a[3].scale, v, 3);
}

static float QX_FN(row_dot_neon)(const void *wrow, const void *x, int nblocks) {
    const QX_BLOCK_T *row = wrow;
    const q8_block_t *xq = x;
    float32x4_t acc = vdupq_n_f32(0.0f);
    int b = 0;
    for (; b + 4 <= nblocks; b += 4) {
        int8x16_t l0, h0, l1, h1, l2, h2, l3, h3;
        QX_UNPACK(&row[b], &l0, &h0);
        QX_UNPACK(&row[b + 1], &l1, &h1);
        QX_UNPACK(&row[b + 2], &l2, &h2);
        QX_UNPACK(&row[b + 3], &l3, &h3);
        float32x4_t sc = vmulq_f32(QX_FN(wscales)(&row[b], 4), QX_FN(full_ascales)(&xq[b]));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(QX_FN(full_dot)(l0, h0, l1, h1, l2, h2, l3, h3, &xq[b])), sc);
    }
    if (b < nblocks) {
        int k = nblocks - b;
        int8x16_t l[4], h[4];
        QX_FN(unpack_group)(&row[b], k, l, h);
        float32x4_t sc = vmulq_f32(QX_FN(wscales)(&row[b], k), QX_FN(ascales)(&xq[b], k));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(QX_FN(group_dot)(l, h, &xq[b], k)), sc);
    }
    return vaddvq_f32(acc);
}

/* Partial last group, kept out of line so it doesn't cost the hot loop registers. */
__attribute__((noinline)) static void QX_FN(tail_group)(const QX_BLOCK_T *w, int k, const q8_block_t *const *a,
                                                        int b, float32x4_t *acc) {
    int8x16_t l[4], h[4];
    QX_FN(unpack_group)(w, k, l, h);
    float32x4_t ws = QX_FN(wscales)(w, k);
    for (int t = 0; t < TILE_TOKENS; t++) {
        float32x4_t sc = vmulq_f32(ws, QX_FN(ascales)(a[t] + b, k));
        acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(QX_FN(group_dot)(l, h, a[t] + b, k)), sc);
    }
}

/* 1 row x TILE_TOKENS tokens: each weight group is unpacked once and reused for every token. */
static void QX_FN(tile_neon)(const void *wrow, const void *x, size_t x_row_bytes, int nblocks, float *y,
                             size_t y_stride) {
    const QX_BLOCK_T *row = wrow;
    const q8_block_t *a[TILE_TOKENS];
    float32x4_t acc[TILE_TOKENS];
    for (int t = 0; t < TILE_TOKENS; t++) {
        a[t] = (const q8_block_t *)((const char *)x + (size_t)t * x_row_bytes);
        acc[t] = vdupq_n_f32(0.0f);
    }
    int b = 0;
    for (; b + 4 <= nblocks; b += 4) {
        int8x16_t l0, h0, l1, h1, l2, h2, l3, h3;
        QX_UNPACK(&row[b], &l0, &h0);
        QX_UNPACK(&row[b + 1], &l1, &h1);
        QX_UNPACK(&row[b + 2], &l2, &h2);
        QX_UNPACK(&row[b + 3], &l3, &h3);
        float32x4_t ws = QX_FN(wscales)(&row[b], 4);
        for (int t = 0; t < TILE_TOKENS; t++) {
            float32x4_t sc = vmulq_f32(ws, QX_FN(full_ascales)(a[t] + b));
            acc[t] = vfmaq_f32(
                acc[t], vcvtq_f32_s32(QX_FN(full_dot)(l0, h0, l1, h1, l2, h2, l3, h3, a[t] + b)), sc);
        }
    }
    if (b < nblocks) QX_FN(tail_group)(&row[b], nblocks - b, a, b, acc);
    for (int t = 0; t < TILE_TOKENS; t++) y[(size_t)t * y_stride] = vaddvq_f32(acc[t]);
}

#undef QX_FN
#undef QX_CAT
#undef QX_CAT2
#undef QX_PREFIX
#undef QX_UNPACK
#undef QX_BLOCK_T
