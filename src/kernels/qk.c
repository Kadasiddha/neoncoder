#include <arm_neon.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "qk.h"
#include "rowmm.h"

#define ALWAYS_INLINE static inline __attribute__((always_inline))

/*
 * Scales and mins of the 8 sub-blocks as two little-endian 64-bit words
 * (byte j = sub-block j). Treats scales[12] as three 32-bit words A, B, C:
 * sc_0..3 = A & 63, sc_4..7 = (C & 15) | (top 2 bits of A) << 4;
 * m_0..3  = B & 63, m_4..7  = (C >> 4) | (top 2 bits of B) << 4.
 * Shifting a whole word right by 2 or 4 pulls bits of the next byte into the
 * top of each byte; the masks drop them.
 */
ALWAYS_INLINE void scales_words(const uint8_t s[12], uint64_t *sc, uint64_t *m) {
    uint32_t a, b, c;
    memcpy(&a, s, 4);
    memcpy(&b, s + 4, 4);
    memcpy(&c, s + 8, 4);
    uint32_t sc_lo = a & 0x3F3F3F3Fu, sc_hi = (c & 0x0F0F0F0Fu) | ((a >> 2) & 0x30303030u);
    uint32_t m_lo = b & 0x3F3F3F3Fu, m_hi = ((c >> 4) & 0x0F0F0F0Fu) | ((b >> 2) & 0x30303030u);
    *sc = sc_lo | (uint64_t)sc_hi << 32;
    *m = m_lo | (uint64_t)m_hi << 32;
}

void qk_unpack_scales(const uint8_t scales[12], uint8_t sc[8], uint8_t m[8]) {
    for (int j = 0; j < 8; j++) {
        if (j < 4) {
            sc[j] = scales[j] & 63;
            m[j] = scales[j + 4] & 63;
        } else {
            sc[j] = (uint8_t)((scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4));
            m[j] = (uint8_t)((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
        }
    }
}

/* ---- scalar reference --------------------------------------------------- */

/* Quantized values 0..15 (Q4_K) or 0..31 (Q5_K) of one super-block in natural order. */
static void unpack_q4k(const void *blk, uint8_t q[QK_WEIGHTS]) {
    const q4k_block_t *b = blk;
    for (int g = 0; g < 4; g++)
        for (int l = 0; l < 32; l++) {
            q[64 * g + l] = b->qs[32 * g + l] & 0x0F;
            q[64 * g + 32 + l] = b->qs[32 * g + l] >> 4;
        }
}

static void unpack_q5k(const void *blk, uint8_t q[QK_WEIGHTS]) {
    const q5k_block_t *b = blk;
    for (int g = 0; g < 4; g++)
        for (int l = 0; l < 32; l++) {
            q[64 * g + l] = (uint8_t)((b->qs[32 * g + l] & 0x0F) | (((b->qh[l] >> (2 * g)) & 1) << 4));
            q[64 * g + 32 + l] = (uint8_t)((b->qs[32 * g + l] >> 4) | (((b->qh[l] >> (2 * g + 1)) & 1) << 4));
        }
}

/* Both block types start with d, dmin, scales[12]. */
typedef struct {
    __fp16 d, dmin;
    uint8_t scales[12];
} k_head_t;

typedef void (*unpack_fn)(const void *blk, uint8_t q[QK_WEIGHTS]);

static void dequant(const void *row, size_t blk_bytes, unpack_fn unpack, int cols, float *out) {
    uint8_t q[QK_WEIGHTS], sc[8], m[8];
    for (int b = 0; b < cols / QK_WEIGHTS; b++) {
        const void *blk = (const char *)row + (size_t)b * blk_bytes;
        const k_head_t *h = blk;
        float d = (float)h->d, dmin = (float)h->dmin;
        qk_unpack_scales(h->scales, sc, m);
        unpack(blk, q);
        for (int j = 0; j < 8; j++) {
            float ds = d * (float)sc[j], dm = dmin * (float)m[j];
            for (int i = 0; i < 32; i++) {
                /* Separate statements: no contraction into an FMA, to match gguf-py bit for bit. */
                float p = ds * (float)q[32 * j + i];
                out[(size_t)b * QK_WEIGHTS + 32 * j + i] = p - dm;
            }
        }
    }
}

void q4k_dequant_row(const q4k_block_t *row, int cols, float *out) {
    dequant(row, sizeof(q4k_block_t), unpack_q4k, cols, out);
}

void q5k_dequant_row(const q5k_block_t *row, int cols, float *out) {
    dequant(row, sizeof(q5k_block_t), unpack_q5k, cols, out);
}

static void matmul_f_scalar(const void *w, size_t blk_bytes, unpack_fn unpack, int rows, int cols,
                            const float *x, int n, float *y) {
    int nb = cols / QK_WEIGHTS;
    float buf[QK_WEIGHTS];
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++) {
            float sum = 0.0f;
            for (int b = 0; b < nb; b++) {
                dequant((const char *)w + ((size_t)r * nb + b) * blk_bytes, blk_bytes, unpack, QK_WEIGHTS, buf);
                for (int i = 0; i < QK_WEIGHTS; i++) sum += buf[i] * x[(size_t)t * cols + b * QK_WEIGHTS + i];
            }
            y[(size_t)t * rows + r] = sum;
        }
}

void q4kf_matmul_scalar(const q4k_block_t *w, int rows, int cols, const float *x, int n, float *y) {
    matmul_f_scalar(w, sizeof(q4k_block_t), unpack_q4k, rows, cols, x, n, y);
}

void q5kf_matmul_scalar(const q5k_block_t *w, int rows, int cols, const float *x, int n, float *y) {
    matmul_f_scalar(w, sizeof(q5k_block_t), unpack_q5k, rows, cols, x, n, y);
}

/* Per sub-block j: a.scale * (d * sc_j * sum(q * a) - dmin * m_j * sum(a)), integer sums exact. */
static void matmul_8_scalar(const void *w, size_t blk_bytes, unpack_fn unpack, int rows, int cols,
                            const q8_block_t *xq, int n, float *y) {
    int nb = cols / QK_WEIGHTS, n32 = cols / 32;
    uint8_t q[QK_WEIGHTS], sc[8], m[8];
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++) {
            float sum = 0.0f;
            for (int b = 0; b < nb; b++) {
                const void *blk = (const char *)w + ((size_t)r * nb + b) * blk_bytes;
                const k_head_t *h = blk;
                qk_unpack_scales(h->scales, sc, m);
                unpack(blk, q);
                for (int j = 0; j < 8; j++) {
                    const q8_block_t *a = &xq[(size_t)t * n32 + b * 8 + j];
                    int32_t sqa = 0, sa = 0;
                    for (int i = 0; i < 32; i++) {
                        sqa += q[32 * j + i] * a->qs[i];
                        sa += a->qs[i];
                    }
                    sum += a->scale * ((float)h->d * (float)(sc[j] * sqa) - (float)h->dmin * (float)(m[j] * sa));
                }
            }
            y[(size_t)t * rows + r] = sum;
        }
}

void q4k8_matmul_scalar(const q4k_block_t *w, int rows, int cols, const q8_block_t *xq, int n, float *y) {
    matmul_8_scalar(w, sizeof(q4k_block_t), unpack_q4k, rows, cols, xq, n, y);
}

void q5k8_matmul_scalar(const q5k_block_t *w, int rows, int cols, const q8_block_t *xq, int n, float *y) {
    matmul_8_scalar(w, sizeof(q5k_block_t), unpack_q5k, rows, cols, xq, n, y);
}

/* ---- NEON --------------------------------------------------------------- */

/*
 * Unpacks one super-block into 16 vectors of 16 values: q[2j], q[2j + 1] are
 * sub-block j's weights 0-15 and 16-31. Values are 0..31, so they serve as
 * int8 for SDOT.
 */
ALWAYS_INLINE void unpack_neon(const unsigned char *blk, int five, int8x16_t q[16]) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F), b4 = vdupq_n_u8(0x10);
    const uint8_t *qs = five ? ((const q5k_block_t *)blk)->qs : ((const q4k_block_t *)blk)->qs;
    uint8x16_t h0 = vdupq_n_u8(0), h1 = vdupq_n_u8(0);
    if (five) {
        h0 = vld1q_u8(((const q5k_block_t *)blk)->qh);
        h1 = vld1q_u8(((const q5k_block_t *)blk)->qh + 16);
    }
    for (int g = 0; g < 4; g++) {
        uint8x16_t v0 = vld1q_u8(qs + 32 * g), v1 = vld1q_u8(qs + 32 * g + 16);
        uint8x16_t lo0 = vandq_u8(v0, m4), lo1 = vandq_u8(v1, m4);
        uint8x16_t hi0 = vshrq_n_u8(v0, 4), hi1 = vshrq_n_u8(v1, 4);
        if (five) {
            /* Bit 0 of the remaining qh bits goes to the low-nibble weight, bit 1 to the high one. */
            lo0 = vorrq_u8(lo0, vandq_u8(vshlq_n_u8(h0, 4), b4));
            lo1 = vorrq_u8(lo1, vandq_u8(vshlq_n_u8(h1, 4), b4));
            hi0 = vorrq_u8(hi0, vandq_u8(vshlq_n_u8(h0, 3), b4));
            hi1 = vorrq_u8(hi1, vandq_u8(vshlq_n_u8(h1, 3), b4));
            h0 = vshrq_n_u8(h0, 2);
            h1 = vshrq_n_u8(h1, 2);
        }
        q[4 * g] = vreinterpretq_s8_u8(lo0);
        q[4 * g + 1] = vreinterpretq_s8_u8(lo1);
        q[4 * g + 2] = vreinterpretq_s8_u8(hi0);
        q[4 * g + 3] = vreinterpretq_s8_u8(hi1);
    }
}

/* Per-super-block constants: scales as int32 lanes, mins as float lanes (sub-blocks 0-3, 4-7). */
typedef struct {
    int32x4_t sc0, sc1;
    float32x4_t mn0, mn1;
    float d, dmin;
} sb_consts_t;

ALWAYS_INLINE sb_consts_t consts_neon(const unsigned char *blk) {
    const k_head_t *h = (const k_head_t *)blk;
    uint64_t sw, mw;
    scales_words(h->scales, &sw, &mw);
    uint16x8_t s = vmovl_u8(vcreate_u8(sw)), m = vmovl_u8(vcreate_u8(mw));
    sb_consts_t c;
    c.sc0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s)));
    c.sc1 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(s)));
    c.mn0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(m)));
    c.mn1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(m)));
    c.d = (float)h->d;
    c.dmin = (float)h->dmin;
    return c;
}

/* fp32 activations ------------------------------------------------------- */

ALWAYS_INLINE float32x4_t dot32f(int8x16_t q0, int8x16_t q1, const float *x) {
    int16x8_t a = vmovl_s8(vget_low_s8(q0)), b = vmovl_s8(vget_high_s8(q0));
    int16x8_t c = vmovl_s8(vget_low_s8(q1)), e = vmovl_s8(vget_high_s8(q1));
    float32x4_t p = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a))), vld1q_f32(x));
    p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a))), vld1q_f32(x + 4));
    p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b))), vld1q_f32(x + 8));
    p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b))), vld1q_f32(x + 12));
    p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_low_s16(c))), vld1q_f32(x + 16));
    p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(c))), vld1q_f32(x + 20));
    p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_low_s16(e))), vld1q_f32(x + 24));
    return vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(e))), vld1q_f32(x + 28));
}

ALWAYS_INLINE float32x4_t sum32f(const float *x) {
    float32x4_t s0 = vaddq_f32(vld1q_f32(x), vld1q_f32(x + 4));
    float32x4_t s1 = vaddq_f32(vld1q_f32(x + 8), vld1q_f32(x + 12));
    float32x4_t s2 = vaddq_f32(vld1q_f32(x + 16), vld1q_f32(x + 20));
    float32x4_t s3 = vaddq_f32(vld1q_f32(x + 24), vld1q_f32(x + 28));
    return vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
}

/* sum_j d * sc_j * sum(q * x) - dmin * m_j * sum(x), per sub-block. */
ALWAYS_INLINE float row_dot_f(const void *wrow, const float *x, int nblocks32, int five) {
    size_t bytes = five ? sizeof(q5k_block_t) : sizeof(q4k_block_t);
    int nb = nblocks32 / 8;
    float32x4_t acc = vdupq_n_f32(0.0f);
    uint8_t sc[8], m[8];
    for (int b = 0; b < nb; b++) {
        const unsigned char *blk = (const unsigned char *)wrow + (size_t)b * bytes;
        const k_head_t *h = (const k_head_t *)blk;
        int8x16_t q[16];
        unpack_neon(blk, five, q);
        uint64_t sw, mw;
        scales_words(h->scales, &sw, &mw);
        memcpy(sc, &sw, 8);
        memcpy(m, &mw, 8);
        float d = (float)h->d, dmin = (float)h->dmin;
        const float *xb = x + (size_t)b * QK_WEIGHTS;
        for (int j = 0; j < 8; j++) {
            acc = vfmaq_n_f32(acc, dot32f(q[2 * j], q[2 * j + 1], xb + 32 * j), d * (float)sc[j]);
            acc = vfmsq_f32(acc, sum32f(xb + 32 * j), vdupq_n_f32(dmin * (float)m[j]));
        }
    }
    return vaddvq_f32(acc);
}

static float row_dot_q4kf(const void *wrow, const void *x, int nblocks32) {
    return row_dot_f(wrow, x, nblocks32, 0);
}

static float row_dot_q5kf(const void *wrow, const void *x, int nblocks32) {
    return row_dot_f(wrow, x, nblocks32, 1);
}

void q4kf_matmul_neon(const q4k_block_t *w, int rows, int cols, const float *x, int n, float *y,
                      q4_pool_t *pool) {
    rowmm_run(w, sizeof(q4k_block_t) * (size_t)(cols / QK_WEIGHTS), rows, cols, x,
              sizeof(float) * (size_t)cols, n, y, pool, row_dot_q4kf);
}

void q5kf_matmul_neon(const q5k_block_t *w, int rows, int cols, const float *x, int n, float *y,
                      q4_pool_t *pool) {
    rowmm_run(w, sizeof(q5k_block_t) * (size_t)(cols / QK_WEIGHTS), rows, cols, x,
              sizeof(float) * (size_t)cols, n, y, pool, row_dot_q5kf);
}

/* int8 activations -------------------------------------------------------- */

/*
 * Activations regrouped per super-block: the 8 q8 block scales and their
 * scale * sum(qs) side by side, so the min term is two vector multiplies.
 */
typedef struct {
    float scale[8];
    float sum[8];
    int8_t qs[QK_WEIGHTS];
} qk_act_t;

static qk_act_t *prepare(const q8_block_t *xq, int n, int cols) {
    int nsb = cols / QK_WEIGHTS;
    qk_act_t *a = malloc(sizeof(qk_act_t) * (size_t)n * (size_t)(nsb ? nsb : 1));
    if (!a) return NULL;
    for (size_t i = 0; i < (size_t)n * nsb; i++)
        for (int j = 0; j < 8; j++) {
            const q8_block_t *blk = &xq[i * 8 + j];
            int8x16_t v0 = vld1q_s8(blk->qs), v1 = vld1q_s8(blk->qs + 16);
            int s = vaddlvq_s8(v0) + vaddlvq_s8(v1);
            a[i].scale[j] = blk->scale;
            a[i].sum[j] = blk->scale * (float)s;
            vst1q_s8(a[i].qs + 32 * j, v0);
            vst1q_s8(a[i].qs + 32 * j + 16, v1);
        }
    return a;
}

/* One super-block against one token's activations, added to acc. Shared by the row and tile kernels. */
ALWAYS_INLINE float32x4_t sb_dot8(const int8x16_t q[16], const sb_consts_t *c, const qk_act_t *a,
                                  float32x4_t acc) {
    int32x4_t s[8];
    for (int j = 0; j < 8; j++)
        s[j] = idot32(q[2 * j], q[2 * j + 1], vld1q_s8(a->qs + 32 * j), vld1q_s8(a->qs + 32 * j + 16));
    /* Lane j: sc_j * sum(q * a) for sub-blocks 0-3 and 4-7; exact in int32 and in fp32 (< 2^23). */
    int32x4_t t0 = vmulq_s32(hsum4(s[0], s[1], s[2], s[3]), c->sc0);
    int32x4_t t1 = vmulq_s32(hsum4(s[4], s[5], s[6], s[7]), c->sc1);
    float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(t0), vld1q_f32(a->scale));
    float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(t1), vld1q_f32(a->scale + 4));
    float32x4_t g0 = vmulq_f32(c->mn0, vld1q_f32(a->sum));
    float32x4_t g1 = vmulq_f32(c->mn1, vld1q_f32(a->sum + 4));
    float32x4_t dm = vdupq_n_f32(c->dmin);
    acc = vfmaq_n_f32(acc, f0, c->d);
    acc = vfmaq_n_f32(acc, f1, c->d);
    acc = vfmsq_f32(acc, g0, dm);
    return vfmsq_f32(acc, g1, dm);
}

ALWAYS_INLINE float row_dot_8(const void *wrow, const void *x, int nblocks32, int five) {
    size_t bytes = five ? sizeof(q5k_block_t) : sizeof(q4k_block_t);
    const qk_act_t *a = x;
    int nb = nblocks32 / 8;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        const unsigned char *blk = (const unsigned char *)wrow + (size_t)b * bytes;
        int8x16_t q[16];
        unpack_neon(blk, five, q);
        sb_consts_t c = consts_neon(blk);
        acc = sb_dot8(q, &c, &a[b], acc);
    }
    return vaddvq_f32(acc);
}

/* 1 row x T tokens: each super-block is unpacked once; per-output order matches row_dot_8. */
ALWAYS_INLINE void tile_8(const void *wrow, const void *x, size_t x_row_bytes, int nblocks32, float *y,
                          size_t y_stride, int five, int T) {
    size_t bytes = five ? sizeof(q5k_block_t) : sizeof(q4k_block_t);
    const qk_act_t *a[8];
    float32x4_t acc[8];
    for (int t = 0; t < T; t++) {
        a[t] = (const qk_act_t *)((const char *)x + (size_t)t * x_row_bytes);
        acc[t] = vdupq_n_f32(0.0f);
    }
    int nb = nblocks32 / 8;
    for (int b = 0; b < nb; b++) {
        const unsigned char *blk = (const unsigned char *)wrow + (size_t)b * bytes;
        int8x16_t q[16];
        unpack_neon(blk, five, q);
        sb_consts_t c = consts_neon(blk);
        for (int t = 0; t < T; t++) acc[t] = sb_dot8(q, &c, &a[t][b], acc[t]);
    }
    for (int t = 0; t < T; t++) y[(size_t)t * y_stride] = vaddvq_f32(acc[t]);
}

static float row_dot_q4k8(const void *wrow, const void *x, int nblocks32) {
    return row_dot_8(wrow, x, nblocks32, 0);
}

static float row_dot_q5k8(const void *wrow, const void *x, int nblocks32) {
    return row_dot_8(wrow, x, nblocks32, 1);
}

static void tile8_q4k8(const void *wrow, const void *x, size_t xb, int nblocks32, float *y, size_t ys) {
    tile_8(wrow, x, xb, nblocks32, y, ys, 0, 8);
}

static void tile4_q4k8(const void *wrow, const void *x, size_t xb, int nblocks32, float *y, size_t ys) {
    tile_8(wrow, x, xb, nblocks32, y, ys, 0, 4);
}

static void tile8_q5k8(const void *wrow, const void *x, size_t xb, int nblocks32, float *y, size_t ys) {
    tile_8(wrow, x, xb, nblocks32, y, ys, 1, 8);
}

static void tile4_q5k8(const void *wrow, const void *x, size_t xb, int nblocks32, float *y, size_t ys) {
    tile_8(wrow, x, xb, nblocks32, y, ys, 1, 4);
}

/*
 * Whole groups of 8 tokens use the 8-token tile, the rest the 4-token tile and
 * then single rows (two pool dispatches when n is not a multiple of 8). All
 * three compute each output identically, so results do not depend on n.
 * Returns 0 if the activation copy could not be allocated.
 */
static int run8(const void *w, size_t w_row_bytes, int rows, int cols, const q8_block_t *xq, int n, float *y,
                q4_pool_t *pool, row_dot_fn dot, tile_fn tile8, tile_fn tile4) {
    qk_act_t *a = prepare(xq, n, cols);
    if (!a) return 0;
    size_t a_row_bytes = sizeof(qk_act_t) * (size_t)(cols / QK_WEIGHTS);
    int n8 = n / 8 * 8;
    if (n8) rowmm_run_tiled(w, w_row_bytes, rows, cols, a, a_row_bytes, n8, y, pool, dot, tile8, 8);
    if (n > n8)
        rowmm_run_tiled(w, w_row_bytes, rows, cols, (const char *)a + (size_t)n8 * a_row_bytes, a_row_bytes,
                        n - n8, y + (size_t)n8 * rows, pool, dot, tile4, 4);
    free(a);
    return 1;
}

void q4k8_matmul_neon(const q4k_block_t *w, int rows, int cols, const q8_block_t *xq, int n,
                      float *y, q4_pool_t *pool) {
    if (!run8(w, sizeof(q4k_block_t) * (size_t)(cols / QK_WEIGHTS), rows, cols, xq, n, y, pool, row_dot_q4k8,
              tile8_q4k8, tile4_q4k8))
        q4k8_matmul_scalar(w, rows, cols, xq, n, y);
}

void q5k8_matmul_neon(const q5k_block_t *w, int rows, int cols, const q8_block_t *xq, int n,
                      float *y, q4_pool_t *pool) {
    if (!run8(w, sizeof(q5k_block_t) * (size_t)(cols / QK_WEIGHTS), rows, cols, xq, n, y, pool, row_dot_q5k8,
              tile8_q5k8, tile4_q5k8))
        q5k8_matmul_scalar(w, rows, cols, xq, n, y);
}

/* ---- Q2_K and Q3_K ------------------------------------------------------ */

static void unpack_q2k(const q2k_block_t *b, uint8_t q[QK_WEIGHTS]) {
    for (int half = 0; half < 2; half++) {
        const uint8_t *qs = b->qs + 32 * half;
        for (int qr = 0; qr < 4; qr++) {
            int sh = 2 * qr;
            for (int l = 0; l < 32; l++) q[128 * half + 32 * qr + l] = (qs[l] >> sh) & 3;
        }
    }
}

void q2k_dequant_row(const q2k_block_t *row, int cols, float *out) {
    uint8_t q[QK_WEIGHTS];
    for (int b = 0; b < cols / QK_WEIGHTS; b++) {
        const q2k_block_t *blk = &row[b];
        float d = (float)blk->d, dmin = (float)blk->dmin;
        unpack_q2k(blk, q);
        for (int j = 0; j < 16; j++) {
            float ds = d * (float)(blk->scales[j] & 0x0F);
            float dm = dmin * (float)(blk->scales[j] >> 4);
            for (int i = 0; i < 16; i++) {
                float p = ds * (float)q[16 * j + i];
                out[(size_t)b * QK_WEIGHTS + 16 * j + i] = p - dm;
            }
        }
    }
}

void q2kf_matmul_scalar(const q2k_block_t *w, int rows, int cols, const float *x, int n, float *y) {
    int nb = cols / QK_WEIGHTS;
    float buf[QK_WEIGHTS];
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++) {
            float sum = 0.0f;
            for (int b = 0; b < nb; b++) {
                q2k_dequant_row(&w[(size_t)r * nb + b], QK_WEIGHTS, buf);
                for (int i = 0; i < QK_WEIGHTS; i++) sum += buf[i] * x[(size_t)t * cols + b * QK_WEIGHTS + i];
            }
            y[(size_t)t * rows + r] = sum;
        }
}

void q2k8_matmul_scalar(const q2k_block_t *w, int rows, int cols, const q8_block_t *xq, int n, float *y) {
    int nb = cols / QK_WEIGHTS, n32 = cols / 32;
    uint8_t q[QK_WEIGHTS];
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++) {
            float sum = 0.0f;
            for (int b = 0; b < nb; b++) {
                const q2k_block_t *blk = &w[(size_t)r * nb + b];
                float d = (float)blk->d, dmin = (float)blk->dmin;
                unpack_q2k(blk, q);
                for (int j = 0; j < 16; j++) {
                    const q8_block_t *a = &xq[(size_t)t * n32 + b * 8 + (j >> 1)];
                    int off = (j & 1) * 16;
                    int32_t sqa = 0, sa = 0;
                    for (int i = 0; i < 16; i++) {
                        sqa += q[16 * j + i] * a->qs[off + i];
                        sa += a->qs[off + i];
                    }
                    uint8_t sc = blk->scales[j] & 0x0F, m = blk->scales[j] >> 4;
                    sum += a->scale * (d * (float)(sc * sqa) - dmin * (float)(m * sa));
                }
            }
            y[(size_t)t * rows + r] = sum;
        }
}

static void unpack_q3k_scales(const uint8_t scales[12], int8_t sc[16]) {
    uint32_t u0, u1, u2;
    memcpy(&u0, scales, 4);
    memcpy(&u1, scales + 4, 4);
    memcpy(&u2, scales + 8, 4);
    uint32_t aux[4];
    aux[0] = (u0 & 0x0F0F0F0Fu) | ((u2 & 0x03030303u) << 4);
    aux[1] = (u1 & 0x0F0F0F0Fu) | (((u2 >> 2) & 0x03030303u) << 4);
    aux[2] = ((u0 >> 4) & 0x0F0F0F0Fu) | (((u2 >> 4) & 0x03030303u) << 4);
    aux[3] = ((u1 >> 4) & 0x0F0F0F0Fu) | (((u2 >> 6) & 0x03030303u) << 4);
    uint8_t tmp[16];
    memcpy(tmp, aux, 16);
    for (int j = 0; j < 16; j++) sc[j] = (int8_t)((int)tmp[j] - 32);
}

static void unpack_q3k(const q3k_block_t *b, int8_t q[QK_WEIGHTS]) {
    for (int half = 0; half < 2; half++) {
        const uint8_t *qs = b->qs + 32 * half;
        for (int qr = 0; qr < 4; qr++) {
            int sh = 2 * qr;
            uint8_t hbit = (uint8_t)(1u << (4 * half + qr));
            for (int l = 0; l < 32; l++) {
                int q2 = (qs[l] >> sh) & 3;
                int sub = (b->hmask[l] & hbit) ? 0 : 4;
                q[128 * half + 32 * qr + l] = (int8_t)(q2 - sub);
            }
        }
    }
}

void q3k_dequant_row(const q3k_block_t *row, int cols, float *out) {
    int8_t q[QK_WEIGHTS], sc[16];
    for (int b = 0; b < cols / QK_WEIGHTS; b++) {
        const q3k_block_t *blk = &row[b];
        float d = (float)blk->d;
        unpack_q3k_scales(blk->scales, sc);
        unpack_q3k(blk, q);
        for (int j = 0; j < 16; j++) {
            float ds = d * (float)sc[j];
            for (int i = 0; i < 16; i++) out[(size_t)b * QK_WEIGHTS + 16 * j + i] = ds * (float)q[16 * j + i];
        }
    }
}

void q3kf_matmul_scalar(const q3k_block_t *w, int rows, int cols, const float *x, int n, float *y) {
    int nb = cols / QK_WEIGHTS;
    float buf[QK_WEIGHTS];
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++) {
            float sum = 0.0f;
            for (int b = 0; b < nb; b++) {
                q3k_dequant_row(&w[(size_t)r * nb + b], QK_WEIGHTS, buf);
                for (int i = 0; i < QK_WEIGHTS; i++) sum += buf[i] * x[(size_t)t * cols + b * QK_WEIGHTS + i];
            }
            y[(size_t)t * rows + r] = sum;
        }
}

void q3k8_matmul_scalar(const q3k_block_t *w, int rows, int cols, const q8_block_t *xq, int n, float *y) {
    int nb = cols / QK_WEIGHTS, n32 = cols / 32;
    int8_t q[QK_WEIGHTS], sc[16];
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++) {
            float sum = 0.0f;
            for (int b = 0; b < nb; b++) {
                const q3k_block_t *blk = &w[(size_t)r * nb + b];
                float d = (float)blk->d;
                unpack_q3k_scales(blk->scales, sc);
                unpack_q3k(blk, q);
                for (int j = 0; j < 16; j++) {
                    const q8_block_t *a = &xq[(size_t)t * n32 + b * 8 + (j >> 1)];
                    int off = (j & 1) * 16;
                    int32_t sqa = 0;
                    for (int i = 0; i < 16; i++) sqa += q[16 * j + i] * a->qs[off + i];
                    sum += a->scale * d * (float)((int32_t)sc[j] * sqa);
                }
            }
            y[(size_t)t * rows + r] = sum;
        }
}

/* NEON Q2_K / Q3_K */

ALWAYS_INLINE void unpack_q2k_neon(const q2k_block_t *b, int8x16_t q[16]) {
    const uint8x16_t m2 = vdupq_n_u8(3);
    for (int half = 0; half < 2; half++) {
        uint8x16_t v0 = vld1q_u8(b->qs + 32 * half);
        uint8x16_t v1 = vld1q_u8(b->qs + 32 * half + 16);
        for (int qr = 0; qr < 4; qr++) {
            q[8 * half + 2 * qr] = vreinterpretq_s8_u8(vandq_u8(v0, m2));
            q[8 * half + 2 * qr + 1] = vreinterpretq_s8_u8(vandq_u8(v1, m2));
            v0 = vshrq_n_u8(v0, 2);
            v1 = vshrq_n_u8(v1, 2);
        }
    }
}

ALWAYS_INLINE void unpack_q3k_neon(const q3k_block_t *b, int8x16_t q[16]) {
    const uint8x16_t m2 = vdupq_n_u8(3), one = vdupq_n_u8(1);
    const int8x16_t four = vdupq_n_s8(4);
    uint8x16_t h0 = vld1q_u8(b->hmask);
    uint8x16_t h1 = vld1q_u8(b->hmask + 16);
    for (int half = 0; half < 2; half++) {
        uint8x16_t v0 = vld1q_u8(b->qs + 32 * half);
        uint8x16_t v1 = vld1q_u8(b->qs + 32 * half + 16);
        for (int qr = 0; qr < 4; qr++) {
            int8x16_t q0 = vreinterpretq_s8_u8(vandq_u8(v0, m2));
            int8x16_t q1 = vreinterpretq_s8_u8(vandq_u8(v1, m2));
            /* Clear bit -> subtract 4; set bit -> subtract 0. */
            int8x16_t s0 = vsubq_s8(four, vreinterpretq_s8_u8(vshlq_n_u8(vandq_u8(h0, one), 2)));
            int8x16_t s1 = vsubq_s8(four, vreinterpretq_s8_u8(vshlq_n_u8(vandq_u8(h1, one), 2)));
            q[8 * half + 2 * qr] = vsubq_s8(q0, s0);
            q[8 * half + 2 * qr + 1] = vsubq_s8(q1, s1);
            v0 = vshrq_n_u8(v0, 2);
            v1 = vshrq_n_u8(v1, 2);
            h0 = vshrq_n_u8(h0, 1);
            h1 = vshrq_n_u8(h1, 1);
        }
    }
}

ALWAYS_INLINE float32x4_t dot16f(int8x16_t q, const float *x) {
    int16x8_t a = vmovl_s8(vget_low_s8(q)), b = vmovl_s8(vget_high_s8(q));
    float32x4_t p = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a))), vld1q_f32(x));
    p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a))), vld1q_f32(x + 4));
    p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b))), vld1q_f32(x + 8));
    return vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b))), vld1q_f32(x + 12));
}

ALWAYS_INLINE float32x4_t sum16f(const float *x) {
    float32x4_t s0 = vaddq_f32(vld1q_f32(x), vld1q_f32(x + 4));
    float32x4_t s1 = vaddq_f32(vld1q_f32(x + 8), vld1q_f32(x + 12));
    return vaddq_f32(s0, s1);
}

static float row_dot_q2kf(const void *wrow, const void *x, int nblocks32) {
    const q2k_block_t *w = wrow;
    const float *xf = x;
    int nb = nblocks32 / 8;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        int8x16_t q[16];
        unpack_q2k_neon(&w[b], q);
        float d = (float)w[b].d, dmin = (float)w[b].dmin;
        const float *xb = xf + (size_t)b * QK_WEIGHTS;
        for (int j = 0; j < 16; j++) {
            acc = vfmaq_n_f32(acc, dot16f(q[j], xb + 16 * j), d * (float)(w[b].scales[j] & 0x0F));
            acc = vfmsq_f32(acc, sum16f(xb + 16 * j), vdupq_n_f32(dmin * (float)(w[b].scales[j] >> 4)));
        }
    }
    return vaddvq_f32(acc);
}

static float row_dot_q3kf(const void *wrow, const void *x, int nblocks32) {
    const q3k_block_t *w = wrow;
    const float *xf = x;
    int nb = nblocks32 / 8;
    float32x4_t acc = vdupq_n_f32(0.0f);
    int8_t sc[16];
    for (int b = 0; b < nb; b++) {
        int8x16_t q[16];
        unpack_q3k_neon(&w[b], q);
        unpack_q3k_scales(w[b].scales, sc);
        float d = (float)w[b].d;
        const float *xb = xf + (size_t)b * QK_WEIGHTS;
        for (int j = 0; j < 16; j++)
            acc = vfmaq_n_f32(acc, dot16f(q[j], xb + 16 * j), d * (float)sc[j]);
    }
    return vaddvq_f32(acc);
}

void q2kf_matmul_neon(const q2k_block_t *w, int rows, int cols, const float *x, int n, float *y,
                      q4_pool_t *pool) {
    rowmm_run(w, sizeof(q2k_block_t) * (size_t)(cols / QK_WEIGHTS), rows, cols, x,
              sizeof(float) * (size_t)cols, n, y, pool, row_dot_q2kf);
}

void q3kf_matmul_neon(const q3k_block_t *w, int rows, int cols, const float *x, int n, float *y,
                      q4_pool_t *pool) {
    rowmm_run(w, sizeof(q3k_block_t) * (size_t)(cols / QK_WEIGHTS), rows, cols, x,
              sizeof(float) * (size_t)cols, n, y, pool, row_dot_q3kf);
}

static float row_dot_q2k8(const void *wrow, const void *x, int nblocks32) {
    const q2k_block_t *w = wrow;
    const q8_block_t *xq = x;
    int nb = nblocks32 / 8;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        int8x16_t q[16];
        unpack_q2k_neon(&w[b], q);
        float d = (float)w[b].d, dmin = (float)w[b].dmin;
        for (int j = 0; j < 16; j++) {
            const q8_block_t *a = &xq[b * 8 + (j >> 1)];
            int8x16_t av = vld1q_s8(a->qs + (j & 1) * 16);
            int32_t sqa = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q[j], av));
            int32_t sa = vaddlvq_s8(av);
            uint8_t sc = w[b].scales[j] & 0x0F, m = w[b].scales[j] >> 4;
            acc += a->scale * (d * (float)(sc * sqa) - dmin * (float)(m * sa));
        }
    }
    return acc;
}

static float row_dot_q3k8(const void *wrow, const void *x, int nblocks32) {
    const q3k_block_t *w = wrow;
    const q8_block_t *xq = x;
    int nb = nblocks32 / 8;
    float acc = 0.0f;
    int8_t sc[16];
    for (int b = 0; b < nb; b++) {
        int8x16_t q[16];
        unpack_q3k_neon(&w[b], q);
        unpack_q3k_scales(w[b].scales, sc);
        float d = (float)w[b].d;
        for (int j = 0; j < 16; j++) {
            const q8_block_t *a = &xq[b * 8 + (j >> 1)];
            int8x16_t av = vld1q_s8(a->qs + (j & 1) * 16);
            int32_t sqa = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q[j], av));
            acc += a->scale * d * (float)((int32_t)sc[j] * sqa);
        }
    }
    return acc;
}

void q2k8_matmul_neon(const q2k_block_t *w, int rows, int cols, const q8_block_t *xq, int n,
                      float *y, q4_pool_t *pool) {
    rowmm_run(w, sizeof(q2k_block_t) * (size_t)(cols / QK_WEIGHTS), rows, cols, xq,
              sizeof(q8_block_t) * (size_t)(cols / 32), n, y, pool, row_dot_q2k8);
}

void q3k8_matmul_neon(const q3k_block_t *w, int rows, int cols, const q8_block_t *xq, int n,
                      float *y, q4_pool_t *pool) {
    rowmm_run(w, sizeof(q3k_block_t) * (size_t)(cols / QK_WEIGHTS), rows, cols, xq,
              sizeof(q8_block_t) * (size_t)(cols / 32), n, y, pool, row_dot_q3k8);
}
