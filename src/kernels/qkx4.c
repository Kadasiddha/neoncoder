#include <arm_neon.h>
#include <stdatomic.h>
#include <string.h>

#include "lane_dot.h"
#include "qkx4.h"

#define ALWAYS_INLINE static inline __attribute__((always_inline))

/* Tokens per micro-kernel call and row groups (of 4) per work item. */
#define TILE_T 8
#define ITEM_GROUPS 4
/*
 * Super-blocks to prefetch ahead: +13-17% at 4 tokens (where streaming the
 * weights and computing otherwise overlap poorly), neutral at 1 and 8. Past
 * the end of a group it touches the next group or beyond; prefetches never fault.
 */
#ifndef PF_AHEAD
#define PF_AHEAD 4
#endif

size_t q4kx4_bytes(int rows, int cols) {
    return sizeof(q4kx4_block_t) * (size_t)(rows / 4) * (size_t)(cols / QK_WEIGHTS);
}

size_t q6kx4_bytes(int rows, int cols) {
    return sizeof(q6kx4_block_t) * (size_t)(rows / 4) * (size_t)(cols / Q6K_WEIGHTS);
}

/* ---- repacking ---------------------------------------------------------- */

void q4kx4_repack(const q4k_block_t *src, int rows, int cols, q4kx4_block_t *dst, int r0, int r1) {
    (void)rows;
    int nsb = cols / QK_WEIGHTS;
    for (int g = r0 / 4; g < r1 / 4; g++)
        for (int b = 0; b < nsb; b++) {
            q4kx4_block_t *o = &dst[(size_t)g * nsb + b];
            memset(o->lo, 0, sizeof(o->lo));
            memset(o->hi, 0, sizeof(o->hi));
            for (int r = 0; r < 4; r++) {
                const q4k_block_t *s = &src[(size_t)(4 * g + r) * nsb + b];
                uint8_t sc[8], m[8];
                qk_unpack_scales(s->scales, sc, m);
                o->d[r] = s->d;
                o->dmin[r] = s->dmin;
                for (int j = 0; j < 8; j++)
                    for (int kind = 0; kind < 2; kind++) {
                        int k = 2 * kind + j / 4, i = 4 * (j % 4) + r;
                        uint8_t v = kind ? m[j] : sc[j];
                        o->lo[16 * (k / 2) + i] |= (uint8_t)((v & 15) << (4 * (k % 2)));
                        o->hi[i] |= (uint8_t)((v >> 4) << (2 * k));
                    }
                for (int p = 0; p < 4; p++)
                    for (int v = 0; v < 8; v++) memcpy(o->qs + 128 * p + 16 * v + 4 * r, s->qs + 32 * p + 4 * v, 4);
            }
        }
}

/* The 6-bit values 0..63 of one Q6_K super-block in natural order. */
static void q6_values(const q6k_block_t *blk, uint8_t q[Q6K_WEIGHTS]) {
    for (int half = 0; half < 2; half++) {
        const uint8_t *ql = blk->ql + 64 * half, *qh = blk->qh + 32 * half;
        uint8_t *o = q + 128 * half;
        for (int l = 0; l < 32; l++) {
            o[l] = (uint8_t)((ql[l] & 0x0F) | ((qh[l] & 3) << 4));
            o[l + 32] = (uint8_t)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4));
            o[l + 64] = (uint8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4));
            o[l + 96] = (uint8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4));
        }
    }
}

void q6kx4_repack(const q6k_block_t *src, int rows, int cols, q6kx4_block_t *dst, int r0, int r1) {
    (void)rows;
    int nsb = cols / Q6K_WEIGHTS;
    for (int g = r0 / 4; g < r1 / 4; g++)
        for (int b = 0; b < nsb; b++) {
            q6kx4_block_t *o = &dst[(size_t)g * nsb + b];
            for (int r = 0; r < 4; r++) {
                const q6k_block_t *s = &src[(size_t)(4 * g + r) * nsb + b];
                uint8_t q[Q6K_WEIGHTS];
                q6_values(s, q);
                for (int i = 0; i < Q6K_WEIGHTS; i++) q[i] ^= 32;
                o->d[r] = s->scale;
                for (int j = 0; j < 16; j++) o->sc[4 * j + r] = s->scales[j];
                for (int p = 0; p < 4; p++)
                    for (int e = 0; e < 4; e++) {
                        const uint8_t *w = q + 64 * p + e;
                        for (int v = 0; v < 8; v++)
                            o->ql[128 * p + 16 * v + 4 * r + e] =
                                (uint8_t)((w[4 * v] & 15) | (w[32 + 4 * v] & 15) << 4);
                        for (int u = 0; u < 4; u++)
                            o->qh[64 * p + 16 * u + 4 * r + e] =
                                (uint8_t)((w[4 * u] >> 4) | (w[4 * (u + 4)] >> 4) << 2 |
                                          (w[32 + 4 * (u + 4)] >> 4) << 4 | (w[32 + 4 * u] >> 4) << 6);
                    }
            }
        }
}

/* ---- activation block sums ---------------------------------------------- */

void q8_block_sums(const q8_block_t *xq, size_t nblocks, float *out) {
    for (size_t i = 0; i < nblocks; i++) {
        int16x8_t s = vpaddlq_s8(vld1q_s8(xq[i].qs));
        s = vpadalq_s8(s, vld1q_s8(xq[i].qs + 16));
        out[i] = xq[i].scale * (float)vaddlvq_s16(s);
    }
}

/* ---- micro-kernels: one group of 4 rows against nt <= TILE_T tokens ----- */

/*
 * d * sc_j and dmin * m_j of the 4 rows (one vector per sub-block j). Both
 * products are exact in fp32 (11-bit significand times a 6-bit integer).
 */
ALWAYS_INLINE void q4k_consts(const q4kx4_block_t *blk, float32x4_t dsc[8], float32x4_t dm[8]) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m30 = vdupq_n_u8(0x30);
    uint8x16_t l0 = vld1q_u8(blk->lo), l1 = vld1q_u8(blk->lo + 16), h = vld1q_u8(blk->hi);
    uint8x16_t v[4];
    v[0] = vorrq_u8(vandq_u8(l0, m4), vandq_u8(vshlq_n_u8(h, 4), m30));
    v[1] = vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(vshlq_n_u8(h, 2), m30));
    v[2] = vorrq_u8(vandq_u8(l1, m4), vandq_u8(h, m30));
    v[3] = vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(vshrq_n_u8(h, 2), m30));
    float32x4_t d = vcvt_f32_f16(vld1_f16(blk->d)), dmin = vcvt_f32_f16(vld1_f16(blk->dmin));
    for (int k = 0; k < 4; k++) {
        uint16x8_t a = vmovl_u8(vget_low_u8(v[k])), b = vmovl_u8(vget_high_u8(v[k]));
        float32x4_t *o = k < 2 ? dsc + 4 * k : dm + 4 * (k - 2);
        float32x4_t s = k < 2 ? d : dmin;
        o[0] = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))), s);
        o[1] = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(a))), s);
        o[2] = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b))), s);
        o[3] = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(b))), s);
    }
}

/* Sum over the 32 weights of 8 unpacked vectors w against one activation block. */
ALWAYS_INLINE int32x4_t dot32x4(const int8x16_t w[8], const q8_block_t *a) {
    int8x16_t a0 = vld1q_s8(a->qs), a1 = vld1q_s8(a->qs + 16);
    int32x4_t s = vdupq_n_s32(0);
    s = LANE_DOT(s, w[0], a0, 0);
    s = LANE_DOT(s, w[1], a0, 1);
    s = LANE_DOT(s, w[2], a0, 2);
    s = LANE_DOT(s, w[3], a0, 3);
    s = LANE_DOT(s, w[4], a1, 0);
    s = LANE_DOT(s, w[5], a1, 1);
    s = LANE_DOT(s, w[6], a1, 2);
    return LANE_DOT(s, w[7], a1, 3);
}

/* Same, but returns the sums over weights 0-15 and 16-31 separately (Q6_K's 16-weight sub-blocks). */
ALWAYS_INLINE void dot16x2(const int8x16_t w[8], const q8_block_t *a, int32x4_t *s0, int32x4_t *s1) {
    int8x16_t a0 = vld1q_s8(a->qs), a1 = vld1q_s8(a->qs + 16);
    int32x4_t p = vdupq_n_s32(0), q = vdupq_n_s32(0);
    p = LANE_DOT(p, w[0], a0, 0);
    q = LANE_DOT(q, w[4], a1, 0);
    p = LANE_DOT(p, w[1], a0, 1);
    q = LANE_DOT(q, w[5], a1, 1);
    p = LANE_DOT(p, w[2], a0, 2);
    q = LANE_DOT(q, w[6], a1, 2);
    p = LANE_DOT(p, w[3], a0, 3);
    q = LANE_DOT(q, w[7], a1, 3);
    *s0 = p;
    *s1 = q;
}

/*
 * Per sub-block j and token: acc += a.scale * (d * sc_j) * sum(q * a)
 * - (dmin * m_j) * a.scale * sum(a), lanes = the 4 rows. Every (row, token)
 * output goes through the same operations whatever nt is.
 */
ALWAYS_INLINE void q4k_micro(const void *wgv, int nsb, const q8_block_t *x, const float *xsum, int nt, float *y,
                             int rows) {
    const q4kx4_block_t *wg = wgv;
    size_t nb32 = (size_t)nsb * 8;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    float32x4_t acc[TILE_T];
    for (int t = 0; t < nt; t++) acc[t] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nsb; b++) {
        const q4kx4_block_t *blk = wg + b;
        for (int i = 0; i < (int)sizeof(*blk); i += 128) __builtin_prefetch((const char *)(blk + PF_AHEAD) + i);
        float32x4_t dsc[8], dm[8];
        q4k_consts(blk, dsc, dm);
        for (int j = 0; j < 8; j++) {
            /* Sub-block 2p uses the low nibbles of quarter p, sub-block 2p + 1 the high ones. */
            const uint8_t *qs = blk->qs + 128 * (j / 2);
            int8x16_t w[8];
            for (int v = 0; v < 8; v++) {
                uint8x16_t raw = vld1q_u8(qs + 16 * v);
                w[v] = vreinterpretq_s8_u8(j % 2 ? vshrq_n_u8(raw, 4) : vandq_u8(raw, m4));
            }
            for (int t = 0; t < nt; t++) {
                size_t ai = (size_t)t * nb32 + 8 * (size_t)b + j;
                const q8_block_t *a = &x[ai];
                float32x4_t f = vmulq_f32(vcvtq_f32_s32(dot32x4(w, a)), dsc[j]);
                acc[t] = vfmaq_n_f32(acc[t], f, a->scale);
                acc[t] = vfmsq_f32(acc[t], dm[j], vdupq_n_f32(xsum[ai]));
            }
        }
    }
    for (int t = 0; t < nt; t++) vst1q_f32(y + (size_t)t * rows, acc[t]);
}

/*
 * Per super-block and token: acc += (d / 4) * sum over activation blocks k
 * (32 weights, sub-blocks 2k and 2k + 1 of 16) of a.scale * (sc_2k * S0 +
 * sc_2k+1 * S1), where S0, S1 are the dot products of (q - 32) * 4 with the
 * activations (exact integers).
 */
ALWAYS_INLINE void q6k_micro(const void *wgv, int nsb, const q8_block_t *x, const float *xsum, int nt, float *y,
                             int rows) {
    (void)xsum;
    const q6kx4_block_t *wg = wgv;
    size_t nb32 = (size_t)nsb * 8;
    const uint8x16_t mf0 = vdupq_n_u8(0xF0);
    float32x4_t acc[TILE_T];
    for (int t = 0; t < nt; t++) acc[t] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nsb; b++) {
        const q6kx4_block_t *blk = wg + b;
        for (int i = 0; i < (int)sizeof(*blk); i += 128) __builtin_prefetch((const char *)(blk + PF_AHEAD) + i);
        float32x4_t dq = vmulq_n_f32(vcvt_f32_f16(vld1_f16(blk->d)), 0.25f), part[TILE_T];
        for (int t = 0; t < nt; t++) part[t] = vdupq_n_f32(0.0f);
        int32x4_t sc[16];
        for (int k = 0; k < 4; k++) {
            int8x16_t s = vld1q_s8(blk->sc + 16 * k);
            int16x8_t lo = vmovl_s8(vget_low_s8(s)), hi = vmovl_s8(vget_high_s8(s));
            sc[4 * k] = vmovl_s16(vget_low_s16(lo));
            sc[4 * k + 1] = vmovl_s16(vget_high_s16(lo));
            sc[4 * k + 2] = vmovl_s16(vget_low_s16(hi));
            sc[4 * k + 3] = vmovl_s16(vget_high_s16(hi));
        }
        for (int k = 0; k < 8; k++) {
            /* Activation block 2p uses the low fields of quarter p, block 2p + 1 the high ones. */
            int p = k / 2;
            const uint8_t *ql = blk->ql + 128 * p, *qh = blk->qh + 64 * p;
            int8x16_t w[8];
            for (int u = 0; u < 4; u++) {
                uint8x16_t h = vld1q_u8(qh + 16 * u), v0 = vld1q_u8(ql + 16 * u), v1 = vld1q_u8(ql + 16 * (u + 4));
                uint8x16_t w0, w1;
                if (k % 2 == 0) {
                    w0 = vsliq_n_u8(vshlq_n_u8(v0, 2), h, 6);
                    w1 = vsliq_n_u8(vshlq_n_u8(v1, 2), vshrq_n_u8(h, 2), 6);
                } else {
                    w0 = vsriq_n_u8(h, vandq_u8(v0, mf0), 2);
                    w1 = vsriq_n_u8(vshlq_n_u8(h, 2), vandq_u8(v1, mf0), 2);
                }
                w[u] = vreinterpretq_s8_u8(w0);
                w[u + 4] = vreinterpretq_s8_u8(w1);
            }
            int32x4_t sa = sc[2 * k], sb = sc[2 * k + 1];
            for (int t = 0; t < nt; t++) {
                const q8_block_t *a = &x[(size_t)t * nb32 + 8 * (size_t)b + k];
                int32x4_t s0, s1;
                dot16x2(w, a, &s0, &s1);
                int32x4_t s = vmlaq_s32(vmulq_s32(s0, sa), s1, sb);
                part[t] = vfmaq_n_f32(part[t], vcvtq_f32_s32(s), a->scale);
            }
        }
        for (int t = 0; t < nt; t++) acc[t] = vfmaq_f32(acc[t], part[t], dq);
    }
    for (int t = 0; t < nt; t++) vst1q_f32(y + (size_t)t * rows, acc[t]);
}

/*
 * One specialization per token count and format: with nt a constant the
 * compiler keeps every accumulator in a register.
 */
typedef void (*micro_fn)(const void *, int, const q8_block_t *, const float *, float *, int);

#define MICRO(NT)                                                                                          \
    static void q4k_##NT(const void *wg, int nsb, const q8_block_t *x, const float *xs, float *y, int rows) { \
        q4k_micro(wg, nsb, x, xs, NT, y, rows);                                                            \
    }                                                                                                      \
    static void q6k_##NT(const void *wg, int nsb, const q8_block_t *x, const float *xs, float *y, int rows) { \
        q6k_micro(wg, nsb, x, xs, NT, y, rows);                                                            \
    }
MICRO(1)
MICRO(2)
MICRO(3)
MICRO(4)
MICRO(5)
MICRO(6)
MICRO(7)
MICRO(8)
#undef MICRO

static const micro_fn micro_q4k[TILE_T + 1] = {0, q4k_1, q4k_2, q4k_3, q4k_4, q4k_5, q4k_6, q4k_7, q4k_8};
static const micro_fn micro_q6k[TILE_T + 1] = {0, q6k_1, q6k_2, q6k_3, q6k_4, q6k_5, q6k_6, q6k_7, q6k_8};
_Static_assert(TILE_T == 8, "one micro-kernel per token count up to TILE_T");

/* ---- dispatch ------------------------------------------------------------ */

typedef struct {
    const void *w[4];
    float *y[4];
    int rows[4], first_item[5];
    int nmat, nsb, n;
    size_t group_bytes;
    const q8_block_t *xq;
    const float *xsum;
    const micro_fn *micro;
    atomic_int next;
} job_t;

static void worker(void *arg, int ith, int nth) {
    (void)ith;
    (void)nth;
    job_t *j = arg;
    size_t nb32 = (size_t)j->nsb * 8;
    for (;;) {
        int it = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (it >= j->first_item[j->nmat]) return;
        int k = 0;
        while (it >= j->first_item[k + 1]) k++;
        int groups = j->rows[k] / 4;
        int g0 = (it - j->first_item[k]) * ITEM_GROUPS, g1 = g0 + ITEM_GROUPS < groups ? g0 + ITEM_GROUPS : groups;
        /* Token chunks outermost within an item so each group's weights are reused from cache. */
        for (int t0 = 0; t0 < j->n; t0 += TILE_T) {
            int nt = j->n - t0 < TILE_T ? j->n - t0 : TILE_T;
            const float *xs = j->xsum ? j->xsum + (size_t)t0 * nb32 : NULL;
            for (int g = g0; g < g1; g++)
                j->micro[nt]((const char *)j->w[k] + (size_t)g * j->group_bytes, j->nsb, j->xq + (size_t)t0 * nb32,
                             xs, j->y[k] + (size_t)t0 * j->rows[k] + 4 * g, j->rows[k]);
        }
    }
}

static void run_multi(const micro_fn *micro, size_t block_bytes, int nmat, const void *const *w, const int *rows,
                      int cols, const q8_block_t *xq, const float *xsum, int n, float *const *y, q4_pool_t *pool) {
    int nsb = cols / QK_WEIGHTS;
    job_t job = {{0}, {0}, {0}, {0}, nmat, nsb, n, block_bytes * (size_t)nsb, xq, xsum, micro, 0};
    for (int k = 0; k < nmat; k++) {
        job.w[k] = w[k];
        job.y[k] = y[k];
        job.rows[k] = rows[k];
        job.first_item[k + 1] = job.first_item[k] + (rows[k] / 4 + ITEM_GROUPS - 1) / ITEM_GROUPS;
    }
    atomic_init(&job.next, 0);
    q4_pool_run(pool, worker, &job);
}

void q4kx4q8_matmul_multi(int nmat, const q4kx4_block_t *const *w, const int *rows, int cols,
                          const q8_block_t *xq, const float *xsum, int n, float *const *y, q4_pool_t *pool) {
    run_multi(micro_q4k, sizeof(q4kx4_block_t), nmat, (const void *const *)w, rows, cols, xq, xsum, n, y, pool);
}

void q6kx4q8_matmul_multi(int nmat, const q6kx4_block_t *const *w, const int *rows, int cols,
                          const q8_block_t *xq, int n, float *const *y, q4_pool_t *pool) {
    run_multi(micro_q6k, sizeof(q6kx4_block_t), nmat, (const void *const *)w, rows, cols, xq, NULL, n, y, pool);
}
