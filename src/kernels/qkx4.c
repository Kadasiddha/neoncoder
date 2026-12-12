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

size_t q5kx4_bytes(int rows, int cols) {
    return sizeof(q5kx4_block_t) * (size_t)(rows / 4) * (size_t)(cols / QK_WEIGHTS);
}

size_t q6kx4_bytes(int rows, int cols) {
    return sizeof(q6kx4_block_t) * (size_t)(rows / 4) * (size_t)(cols / Q6K_WEIGHTS);
}

/* ---- repacking ---------------------------------------------------------- */

ALWAYS_INLINE void qk_repack(const void *src, int cols, void *dst, int r0, int r1, int five) {
    int nsb = cols / QK_WEIGHTS;
    for (int g = r0 / 4; g < r1 / 4; g++)
        for (int b = 0; b < nsb; b++) {
            q4kx4_block_t *o4 = five ? NULL : (q4kx4_block_t *)dst + (size_t)g * nsb + b;
            q5kx4_block_t *o5 = five ? (q5kx4_block_t *)dst + (size_t)g * nsb + b : NULL;
            uint8_t *lo = five ? o5->lo : o4->lo;
            uint8_t *hi = five ? o5->hi : o4->hi;
            uint8_t *oqs = five ? o5->qs : o4->qs;
            __fp16 *od = five ? o5->d : o4->d;
            __fp16 *odmin = five ? o5->dmin : o4->dmin;
            memset(lo, 0, 32);
            memset(hi, 0, 16);
            for (int r = 0; r < 4; r++) {
                size_t si = (size_t)(4 * g + r) * nsb + b;
                const q4k_block_t *s4 = five ? NULL : (const q4k_block_t *)src + si;
                const q5k_block_t *s5 = five ? (const q5k_block_t *)src + si : NULL;
                uint8_t sc[8], m[8];
                qk_unpack_scales(five ? s5->scales : s4->scales, sc, m);
                od[r] = five ? s5->d : s4->d;
                odmin[r] = five ? s5->dmin : s4->dmin;
                for (int j = 0; j < 8; j++)
                    for (int kind = 0; kind < 2; kind++) {
                        int k = 2 * kind + j / 4, i = 4 * (j % 4) + r;
                        uint8_t v = kind ? m[j] : sc[j];
                        lo[16 * (k / 2) + i] |= (uint8_t)((v & 15) << (4 * (k % 2)));
                        hi[i] |= (uint8_t)((v >> 4) << (2 * k));
                    }
                if (five)
                    for (int v = 0; v < 8; v++) memcpy(o5->qh + 16 * v + 4 * r, s5->qh + 4 * v, 4);
                const uint8_t *sqs = five ? s5->qs : s4->qs;
                for (int p = 0; p < 4; p++)
                    for (int v = 0; v < 8; v++) memcpy(oqs + 128 * p + 16 * v + 4 * r, sqs + 32 * p + 4 * v, 4);
            }
        }
}

void q4kx4_repack(const q4k_block_t *src, int rows, int cols, q4kx4_block_t *dst, int r0, int r1) {
    (void)rows;
    qk_repack(src, cols, dst, r0, r1, 0);
}

void q5kx4_repack(const q5k_block_t *src, int rows, int cols, q5kx4_block_t *dst, int r0, int r1) {
    (void)rows;
    qk_repack(src, cols, dst, r0, r1, 1);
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
ALWAYS_INLINE void qk_consts(const __fp16 d_in[4], const __fp16 dmin_in[4], const uint8_t lo[32],
                             const uint8_t hi[16], float32x4_t dsc[8], float32x4_t dm[8]) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m30 = vdupq_n_u8(0x30);
    uint8x16_t l0 = vld1q_u8(lo), l1 = vld1q_u8(lo + 16), h = vld1q_u8(hi);
    uint8x16_t v[4];
    v[0] = vorrq_u8(vandq_u8(l0, m4), vandq_u8(vshlq_n_u8(h, 4), m30));
    v[1] = vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(vshlq_n_u8(h, 2), m30));
    v[2] = vorrq_u8(vandq_u8(l1, m4), vandq_u8(h, m30));
    v[3] = vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(vshrq_n_u8(h, 2), m30));
    float32x4_t d = vcvt_f32_f16(vld1_f16(d_in)), dmin = vcvt_f32_f16(vld1_f16(dmin_in));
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
ALWAYS_INLINE void qk_micro(const void *wgv, int nsb, const q8_block_t *x, const float *xsum, int nt, float *y,
                            int rows, int five) {
    const q4kx4_block_t *wg4 = five ? NULL : wgv;
    const q5kx4_block_t *wg5 = five ? wgv : NULL;
    size_t nb32 = (size_t)nsb * 8;
    const uint8x16_t m4 = vdupq_n_u8(0x0F), b4 = vdupq_n_u8(0x10);
    float32x4_t acc[TILE_T];
    for (int t = 0; t < nt; t++) acc[t] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nsb; b++) {
        const q4kx4_block_t *b4k = five ? NULL : wg4 + b;
        const q5kx4_block_t *b5k = five ? wg5 + b : NULL;
        const char *pf = five ? (const char *)(b5k + PF_AHEAD) : (const char *)(b4k + PF_AHEAD);
        int blksz = five ? (int)sizeof(*b5k) : (int)sizeof(*b4k);
        for (int i = 0; i < blksz; i += 128) __builtin_prefetch(pf + i);
        float32x4_t dsc[8], dm[8];
        if (five) qk_consts(b5k->d, b5k->dmin, b5k->lo, b5k->hi, dsc, dm);
        else qk_consts(b4k->d, b4k->dmin, b4k->lo, b4k->hi, dsc, dm);
        const uint8_t *qs_base = five ? b5k->qs : b4k->qs;
        for (int j = 0; j < 8; j++) {
            /* Sub-block 2p uses the low nibbles of quarter p, sub-block 2p + 1 the high ones. */
            const uint8_t *qs = qs_base + 128 * (j / 2);
            int8x16_t sh = five ? vdupq_n_s8((int8_t)(4 - j)) : vdupq_n_s8(0);
            int8x16_t w[8];
            for (int v = 0; v < 8; v++) {
                uint8x16_t raw = vld1q_u8(qs + 16 * v);
                uint8x16_t nib = j % 2 ? vshrq_n_u8(raw, 4) : vandq_u8(raw, m4);
                if (five) {
                    uint8x16_t qh = vld1q_u8(b5k->qh + 16 * v);
                    nib = vorrq_u8(nib, vandq_u8(vshlq_u8(qh, sh), b4));
                }
                w[v] = vreinterpretq_s8_u8(nib);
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

#define MICRO(NT)                                                                                           \
    static void q4k_##NT(const void *wg, int nsb, const q8_block_t *x, const float *xs, float *y, int rows) { \
        qk_micro(wg, nsb, x, xs, NT, y, rows, 0);                                                           \
    }                                                                                                       \
    static void q5k_##NT(const void *wg, int nsb, const q8_block_t *x, const float *xs, float *y, int rows) { \
        qk_micro(wg, nsb, x, xs, NT, y, rows, 1);                                                           \
    }                                                                                                       \
    static void q6k_##NT(const void *wg, int nsb, const q8_block_t *x, const float *xs, float *y, int rows) { \
        q6k_micro(wg, nsb, x, xs, NT, y, rows);                                                             \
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
static const micro_fn micro_q5k[TILE_T + 1] = {0, q5k_1, q5k_2, q5k_3, q5k_4, q5k_5, q5k_6, q5k_7, q5k_8};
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

void q5kx4q8_matmul_multi(int nmat, const q5kx4_block_t *const *w, const int *rows, int cols,
                          const q8_block_t *xq, const float *xsum, int n, float *const *y, q4_pool_t *pool) {
    run_multi(micro_q5k, sizeof(q5kx4_block_t), nmat, (const void *const *)w, rows, cols, xq, xsum, n, y, pool);
}

void q6kx4q8_matmul_multi(int nmat, const q6kx4_block_t *const *w, const int *rows, int cols,
                          const q8_block_t *xq, int n, float *const *y, q4_pool_t *pool) {
    run_multi(micro_q6k, sizeof(q6kx4_block_t), nmat, (const void *const *)w, rows, cols, xq, NULL, n, y, pool);
}
