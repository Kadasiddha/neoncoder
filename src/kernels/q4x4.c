#include <arm_neon.h>
#include <stdatomic.h>
#include <string.h>

#include "lane_dot.h"
#include "q4x4.h"
#include "q8q8.h"

/* Tokens per micro-kernel call and row groups (of 4) per work item. */
#define TILE_T 8
#define ITEM_GROUPS 4

size_t q4x4_bytes(int rows, int cols) { return sizeof(q4x4_block_t) * (size_t)(rows / 4) * (size_t)(cols / 32); }

void q4x4_repack(const q4_block_t *src, int rows, int cols, q4x4_block_t *dst, int r0, int r1) {
    (void)rows;
    int nb = cols / 32;
    for (int g = r0 / 4; g < r1 / 4; g++)
        for (int b = 0; b < nb; b++) {
            q4x4_block_t *o = &dst[(size_t)g * nb + b];
            for (int r = 0; r < 4; r++) {
                const q4_block_t *s = &src[(size_t)(4 * g + r) * nb + b];
                o->scale[r] = s->scale;
                for (int p = 0; p < 4; p++) memcpy(o->qs + 16 * p + 4 * r, s->qs + 4 * p, 4);
            }
        }
}

/*
 * One group of 4 rows against nt <= TILE_T tokens. Each (row, token) output
 * goes through the same per-block operations whatever nt is, so batched and
 * token-by-token results are bitwise identical.
 */
/* kind = 0: Q4_0 (q4x4_block_t); 1: Q8_0 (q8x4_block_t); 2: Q4_1 (q41x4_block_t). */
static inline __attribute__((always_inline)) void micro_n(const void *wgv, int nb, const q8_block_t *x,
                                                          const float *xsum, int nt, float *y, int rows, int kind) {
    float32x4_t acc[TILE_T];
    for (int t = 0; t < nt; t++) acc[t] = vdupq_n_f32(0.0f);
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8x16_t eight = vdupq_n_s8(8);
    for (int b = 0; b < nb; b++) {
        float32x4_t dw, dm = vdupq_n_f32(0.0f);
        int8x16_t lo[4], hi[4];
        if (kind == 1) {
            const q8x4_block_t *blk = (const q8x4_block_t *)wgv + b;
            dw = vcvt_f32_f16(vld1_f16(blk->scale));
            for (int p = 0; p < 4; p++) {
                lo[p] = vld1q_s8(blk->qs + 16 * p);
                hi[p] = vld1q_s8(blk->qs + 64 + 16 * p);
            }
        } else if (kind == 2) {
            const q41x4_block_t *blk = (const q41x4_block_t *)wgv + b;
            dw = vcvt_f32_f16(vld1_f16(blk->scale));
            dm = vcvt_f32_f16(vld1_f16(blk->min));
            for (int p = 0; p < 4; p++) {
                uint8x16_t raw = vld1q_u8(blk->qs + 16 * p);
                lo[p] = vreinterpretq_s8_u8(vandq_u8(raw, m4));
                hi[p] = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
            }
        } else {
            const q4x4_block_t *blk = (const q4x4_block_t *)wgv + b;
            dw = vcvt_f32_f16(vld1_f16(blk->scale));
            for (int p = 0; p < 4; p++) {
                uint8x16_t raw = vld1q_u8(blk->qs + 16 * p);
                lo[p] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m4)), eight);
                hi[p] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), eight);
            }
        }
        for (int t = 0; t < nt; t++) {
            const q8_block_t *a = &x[(size_t)t * nb + b];
            int8x16_t a0 = vld1q_s8(a->qs), a1 = vld1q_s8(a->qs + 16);
            /* Two independent chains halve the dot-product latency each token waits on. */
            int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
            s0 = LANE_DOT(s0, lo[0], a0, 0);
            s1 = LANE_DOT(s1, hi[0], a1, 0);
            s0 = LANE_DOT(s0, lo[1], a0, 1);
            s1 = LANE_DOT(s1, hi[1], a1, 1);
            s0 = LANE_DOT(s0, lo[2], a0, 2);
            s1 = LANE_DOT(s1, hi[2], a1, 2);
            s0 = LANE_DOT(s0, lo[3], a0, 3);
            s1 = LANE_DOT(s1, hi[3], a1, 3);
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(vaddq_s32(s0, s1)), vmulq_n_f32(dw, a->scale));
            if (kind == 2) acc[t] = vfmaq_f32(acc[t], dm, vdupq_n_f32(xsum[(size_t)t * nb + b]));
        }
    }
    for (int t = 0; t < nt; t++) vst1q_f32(y + (size_t)t * rows, acc[t]);
}

/*
 * One specialization per token count and weight kind: with nt a constant the
 * compiler keeps every accumulator in a register (a variable nt spills them).
 */
#define MICRO(NT)                                                                                      \
    static void micro4_##NT(const void *wg, int nb, const q8_block_t *x, const float *xs, float *y, int rows) { \
        micro_n(wg, nb, x, xs, NT, y, rows, 0);                                                        \
    }                                                                                                  \
    static void micro8_##NT(const void *wg, int nb, const q8_block_t *x, const float *xs, float *y, int rows) { \
        micro_n(wg, nb, x, xs, NT, y, rows, 1);                                                        \
    }                                                                                                  \
    static void micro41_##NT(const void *wg, int nb, const q8_block_t *x, const float *xs, float *y, int rows) { \
        micro_n(wg, nb, x, xs, NT, y, rows, 2);                                                        \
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

typedef void (*micro_fn)(const void *, int, const q8_block_t *, const float *, float *, int);
static const micro_fn micro_q4[TILE_T + 1] = {0, micro4_1, micro4_2, micro4_3, micro4_4,
                                               micro4_5, micro4_6, micro4_7, micro4_8};
static const micro_fn micro_q8[TILE_T + 1] = {0, micro8_1, micro8_2, micro8_3, micro8_4,
                                               micro8_5, micro8_6, micro8_7, micro8_8};
static const micro_fn micro_q41[TILE_T + 1] = {0, micro41_1, micro41_2, micro41_3, micro41_4,
                                                micro41_5, micro41_6, micro41_7, micro41_8};
_Static_assert(TILE_T == 8, "one micro-kernel per token count up to TILE_T");

static void micro(const void *wg, int nb, const q8_block_t *x, const float *xs, int nt, float *y, int rows, int kind) {
    (kind == 1 ? micro_q8 : kind == 2 ? micro_q41 : micro_q4)[nt](wg, nb, x, xs, y, rows);
}

size_t q41x4_bytes(int rows, int cols) { return sizeof(q41x4_block_t) * (size_t)(rows / 4) * (size_t)(cols / 32); }

void q41x4_repack(const q41_block_t *src, int rows, int cols, q41x4_block_t *dst, int r0, int r1) {
    (void)rows;
    int nb = cols / 32;
    for (int g = r0 / 4; g < r1 / 4; g++)
        for (int b = 0; b < nb; b++) {
            q41x4_block_t *o = &dst[(size_t)g * nb + b];
            for (int r = 0; r < 4; r++) {
                const q41_block_t *s = &src[(size_t)(4 * g + r) * nb + b];
                o->scale[r] = s->scale;
                o->min[r] = s->min;
                for (int p = 0; p < 4; p++) memcpy(o->qs + 16 * p + 4 * r, s->qs + 4 * p, 4);
            }
        }
}

size_t q8x4_bytes(int rows, int cols) { return sizeof(q8x4_block_t) * (size_t)(rows / 4) * (size_t)(cols / 32); }

void q8x4_repack(const void *src_q8_0, int rows, int cols, q8x4_block_t *dst, int r0, int r1) {
    (void)rows;
    const q8_0_block_t *src = src_q8_0;
    int nb = cols / 32;
    for (int g = r0 / 4; g < r1 / 4; g++)
        for (int b = 0; b < nb; b++) {
            q8x4_block_t *o = &dst[(size_t)g * nb + b];
            for (int r = 0; r < 4; r++) {
                const q8_0_block_t *s = &src[(size_t)(4 * g + r) * nb + b];
                o->scale[r] = s->scale;
                for (int p = 0; p < 8; p++) memcpy(o->qs + 16 * p + 4 * r, s->qs + 4 * p, 4);
            }
        }
}

typedef struct {
    const void *w[4];
    size_t group_bytes;
    int kind;
    float *y[4];
    int rows[4], first_item[5];
    int nmat, nb, n;
    const q8_block_t *xq;
    const float *xsum;
    atomic_int next;
} job_t;

static void worker(void *arg, int ith, int nth) {
    (void)ith;
    (void)nth;
    job_t *j = arg;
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
            for (int g = g0; g < g1; g++)
                micro((const char *)j->w[k] + (size_t)g * j->group_bytes, j->nb, j->xq + (size_t)t0 * j->nb,
                      j->xsum ? j->xsum + (size_t)t0 * j->nb : NULL, nt,
                      j->y[k] + (size_t)t0 * j->rows[k] + 4 * g, j->rows[k], j->kind);
        }
    }
}

static void run_multi(int kind, int nmat, const void *const *w, const int *rows, int cols,
                      const q8_block_t *xq, const float *xsum, int n, float *const *y, q4_pool_t *pool) {
    size_t bsz = kind == 1 ? sizeof(q8x4_block_t) : kind == 2 ? sizeof(q41x4_block_t) : sizeof(q4x4_block_t);
    size_t gb = bsz * (size_t)(cols / 32);
    job_t job = {{0}, gb, kind, {0}, {0}, {0}, nmat, cols / 32, n, xq, xsum, 0};
    for (int k = 0; k < nmat; k++) {
        job.w[k] = w[k];
        job.y[k] = y[k];
        job.rows[k] = rows[k];
        job.first_item[k + 1] = job.first_item[k] + (rows[k] / 4 + ITEM_GROUPS - 1) / ITEM_GROUPS;
    }
    atomic_init(&job.next, 0);
    q4_pool_run(pool, worker, &job);
}

void q4x4q8_matmul_multi(int nmat, const q4x4_block_t *const *w, const int *rows, int cols,
                         const q8_block_t *xq, int n, float *const *y, q4_pool_t *pool) {
    run_multi(0, nmat, (const void *const *)w, rows, cols, xq, NULL, n, y, pool);
}

void q8x4q8_matmul_multi(int nmat, const q8x4_block_t *const *w, const int *rows, int cols,
                         const q8_block_t *xq, int n, float *const *y, q4_pool_t *pool) {
    run_multi(1, nmat, (const void *const *)w, rows, cols, xq, NULL, n, y, pool);
}

void q41x4q8_matmul_multi(int nmat, const q41x4_block_t *const *w, const int *rows, int cols,
                          const q8_block_t *xq, const float *xsum, int n, float *const *y, q4_pool_t *pool) {
    run_multi(2, nmat, (const void *const *)w, rows, cols, xq, xsum, n, y, pool);
}

void q4x4q8_matmul_neon(const q4x4_block_t *w, int rows, int cols, const q8_block_t *xq, int n,
                        float *y, q4_pool_t *pool) {
    q4x4q8_matmul_multi(1, &w, &rows, cols, xq, n, &y, pool);
}
