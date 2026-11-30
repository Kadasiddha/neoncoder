#ifndef NEONCODER_ROWMM_H
#define NEONCODER_ROWMM_H

#include <arm_neon.h>
#include <stddef.h>

#include "q4q8.h"

/*
 * Shared matmul driver: rows are claimed in tiles by the pool's workers and
 * each output is one row_dot call. Activations are opaque (fp32 or q8 blocks);
 * token t's activations start at x + t * x_row_bytes.
 */
typedef float (*row_dot_fn)(const void *wrow, const void *x, int nblocks);

void rowmm_run(const void *w, size_t w_row_bytes, int rows, int cols, const void *x,
               size_t x_row_bytes, int n, float *y, q4_pool_t *pool, row_dot_fn dot);

/*
 * Micro-kernel for one weight row against tile_tokens tokens, so each weight
 * block is unpacked once per tile instead of once per token. Writes
 * y[t * y_stride]. Must produce bitwise the same value per output as row_dot,
 * so batched and token-by-token evaluation agree exactly.
 */
typedef void (*tile_fn)(const void *wrow, const void *x, size_t x_row_bytes, int nblocks,
                        float *y, size_t y_stride);

/* As rowmm_run, using `tile` for each full group of tile_tokens tokens and `dot` for the rest. */
void rowmm_run_tiled(const void *w, size_t w_row_bytes, int rows, int cols, const void *x,
                     size_t x_row_bytes, int n, float *y, q4_pool_t *pool, row_dot_fn dot,
                     tile_fn tile, int tile_tokens);

/* Integer dot of 32 int8 weights (w0|w1) with 32 int8 activations, as 4 int32 partial lanes. */
static inline int32x4_t idot32(int8x16_t w0, int8x16_t w1, int8x16_t a0, int8x16_t a1) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, a0), w1, a1);
#else
    /* No SDOT (e.g. Cortex-A72 / Raspberry Pi 4): widen-multiply and pairwise-add. */
    int32x4_t s = vpaddlq_s16(vmull_s8(vget_low_s8(w0), vget_low_s8(a0)));
    s = vpadalq_s16(s, vmull_s8(vget_high_s8(w0), vget_high_s8(a0)));
    s = vpadalq_s16(s, vmull_s8(vget_low_s8(w1), vget_low_s8(a1)));
    return vpadalq_s16(s, vmull_s8(vget_high_s8(w1), vget_high_s8(a1)));
#endif
}

/* Lane k = total of the 4 lanes of v_k: four exact per-block integer sums in one vector. */
static inline int32x4_t hsum4(int32x4_t a, int32x4_t b, int32x4_t c, int32x4_t d) {
    return vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
}

#endif
