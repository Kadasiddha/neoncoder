#ifndef NEONCODER_Q41_H
#define NEONCODER_Q41_H

#include "q4q8.h"

/*
 * GGUF Q4_1 block: fp16 scale d, fp16 offset m, 16 bytes of 4-bit values
 * (same nibble order as Q4_0). Weight = q * d + m with q in 0..15.
 */
typedef struct {
    __fp16 scale;
    __fp16 min;
    uint8_t qs[Q4_BLOCK_BYTES];
} q41_block_t;

_Static_assert(sizeof(q41_block_t) == 20, "q41_block_t must match the GGUF Q4_1 layout");

/* Same shapes as q4_matmul_* / q4q8_matmul_*. */
void q41f_matmul_scalar(const q41_block_t *w, int rows, int cols, const float *x, int n, float *y);
void q41f_matmul_neon(const q41_block_t *w, int rows, int cols, const float *x, int n, float *y,
                      q4_pool_t *pool);
void q41q8_matmul_scalar(const q41_block_t *w, int rows, int cols, const q8_block_t *xq, int n, float *y);
void q41q8_matmul_neon(const q41_block_t *w, int rows, int cols, const q8_block_t *xq, int n,
                       float *y, q4_pool_t *pool);

/* Dequantizes `cols` weights (a multiple of 32) of one row. */
void q41_dequant_row(const q41_block_t *row, int cols, float *out);

#endif
