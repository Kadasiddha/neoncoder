#ifndef NEONCODER_Q4Q8_H
#define NEONCODER_Q4Q8_H

#include "../pool.h"
#include "q4_dot.h"

/*
 * Activations quantized to int8 in blocks of 32: x[i] ~= qs[i] * scale with
 * scale = max|x| / 127 and round-to-nearest-even. Kept in memory only, so
 * the scale stays fp32 for precision.
 */
typedef struct {
    float scale;
    int8_t qs[Q4_BLOCK_WEIGHTS];
} q8_block_t;

/* x is n x cols floats; xq receives n * cols / 32 blocks, row-major. */
void q8_quantize_scalar(const float *x, int n, int cols, q8_block_t *xq);
void q8_quantize_neon(const float *x, int n, int cols, q8_block_t *xq);
/* Same as q8_quantize_neon, also writing scale * sum(qs) per block to xsum. */
void q8_quantize_sums_neon(const float *x, int n, int cols, q8_block_t *xq, float *xsum);

/* Same shapes as q4_matmul_*, but against pre-quantized activations. */
void q4q8_matmul_scalar(const q4_block_t *w, int rows, int cols,
                        const q8_block_t *xq, int n, float *y);
void q4q8_matmul_neon(const q4_block_t *w, int rows, int cols,
                      const q8_block_t *xq, int n, float *y, q4_pool_t *pool);

#endif
