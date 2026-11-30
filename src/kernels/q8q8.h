#ifndef NEONCODER_Q8Q8_H
#define NEONCODER_Q8Q8_H

#include "q4q8.h"

/* Weight block byte-compatible with GGUF Q8_0: fp16 scale + 32 int8, value = q * scale. */
typedef struct {
    __fp16 scale;
    int8_t qs[Q4_BLOCK_WEIGHTS];
} q8_0_block_t;

_Static_assert(sizeof(q8_0_block_t) == 34, "q8_0_block_t must match the GGUF Q8_0 layout");

/* Same shapes as q4q8_matmul_*: Q8_0 weights against int8-quantized activations. */
void q8q8_matmul_scalar(const q8_0_block_t *w, int rows, int cols,
                        const q8_block_t *xq, int n, float *y);
void q8q8_matmul_neon(const q8_0_block_t *w, int rows, int cols,
                      const q8_block_t *xq, int n, float *y, q4_pool_t *pool);

/* Q8_0 weights against fp32 activations (x is n x cols): slower, no activation rounding. */
void q8f_matmul_scalar(const q8_0_block_t *w, int rows, int cols, const float *x, int n, float *y);
void q8f_matmul_neon(const q8_0_block_t *w, int rows, int cols, const float *x, int n, float *y,
                     q4_pool_t *pool);

#endif
