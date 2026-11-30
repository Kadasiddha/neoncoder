#ifndef NEONCODER_Q4_MATMUL_H
#define NEONCODER_Q4_MATMUL_H

#include "../pool.h"
#include "q4_dot.h"

/*
 * Weights are row-major: row r is `cols / Q4_BLOCK_WEIGHTS` consecutive
 * blocks. `cols` must be a multiple of Q4_BLOCK_WEIGHTS. Activations X are
 * n x cols floats, output Y is n x rows floats: Y[t][r] = dot(W[r], X[t]).
 */
float q4_row_dot_scalar(const q4_block_t *row, int nblocks, const float *acts);
float q4_row_dot_neon(const q4_block_t *row, int nblocks, const float *acts);

void q4_matmul_scalar(const q4_block_t *w, int rows, int cols,
                      const float *x, int n, float *y);

/* pool == NULL runs on the calling thread. */
void q4_matmul_neon(const q4_block_t *w, int rows, int cols,
                    const float *x, int n, float *y, q4_pool_t *pool);

#endif
