#ifndef NEONCODER_Q6K_H
#define NEONCODER_Q6K_H

#include <stdint.h>

#include "../pool.h"
#include "q4q8.h"

/*
 * GGUF Q6_K super-block: 256 weights as 6-bit values (low 4 bits in ql, high
 * 2 bits in qh), 16 int8 sub-scales (one per 16 weights) and an fp16 scale.
 * Weight = scale * scales[sub] * (q - 32).
 */
#define Q6K_WEIGHTS 256

typedef struct {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    __fp16 scale;
} q6k_block_t;

_Static_assert(sizeof(q6k_block_t) == 210, "q6k_block_t must match the GGUF Q6_K layout");

/* Dequantizes `cols` weights (a multiple of 256) of one row. */
void q6k_dequant_row(const q6k_block_t *row, int cols, float *out);

/* Q6_K weights against fp32 activations, same shapes as q4_matmul_*. */
void q6kf_matmul_scalar(const q6k_block_t *w, int rows, int cols, const float *x, int n, float *y);
void q6kf_matmul_neon(const q6k_block_t *w, int rows, int cols, const float *x, int n, float *y,
                      q4_pool_t *pool);

/* Q6_K weights against int8-quantized activations (q8_quantize_*), same shapes as q4q8_matmul_*. */
void q6k8_matmul_scalar(const q6k_block_t *w, int rows, int cols, const q8_block_t *xq, int n, float *y);
void q6k8_matmul_neon(const q6k_block_t *w, int rows, int cols, const q8_block_t *xq, int n,
                      float *y, q4_pool_t *pool);

#endif
