#ifndef NEONCODER_QK_H
#define NEONCODER_QK_H

#include <stdint.h>

#include "../pool.h"
#include "q4q8.h"

/*
 * GGUF Q4_K and Q5_K super-blocks: 256 weights in 8 sub-blocks of 32. Each
 * sub-block j has a 6-bit scale sc_j and a 6-bit min m_j packed into
 * scales[12]; weight = d * sc_j * q - dmin * m_j.
 *
 * scales[12]: bytes 0-3 hold sc_0..3 (low 6 bits) and bits 4-5 of sc_4..7
 * (top 2 bits); bytes 4-7 hold m_0..3 and bits 4-5 of m_4..7; bytes 8-11
 * hold the low 4 bits of sc_4..7 (low nibble) and of m_4..7 (high nibble).
 *
 * qs[128]: 64-weight group g (0..3) uses bytes [32g, 32g + 32): weight
 * 64g + l is the low nibble of byte 32g + l (sub-block 2g), weight 64g + 32 + l
 * the high nibble (sub-block 2g + 1).
 *
 * Q5_K adds qh[32]: bit 2g of qh[l] is the fifth bit (value 16) of weight
 * 64g + l, bit 2g + 1 that of weight 64g + 32 + l.
 */
#define QK_WEIGHTS 256

typedef struct {
    uint8_t scales[16];
    uint8_t qs[64];
    __fp16 d;
    __fp16 dmin;
} q2k_block_t;

typedef struct {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    __fp16 d;
} q3k_block_t;

typedef struct {
    __fp16 d;
    __fp16 dmin;
    uint8_t scales[12];
    uint8_t qs[128];
} q4k_block_t;

typedef struct {
    __fp16 d;
    __fp16 dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
} q5k_block_t;

_Static_assert(sizeof(q2k_block_t) == 84, "q2k_block_t must match the GGUF Q2_K layout");
_Static_assert(sizeof(q3k_block_t) == 110, "q3k_block_t must match the GGUF Q3_K layout");
_Static_assert(sizeof(q4k_block_t) == 144, "q4k_block_t must match the GGUF Q4_K layout");
_Static_assert(sizeof(q5k_block_t) == 176, "q5k_block_t must match the GGUF Q5_K layout");

/* The 6-bit scales and mins of the 8 sub-blocks. */
void qk_unpack_scales(const uint8_t scales[12], uint8_t sc[8], uint8_t m[8]);

/*
 * Dequantizes `cols` weights (a multiple of 256) of one row, rounding exactly
 * as gguf-py does in fp32: (d * sc) * q - dmin * m, without fused multiply-add.
 */
void q2k_dequant_row(const q2k_block_t *row, int cols, float *out);
void q3k_dequant_row(const q3k_block_t *row, int cols, float *out);
void q4k_dequant_row(const q4k_block_t *row, int cols, float *out);
void q5k_dequant_row(const q5k_block_t *row, int cols, float *out);

/* Weights against fp32 activations, same shapes as q4_matmul_*. */
void q2kf_matmul_scalar(const q2k_block_t *w, int rows, int cols, const float *x, int n, float *y);
void q2kf_matmul_neon(const q2k_block_t *w, int rows, int cols, const float *x, int n, float *y,
                      q4_pool_t *pool);
void q3kf_matmul_scalar(const q3k_block_t *w, int rows, int cols, const float *x, int n, float *y);
void q3kf_matmul_neon(const q3k_block_t *w, int rows, int cols, const float *x, int n, float *y,
                      q4_pool_t *pool);
void q4kf_matmul_scalar(const q4k_block_t *w, int rows, int cols, const float *x, int n, float *y);
void q4kf_matmul_neon(const q4k_block_t *w, int rows, int cols, const float *x, int n, float *y,
                      q4_pool_t *pool);
void q5kf_matmul_scalar(const q5k_block_t *w, int rows, int cols, const float *x, int n, float *y);
void q5kf_matmul_neon(const q5k_block_t *w, int rows, int cols, const float *x, int n, float *y,
                      q4_pool_t *pool);

/*
 * Weights against int8-quantized activations (q8_quantize_*), same shapes as
 * q4q8_matmul_*. The NEON kernels first copy the activations into a private
 * layout with per-block sums (one malloc per call); if that allocation fails
 * they fall back to the scalar kernel.
 */
void q2k8_matmul_scalar(const q2k_block_t *w, int rows, int cols, const q8_block_t *xq, int n, float *y);
void q2k8_matmul_neon(const q2k_block_t *w, int rows, int cols, const q8_block_t *xq, int n,
                      float *y, q4_pool_t *pool);
void q3k8_matmul_scalar(const q3k_block_t *w, int rows, int cols, const q8_block_t *xq, int n, float *y);
void q3k8_matmul_neon(const q3k_block_t *w, int rows, int cols, const q8_block_t *xq, int n,
                      float *y, q4_pool_t *pool);
void q4k8_matmul_scalar(const q4k_block_t *w, int rows, int cols, const q8_block_t *xq, int n, float *y);
void q4k8_matmul_neon(const q4k_block_t *w, int rows, int cols, const q8_block_t *xq, int n,
                      float *y, q4_pool_t *pool);
void q5k8_matmul_scalar(const q5k_block_t *w, int rows, int cols, const q8_block_t *xq, int n, float *y);
void q5k8_matmul_neon(const q5k_block_t *w, int rows, int cols, const q8_block_t *xq, int n,
                      float *y, q4_pool_t *pool);

#endif
