#ifndef NEONCODER_Q4X4_H
#define NEONCODER_Q4X4_H

#include <stddef.h>

#include "q41.h"
#include "q4q8.h"

/*
 * Q4_0 weights repacked in groups of 4 rows. For each group and 32-weight
 * block: the 4 rows' fp16 scales, then 64 bytes where byte 16p + 4r + e is
 * byte 4p + e of row r's original block. A byte's low nibble is weight
 * 4p + e and its high nibble weight 16 + 4p + e, so one unpacked 16-byte
 * vector holds 4 consecutive weights of each of the 4 rows, which a
 * lane-broadcast dot product multiplies by 4 activations at once.
 */
typedef struct {
    __fp16 scale[4];
    uint8_t qs[64];
} q4x4_block_t;

_Static_assert(sizeof(q4x4_block_t) == 72, "q4x4_block_t is 4 Q4_0 blocks");

/* Bytes needed to repack a rows x cols Q4_0 matrix (rows must be a multiple of 4). */
size_t q4x4_bytes(int rows, int cols);

/* Repacks rows [r0, r1) (multiples of 4) of a Q4_0 matrix into dst (laid out for the whole matrix). */
void q4x4_repack(const q4_block_t *src, int rows, int cols, q4x4_block_t *dst, int r0, int r1);

/* Same result definition as q4q8_matmul_*, on repacked weights. */
void q4x4q8_matmul_neon(const q4x4_block_t *w, int rows, int cols, const q8_block_t *xq, int n,
                        float *y, q4_pool_t *pool);

/*
 * Up to 4 matrices with the same cols applied to the same activations in one
 * pool dispatch (e.g. Q/K/V), so threads synchronize once instead of per matrix.
 */
void q4x4q8_matmul_multi(int nmat, const q4x4_block_t *const *w, const int *rows, int cols,
                         const q8_block_t *xq, int n, float *const *y, q4_pool_t *pool);

/*
 * Q8_0 weights repacked the same way: per group of 4 rows and block, the 4
 * scales then 128 bytes where byte 16p + 4r + e is weight 4p + e of row r.
 */
typedef struct {
    __fp16 scale[4];
    int8_t qs[128];
} q8x4_block_t;

_Static_assert(sizeof(q8x4_block_t) == 136, "q8x4_block_t is 4 Q8_0 blocks");

size_t q8x4_bytes(int rows, int cols);
void q8x4_repack(const void *src_q8_0, int rows, int cols, q8x4_block_t *dst, int r0, int r1);
void q8x4q8_matmul_multi(int nmat, const q8x4_block_t *const *w, const int *rows, int cols,
                         const q8_block_t *xq, int n, float *const *y, q4_pool_t *pool);

/*
 * Q4_1 weights repacked in groups of 4 rows: per group and 32-weight block,
 * 4 fp16 scales, 4 fp16 mins, and 64 bytes of nibbles in the same layout as Q4_0.
 */
typedef struct {
    __fp16 scale[4];
    __fp16 min[4];
    uint8_t qs[64];
} q41x4_block_t;

_Static_assert(sizeof(q41x4_block_t) == 4 * sizeof(q41_block_t), "q41x4_block_t is 4 Q4_1 blocks");

size_t q41x4_bytes(int rows, int cols);
void q41x4_repack(const q41_block_t *src, int rows, int cols, q41x4_block_t *dst, int r0, int r1);
void q41x4q8_matmul_multi(int nmat, const q41x4_block_t *const *w, const int *rows, int cols,
                          const q8_block_t *xq, const float *xsum, int n, float *const *y, q4_pool_t *pool);

#endif
