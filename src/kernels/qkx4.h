#ifndef NEONCODER_QKX4_H
#define NEONCODER_QKX4_H

#include <stddef.h>
#include <stdint.h>

#include "q6k.h"
#include "qk.h"

/*
 * Q4_K, Q5_K and Q6_K weights repacked in groups of 4 rows, for the
 * int8-activation kernels. One repacked block holds the same super-block (256
 * weights) of the 4 rows and has exactly the size of the 4 original blocks, so
 * a matrix can be repacked in place.
 *
 * In all three layouts the quantized weights of each 64-weight quarter P of the
 * super-block form 8 vectors of 16 bytes; byte 4r + e of vector v (0..7)
 * holds row r's weight 64P + 4v + e (low nibble / low field) and weight
 * 64P + 32 + 4v + e (high nibble / high field). An unpacked vector therefore
 * holds 4 consecutive weights of each of the 4 rows, which a lane-broadcast
 * dot product multiplies by 4 activations at once.
 */

/*
 * Q4_K: 64 bytes of scales, then the nibbles (row r's original qs[32P + l]
 * lands at qs[128P + 16 * (l / 4) + 4r + l % 4], unchanged).
 *
 * The 6-bit scale sc_j and min m_j of sub-block j (32 weights) of each row
 * are stored as values V(k, i), k = 0..3, i = 4 * (j % 4) + r: k = 0 holds
 * sc_0..3, k = 1 sc_4..7, k = 2 m_0..3, k = 3 m_4..7. Their low 4 bits are
 * nibbles of lo[]: lo[i] = V(0, i) | V(1, i) << 4, lo[16 + i] = V(2, i) |
 * V(3, i) << 4 (low 4 bits each); their top 2 bits are bit fields of hi[]:
 * bits 2k..2k+1 of hi[i] are the top 2 bits of V(k, i).
 */
typedef struct {
    __fp16 d[4];
    __fp16 dmin[4];
    uint8_t lo[32];
    uint8_t hi[16];
    uint8_t qs[512];
} q4kx4_block_t;

_Static_assert(sizeof(q4kx4_block_t) == 4 * sizeof(q4k_block_t), "q4kx4_block_t is 4 Q4_K blocks");

/*
 * Q5_K: same scales and qs layout as Q4_K, plus qh[128] where byte 4r + e of
 * vector v (0..7) holds row r's qh[4v + e] (bits 0..7 are the fifth bit of
 * weight 4v + e in sub-blocks 0..7).
 */
typedef struct {
    __fp16 d[4];
    __fp16 dmin[4];
    uint8_t lo[32];
    uint8_t hi[16];
    uint8_t qh[128];
    uint8_t qs[512];
} q5kx4_block_t;

_Static_assert(sizeof(q5kx4_block_t) == 4 * sizeof(q5k_block_t), "q5kx4_block_t is 4 Q5_K blocks");

/*
 * Q6_K: d of each row, the 16 int8 sub-block scales (16 weights each) as
 * sc[4j + r], then the 6-bit values. Each value is stored as q ^ 32 (so that
 * reading the 6 bits as a signed number gives q - 32): its low 4 bits in
 * nibbles of ql (laid out as described above), its top 2 bits in qh. qh has
 * 4 vectors per quarter P; byte 4r + e of vector u (0..3) holds the top 2
 * bits of row r's weights, at bits 0-1: 64P + 4u + e; bits 2-3:
 * 64P + 4(u + 4) + e; bits 4-5: 64P + 32 + 4(u + 4) + e; bits 6-7:
 * 64P + 32 + 4u + e. The kernel builds (q - 32) * 4 in each byte with two
 * shift-insert instructions per vector and divides d by 4 instead.
 */
typedef struct {
    __fp16 d[4];
    int8_t sc[64];
    uint8_t ql[512];
    uint8_t qh[256];
} q6kx4_block_t;

_Static_assert(sizeof(q6kx4_block_t) == 4 * sizeof(q6k_block_t), "q6kx4_block_t is 4 Q6_K blocks");

/* Bytes of a repacked rows x cols matrix (rows a multiple of 4): the same as the original. */
size_t q4kx4_bytes(int rows, int cols);
size_t q5kx4_bytes(int rows, int cols);
size_t q6kx4_bytes(int rows, int cols);

/*
 * Repacks rows [r0, r1) (multiples of 4) of a matrix into dst, laid out for
 * the whole matrix. src and dst must not overlap (in-place repacking copies
 * each group aside first).
 */
void q4kx4_repack(const q4k_block_t *src, int rows, int cols, q4kx4_block_t *dst, int r0, int r1);
void q5kx4_repack(const q5k_block_t *src, int rows, int cols, q5kx4_block_t *dst, int r0, int r1);
void q6kx4_repack(const q6k_block_t *src, int rows, int cols, q6kx4_block_t *dst, int r0, int r1);

/*
 * Per int8 activation block: scale * sum(qs), which the Q4_K / Q5_K kernels
 * need for the min term. out receives nblocks floats.
 */
void q8_block_sums(const q8_block_t *xq, size_t nblocks, float *out);

/*
 * y = W x against int8-quantized activations (q8_quantize_*), like
 * q4x4q8_matmul_multi: up to 4 matrices with the same cols applied to the same
 * activations in one pool dispatch. The Q4_K / Q5_K kernels also take the block
 * sums of xq (q8_block_sums over n * cols / 32 blocks). Each (row, token) output
 * is computed by the same operations whatever the token count, tile or thread
 * count, so a batch is bitwise equal to its tokens evaluated one at a time.
 */
void q4kx4q8_matmul_multi(int nmat, const q4kx4_block_t *const *w, const int *rows, int cols,
                          const q8_block_t *xq, const float *xsum, int n, float *const *y, q4_pool_t *pool);
void q5kx4q8_matmul_multi(int nmat, const q5kx4_block_t *const *w, const int *rows, int cols,
                          const q8_block_t *xq, const float *xsum, int n, float *const *y, q4_pool_t *pool);
void q6kx4q8_matmul_multi(int nmat, const q6kx4_block_t *const *w, const int *rows, int cols,
                          const q8_block_t *xq, int n, float *const *y, q4_pool_t *pool);

#endif
