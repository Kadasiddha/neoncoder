#ifndef NEONCODER_Q4_DOT_H
#define NEONCODER_Q4_DOT_H

#include <stdint.h>

/*
 * Block format: 16 bytes of packed 4-bit weights (32 values) + one fp32
 * scale. Unpack convention: value[i] for i in 0..15 is the low nibble of
 * byte i; value[16+i] for i in 0..15 is the high nibble of byte i. Both
 * kernels must agree on this ordering, and callers must order `acts` to
 * match it.
 */
#define Q4_BLOCK_WEIGHTS 32
#define Q4_BLOCK_BYTES 16

typedef struct {
    uint8_t qs[Q4_BLOCK_BYTES];
    float scale;
} q4_block_t;

float q4_dot_scalar(const q4_block_t *block, const float *acts);
float q4_dot_neon(const q4_block_t *block, const float *acts);

#endif
