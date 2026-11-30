#ifndef NEONCODER_Q4_DOT_H
#define NEONCODER_Q4_DOT_H

#include <stdint.h>

/*
 * Block format, byte-compatible with GGUF Q4_0: an fp16 scale followed by
 * 16 bytes of packed 4-bit weights (32 values), 18 bytes total. Weight value
 * is (q - 8) * scale. Unpack convention: value[i] for i in 0..15 is the low
 * nibble of byte i; value[16+i] is the high nibble of byte i. Both kernels
 * must agree on this ordering, and callers must order `acts` to match it.
 */
#define Q4_BLOCK_WEIGHTS 32
#define Q4_BLOCK_BYTES 16

typedef struct {
    __fp16 scale;
    uint8_t qs[Q4_BLOCK_BYTES];
} q4_block_t;

_Static_assert(sizeof(q4_block_t) == 18, "q4_block_t must match the GGUF Q4_0 layout");

float q4_dot_scalar(const q4_block_t *block, const float *acts);
float q4_dot_neon(const q4_block_t *block, const float *acts);

#endif
