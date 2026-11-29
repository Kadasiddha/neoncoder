#include "q4_dot.h"

float q4_dot_scalar(const q4_block_t *block, const float *acts) {
    float sum = 0.0f;
    for (int i = 0; i < Q4_BLOCK_BYTES; i++) {
        int lo = block->qs[i] & 0x0F;
        int hi = block->qs[i] >> 4;
        sum += (float)(lo - 8) * acts[i];
        sum += (float)(hi - 8) * acts[Q4_BLOCK_BYTES + i];
    }
    return sum * block->scale;
}
