#ifndef NEONCODER_LANE_DOT_H
#define NEONCODER_LANE_DOT_H

#include <arm_neon.h>

/*
 * acc[r] += dot(the 4 int8 weights in bytes 4r..4r+3 of w, the 4 activations
 * in 32-bit lane p of a). With SDOT this is one instruction; without it (e.g.
 * -mcpu=cortex-a72) a widening multiply against the broadcast lane gives the
 * same exact integer sums.
 */
#if defined(__ARM_FEATURE_DOTPROD)
#define LANE_DOT(acc, w, a, p) vdotq_laneq_s32(acc, w, a, p)
#else
static inline int32x4_t lane_dot_bcast(int32x4_t acc, int8x16_t w, int32x4_t bcast) {
    int8x16_t ab = vreinterpretq_s8_s32(bcast);
    int32x4_t lo = vpaddlq_s16(vmull_s8(vget_low_s8(w), vget_low_s8(ab)));
    int32x4_t hi = vpaddlq_s16(vmull_s8(vget_high_s8(w), vget_high_s8(ab)));
    return vaddq_s32(acc, vpaddq_s32(lo, hi));
}
#define LANE_DOT(acc, w, a, p) lane_dot_bcast(acc, w, vdupq_laneq_s32(vreinterpretq_s32_s8(a), p))
#endif

#endif
