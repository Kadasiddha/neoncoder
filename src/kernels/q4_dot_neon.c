#include <arm_neon.h>
#include "q4_dot.h"

/*
 * Unpacks 16 bytes into 32 4-bit values (see q4_dot.h for ordering),
 * widens to float32, and does 8 lanes of multiply-accumulate against
 * `acts` at a time.
 */
float q4_dot_neon(const q4_block_t *block, const float *acts) {
    uint8x16_t raw = vld1q_u8(block->qs);
    uint8x16_t lo_nib = vandq_u8(raw, vdupq_n_u8(0x0F));
    uint8x16_t hi_nib = vshrq_n_u8(raw, 4);

    int16x8_t lo_s16_0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(lo_nib)));
    int16x8_t lo_s16_1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(lo_nib)));
    int16x8_t hi_s16_0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(hi_nib)));
    int16x8_t hi_s16_1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(hi_nib)));

    int16x8_t eight = vdupq_n_s16(8);
    lo_s16_0 = vsubq_s16(lo_s16_0, eight);
    lo_s16_1 = vsubq_s16(lo_s16_1, eight);
    hi_s16_0 = vsubq_s16(hi_s16_0, eight);
    hi_s16_1 = vsubq_s16(hi_s16_1, eight);

    float32x4_t acc = vdupq_n_f32(0.0f);

#define MLA_HALF(s16vec, act_off)                                           \
    do {                                                                    \
        int32x4_t lo32 = vmovl_s16(vget_low_s16(s16vec));                   \
        int32x4_t hi32 = vmovl_s16(vget_high_s16(s16vec));                  \
        float32x4_t lof = vcvtq_f32_s32(lo32);                              \
        float32x4_t hif = vcvtq_f32_s32(hi32);                              \
        acc = vmlaq_f32(acc, lof, vld1q_f32(acts + (act_off)));             \
        acc = vmlaq_f32(acc, hif, vld1q_f32(acts + (act_off) + 4));         \
    } while (0)

    MLA_HALF(lo_s16_0, 0);
    MLA_HALF(lo_s16_1, 8);
    MLA_HALF(hi_s16_0, 16);
    MLA_HALF(hi_s16_1, 24);

#undef MLA_HALF

    return vaddvq_f32(acc) * block->scale;
}
