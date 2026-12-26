// UC8 conversion with NEON functions (AArch64), the results are the same as with the C code in convert.c.
//
// A sample has two bytes, I and Q. A byte b is as far from the center (127.5) as 255 - b, so 128 x 128 magnitudes are
// enough instead of 256 x 256. This table has 32 KB instead of 128 KB and stays in the caches.
#include <arm_neon.h>

static uint16_t *uc8_folded;

static bool init_uc8_lookup() {
    if (uc8_folded)
        return true;

    uc8_folded = cmalloc(sizeof (uint16_t) * 128 * 128);
    if (!uc8_folded) {
        fprintf(stderr, "can't allocate UC8 conversion lookup table\n");
        return false;
    }

    for (int q = 0; q < 128; q++) {
        for (int i = 0; i < 128; i++)
            uc8_folded[q * 128 + i] = uc8_magnitude(q + 128, i + 128);
    }

    return true;
}

// The table lookup for one sample. lookup_offsets() and lookup_magnitudes() do the same for 8 samples.
static inline uint32_t folded_magnitude(uint16_t iq) {
    // distance from the center: b - 128 from 128 on, else 127 - b
    uint32_t i = iq & 0xff, q = iq >> 8;
    i = i >= 128 ? i - 128 : 127 - i;
    q = q >= 128 ? q - 128 : 127 - q;
    return uc8_folded[q * 128 + i];
}

// Offsets in the table in bytes, plus 32768: (128 + q) * 256 + (128 + i) * 2, with the distances q and i from above.
// 128 + distance is max(b, 255 - b), and 255 - b is the same as ~b. The high byte of each offset comes from Q and the
// low byte from I, times 2: shifted left by 1, this also removes the 128.
static inline uint16x8_t lookup_offsets(const uint16_t *in) {
    const int8x16_t shift = vreinterpretq_s8_u16(vdupq_n_u16(0x0001)); // low bytes: 1, high bytes: 0
    const uint8x16_t bytes = vreinterpretq_u8_u16(vld1q_u16(in));
    return vreinterpretq_u16_u8(vshlq_u8(vmaxq_u8(bytes, vmvnq_u8(bytes)), shift));
}

// NEON has no lookup for a table of this size: load the magnitudes one by one, and put 4 of them together in a register
static inline __attribute__((always_inline)) uint16x8_t lookup_magnitudes(uint16x8_t offsets) {
    const char *table = (const char *) uc8_folded - 32768;
#define LOOKUP(k) ((uint64_t) *(const uint16_t *) (table + vgetq_lane_u16(offsets, k)))
    uint64_t low = LOOKUP(0) | LOOKUP(1) << 16 | (LOOKUP(2) | LOOKUP(3) << 16) << 32;
    uint64_t high = LOOKUP(4) | LOOKUP(5) << 16 | (LOOKUP(6) | LOOKUP(7) << 16) << 32;
#undef LOOKUP
    return vreinterpretq_u16_u64(vcombine_u64(vcreate_u64(low), vcreate_u64(high)));
}

// Writes the magnitudes of n samples. Adds them to sum_level and their squares to sum_power.
static void convert_uc8_neon(const uint16_t *in, uint16_t *out, unsigned n, uint64_t *sum_level, uint64_t *sum_power) {
    if (n >= 40) {
        uint64x2_t level = vdupq_n_u64(0), power = vdupq_n_u64(0);
        // always one vector ahead: then the lookups don't have to wait for their offsets
        uint16x8_t offsets = lookup_offsets(in);
        for (; n >= 40; n -= 32) {
            __builtin_prefetch(in + 512);
#pragma GCC unroll 4
            for (unsigned k = 0; k < 4; k++) {
                in += 8;
                const uint16x8_t next = lookup_offsets(in);
                const uint16x8_t mag = lookup_magnitudes(offsets);
                offsets = next;
                vst1q_u16(out, mag);
                out += 8;
                level = vpadalq_u32(level, vpaddlq_u16(mag));
                power = vpadalq_u32(power, vmull_u16(vget_low_u16(mag), vget_low_u16(mag)));
                power = vpadalq_u32(power, vmull_high_u16(mag, mag));
            }
        }
        *sum_level += vaddvq_u64(level);
        *sum_power += vaddvq_u64(power);
    }
    for (; n; n--) {
        const uint32_t mag = folded_magnitude(*in++);
        *out++ = mag;
        *sum_level += mag;
        *sum_power += mag * mag;
    }
}
