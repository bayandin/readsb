// The slow parts of the 2.4 MHz demodulator with NEON functions (AArch64).
// The messages, statistics and gain decisions are exactly the same as with the C code in demod_2400.c.
//
// The C code does all steps for one position, then it goes to the next one. Here each step is a loop over many positions
// or messages, on a chunk of the samples that stays in the L1 cache (32 KB):
//
//   candidate_mask()    a quick filter: which positions can be the start of a preamble?
//   find_preambles()    the exact preamble test of demodulate2400() for these positions
//   hit_types()         the downlink formats: which phases can be a long or a short message?
//   slice_messages()    the bits and the CRCs of these messages
//   check_batch()       a quick check of the CRCs, it rejects almost all bad messages
//   next_message()      the other ones go to scoreModesMessage(), in the order of the positions
//   measure_noise()     the counters for the automatic gain
//
// Some NEON functions that are used here. A vector has 16 values of 8 bits, 8 of 16 bits or 4 of 32 bits:
//
//   vextq_u8(a, b, n)       values n to n + 15 of a and b together: for a and the next vector b, the values n positions later
//   vqaddq_u8, vqsubq_u8    + and -, but the results stay between 0 and 255
//   vcgeq_u8(a, b)          a >= b: all bits of the result are 1 where this is true, else 0
//   vpaddq_u8(a, b)         sums of neighbors: a[0] + a[1], a[2] + a[3], ... b[0] + b[1], ...
//   vpadalq_u16(a, b)       adds the sums of neighbors in b to the wider values in a
//   vaddvq_u32, vmaxvq_u8   sum and maximum of all values in a vector
//   vsriq_n_u32(a, b, 1)    keeps the highest bit of a, and puts b after it: (a & 0x80000000) | (b >> 1)
#include <arm_neon.h>

#define CAND_CHUNK 3072
#define CAND_WORDS (CAND_CHUNK / 64)

// ---- The filter ----
//
// With x = m / 128, rounded down and at most 255, this is the filter for the position m:
//
//   noise     = x[5] + x[8] + x[16] + x[17] + x[18];
//   phase4567 = x[9] + max(x[3] - x[2], 0);
//   phase8    = 2 * max(x[2] - x[3], 0);
//   preamble  = x[1] + x[4] + x[12] + max(phase4567, phase8) + abs(x[10] - x[11]) + 5;
//   pass      = preamble >= 1.8125 * noise && x[1] >= x[7] && x[12] >= x[14] && x[12] >= x[15];
//
// The values have 8 bits, so 16 positions fit in a vector. The filter must never lose a position that passes the exact
// test for a threshold of 58 (= 1.8125 * 32) or more, but it may keep a few that don't pass:
//
// - The exact test takes the largest sum of three, for the phases 4 and 5, 6 and 7, and 8. 'preamble' is at least as large.
// - Rounding makes 'preamble' too small, by less than 6. All values are integers: add 5.
// - Rounding makes the noise smaller. This only keeps more positions.
// - If a sum in 'preamble' is limited to 255, all sums that depend on it are 255 too, and the position passes.
// - The differences are wrong if a value of x is limited to 255, a signal at half of the full scale or more. Then
//   filter_loud() does the test again. filter_loud() is also for the lower thresholds.

static inline uint8x16_t filter_samples(const uint16_t *m) {
    return vqshrn_high_n_u16(vqshrn_n_u16(vld1q_u16(m), 7), vld1q_u16(m + 8), 7);
}

// One bit for each of 64 positions
static inline __attribute__((always_inline)) uint64_t pack_bits(const uint8x16_t *pass) {
    const uint8x16_t bit = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201ULL)); // 1, 2, 4, 8, ... 128, 1, 2, ...
    uint8x16_t a = vpaddq_u8(vandq_u8(pass[0], bit), vandq_u8(pass[1], bit));
    uint8x16_t b = vpaddq_u8(vandq_u8(pass[2], bit), vandq_u8(pass[3], bit));
    a = vpaddq_u8(a, b);
    return vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(a, a)), 0);
}

// The values for 16 positions that the filter needs at more than one offset
struct filter_values {
    uint8x16_t x, x1, x2, x3; // x[0], x[1], x[2], x[3]
    uint8x16_t sum_0_3; // x[0] + x[3]
    uint8x16_t max_0_1; // max(x[0], x[1])
};

static inline __attribute__((always_inline)) struct filter_values filter_values(uint8x16_t x, uint8x16_t next) {
    struct filter_values v = { .x = x, .x1 = vextq_u8(x, next, 1), .x2 = vextq_u8(x, next, 2), .x3 = vextq_u8(x, next, 3) };
    v.sum_0_3 = vqaddq_u8(v.x, v.x3);
    v.max_0_1 = vmaxq_u8(v.x, v.x1);
    return v;
}

// The value of a field n positions later. a: the values for these 16 positions, b: for the next 16
#define LATER(field, n) vextq_u8(a->field, b->field, n)

static inline __attribute__((always_inline)) uint8x16_t filter_precheck(const struct filter_values *a, const struct filter_values *b) {
    return vandq_u8(vcgeq_u8(a->x1, LATER(x, 7)), vcgeq_u8(LATER(x, 12), LATER(max_0_1, 14)));
}

static inline __attribute__((always_inline)) uint8x16_t filter_noise(const struct filter_values *a, const struct filter_values *b) {
    // x[5] + x[8] + x[16] + x[17] + x[18]
    return vqaddq_u8(LATER(sum_0_3, 5), vqaddq_u8(vqaddq_u8(b->x, b->x1), b->x2));
}

static inline __attribute__((always_inline)) uint8x16_t filter_test(const struct filter_values *a, const struct filter_values *b) {
    // noise * 1.8125 = noise + (noise + (noise + noise / 4) / 2) / 2
    uint8x16_t noise = filter_noise(a, b);
    uint8x16_t ref = vqaddq_u8(noise, vhaddq_u8(noise, vhaddq_u8(noise, vshrq_n_u8(noise, 2))));

    uint8x16_t phase4567 = vqaddq_u8(LATER(x, 9), vqsubq_u8(a->x3, a->x2));
    uint8x16_t phase8 = vqsubq_u8(a->x2, a->x3);
    phase8 = vqaddq_u8(phase8, phase8);

    uint8x16_t preamble = vqaddq_u8(vqaddq_u8(LATER(sum_0_3, 1), LATER(x, 12)), vdupq_n_u8(5));
    preamble = vqaddq_u8(preamble, vmaxq_u8(phase4567, phase8));
    preamble = vqaddq_u8(preamble, vabdq_u8(LATER(x, 10), LATER(x, 11)));
    return vandq_u8(vcgeq_u8(preamble, ref), filter_precheck(a, b));
}

_Static_assert(PREAMBLE_THRESHOLD_MIN >= 40 && PREAMBLE_THRESHOLD_DEFAULT >= 40,
        "the filter needs a preamble threshold of at least 40, build with -DDISABLE_DEMOD_NEON for less");

// The filter for 64 positions, for loud signals and for all thresholds from PREAMBLE_THRESHOLD_MIN (40) on.
// It has only sums on both sides: if the right side is limited to 255, the left side is too, or the position can't pass.
//
//   noise * 1.75 (from threshold 56 on) or 1.25 = ref
//   phase 4 to 7: x[1] + x[4] + x[9] + x[12] + x[3] + max(x[10], x[11]) + 5 >= ref + x[2] + min(x[10], x[11])
//   phase 8:      x[1] + x[4] + x[12] + 2 * x[2] + x[10] + 5               >= ref + 2 * x[3] + x[11]
static uint64_t filter_loud(const uint16_t *m, uint32_t threshold) {
    const int8x16_t half = vdupq_n_s8(threshold >= 56 ? -1 : -8); // shift right by 1, or by 8: 0
    uint8x16_t pass[4];
    for (uint32_t k = 0; k < 4; k++, m += 16) {
        const uint8x16_t next = filter_samples(m + 16);
        const struct filter_values va = filter_values(filter_samples(m), next), vb = filter_values(next, filter_samples(m + 32));
        const struct filter_values *a = &va, *b = &vb;
        uint8x16_t noise = filter_noise(a, b);
        uint8x16_t ref = vqaddq_u8(vqaddq_u8(noise, vshrq_n_u8(noise, 2)), vshlq_u8(noise, half));
        uint8x16_t x9 = LATER(x, 9), x10 = LATER(x, 10), x11 = LATER(x, 11), x12 = LATER(x, 12);
        uint8x16_t sum = vqaddq_u8(vqaddq_u8(LATER(sum_0_3, 1), x12), vdupq_n_u8(5));

        uint8x16_t left = vqaddq_u8(vqaddq_u8(sum, x9), vqaddq_u8(a->x3, vmaxq_u8(x10, x11)));
        uint8x16_t right = vqaddq_u8(ref, vqaddq_u8(a->x2, vminq_u8(x10, x11)));
        uint8x16_t left8 = vqaddq_u8(sum, vqaddq_u8(vqaddq_u8(a->x2, a->x2), x10));
        uint8x16_t right8 = vqaddq_u8(ref, vqaddq_u8(vqaddq_u8(a->x3, a->x3), x11));
        pass[k] = vandq_u8(vorrq_u8(vcgeq_u8(left, right), vcgeq_u8(left8, right8)), filter_precheck(a, b));
    }
    return pack_bits(pass);
}
#undef LATER

// Marks the positions from 0 to 'left' - 1 that pass the filter, at most one chunk: one bit for each position.
// Reads up to m[left + 94], in the trailing samples of the buffer.
static void candidate_mask(const uint16_t *m, uint32_t left, uint32_t threshold, uint64_t *mask) {
    const uint32_t words = left < CAND_CHUNK ? (left + 63) / 64 : CAND_WORDS;
    uint8x16_t next = filter_samples(m + 16);
    struct filter_values a = filter_values(filter_samples(m), next);
    for (uint32_t w = 0; w < words; w++, m += 64) {
        uint8x16_t pass[4], max = a.max_0_1;
        __builtin_prefetch(m + 320);
        __builtin_prefetch(m + 352);
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; k++) {
            const uint8x16_t x = next;
            next = filter_samples(m + 16 * k + 32);
            const struct filter_values b = filter_values(x, next);
            pass[k] = filter_test(&a, &b);
            max = vmaxq_u8(max, b.max_0_1);
            a = b;
        }
        mask[w] = pack_bits(pass);
        if (__builtin_expect(vmaxvq_u8(max) == 255 || threshold < 58, 0))
            mask[w] = filter_loud(m, threshold);
    }
}

// ---- The exact preamble test ----

// Tests the marked positions from 'from' up to 'to' - 1 of a chunk and returns the number of hits. Each hit is the position
// and the phases to try: bit 16 for the phases 4 and 5, bit 17 for 6 and 7, bit 18 for 8.
// There is no branch for the result of the test, it would be hard to predict: each position is written to the end of 'hits',
// but the end only moves if it passes.
static uint32_t find_preambles(const uint16_t *m, const uint64_t *mask, uint32_t from, uint32_t to, uint32_t threshold, uint32_t *hits) {
    uint32_t count = 0;
    for (uint32_t w = from / 64; w * 64 < to; w++) {
        uint64_t bits = mask[w];
        if (w == from / 64)
            bits &= ~0ULL << (from % 64);
        if (to - w * 64 < 64)
            bits &= ~(~0ULL << (to % 64));
        for (; bits; bits &= bits - 1) {
            const uint32_t position = w * 64 + __builtin_ctzll(bits);
            const uint16_t *pa = m + position;
            // the same names as in demodulate2400()
            const int32_t base_noise = pa[5] + pa[8] + pa[16] + pa[17] + pa[18];
            const int32_t ref_level = (base_noise * threshold) >> 5;
            const int32_t diff_2_3 = pa[2] - pa[3], sum_1_4 = pa[1] + pa[4], diff_10_11 = pa[10] - pa[11];
            const int32_t common3456 = sum_1_4 - diff_2_3 + pa[9] + pa[12];
            uint32_t phases = common3456 - diff_10_11 >= ref_level;
            phases |= (common3456 + diff_10_11 >= ref_level) << 1;
            phases |= (sum_1_4 + 2 * diff_2_3 + diff_10_11 + pa[12] >= ref_level) << 2;
            hits[count] = position | phases << 16;
            count += (pa[1] > pa[7]) & (pa[12] > pa[14]) & (pa[12] > pa[15]) & (phases != 0);
        }
    }
    return count;
}

// ---- Downlink formats ----

// Bit 0 for a long message, bit 1 for a short one, from the first 5 bits
static inline __attribute__((always_inline)) uint32_t message_type(int bit0, int bit1, int bit2, int bit3, int bit4) {
    const uint32_t df = (bit0 > 0) << 4 | (bit1 > 0) << 3 | (bit2 > 0) << 2 | (bit3 > 0) << 1 | (bit4 > 0);
    return (valid_df_long_bitset >> df & 1) | (valid_df_short_bitset >> df & 1) << 1;
}

// The messages to slice for each hit: for phase 4 + k, bit 2 * k is a long message and bit 2 * k + 1 a short one.
// These are the phases to try that have a valid downlink format. The same samples and functions as in slice_byte().
static void hit_types(const uint16_t *m, const uint32_t *hits, uint32_t count, uint16_t *types) {
    for (uint32_t i = 0; i < count; i++) {
        const uint16_t *p = m + (hits[i] & 0xffff) + 19;
        const uint32_t phases = hits[i] >> 16;
        uint32_t t = 0;
        if (phases & 1) {
            t |= message_type(slice_phase4(p + 0), slice_phase1(p + 3), slice_phase3(p + 5), slice_phase0(p + 8), slice_phase2(p + 10));
            t |= message_type(slice_phase0(p + 1), slice_phase2(p + 3), slice_phase4(p + 5), slice_phase1(p + 8), slice_phase3(p + 10)) << 2;
        }
        if (phases & 2) {
            t |= message_type(slice_phase1(p + 1), slice_phase3(p + 3), slice_phase0(p + 6), slice_phase2(p + 8), slice_phase4(p + 10)) << 4;
            t |= message_type(slice_phase2(p + 1), slice_phase4(p + 3), slice_phase1(p + 6), slice_phase3(p + 8), slice_phase0(p + 11)) << 6;
        }
        if (phases & 4)
            t |= message_type(slice_phase3(p + 1), slice_phase0(p + 4), slice_phase2(p + 6), slice_phase4(p + 8), slice_phase1(p + 11)) << 8;
        types[i] = t;
    }
}

// ---- Slicing ----
//
// 5 bits take 12 samples, and then the phase is the same again. In a row of 12 samples that starts with phase 0, the
// bits start at the samples 0, 2, 4, 7 and 9 and use slice_phase0, 2, 4, 1 and 3.
// Data that starts with another phase is on the same grid, some samples and bits later:
//
//   try_phase                          4   5   6   7   8
//   start of the grid from pa         15  20  13  18  11
//   bits of the grid before the data   2   0   3   1   4
//
// A job is the start of the grid in the chunk, and the bits before the data << 16.
#define GRID_JOB(start, bits) ((start) | (uint32_t) (bits) << 16)
static const uint32_t grid_jobs[5] = { GRID_JOB(15, 2), GRID_JOB(20, 0), GRID_JOB(13, 3), GRID_JOB(18, 1), GRID_JOB(11, 4) };

struct sliced_message {
    uint64_t first, last; // the message from the highest bit of 'first' on, the unused bits at the end are 0
    uint32_t crc;
};

// The next 20 bits of a message, from 4 rows of 12 samples
static inline __attribute__((always_inline)) uint32_t slice_20_bits(const uint16_t *m) {
    // Change rows to columns: s0 to s11 have the samples 0 to 11 of each row. The order of the rows is 0, 2, 1, 3.
    // Two columns are in one vector: s0 in the low half of s0_1, s1 in the high half.
    const uint16x8_t v0 = vld1q_u16(m), v1 = vld1q_u16(m + 8), v2 = vld1q_u16(m + 16); // rows 0 and 1
    const uint16x8_t v3 = vld1q_u16(m + 24), v4 = vld1q_u16(m + 32), v5 = vld1q_u16(m + 40); // rows 2 and 3
#define ZIP(half, a, b) vreinterpretq_u32_u16(vzip ## half ## q_u16(a, b))
    const uint32x4_t even0 = ZIP(1, v0, v3), even4 = ZIP(2, v0, v3), even8 = ZIP(1, v1, v4); // rows 0 and 2, 4 columns each
    const uint32x4_t odd0 = ZIP(2, v1, v4), odd4 = ZIP(1, v2, v5), odd8 = ZIP(2, v2, v5); // rows 1 and 3
#undef ZIP
#define ZIP(half, a, b) vreinterpretq_u16_u32(vzip ## half ## q_u32(a, b))
    const uint16x8_t s0_1 = ZIP(1, even0, odd0), s2_3 = ZIP(2, even0, odd0), s4_5 = ZIP(1, even4, odd4);
    const uint16x8_t s6_7 = ZIP(2, even4, odd4), s8_9 = ZIP(1, even8, odd8), s10_11 = ZIP(2, even8, odd8);
#undef ZIP

    // The slice_phase functions with the opposite sign: a bit is 1 if the result is negative, so the highest bit of the
    // result is the bit of the message. Each vector has this bit for the 4 rows.
    // (names: vmull = a * n, vmlal = sum + a * n, vmlsl = sum - a * n, with _high: for the high half of a)
    // All factors are in two registers, so that they don't have to be loaded again and again
    static const uint16_t factors[2][8] = { { 5, 6, 20, 16, 4, 15, 9, 14 }, { 7, 11, 18 } };
    const uint16x8_t f = vld1q_u16(factors[0]), g = vld1q_u16(factors[1]);
    // the factor of each position in f and g
    enum { TIMES_5, TIMES_6, TIMES_20, TIMES_16, TIMES_4, TIMES_15, TIMES_9, TIMES_14 };
    enum { TIMES_7, TIMES_11, TIMES_18 };
    uint32x4_t bit0, bit1, bit2, bit3, bit4;

    // slice_phase0(&s[0]) / 3 = 6 * s0 - 5 * s1 - s2
    bit0 = vmull_high_laneq_u16(s0_1, f, TIMES_5);
    bit0 = vmlsl_laneq_u16(bit0, vget_low_u16(s0_1), f, TIMES_6);
    bit0 = vaddw_u16(bit0, vget_low_u16(s2_3));

    // slice_phase2(&s[2]) = 16 * s2 + 5 * s3 - 20 * s4
    bit1 = vmull_laneq_u16(vget_low_u16(s4_5), f, TIMES_20);
    bit1 = vmlsl_laneq_u16(bit1, vget_low_u16(s2_3), f, TIMES_16);
    bit1 = vmlsl_high_laneq_u16(bit1, s2_3, f, TIMES_5);

    // slice_phase4(&s[4]) = 4 * s4 + 15 * s5 - 20 * s6 + s7
    bit2 = vmull_laneq_u16(vget_low_u16(s6_7), f, TIMES_20);
    bit2 = vmlsl_laneq_u16(bit2, vget_low_u16(s4_5), f, TIMES_4);
    bit2 = vmlsl_high_laneq_u16(bit2, s4_5, f, TIMES_15);
    bit2 = vsubw_high_u16(bit2, s6_7);

    // slice_phase1(&s[7]) = 14 * s7 - 5 * s8 - 9 * s9
    bit3 = vmull_laneq_u16(vget_low_u16(s8_9), f, TIMES_5);
    bit3 = vmlal_high_laneq_u16(bit3, s8_9, f, TIMES_9);
    bit3 = vmlsl_high_laneq_u16(bit3, s6_7, f, TIMES_14);

    // slice_phase3(&s[9]) = 7 * s9 + 11 * s10 - 18 * s11
    bit4 = vmull_high_laneq_u16(s10_11, g, TIMES_18);
    bit4 = vmlsl_high_laneq_u16(bit4, s8_9, g, TIMES_7);
    bit4 = vmlsl_laneq_u16(bit4, vget_low_u16(s10_11), g, TIMES_11);

    // collect the 5 bits of each row in its highest bits, then move the rows to their places: row 0 first
    uint32x4_t bits = vsriq_n_u32(bit3, bit4, 1);
    bits = vsriq_n_u32(bit2, bits, 1);
    bits = vsriq_n_u32(bit1, bits, 1);
    bits = vsriq_n_u32(bit0, bits, 1);
    bits = vandq_u32(bits, vdupq_n_u32(0xf8000000));
    static const int32_t shift[4] = { -12, -22, -17, -27 }; // to the right, for the rows 0, 2, 1, 3
    return vaddvq_u32(vshlq_u32(bits, vld1q_s32(shift)));
}

// Slices long or short messages and calculates their CRCs. jobs[count] must be valid.
//
// Each round slices message i, and at the same time it calculates the CRC of message i - 1: then the processor has something
// to do while it waits for the results of the other one. A step of 20 bits runs together with 2 bytes for the CRC.
static inline __attribute__((always_inline)) void slice_messages(const uint16_t *m, const uint32_t *jobs, uint32_t count, struct sliced_message *results, int is_long) {
    const uint32_t steps = is_long ? 6 : 3; // 120 bits, 60 bits
    const uint32_t unused = 128 - 8 * (is_long ? MODES_LONG_MSG_BYTES : MODES_SHORT_MSG_BYTES);
    unsigned __int128 message = 0; // from the highest bit on
    for (uint32_t i = 0; i <= count; i++) {
        const uint16_t *grid = m + (jobs[i] & 0xffff);
        const uint32_t before = jobs[i] >> 16;
        unsigned __int128 bits = 0;

        // The CRC is the XOR of the last 3 bytes and the table values for all data bytes before them, see modesChecksum().
        // The data bytes are the last ones of 2 * steps bytes: the zeros before them don't change the CRC.
        uint32_t crc = (uint32_t) (message >> unused) & 0xffffff;
        unsigned __int128 data = message >> (unused + 24) << (128 - 16 * steps);
        const uint32_t (*table)[16] = (const uint32_t (*)[16]) crc_nibble + 4 * steps;
#pragma GCC unroll 1
        for (uint32_t step = 0; step < steps; step++) {
            bits = bits << 20 | slice_20_bits(grid + 48 * step);

            const uint32_t two_bytes = (uint32_t) (data >> 112);
            data <<= 16;
            table -= 4;
            crc ^= table[3][two_bytes >> 12] ^ table[2][two_bytes >> 8 & 15] ^ table[1][two_bytes >> 4 & 15] ^ table[0][two_bytes & 15];
        }
        if (i)
            results[i - 1] = (struct sliced_message) { .first = message >> 64, .last = (uint64_t) message, .crc = crc };
        message = bits << (128 - 20 * steps + before) >> unused << unused;
    }
}

// ---- The quick check of the CRCs ----

// The score of most messages is -1 (unknown address) or -2 (bad CRC, not correctable). This finds almost all of them
// without scoreModesMessage(): the address or the syndrome must have its bit in a small bitmap.
struct reject_rule {
    const uint64_t *maybe; // 4096 bits, for the lowest 12 bits of the CRC
    uint32_t fix; // the CRC of a DF17 message with a wrong bit in the downlink format
    int score; // if the bit in 'maybe' is not set and the CRC is not 'fix'
};
static struct reject_rule reject_rules[32];

static void init_reject_rules() {
    static const uint64_t none[(1 << SYNDROME_BITS) / 64];
    static uint64_t all[(1 << SYNDROME_BITS) / 64];
    memset(all, 0xff, sizeof (all));
    _Static_assert(ICAO_MAYBE_BITS == SYNDROME_BITS, "one size for both bitmaps");
    for (int df = 0; df < 32; df++) {
        struct reject_rule r = { .maybe = all, .fix = ~0U, .score = -2 };
        switch (df) {
            case 0: case 4: case 5: case 16: case 20: case 21:
                r.maybe = icao_filter_maybe;
                r.score = -1;
                break;
            case 11:
                r.maybe = syndromes_short;
                break;
            case 17: case 18:
                r.maybe = syndromes_long;
                break;
            case 1: case 19: case 25:
#ifdef ENABLE_DF24
                if (df == 25)
                    break;
#endif
                r.maybe = none; // only valid as a DF17 message with a wrong bit
                break;
        }
        int diff = df ^ 17;
        if (diff && !(diff & (diff - 1)))
            r.fix = modesChecksumBitSyndrome(__builtin_clz(diff) - 27);
        reject_rules[df] = r;
    }
}

#define UNKNOWN_ADDRESS 1 // a message has an unknown address
#define CHECK_SCORE 2 // check the messages with scoreModesMessage()
static inline uint32_t check_message(const struct sliced_message *r) {
    const struct reject_rule *rule = &reject_rules[r->first >> 59];
    const uint32_t low = r->crc & ((1 << SYNDROME_BITS) - 1);
    const uint64_t word = __atomic_load_n(&rule->maybe[low / 64], __ATOMIC_RELAXED); // see icaoFilterAdd()
    // the first 7 bytes must not be 0: then the score is -2 for all types
    uint32_t maybe = (word >> (low % 64) & 1) | (r->crc == rule->fix) | (r->first >> 8 == 0);
    return (maybe ? CHECK_SCORE : 0) | (rule->score == -1 ? UNKNOWN_ADDRESS : 0);
}

// ---- Noise ----

// The pre-check of demodulate2400() for 8 positions: a byte of the result is 0xff if the position passes, else 0
static inline __attribute__((always_inline)) uint64_t precheck8(const uint16_t *p) {
    uint16x8_t p12 = vld1q_u16(p + 12);
    uint16x8_t ok = vandq_u16(vcgtq_u16(vld1q_u16(p + 1), vld1q_u16(p + 7)), vcgtq_u16(p12, vmaxq_u16(vld1q_u16(p + 14), vld1q_u16(p + 15))));
    return vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(ok)), 0);
}

#define NOISE_WINDOW 56

static inline __attribute__((always_inline)) uint32_t sum_window(const uint16_t *m) {
    uint32x4_t sum = vdupq_n_u32(0);
#pragma GCC unroll 7
    for (uint32_t k = 0; k < NOISE_WINDOW; k += 8)
        sum = vpadalq_u16(sum, vld1q_u16(m + k));
    return vaddvq_u32(sum);
}

struct noise_windows {
    uint32_t visited; // a position that the C loop visits
    uint32_t want; // the next window starts at the first visited position from here on
    uint32_t loudThreshold, lowThreshold, highThreshold; // for the sum of a window
    uint32_t loudEvents, lowSamples, highSamples;
};

// Measures the noise windows that start at a position up to 'limit'.
//
// The C loop measures a window at the first position it visits after the end of the previous window. It visits only
// some positions: from position x it goes to c + 1, where c is the first position from x to x + 9 that passes the
// pre-check, or to x + 10 if there is none.
// So after the last position before 'want' that passes, it goes on in steps of 10 up to the next one that passes.
static void measure_noise(struct noise_windows *n, const uint16_t *m, uint32_t limit) {
    uint32_t want = n->want, from = n->visited;
    while (want <= limit) {
        if (from < want) {
            // 'from' is one window before 'want': messages are longer than a window, so after a message it is behind 'want'.
            uint32_t back = 0; // how far 'want' is behind the position after the last pass, or behind 'from'
            uint64_t before = 0;
            while (back < NOISE_WINDOW && !(before = precheck8(m + want - 8 - back)))
                back += 8;
            if (before)
                back += __builtin_clzll(before) / 8;
            const uint32_t skip = (10 - back % 10) % 10; // to the next step of 10: 0 to 9
            // A pass at want + k means a visit at want + k + 1. This is only sooner for k up to skip - 2, at most 7.
            const uint64_t after = precheck8(m + want);
            const uint32_t next = after ? __builtin_ctzll(after) / 8 + 1 : 9;
            from = want + (next < skip ? next : skip);
        }
        if (from > limit)
            break;
        const uint32_t sum = sum_window(m + from);
        n->loudEvents += sum > n->loudThreshold;
        n->lowSamples += NOISE_WINDOW * (sum < n->lowThreshold);
        n->highSamples += NOISE_WINDOW * (sum < n->highThreshold);
        want = from + NOISE_WINDOW;
    }
    n->visited = from;
    n->want = want;
}

// ---- All steps together ----

#define HIT_BATCH 64 // hits to slice at a time
#define LONG 0
#define SHORT 1

struct demod_batch {
    const uint16_t *m;
    uint32_t mlen, threshold;
    uint32_t chunk; // start of the current chunk
    uint32_t hit, batch, batch_end, hit_count; // indexes in hits: next one, first and end of the batch, end
    struct noise_windows noise;

    uint32_t phase_count[8]; // preambles for each combination of phases
    uint32_t rejected_bad, rejected_unknown; // rejected preambles

    int score, phase; // the message that next_message() found
    unsigned char msg[MODES_LONG_MSG_BYTES];

    uint64_t mask[CAND_WORDS]; // one bit for each position of the chunk, see candidate_mask()
    uint32_t hits[CAND_CHUNK + 1]; // see find_preambles()

    // for the hits of the batch
    uint16_t types[HIT_BATCH]; // see hit_types()
    uint8_t states[HIT_BATCH]; // UNKNOWN_ADDRESS, CHECK_SCORE
    struct message_list {
        uint32_t count;
        uint16_t start[HIT_BATCH]; // index of the first message of a hit
        uint8_t hit[HIT_BATCH * 5 + 1]; // the hit of a message
        uint32_t jobs[HIT_BATCH * 5 + 1]; // see grid_jobs
        struct sliced_message results[HIT_BATCH * 5];
    } lists[2]; // LONG and SHORT
};

static void start_chunk(struct demod_batch *b, uint32_t chunk, uint32_t from) {
    const uint32_t left = b->mlen - chunk;
    b->chunk = chunk;
    candidate_mask(b->m + chunk, left, b->threshold, b->mask);
    b->hit_count = find_preambles(b->m + chunk, b->mask, from - chunk, left < CAND_CHUNK ? left : CAND_CHUNK, b->threshold, b->hits);
    b->hit = b->batch = b->batch_end = 0;
}

static void check_batch(struct demod_batch *b) {
    memset(b->states, 0, sizeof (b->states));
    for (uint32_t k = 0; k < 2; k++) {
        const struct message_list *list = &b->lists[k];
        for (uint32_t i = 0; i < list->count; i++)
            b->states[list->hit[i]] |= check_message(&list->results[i]);
    }
}

// Slices all messages of the next hits
static void slice_batch(struct demod_batch *b) {
    const uint16_t *m = b->m + b->chunk;
    const uint32_t *hits = b->hits + b->batch_end;
    const uint32_t left = b->hit_count - b->batch_end, n = left < HIT_BATCH ? left : HIT_BATCH;
    struct message_list *longs = &b->lists[LONG], *shorts = &b->lists[SHORT];
    b->batch = b->batch_end;
    b->batch_end += n;
    hit_types(m, hits, n, b->types);

    longs->count = shorts->count = 0;
    for (uint32_t i = 0; i < n; i++) {
        longs->start[i] = longs->count;
        shorts->start[i] = shorts->count;
        for (uint32_t types = b->types[i]; types; types &= types - 1) {
            const uint32_t type = __builtin_ctz(types);
            struct message_list *list = &b->lists[type % 2];
            list->jobs[list->count] = (hits[i] & 0xffff) + grid_jobs[type / 2];
            list->hit[list->count] = i;
            list->count++;
        }
    }
    longs->jobs[longs->count] = shorts->jobs[shorts->count] = 0;
    slice_messages(m, longs->jobs, longs->count, longs->results, 1);
    slice_messages(m, shorts->jobs, shorts->count, shorts->results, 0);
    check_batch(b);
}

// The best score of a hit: the same as score_phase() for all its phases
static int score_hit(struct demod_batch *b, uint32_t i) {
    const struct sliced_message *next[2] = { &b->lists[LONG].results[b->lists[LONG].start[i]], &b->lists[SHORT].results[b->lists[SHORT].start[i]] };
    int best = -2;
    for (uint32_t types = b->types[i]; types; types &= types - 1) {
        const uint32_t type = __builtin_ctz(types);
        const struct sliced_message *r = next[type % 2]++;
        const uint64_t words[2] = { __builtin_bswap64(r->first), __builtin_bswap64(r->last) };
        unsigned char msg[16];
        memcpy(msg, words, 16);
        const int score = scoreModesMessage(msg, type % 2 == SHORT ? MODES_SHORT_MSG_BITS : MODES_LONG_MSG_BITS);
        if (score > best) {
            best = score;
            b->phase = 4 + type / 2;
            memcpy(b->msg, msg, MODES_LONG_MSG_BYTES);
        }
    }
    return best;
}

// Finds the next message with a score of 0 or more that starts at position 'from' or later. Returns its position, or mlen.
static uint32_t next_message(struct demod_batch *b, uint32_t from) {
    // the last message can add an address to the filter
    if (b->hit < b->batch_end)
        check_batch(b);
    for (;;) {
        // inside the last message
        while (b->hit < b->batch_end && b->chunk + (b->hits[b->hit] & 0xffff) < from)
            b->hit++;
        while (b->hit < b->batch_end) {
            // most hits only have to be counted: one byte for each combination of phases, a batch has at most 64 hits
            uint64_t phases = 0;
            uint32_t i = b->hit - b->batch, unknown = 0;
            const uint32_t first = i, end = b->batch_end - b->batch, *hits = b->hits + b->batch;
            for (; i < end && !(b->states[i] & CHECK_SCORE); i++) {
                phases += 1ULL << (hits[i] >> 16) * 8;
                unknown += b->states[i]; // UNKNOWN_ADDRESS is 1
            }
            b->rejected_bad += i - first - unknown;
            b->rejected_unknown += unknown;
            for (uint32_t k = 1; k < 8; k++)
                b->phase_count[k] += phases >> (8 * k) & 0xff;
            b->hit = b->batch + i;
            if (i == end)
                break;
            // check this one with scoreModesMessage()
            b->hit++;
            b->phase_count[hits[i] >> 16]++;
            b->score = score_hit(b, i);
            if (b->score >= 0)
                return b->chunk + (hits[i] & 0xffff);
            if (b->score == -1)
                b->rejected_unknown++;
            else
                b->rejected_bad++;
        }
        if (b->batch_end < b->hit_count) {
            slice_batch(b);
            continue;
        }
        // the positions of this chunk are final: measure the noise while the samples are in the L1 cache
        const uint32_t end = b->chunk + CAND_CHUNK;
        if (end >= b->mlen)
            return b->mlen;
        if (Modes.autoGain)
            measure_noise(&b->noise, b->m, end - 1);
        start_chunk(b, end, from > end ? from : end);
    }
}
