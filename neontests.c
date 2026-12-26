// Part of readsb, a Mode-S/ADSB/TIS message decoder.
//
// neontests.c - tests for the NEON code
//
// Compares each step of convert_neon.h and demod_neon.h with simple code for random signals. Then compares the whole way
// from the samples of the receiver to the decoded messages with the C code, see neontests_c.c.
// neontests [rounds] [seed]
//
// This file is free software: you may copy, redistribute and/or modify it
// under the terms of the GNU General Public License as published by the
// Free Software Foundation, either version 2 of the License, or (at your
// option) any later version.
//
// This file is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.

#include "readsb.h"

struct _Modes Modes;
struct _Threads Threads;

// The demodulator gets its messages here and passes the good ones on. Both versions write to their own list.
enum { MAX_MESSAGES = 4000 };
struct received_messages {
    uint32_t count;
    struct modesMessage messages[MAX_MESSAGES];
};
static struct received_messages *received;
struct modesMessage *netGetMM(struct messageBuffer *buf) {
    MODES_NOTUSED(buf);
    struct modesMessage *mm = &received->messages[received->count];
    memset(mm, 0, sizeof (*mm));
    return mm;
}
void netUseMessage(struct modesMessage *mm) {
    if (mm->msgbits == MODES_SHORT_MSG_BITS)
        memset(mm->msg + MODES_SHORT_MSG_BYTES, 0, MODES_LONG_MSG_BYTES - MODES_SHORT_MSG_BYTES); // not part of the message
    if (received->count < MAX_MESSAGES - 1)
        received->count++;
}

// The tested files need these, but the tests don't use them
void netDrainMessageBuffers(void) { }
int64_t receiveclock_ms_elapsed(int64_t t1, int64_t t2) { return (t2 - t1) / 12000; }
char *sprint_uuid1(uint64_t id1, char *p) { MODES_NOTUSED(id1); return p; }
void setExit(int arg) { exit(arg); }
void printACASInfoShort(uint32_t addr, unsigned char *MV, struct aircraft *a, struct modesMessage *mm, int64_t now) {
    MODES_NOTUSED(addr); MODES_NOTUSED(MV); MODES_NOTUSED(a); MODES_NOTUSED(mm); MODES_NOTUSED(now);
}

#ifndef DEMOD_NEON

int main() {
    printf("neontests: this build has no NEON code\n");
    return 0;
}

#else

#include "demod_2400.c"
#include "convert.c"

// neontests_c.c
void demodulate2400_c(struct mag_buf *mag);
void reset_demodulator_c(void);
iq_convert_fn init_converter_c(input_format_t format, double sample_rate, int filter_dc, struct converter_state **out_state);
void cleanup_converter_c(struct converter_state **state);

static int errors;
static void check(int ok, const char *what) {
    if (!ok && errors++ < 20)
        printf("neontests: FAIL: %s\n", what);
}

static uint64_t random_state;
static uint32_t rnd(uint32_t limit) { // 0 to limit - 1
    random_state ^= random_state << 13;
    random_state ^= random_state >> 7;
    random_state ^= random_state << 17;
    return (uint32_t) (random_state >> 16) % limit;
}

enum { SAMPLES = 3 * CAND_CHUNK, TRAILING = 400 };
static uint16_t samples[SAMPLES + TRAILING];
static uint16_t *lookup; // the table of convert_uc8_nodc()

static uint32_t threshold;

// The three values that demodulate2400() compares with the noise
struct preamble_levels { int noise, phase45, phase67, phase8; };
static struct preamble_levels preamble_levels(const uint16_t *p) {
    const int common = p[1] + p[4] - p[2] + p[3] + p[9] + p[12], d = p[10] - p[11];
    return (struct preamble_levels) { (p[5] + p[8] + p[16] + p[17] + p[18]) * (int) threshold >> 5,
        common - d, common + d, p[1] + p[4] + 2 * (p[2] - p[3]) + d + p[12] };
}

// Preambles that are exactly at the limit, or 1 below it. The low bits have the largest rounding errors for the filter.
static void limit_samples() {
    for (uint32_t i = 0; i < SAMPLES; i += 20 + rnd(20)) {
        uint16_t *p = samples + i;
        const uint32_t level = 1 + rnd(60);
        for (uint32_t k = 0; k < 19; k++)
            p[k] = 128 * rnd(level) + (k == 1 || k == 4 || k == 9 || (rnd(2) && (k == 2 || k == 3 || k == 10 || k == 11)) ? 127 : 0);
        p[7] = p[12] = p[14] = p[15] = 0;
        const struct preamble_levels a = preamble_levels(p);
        int best = a.phase45 > a.phase67 ? a.phase45 : a.phase67;
        if (a.phase8 > best)
            best = a.phase8;
        if (a.noise > best)
            p[12] = a.noise - best - (rnd(4) == 0);
    }
}

// Noise and pulses of many levels, also at the limits of 8, 15 and 16 bits
static void random_samples() {
    static const uint32_t limits[3] = { PREAMBLE_THRESHOLD_DEFAULT, PREAMBLE_THRESHOLD_DEFAULT + 9, PREAMBLE_THRESHOLD_MAX };
    const uint32_t range = rnd(3);
    threshold = range ? PREAMBLE_THRESHOLD_MIN + rnd(limits[range] - PREAMBLE_THRESHOLD_MIN + 1) : limits[0];
    static const uint8_t preamble[19] = { 0, 9, 6, 7, 9, 1, 1, 1, 1, 9, 8, 7, 9, 1, 1, 1, 2, 2, 2 };
    const uint32_t kind = rnd(9), level = 16u << rnd(13);
    for (uint32_t i = 0; i < SAMPLES + TRAILING; i++) {
        uint32_t v = rnd(level);
        switch (kind) {
            case 0: v = rnd(8) ? v : 32640 + rnd(32896); break;
            case 1: v = 32340 + rnd(600); break;
            case 2: v = (i / 3 % 5 < 2 ? level : level / 3) + v / 4; break;
            case 3: v = rnd(3) ? 65535 : rnd(3); break;
            case 4: v = 128 * rnd(20) + (rnd(2) ? 127 : 0); break; // rounding in the filter
            case 5: case 6: v = preamble[i % 19] * level / 16 + v / 5; break;
        }
        samples[i] = v > 65535 ? 65535 : v;
    }
    if (kind == 8)
        limit_samples();
}

static int precheck(const uint16_t *p) {
    return p[1] > p[7] && p[12] > p[14] && p[12] > p[15];
}

static void test_convert() {
    enum { N = 3000 };
    static uint16_t in[N], out[N + 8];
    const uint32_t n = rnd(4) ? rnd(N + 1) : rnd(40), range = 1u << rnd(9);
    uint64_t level[2] = { 5, 5 }, power[2] = { 7, 7 }; // the function adds to these values
    for (uint32_t i = 0; i < n; i++)
        in[i] = (128 - range / 2 + rnd(range)) | (128 - range / 2 + rnd(range)) << 8;
    memset(out, 0x55, sizeof (out));
    convert_uc8_neon(in, out, n, &level[0], &power[0]);
    int ok = 1;
    for (uint32_t i = 0; i < n; i++) {
        const uint16_t mag = lookup[in[i]];
        ok &= out[i] == mag;
        level[1] += mag;
        power[1] += (uint32_t) mag * mag;
    }
    for (uint32_t i = n; i < N + 8; i++)
        ok &= out[i] == 0x5555;
    check(ok, "convert_uc8_neon: magnitudes");
    check(level[0] == level[1] && power[0] == power[1], "convert_uc8_neon: sums");
}

static void test_preambles() {
    static uint64_t mask[CAND_WORDS + 1];
    static uint32_t hits[CAND_CHUNK + 1];
    const uint32_t left = rnd(2) ? CAND_CHUNK + rnd(99) : rnd(CAND_CHUNK + 1), end = left < CAND_CHUNK ? left : CAND_CHUNK;
    const uint32_t from = rnd(2) ? 0 : rnd(end + 1);
    mask[(end + 63) / 64] = 0x123456789abcdefULL;
    candidate_mask(samples, left, threshold, mask);
    check(mask[(end + 63) / 64] == 0x123456789abcdefULL, "candidate_mask: wrote too much");
    const uint32_t count = find_preambles(samples, mask, from, end, threshold, hits);
    uint32_t n = 0;
    int ok = 1;
    for (uint32_t i = 0; i < end; i++) {
        const uint16_t *p = samples + i;
        const struct preamble_levels a = preamble_levels(p);
        const uint32_t phases = (a.phase45 >= a.noise ? 1 : 0) | (a.phase67 >= a.noise ? 2 : 0) | (a.phase8 >= a.noise ? 4 : 0);
        const int marked = mask[i / 64] >> (i % 64) & 1;
        if (precheck(p) && phases) {
            check(marked, "candidate_mask: lost a preamble");
            if (i >= from) {
                ok &= n < count && hits[n] == (i | phases << 16);
                n++;
            }
        }
        // A filter that marks everything is correct, but useless. It rounds and its sums end at 255 * 128, so check this
        // only for weak signals that are far from a preamble.
        int all = 0;
        for (uint32_t k = 0; k < 19; k++)
            all += p[k];
        const int noise = p[5] + p[8] + p[16] + p[17] + p[18], more = 128 * 20 + 2 * abs(p[10] - p[11]);
        if (all < 14000 && a.phase45 + more < noise && a.phase67 + more < noise && a.phase8 + more < noise)
            check(!marked, "candidate_mask: marked a position that is far from a preamble");
    }
    check(ok && n == count, "find_preambles");
}

// All values of a sample, once in the loop with vectors and once in the loop for the rest
static void test_convert_all() {
    enum { N = 65536 };
    static uint16_t in[N + 8], out[N + 8], rest[8];
    uint64_t sums[2] = { 0, 0 };
    int ok = 1;
    for (uint32_t i = 0; i < N + 8; i++)
        in[i] = i;
    convert_uc8_neon(in, out, N + 8, &sums[0], &sums[1]);
    for (uint32_t i = 0; i < N; i++) {
        if (i % 8 == 0)
            convert_uc8_neon(in + i, rest, 8, &sums[0], &sums[1]);
        ok &= out[i] == lookup[i] && rest[i % 8] == lookup[i];
    }
    check(ok, "convert_uc8_neon: all values");
}

static uint32_t sum_56(uint32_t pa) {
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 56; i++)
        sum += samples[pa + i];
    return sum;
}

// The noise measurement of the C code in demodulate2400(), with some messages to skip
static void test_noise() {
    const uint32_t n = 1 + rnd(SAMPLES), messages = rnd(2) ? 0 : 1 + rnd(200);
    // the sums of three windows as thresholds: then the counters change if a window is at a wrong position
    struct noise_windows w = { .loudThreshold = sum_56(rnd(n)), .lowThreshold = sum_56(rnd(n)), .highThreshold = sum_56(rnd(n)) };
    uint32_t loud = 0, low = 0, high = 0, progress = 0, chunk = rnd(4000);
    for (uint32_t pa = 0; pa < n; pa++) {
        if (pa >= progress) {
            const uint32_t sum = sum_56(pa);
            loud += sum > w.loudThreshold;
            low += 56 * (sum < w.lowThreshold);
            high += 56 * (sum < w.highThreshold);
            progress = pa + 56;
        }
        uint32_t k = 0;
        while (k < 10 && !precheck(samples + pa + k))
            k++;
        if (k == 10) {
            pa += 9;
            continue;
        }
        pa += k;
        // next_message() measures the noise in chunks
        if (pa < n && rnd(9) == 0 && chunk <= pa) {
            measure_noise(&w, samples, chunk);
            chunk = pa + rnd(4000);
        }
        if (pa < n && messages && rnd(messages) == 0) {
            const uint32_t skip = rnd(2) ? 56 * 8 / 4 : 112 * 8 / 4;
            measure_noise(&w, samples, pa);
            w.visited = pa + skip + 1;
            pa += skip;
            if (chunk < pa)
                chunk = pa;
        }
    }
    measure_noise(&w, samples, n - 1);
    check(w.loudEvents == loud && w.lowSamples == low && w.highSamples == high, "measure_noise");
}

// The first bits of a message for try_phase 4 to 8. Each bit has 2.4 samples = 12 / 5.
static void slice_bits(const uint16_t *pa, uint32_t try_phase, uint32_t bits, uint8_t *msg) {
    memset(msg, 0, MODES_LONG_MSG_BYTES);
    for (uint32_t k = 0; k < bits; k++) {
        const uint32_t t = 19 * 5 + try_phase + 12 * k; // in 1/5 of a sample
        const uint16_t *m = pa + t / 5;
        const int results[5] = { slice_phase0(m), slice_phase1(m), slice_phase2(m), slice_phase3(m), slice_phase4(m) };
        msg[k / 8] |= (results[t % 5] > 0) << (7 - k % 8);
    }
}

// The CRC bit by bit
static uint32_t slow_crc(const uint8_t *msg, uint32_t bytes) {
    uint32_t crc = 0;
    for (uint32_t k = 0; k < 8 * (bytes - 3); k++) {
        crc ^= (uint32_t) (msg[k / 8] >> (7 - k % 8) & 1) << 23;
        crc = (crc << 1 & 0xffffff) ^ (crc >> 23 ? 0xfff409 : 0);
    }
    return crc ^ msg[bytes - 3] << 16 ^ msg[bytes - 2] << 8 ^ msg[bytes - 1];
}

static void test_messages() {
    static uint32_t hits[HIT_BATCH], jobs[HIT_BATCH * 5 + 1];
    static uint16_t types[HIT_BATCH];
    static struct sliced_message longs[HIT_BATCH * 5], shorts[HIT_BATCH * 5];
    const uint32_t n = 1 + rnd(HIT_BATCH), count = rnd(8) ? 5 * n : rnd(5 * n);
    for (uint32_t i = 0; i < n; i++)
        hits[i] = rnd(CAND_CHUNK) | (1 + rnd(7)) << 16;
    for (uint32_t i = 0; i < 5 * n; i++)
        jobs[i] = (hits[i / 5] & 0xffff) + grid_jobs[i % 5];
    jobs[count] = 0;
    hit_types(samples, hits, n, types);
    slice_messages(samples, jobs, count, longs, 1);
    slice_messages(samples, jobs, count, shorts, 0);
    for (uint32_t i = 0; i < 5 * n; i++) {
        const uint32_t phase = i % 5, phases = hits[i / 5] >> 16;
        uint8_t msg[16] = { 0 }, result[16];
        slice_bits(samples + (hits[i / 5] & 0xffff), 4 + phase, 112, msg);
        const uint32_t df = msg[0] >> 3;
        uint32_t type = (valid_df_long_bitset >> df & 1) | (valid_df_short_bitset >> df & 1) << 1;
        if (!(phases >> (phase / 2) & 1))
            type = 0;
        check((types[i / 5] >> (2 * phase) & 3) == type, "hit_types");
        if (i >= count)
            continue;

        uint64_t words[2] = { __builtin_bswap64(longs[i].first), __builtin_bswap64(longs[i].last) };
        memcpy(result, words, 16);
        check(!memcmp(msg, result, 16), "slice_messages: long message");
        check(longs[i].crc == slow_crc(msg, 14) && longs[i].crc == modesChecksum(msg, 112), "slice_messages: CRC of a long message");
        memset(msg + 7, 0, 9);
        words[0] = __builtin_bswap64(shorts[i].first);
        words[1] = __builtin_bswap64(shorts[i].last);
        memcpy(result, words, 16);
        check(!memcmp(msg, result, 16), "slice_messages: short message");
        check(shorts[i].crc == slow_crc(msg, 7) && shorts[i].crc == modesChecksum(msg, 56), "slice_messages: CRC of a short message");
    }
}

enum { KNOWN = 500 };
static uint32_t known_addresses[KNOWN];

// The quick check may only reject messages that scoreModesMessage() rejects too
static void test_check_message() {
    uint8_t msg[16] = { 0 };
    const uint32_t df = rnd(32), bytes = df >= 16 ? MODES_LONG_MSG_BYTES : MODES_SHORT_MSG_BYTES;
    for (uint32_t i = 0; i < bytes; i++)
        msg[i] = rnd(256);
    msg[0] = df << 3 | (msg[0] & 7);
    // make the CRC correct for a known address, or change one bit in half of the DF17 and DF18 messages
    const uint32_t address = known_addresses[rnd(KNOWN)], iid = rnd(0x80);
    const int with_address = df == 0 || df == 4 || df == 5 || df == 16 || df == 20 || df == 21;
    if (!with_address && df != 11 && df != 17 && df != 18)
        return;
    const uint32_t crc = slow_crc(msg, bytes) ^ (with_address ? address : df == 11 ? iid : 0);
    msg[bytes - 3] ^= crc >> 16;
    msg[bytes - 2] ^= crc >> 8;
    msg[bytes - 1] ^= crc;
    if (df >= 17 && !with_address && rnd(2)) {
        // errors in the first 5 bits can only be corrected for DF17, see fixDF17msgtype()
        const uint32_t bit = df == 17 ? rnd(112) : 5 + rnd(107);
        msg[bit / 8] ^= 0x80 >> (bit % 8);
    }
    uint64_t words[2];
    memcpy(words, msg, 16);
    const struct sliced_message r = { .first = __builtin_bswap64(words[0]), .last = __builtin_bswap64(words[1]), .crc = slow_crc(msg, bytes) };
    check(check_message(&r) & CHECK_SCORE, "check_message: rejected a good message");

    // these have the score -2, but an unknown address has -1
    const struct sliced_message zeros = { .first = rnd(256), .crc = rnd(1 << 24) };
    check(check_message(&zeros) & CHECK_SCORE, "check_message: 7 bytes with only zeros");
}

// --- the whole way from the samples of the receiver to the decoded messages ---

enum { MAX_SIGNAL = 200000, MAX_BLOCKS = 64 };

struct receiver_result {
    struct received_messages list;
    struct stats stats;
    struct { double level, power; uint32_t loud, low, high; } blocks[MAX_BLOCKS];
};

static float signal_iq[MAX_SIGNAL + 1][2];
static uint8_t signal_uc8[MAX_SIGNAL * 2];

// Adds a message at a position in 1/5 of a sample and returns the end. Half a microsecond is 6/5 of a sample.
static uint32_t add_message(uint32_t at, uint32_t end) {
    static const uint8_t types[12] = { 0, 4, 5, 11, 11, 16, 17, 17, 17, 18, 20, 21 };
    const uint32_t df = rnd(20) ? types[rnd(12)] : rnd(32), bytes = df >= 16 ? MODES_LONG_MSG_BYTES : MODES_SHORT_MSG_BYTES;
    const uint32_t address = rnd(20) ? known_addresses[rnd(20)] : rnd(1 << 24);
    uint8_t msg[MODES_LONG_MSG_BYTES] = { 0 };
    for (uint32_t i = 0; i < bytes; i++)
        msg[i] = rnd(256);
    msg[0] = df << 3 | (msg[0] & 7);
    uint32_t crc = address;
    if (df == 11 || df == 17 || df == 18) {
        msg[1] = address >> 16;
        msg[2] = address >> 8;
        msg[3] = address;
        crc = df == 11 && rnd(3) == 0 ? rnd(0x80) : 0;
    }
    crc ^= slow_crc(msg, bytes);
    msg[bytes - 3] ^= crc >> 16;
    msg[bytes - 2] ^= crc >> 8;
    msg[bytes - 1] ^= crc;
    for (uint32_t wrong = rnd(3) ? 0 : 1 + rnd(2); wrong; wrong--) {
        const uint32_t bit = rnd(8 * bytes);
        msg[bit / 8] ^= 0x80 >> (bit % 8);
    }

    const float level = 4 << rnd(6), angle = rnd(628) / 100.0f, i = level * cosf(angle) / 5, q = level * sinf(angle) / 5;
    const uint32_t pulses = 16 + 16 * bytes;
    for (uint32_t k = 0; k < pulses; k++, at += 6) {
        const uint32_t bit = (k - 16) / 2;
        const int on = k < 16 ? k == 0 || k == 2 || k == 7 || k == 9 : (msg[bit / 8] >> (7 - bit % 8) & 1) != k % 2;
        for (uint32_t t = at; on && t < at + 6 && t < end; t++) {
            signal_iq[t / 5][0] += i;
            signal_iq[t / 5][1] += q;
        }
    }
    return at;
}

static uint8_t to_uc8(float value) {
    return value < 0 ? 0 : value > 255 ? 255 : (uint8_t) value;
}

static void random_signal(uint32_t n) {
    memset(signal_iq, 0, sizeof (signal_iq));
    const uint32_t gap = 1u << (6 + rnd(9)), noise = 1u << rnd(6);
    for (uint32_t at = rnd(gap); at < 5 * n;) {
        const uint32_t end = add_message(at, 5 * n);
        // often a gap, sometimes directly after the message, sometimes an overlap
        at = rnd(4) ? end + rnd(gap * 5) : rnd(2) ? end + rnd(12) : at + 1 + rnd(end - at);
    }
    for (uint32_t i = 0; i < 2 * n; i++)
        signal_uc8[i] = to_uc8(signal_iq[i / 2][i % 2] + 127.5f + (rnd(256) - 127.5f) * noise / 256);
}

// Converts and demodulates the signal in blocks, like the reader and the decode thread do. The buffers have the exact size, so
// that the address sanitizer finds each access behind the end.
static void receive(struct receiver_result *r, const uint32_t *lengths, uint32_t blocks, int neon) {
    struct converter_state *state = NULL;
    iq_convert_fn convert = neon ? init_converter(INPUT_UC8, Modes.sample_rate, 0, &state) : init_converter_c(INPUT_UC8, Modes.sample_rate, 0, &state);
    const uint32_t trailing = Modes.trailing_samples;
    uint16_t *last = cmCalloc(trailing * sizeof (uint16_t));
    memset(&Modes.stats_current, 0, sizeof (Modes.stats_current));
    memset(r, 0, sizeof (*r));
    received = &r->list;
    icaoFilterInit();
    for (uint32_t i = 0, at = 0; i < blocks; at += lengths[i++]) {
        const uint32_t n = lengths[i];
        uint8_t *in = cmalloc(2 * n);
        memcpy(in, signal_uc8 + 2 * at, 2 * n);
        struct mag_buf mag = { .length = n, .sampleTimestamp = 5LL * at, .sysTimestamp = 1000000 + at / 2400 };
        mag.data = cmalloc((trailing + n) * sizeof (uint16_t));
        memcpy(mag.data, last, trailing * sizeof (uint16_t));
        convert(in, mag.data + trailing, n, state, &mag.mean_level, &mag.mean_power);
        if (neon)
            demodulate2400(&mag);
        else
            demodulate2400_c(&mag);
        r->blocks[i].level = mag.mean_level;
        r->blocks[i].power = mag.mean_power;
        r->blocks[i].loud = mag.loudEvents;
        r->blocks[i].low = mag.noiseLowSamples;
        r->blocks[i].high = mag.noiseHighSamples;
        memcpy(last, mag.data + n, trailing * sizeof (uint16_t));
        if (n % 5 == 0)
            icaoFilterExpire();
        sfree(in);
        sfree(mag.data);
    }
    icaoFilterDestroy();
    sfree(last);
    if (neon)
        cleanup_converter(&state);
    else
        cleanup_converter_c(&state);
    r->stats = Modes.stats_current;
    memset(&r->stats.demod_cpu, 0, sizeof (r->stats.demod_cpu));
}

// Returns the number of messages
static uint32_t test_receiver() {
    static struct receiver_result neon, c;
    const uint32_t n = 1 + rnd(rnd(4) ? MAX_SIGNAL : 2000);
    random_signal(n);

    Modes.preambleThreshold = rnd(2) ? PREAMBLE_THRESHOLD_DEFAULT : PREAMBLE_THRESHOLD_MIN + rnd(60);
    Modes.stats_15min.samples_dropped = rnd(8) == 0;
    Modes.fixDF = rnd(4) != 0;
    Modes.nfix_crc = rnd(8) != 0;
    crcCleanupTables();
    modesChecksumInit(Modes.nfix_crc);
    // demodulate2400() makes its tables again with these settings
    valid_df_short_bitset = 0;
    memset(reject_rules, 0, sizeof (reject_rules));
    reset_demodulator_c();
    Modes.autoGain = rnd(4) != 0;
    Modes.loudThreshold = rnd(256);
    Modes.noiseLowThreshold = rnd(64);
    Modes.noiseHighThreshold = rnd(64);

    // blocks of random lengths, the last one gets the rest
    uint32_t lengths[MAX_BLOCKS], blocks = 0, sum = 0;
    const uint32_t longest = 1u << (6 + rnd(13));
    while (blocks < MAX_BLOCKS && sum < n) {
        const uint32_t left = n - sum, length = 1 + rnd(longest);
        lengths[blocks] = blocks == MAX_BLOCKS - 1 || length > left ? left : length;
        sum += lengths[blocks++];
    }

    receive(&neon, lengths, blocks, 1);
    receive(&c, lengths, blocks, 0);
    check(neon.list.count == c.list.count, "receiver: number of messages");
    check(!memcmp(neon.list.messages, c.list.messages, c.list.count * sizeof (struct modesMessage)), "receiver: messages");
    check(!memcmp(&neon.stats, &c.stats, sizeof (c.stats)), "receiver: statistics");
    for (uint32_t i = 0; i < blocks; i++) {
        check(neon.blocks[i].level == c.blocks[i].level && neon.blocks[i].power == c.blocks[i].power, "receiver: mean level and power");
        check(neon.blocks[i].loud == c.blocks[i].loud && neon.blocks[i].low == c.blocks[i].low && neon.blocks[i].high == c.blocks[i].high,
                "receiver: counters for the automatic gain");
    }
    return c.list.count;
}

int main(int argc, char **argv) {
    const int rounds = argc > 1 ? atoi(argv[1]) : 3000;
    random_state = 88172645463325252ULL + (argc > 2 ? strtoul(argv[2], NULL, 10) : 0) * 1000003ULL;

    memset(&Modes, 0, sizeof (Modes));
    Modes.nfix_crc = 1;
    Modes.fixDF = 1;
    modesChecksumInit(Modes.nfix_crc);
    icaoFilterInit();
    init_bitsets();
    init_reject_rules();

    // see uc8_magnitude()
    lookup = cmalloc(sizeof (uint16_t) * 256 * 256);
    for (int i = 0; i < 256; i++) {
        for (int q = 0; q < 256; q++) {
            const float a = (i - 127.5) / 127.5, b = (q - 127.5) / 127.5, square = a * a + b * b;
            lookup[i * 256 + q] = (uint16_t) (sqrtf(square > 1 ? 1 : square) * 65535.0f + 0.5f);
        }
    }
    init_uc8_lookup();

    for (int i = 0; i < KNOWN; i++) {
        known_addresses[i] = rnd(0xffffff) + 1;
        icaoFilterAdd(known_addresses[i]);
    }

    test_convert_all();
    for (int i = 0; i < rounds && errors < 20; i++) {
        random_samples();
        test_convert();
        test_preambles();
        for (int k = 0; k < 3; k++)
            test_noise();
        test_messages();
        for (int k = 0; k < 20; k++)
            test_check_message();
    }
    sfree(lookup);
    sfree(uc8_folded);
    icaoFilterDestroy();

    Modes.sample_rate = 2400000;
    Modes.trailing_samples = (MODES_PREAMBLE_US + MODES_LONG_MSG_BITS + 16) * 2.4; // like readsb.c
    const int signals = (rounds + 9) / 10;
    uint32_t messages = 0;
    for (int i = 0; i < signals && errors < 20; i++)
        messages += test_receiver();
    check(messages >= (uint32_t) signals, "receiver: not enough messages for a test");
    crcCleanupTables();
    printf("neontests: %d rounds, %d signals with %u messages, %d errors\n", rounds, signals, messages, errors);
    return errors != 0;
}

#endif
