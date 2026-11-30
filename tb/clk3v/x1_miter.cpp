// random + corner-case driver of x1_miter: N cycles (argv[1], default 20,000,000), seed argv[2]; biased operand classes so that every alignment shift 0..~90,
// zero / subnormal / infinity / NaN operands, both ftz settings, reductions and all select combinations are exercised
#include "Vx1_miter.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
static uint64_t s;
static inline uint32_t rnd() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 16); }
// biased binary32: classes 0..15
static uint32_t gen(uint32_t base_e) {
    uint32_t sg = (rnd() & 1) << 31, fr = rnd() & 0x7fffff, e;
    switch (rnd() % 16) {
    case 0: return sg;                                            // +-0
    case 1: return sg | (fr & 0x7fffff);                          // subnormal / zero fraction
    case 2: return sg | (1u << 23) | fr;                          // smallest normal exponent
    case 3: return sg | (0xff << 23);                             // inf
    case 4: return sg | (0xff << 23) | (fr ? fr : 1);             // nan
    case 5: return sg | (0xfeu << 23) | fr;                       // max exponent
    case 6: e = base_e; break;                                    // exponent equal to the reference (shift 0)
    case 7: e = base_e + (rnd() % 5) - 2; break;
    case 8: e = base_e + (rnd() % 60) - 30; break;
    case 9: e = base_e + (rnd() % 200) - 100; break;
    case 10: return sg | (rnd() & 0x7fffffff);                    // anything
    case 11: return sg | ((base_e & 0xff) << 23) | (rnd() & 1 ? 0 : 0x7fffff);  // all-ones or zero fraction
    case 12: return (rnd() & 0xffff0000u) | (rnd() & 1 ? 0 : 0x8000);           // few bits set
    case 13: return sg | (1u << 23) | (rnd() & 3);                // tiny fraction
    case 14: return sg | ((0x7fu + (rnd() % 3) - 1) << 23) | fr;  // near 1.0
    default: e = rnd() % 256; break;
    }
    e &= 0xff;
    return sg | (e << 23) | fr;
}
int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    uint64_t N = argc > 1 ? strtoull(argv[1], 0, 0) : 20000000ull;
    s = argc > 2 ? strtoull(argv[2], 0, 0) : 88172645463325252ull;
    Vx1_miter m;
    uint64_t fails = 0, ya = 0, n = 0; uint32_t enh = 0;   // enh bit i: ctl_en at the tick i cycles ago
    auto tick = [&]() { m.clk = 0; m.eval(); m.clk = 1; m.eval(); };
    m.rst_n = 0; m.a_pre = m.b_pre = m.c_pre = 0; m.ctl_pre = 0; m.ctl_en = 1; m.acc_a = m.acc_c = 0; m.red = 0; m.mod8_pre = 0; m.red_ftz = 0;
    for (int i = 0; i < 4; ++i) tick();
    m.rst_n = 1;
    for (int i = 0; i < 4; ++i) tick();
    for (uint64_t c = 0; c < N; ++c) {
        uint32_t be = rnd() % 256;
        m.a_pre = gen(be); m.b_pre = gen(be); m.c_pre = gen(be);
        uint32_t ct = rnd() % 6;     // 0 fma, 1 add/sub, 2 mul, 3 sub, 4 fms, 5 random controls
        uint32_t add = 0, mul = 0, sub = 0, mo = 0;
        switch (ct) {
        case 0: break;
        case 1: add = 1; sub = rnd() & 1; break;
        case 2: mul = 1; mo = 1; break;
        case 3: sub = 1; break;
        case 4: sub = 1; break;
        default: add = rnd() & 1; mul = rnd() & 1; sub = rnd() & 1; mo = rnd() & 1; break;
        }
        m.ctl_pre = (mo << 3) | (sub << 2) | (mul << 1) | add;
        m.ctl_en = (rnd() % 8) != 0;
        enh = (enh << 1) | m.ctl_en;
        m.acc_a = gen(be); m.acc_c = gen(be);
        m.red = (rnd() % 5) == 0;
        m.mod8_pre = rnd() & 1; m.red_ftz = rnd() & 1;
        tick();
        if (c < 8) continue;
        // the lane's control copies follow R every cycle while x_fpctl holds when !ctl_en: the stage word is compared after an enabled tick only, the result when the
        // operands entered X at an enabled tick two ticks ago (a stalled cycle's slot is a bubble)
        // compare after the clock edge: the stage word of the NEW operand registers is valid in the cycle that follows the edge
        m.clk = 0; m.eval();
        ++n;
        if ((enh & 1) && (m.al_ref[0] != m.al_new[0] || m.al_ref[1] != m.al_new[1] || m.al_ref[2] != m.al_new[2] || m.al_ref[3] != m.al_new[3] || m.al_ref[4] != m.al_new[4])) {
            if (fails++ < 10) {
                printf("MISMATCH stage word @%llu a %08x b %08x c %08x ctl %x acc %08x %08x red %d mod8 %d redftz %d\n", (unsigned long long)c, (unsigned)m.a_pre, (unsigned)m.b_pre, (unsigned)m.c_pre,
                       (unsigned)m.ctl_pre, (unsigned)m.acc_a, (unsigned)m.acc_c, m.red, m.mod8_pre, m.red_ftz);
                for (int w = 4; w >= 0; --w) printf(" ref[%d] %08x new[%d] %08x\n", w, (unsigned)m.al_ref[w], w, (unsigned)m.al_new[w]);
            }
        }
        if (((enh >> 2) & 1) && m.y_ref != m.y_new) ++ya;
    }
    printf("x1_miter: %llu cycles, %llu stage-word mismatches, %llu result mismatches\n%s\n", (unsigned long long)n, (unsigned long long)fails, (unsigned long long)ya, (fails || ya) ? "FAIL" : "PASS");
    return (fails || ya) ? 1 : 0;
}
