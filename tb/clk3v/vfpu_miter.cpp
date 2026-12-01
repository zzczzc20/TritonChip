// random driver of vfpu_miter: biased binary32 operands, major / func drawn mostly from the opcodes the unit serves (vector FP 0x11, convert 0x12, reduction 0x15, SFU 0x16), random modes
#include "Vvfpu_miter.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
static uint64_t s;
static inline uint32_t rnd() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 16); }
static uint32_t gen(uint32_t base_e) {
    uint32_t sg = (rnd() & 1) << 31, fr = rnd() & 0x7fffff, e;
    switch (rnd() % 16) {
    case 0: return sg;
    case 1: return sg | (fr & 0x7fffff);
    case 2: return sg | (1u << 23) | fr;
    case 3: return sg | (0xff << 23);
    case 4: return sg | (0xff << 23) | (fr ? fr : 1);
    case 5: return sg | (0xfeu << 23) | fr;
    case 6: e = base_e; break;
    case 7: e = base_e + (rnd() % 5) - 2; break;
    case 8: e = base_e + (rnd() % 60) - 30; break;
    case 9: e = base_e + (rnd() % 200) - 100; break;
    case 10: return sg | (rnd() & 0x7fffffff);
    case 11: return sg | ((base_e & 0xff) << 23) | (rnd() & 1 ? 0 : 0x7fffff);
    case 12: return (rnd() & 0xffff0000u) | (rnd() & 1 ? 0 : 0x8000);
    case 13: return sg | (1u << 23) | (rnd() & 3);
    case 14: return sg | ((0x7fu + (rnd() % 3) - 1) << 23) | fr;
    default: e = rnd() % 256; break;
    }
    e &= 0xff;
    return sg | (e << 23) | fr;
}
static void fill(uint32_t* w, uint32_t be) { for (int i = 0; i < 16; ++i) w[i] = gen(be); }
int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    uint64_t N = argc > 1 ? strtoull(argv[1], 0, 0) : 5000000ull;
    s = argc > 2 ? strtoull(argv[2], 0, 0) : 88172645463325252ull;
    Vvfpu_miter m;
    uint64_t fails = 0, n = 0; uint32_t enh = 0;   // enh: history of m.en, bit i = en at the edge i cycles ago
    auto tick = [&]() { m.clk = 0; m.eval(); m.clk = 1; m.eval(); };
    m.rst_n = 0; m.en = 1; m.start = 0; m.mask = 0xffff;
    for (int i = 0; i < 16; ++i) { m.pa[i] = m.pb[i] = m.pc[i] = 0; }
    m.r_major = 0; m.r_func = 0; m.r_mod = 0; m.r_fpctl = 0;
    for (int i = 0; i < 6; ++i) tick();
    m.rst_n = 1;
    for (uint64_t c = 0; c < N; ++c) {
        uint32_t be = rnd() % 256;
        uint32_t pw[16];
        fill(pw, be); for (int i = 0; i < 16; ++i) m.pa[i] = pw[i];
        fill(pw, be); for (int i = 0; i < 16; ++i) m.pb[i] = pw[i];
        fill(pw, be); for (int i = 0; i < 16; ++i) m.pc[i] = pw[i];
        uint32_t k = rnd() % 8;
        uint32_t maj, fn;
        // vector FP 0x11: add 0, sub 1, mul 2, fma 3, fms 4, min/max/neg/abs/cmp elsewhere; convert 0x12 (fmt 0 .. int 1..); reduction 0x15 (FP funcs >= TNCA_RD_FADD); SFU 0x16
        if (k < 4) { maj = 0x11; fn = rnd() % 16; }
        else if (k < 6) { maj = 0x12; fn = rnd() % 6; }
        else if (k == 6) { maj = 0x15; fn = rnd() % 12; }
        else { maj = (rnd() % 4 == 0) ? 0x16 : (rnd() & 0xff); fn = rnd() % 8; }
        m.r_major = maj; m.r_func = fn; m.r_mod = rnd() & 0x3ff;
        // r_fpctl as the core decodes it, but with the bits also drawn freely 1 time in 4
        uint32_t add = (fn == 0 || fn == 1), mul = (fn == 2), sub = (fn == 1 || fn == 4), mo = (maj == 0x11 && fn == 2);
        uint32_t f = (mo << 3) | (sub << 2) | (mul << 1) | add;
        if (rnd() % 4 == 0) f = rnd() & 0xf;
        m.r_fpctl = f;
        m.en = (rnd() % 8) != 0;
        enh = (enh << 1) | m.en;
        m.mask = (rnd() % 4 == 0) ? (rnd() & 0xffff) : 0xffff;
        m.start = (rnd() % 16) == 0;
        // the instruction loaded by the edge `en` was set (bit 0 after this tick) is in X during the next cycle; its result is in vres two cycles later: the sample after the
        // tick at which enh bit 2 (en two edges ago) says the slot is valid
        m.cmp_vres = (enh >> 2) & 1;
        tick();
        if (c < 16) continue;
        ++n;
        if (!m.ok) {
            if (fails++ < 5) printf("MISMATCH @%llu major %02x func %02x mod %03x fpctl %02x okv %03x (mc busy rb done vres sres pres ms mv)\n", (unsigned long long)c, m.r_major, m.r_func, m.r_mod, m.r_fpctl, (unsigned)m.okv);
        }
    }
    printf("vfpu_miter: %llu cycles, %llu mismatching cycles\n%s\n", (unsigned long long)n, (unsigned long long)fails, fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
