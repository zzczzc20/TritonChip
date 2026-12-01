// every 16-bit pattern for every (src, dst) in 0..7, then random 32-bit words with random (src, dst); argv[1] = number of random words
#include "Vcvt_miter.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
static uint64_t s = 88172645463325252ull;
static inline uint32_t rnd() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 16); }
int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    uint64_t N = argc > 1 ? strtoull(argv[1], 0, 0) : 30000000ull;
    Vcvt_miter m; uint64_t f = 0, n = 0, c = 0;
    auto tick = [&]() { m.clk = 0; m.eval(); m.clk = 1; m.eval(); };
    m.rst = 1; m.src = m.dst = 0; m.x = 0; for (int i = 0; i < 4; ++i) tick(); m.rst = 0;
    auto step = [&](uint32_t sr, uint32_t ds, uint32_t x) {
        m.src = sr; m.dst = ds; m.x = x; tick(); ++c;
        if (c > 4) { ++n; if (m.y_ref != m.y_new && f++ < 5) printf("MISMATCH src %u dst %u x %08x ref %08x new %08x\n", sr, ds, x, (unsigned)m.y_ref, (unsigned)m.y_new); }
    };
    for (int sr = 0; sr < 8; ++sr) for (int ds = 0; ds < 8; ++ds) for (uint32_t x = 0; x < 65536; ++x) step(sr, ds, x);
    for (uint64_t i = 0; i < N; ++i) step(rnd() % 8, rnd() % 8, rnd());
    printf("cvt_miter: %llu compares, %llu mismatches\n%s\n", (unsigned long long)n, (unsigned long long)f, f ? "FAIL" : "PASS");
    return f != 0;
}
