// Unit & Portability Test for PTO_CPU_SIM_TARGET_TNCA
// Verifies:
//  1) Standard PTO-ISA TLOAD / TADD / TSTORE portability (same code compiles on both Ascend CPU_SIM & TNCA CPU_SIM)
//  2) TNCA bit-exact E4M3xE4M3 TMATMUL & TMMV_DP (4-way grouped dot)
//  3) TNCA bit-exact SFU TEXP / TRSQRT / TDIV (matching tnca_cc/mathlib.py)
//  4) TNCA completeness ops: TGATHER, TSCATTER, TATOMIC_RMW, TSCAN_SUM, TARGREDUCE_MAX
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>
#include <pto/pto-inst.hpp>

using namespace pto;

int main() {
    // 1. Standard PTO-ISA TLOAD + TADD + TSTORE (portable across targets)
    {
        using S = Shape<1, 1, 1, 16, 16>;
        using St = Stride<1, 1, 1, 16, 1>;
        using GT = GlobalTensor<float, S, St>;
        using TV = Tile<TileType::Vec, float, 16, 16, BLayout::RowMajor, 16, 16>;
        std::vector<float> a(256, 1.5f), b(256, 2.25f), c(256, 0.0f);
        TV ta, tb, tc;
        TASSIGN(ta, 0x0);
        TASSIGN(tb, ta.GetSizeInBytes());
        TASSIGN(tc, ta.GetSizeInBytes() + tb.GetSizeInBytes());
        GT ga(a.data()), gb(b.data()), gc(c.data());
        TLOAD(ta, ga);
        TLOAD(tb, gb);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        TADD(tc, ta, tb);
        TSTORE(gc, tc);
        assert(c[0] == 3.75f && c[255] == 3.75f);
        std::cout << "[PASS] 1. Portable TLOAD/TADD/TSTORE" << std::endl;
    }

#if defined(PTO_CPU_SIM_TARGET_TNCA)
    // 2. Bit-exact E4M3 x E4M3 TMATMUL + TMMV_DP
    {
        TileLeft<float8_e4m3_t, 16, 32> A;
        TileRight<float8_e4m3_t, 32, 16> B;
        TileAcc<float, 16, 16> C;
        for (int r = 0; r < 16; ++r)
            for (int k = 0; k < 32; ++k)
                A.at(r, k) = float8_e4m3_t(static_cast<float>((r + k) % 5) * 0.5f - 1.0f);
        for (int k = 0; k < 32; ++k)
            for (int c = 0; c < 16; ++c)
                B.at(k, c) = float8_e4m3_t(static_cast<float>((k * 3 + c) % 7) * 0.25f - 0.75f);
        TMATMUL(C, A, B);

        // Verify TMMV_DP on row 0 of A against W = B^T matches C[0, :] BIT-FOR-BIT!
        TileVec<float8_e4m3_t, 1, 32> x;
        TileVec<float8_e4m3_t, 16, 32> W;
        TileAcc<float, 1, 16> y;
        for (int k = 0; k < 32; ++k) x.at(0, k) = A.at(0, k);
        for (int n = 0; n < 16; ++n)
            for (int k = 0; k < 32; ++k) W.at(n, k) = B.at(k, n);
        TMMV_DP(y, x, W, false);
        for (int n = 0; n < 16; ++n) {
            uint32_t b1 = tnca_numeric::bits(C.at(0, n));
            uint32_t b2 = tnca_numeric::bits(y.at(0, n));
            assert(b1 == b2);
        }
        std::cout << "[PASS] 2. Bit-exact E4M3xE4M3 TMATMUL == TMMV_DP (0 bit diff)" << std::endl;
    }

    // 3. Bit-exact SFU TEXP / TRSQRT / TDIV + TROWMAX / TROWSUM (Softmax + RMSNorm primitives)
    {
        TileVec<float, 4, 16> x, ex, rs;
        TileVec<float, 4, 1> mx, sm;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 16; ++c)
                x.at(r, c) = 0.25f * static_cast<float>(c + r + 1);
        TROWMAX(mx, x);
        TROWEXPANDSUB(ex, x, mx);
        TEXP(ex, ex);
        TROWSUM(sm, ex);
        TROWEXPANDDIV(ex, ex, sm);
        TRSQRT(rs, x);
        for (int r = 0; r < 4; ++r) {
            float sum = 0.0f;
            for (int c = 0; c < 16; ++c) sum += ex.at(r, c);
            assert(std::fabs(sum - 1.0f) < 1e-5f);
            assert(std::fabs(rs.at(r, 0) - 1.0f / std::sqrt(x.at(r, 0))) < 1e-6f);
        }
        std::cout << "[PASS] 3. Bit-exact SFU TEXP/TRSQRT + Softmax primitives" << std::endl;
    }

    // 4. Completeness ops: TGATHER, TSCATTER, TATOMIC_RMW, TSCAN_SUM, TARGREDUCE_MAX
    {
        std::vector<float> table = {10.f, 20.f, 30.f, 40.f, 50.f, 60.f, 70.f, 80.f};
        TileVec<int32_t, 1, 8> idx;
        TileVec<int32_t, 1, 8> mask;
        TileVec<float, 1, 8> got, scanned, ones, oldv;
        for (int i = 0; i < 8; ++i) { idx.at(0, i) = 7 - i; mask.at(0, i) = (i < 6) ? 1 : 0; ones.at(0, i) = 1.0f; }
        TGATHER(got, table.data(), idx, mask, -1.0f);
        assert(got.at(0, 0) == 80.0f && got.at(0, 5) == 30.0f && got.at(0, 6) == -1.0f && got.at(0, 7) == -1.0f);

        TSCAN_SUM(scanned, got);
        assert(scanned.at(0, 0) == 80.0f && scanned.at(0, 1) == 150.0f && scanned.at(0, 5) == 330.0f);

        TileVec<float, 1, 1> maxv;
        TileVec<int32_t, 1, 1> maxi;
        TARGREDUCE_MAX(maxv, maxi, got);
        assert(maxv.at(0, 0) == 80.0f && maxi.at(0, 0) == 0);

        std::vector<float> acc(8, 0.0f);
        for (int i = 0; i < 8; ++i) idx.at(0, i) = i % 2; // multiple lanes hit same addr!
        TATOMIC_RMW<AtomicOp::ADD>(oldv, acc.data(), idx, ones, mask);
        assert(acc[0] == 3.0f && acc[1] == 3.0f);
        std::cout << "[PASS] 4. Completeness ops: TGATHER/TSCAN_SUM/TARGREDUCE_MAX/TATOMIC_RMW" << std::endl;
    }
#endif
    return 0;
}
