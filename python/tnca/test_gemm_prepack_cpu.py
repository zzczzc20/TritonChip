"""CPU unit checks for the transposed-weight GEMM layout decision (R42 nt, tnca.gemm_prepack)."""
from unittest import TestCase, main

from tnca.gemm_prepack import distinct_sets, worth_prepacking, SETS, MIN_M, MIN_WEIGHT


class PrepackGateTests(TestCase):
    def test_rows_a_set_span_apart_fall_on_one_set(self):
        # SETS = 32 sets of 64-byte lines: a stride of 2 KiB (K = 1024 fp16) or any multiple selects one set
        self.assertEqual(distinct_sets(2048), 1)
        self.assertEqual(distinct_sets(4096), 1)
        self.assertEqual(distinct_sets(16384), 1)
        self.assertEqual(distinct_sets(1024), 2)           # K = 512 fp16: rows pair up on two sets
        self.assertEqual(distinct_sets(512), 4)
        self.assertEqual(distinct_sets(640), SETS // 2)     # K = 320 fp16: 10 lines, gcd(32, 10) = 2
        self.assertEqual(distinct_sets(2000), SETS)         # rows start inside different lines

    def test_gate_needs_reuse_a_big_weight_and_an_aliasing_stride(self):
        big = dict(n=8192, k=2048, elem_bytes=2, k_contiguous=True)
        self.assertTrue(worth_prepacking(512, **big))
        self.assertTrue(worth_prepacking(MIN_M, **big))
        self.assertFalse(worth_prepacking(MIN_M - 1, **big))                       # too few rows of A reuse the copy
        self.assertFalse(worth_prepacking(512, n=256, k=320, elem_bytes=2, k_contiguous=True))    # no aliasing
        self.assertFalse(worth_prepacking(512, n=64, k=2048, elem_bytes=2, k_contiguous=True))    # weight below MIN_WEIGHT
        self.assertTrue(worth_prepacking(512, n=MIN_WEIGHT // 1024, k=1024, elem_bytes=2, k_contiguous=True))
        self.assertFalse(worth_prepacking(512, **dict(big, k_contiguous=False)))   # B already row-major


if __name__ == '__main__':
    main()
