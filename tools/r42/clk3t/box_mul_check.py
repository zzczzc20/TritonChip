#!/usr/bin/env python3
"""box_mul_check.py -- exhaustive equality of tnca_tensor's box_mul (21 x 21 -> saturate at 2^20) and box_mul2 (TXF_BOXEL: 21 x 9 plus the saturation flag) over the whole
domain the fold can reach: p = every value 0 .. 2^20 (the running element count, saturated at 2^20) and f = every value box_factor returns (0..256, and 2^20).
Domain: python arithmetic on the function bodies of rtl/core/tnca_tensor.v (a transcription, not a simulation); the RTL itself is checked by tools/r42/clk3t/tb_box_fold.v."""
import numpy as np, sys
SAT = 0x100000
def box_mul(p, f):
    x = p.astype(np.int64) * np.int64(f)
    return np.where(x >= SAT, SAT, x & 0x1FFFFF)
def box_mul2(p, f):
    p = p.astype(np.int64)
    if f & 0x100000:                      # f[20]
        return np.where(p != 0, SAT, 0)
    x = p * np.int64(f & 0x1FF)           # 21 x 9, 30 bits
    return np.where((x >> 20) != 0, SAT, x & 0xFFFFF)
P = np.arange(0, SAT + 1, dtype=np.int64)
bad = 0
for f in list(range(0, 257)) + [SAT]:
    a, b = box_mul(P, f), box_mul2(P, f)
    n = int(np.count_nonzero(a != b))
    if n:
        bad += n; print('MISMATCH f=%d: %d values of p' % (f, n))
print('box_mul == box_mul2 over p in 0..2^20, f in 0..256 and 2^20: %s (%d mismatches, %d pairs)' % ('PASS' if not bad else 'FAIL', bad, len(P) * 258))
sys.exit(1 if bad else 0)
