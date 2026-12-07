"""R42-tiny: scalar constants in the fewest words, and a constant divisor as a constant reciprocal.

`.li` is four words (movz and three movk, a dependent chain) whatever the value; `codegen.const_words`
is the shortest movz / movn / movk sequence that makes a 64-bit value, and `mathlib.exact_reciprocal`
is RN32(1/c) where the refined reciprocal sequence is provably that number. Pure Python, no Triton, no RTL.
"""
from fractions import Fraction
from pathlib import Path
import random
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'compiler/python')]
from tnca_cc.codegen import const_words
from tnca_cc.mathlib import exact_reciprocal

M64 = (1 << 64) - 1


def run_words(words):
    """The register after the words, as rtl/core/tnca_scalar_alu.v computes them."""
    r = 0
    for mnemonic, imm, shift in words:
        assert 0 <= imm <= 0xFFFF and shift in (0, 16, 32, 48)
        val, mask = imm << shift, 0xFFFF << shift
        if mnemonic == 's.movz':
            r = val
        elif mnemonic == 's.movk':
            r = (r & ~mask) | val
        elif mnemonic == 's.movn':
            r = ~val & M64
        else:
            raise AssertionError(mnemonic)
        r &= M64
    return r


def f32(x):
    try:
        return struct.unpack('<f', struct.pack('<f', x))[0]
    except OverflowError:
        return float('inf')


class ConstWords(unittest.TestCase):
    def test_exact_for_edge_and_random_values(self):
        rng = random.Random(7)
        values = [0, 1, 0xFFFF, 0x10000, 0x3F800000, 0xFF800000, 0x7FC00000, 0x7F800000, -1, -2, -0x10000, -0x10001,
                  M64, 1 << 63, -(1 << 63), 0xFFFFFFFF, 1 << 32, 0x1234567890ABCDEF, 0xFFFF0000FFFF0000, 0xFFFFFFFFFFFF0000]
        values += [rng.getrandbits(rng.choice([8, 16, 24, 32, 48, 64])) for _ in range(5000)]
        values += [-rng.getrandbits(rng.choice([8, 16, 31, 48, 63])) for _ in range(1000)]
        for v in values:
            w = const_words(v)
            self.assertLessEqual(len(w), 4)
            self.assertEqual(run_words(w), v & M64, hex(v & M64))

    def test_word_counts(self):
        one = lambda v: len(const_words(v))
        self.assertEqual(one(0), 1)
        self.assertEqual(one(37), 1)                 # fits the low half: movz
        self.assertEqual(one(0x3F800000), 1)         # 1.0f: one movz at lsl 16
        self.assertEqual(one(0xFF800000), 1)         # -inf
        self.assertEqual(one(0x7FC00000), 1)         # NaN
        self.assertEqual(one(-1), 1)                 # movn
        self.assertEqual(one(-65536), 1)
        self.assertEqual(one(0x3727C5AC), 2)         # 1e-5f
        self.assertEqual(one(0x1234567890ABCDEF), 4)


class ExactReciprocal(unittest.TestCase):
    def test_powers_of_two_and_small_integers(self):
        for c in (1.0, 2.0, 4.0, 16.0, 64.0, 0.5, -64.0):
            self.assertEqual(exact_reciprocal(c), f32(1.0 / c))
        for c in (3.0, 5.0, 6.0, 7.0, 10.0, 37.0, 127.0):
            self.assertEqual(exact_reciprocal(c), f32(1.0 / c))

    def test_agrees_with_exact_rounding_and_refuses_the_rest(self):
        rng = random.Random(11)
        refused = 0
        for _ in range(20000):
            c = f32(rng.uniform(0.001, 1000) * rng.choice([1, -1]))
            r = exact_reciprocal(c)
            if r is None:
                refused += 1
                continue
            self.assertEqual(r, f32(float(Fraction(1) / Fraction(c))))
        self.assertLess(refused, 20)
        for c in (0.0, float('inf'), float('nan'), 1e-40, 1e40, 3.4e38):
            self.assertIsNone(exact_reciprocal(c))

    def test_the_constant_is_the_binary32_it_rounds_to(self):
        # 1.4142135 is not a binary32; the kernel's constant is f32(1.4142135)
        self.assertEqual(exact_reciprocal(1.4142135), exact_reciprocal(f32(1.4142135)))


if __name__ == '__main__':
    unittest.main()
