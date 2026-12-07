"""R42 round 5 (fp8 worker): vector hoisting out of the Role Context program loop, and the longer value-numbering reach for
expensive vector operations.

Each is a rewrite of the same program: the tests check that what is hoisted or merged is only what is the same value in
every program / at both sites, and that the bounds (register cap, mutated values, predicates) hold.
"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'compiler/python'), str(ROOT/'compiler/test')]
from tnca_cc import rctx_spmd
from tnca_cc.ir import Builder, make_kernel
from tnca_cc.optimization import dominating_value_numbering


def pointwise(extra=None):
    """program_id, a lane-index vector, a constant vector, their sum, then a vector that depends on the program id."""
    kernel = make_kernel('hoist')
    b = Builder(kernel, kernel.role(0).region)
    pid = b.program_id(0)
    lanes = b.arange()
    const = b.vmovi(16)
    both = b.vbin('add', lanes, const, dtype='i32')
    mine = b.vbin('add', both, b.splat(pid, dtype='i32'), dtype='i32')
    if extra:
        extra(b, both)
    b.store(b.sbini('add', pid, 0), mine, size='w')
    b.exit()
    return kernel


def ops_before_loop(kernel):
    ops = kernel.role(0).region.ops
    at = next(i for i, o in enumerate(ops) if o.kind == 'label' and o.attrs['name'] == rctx_spmd._BODY)
    return ops[:at], ops[at:]


class VectorHoist(unittest.TestCase):
    def test_program_independent_vectors_are_computed_once(self):
        kernel = pointwise()
        rctx_spmd.apply(kernel, 4, hoist_vectors=True)
        before, loop = ops_before_loop(kernel)
        self.assertEqual(sorted(o.kind for o in before if o.kind in ('arange', 'vmovi', 'vbin')),
                         ['arange', 'vbin', 'vmovi'])               # lanes, constant and their sum
        # the sum with the program id and the splat of it stay: they differ per program
        self.assertEqual([o.kind for o in loop if o.kind in ('arange', 'vmovi')], [])
        self.assertEqual(sum(1 for o in loop if o.kind == 'vbin'), 1)

    def test_off_is_the_scalar_hoisting_of_before(self):
        kernel = pointwise()
        rctx_spmd.apply(kernel, 4, hoist_vectors=False)
        before, loop = ops_before_loop(kernel)
        self.assertEqual([o.kind for o in before if o.kind in ('arange', 'vmovi', 'vbin')], [])
        self.assertEqual(sum(1 for o in loop if o.kind in ('arange', 'vmovi', 'vbin')), 4)

    def test_the_register_cap_turns_it_off(self):
        saved = rctx_spmd.VECTOR_HOIST_CAP
        rctx_spmd.VECTOR_HOIST_CAP = 0
        try:
            kernel = pointwise()
            rctx_spmd.apply(kernel, 4, hoist_vectors=True)
            before, _ = ops_before_loop(kernel)
            self.assertEqual([o.kind for o in before if o.kind in ('arange', 'vmovi', 'vbin')], [])
        finally:
            rctx_spmd.VECTOR_HOIST_CAP = saved

    def test_a_vector_something_writes_in_place_stays(self):
        def insert(b, both):
            b.vinsert(both, b.const(3), 0)       # writes `both` in place: its value differs between programs
        kernel = pointwise(insert)
        rctx_spmd.apply(kernel, 4, hoist_vectors=True)
        before, loop = ops_before_loop(kernel)
        self.assertEqual(sum(1 for o in before if o.kind == 'vbin'), 0)    # the sum is written in place
        self.assertEqual(sum(1 for o in loop if o.kind == 'vbin'), 2)


class ExpensiveValueNumbering(unittest.TestCase):
    def kernel(self, gap):
        """rcp(x) twice, `gap` operations apart, and a splat of one constant twice, `gap` apart."""
        kernel = make_kernel('vn')
        b = Builder(kernel, kernel.role(0).region)
        x = b.vbin('add', b.arange(), b.vmovi(1), dtype='f32')
        first = b.vun('rcp', x, dtype='f32')
        c = b.const(7)
        s1 = b.splat(c, dtype='i32')
        pad = x
        for _ in range(gap):
            pad = b.vbin('add', pad, x, dtype='f32')
        second = b.vun('rcp', x, dtype='f32')
        s2 = b.splat(c, dtype='i32')
        b.store(b.const(0), b.vbin('add', first, second, dtype='f32'), size='w')
        b.store(b.const(0), b.vbin('add', s1, s2, dtype='i32'), size='w')
        b.store(b.const(0), pad, size='w')
        b.exit()
        return kernel

    def count(self, kernel, kind):
        return sum(1 for o in kernel.role(0).region.ops if o.kind == kind)

    def test_an_expensive_vector_op_is_merged_beyond_the_splat_window(self):
        kernel = self.kernel(20)
        dominating_value_numbering(kernel, scalar_window=64, vector_window=8, expensive_window=64)
        self.assertEqual(self.count(kernel, 'vun'), 1)           # the reciprocal is formed once
        self.assertEqual(self.count(kernel, 'splat'), 2)         # a splat stays within its short reach

    def test_without_the_expensive_window_nothing_changes(self):
        kernel = self.kernel(20)
        dominating_value_numbering(kernel, scalar_window=64, vector_window=8)
        self.assertEqual(self.count(kernel, 'vun'), 2)

    def test_beyond_the_expensive_window_both_stay(self):
        kernel = self.kernel(80)
        dominating_value_numbering(kernel, scalar_window=64, vector_window=8, expensive_window=64)
        self.assertEqual(self.count(kernel, 'vun'), 2)


if __name__ == '__main__':
    unittest.main()
