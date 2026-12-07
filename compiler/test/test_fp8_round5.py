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
from tnca_cc import rctx_spmd, schedule
from tnca_cc.ir import Builder, make_kernel
from tnca_cc.optimization import dominating_value_numbering
from tnca_cc.target import TargetInfo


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


def accumulator_rows(rows=8):
    """acc[r] = acc[r] * 2 + 1 for every row, one chain per row (the shape of a K-loop accumulate / an epilogue)."""
    kernel = make_kernel('acc')
    b = Builder(kernel, kernel.role(0).region)
    acc = b.accumulator()
    b.acc_zero(acc)
    two = b.splat(b.const(2), dtype='f32')
    for r in range(rows):
        row = b.const(r)
        v = b.acc_read(acc, row)
        v = b.vbin('mul', v, two, dtype='f32')
        v = b.vbin('add', v, two, dtype='f32')
        b.acc_write(acc, row, v)
    b.exit()
    return kernel


class AccumulatorRows(unittest.TestCase):
    def scheduled(self, kernel):
        ops = kernel.role(0).region.ops
        locs = schedule.memory_locations(ops)
        model = schedule.Model.for_target(TargetInfo.default())
        return schedule.schedule_block(ops, model, set(), set(), None, None, locs)

    def test_rows_of_one_accumulator_are_independent(self):
        out = self.scheduled(accumulator_rows())
        kinds = [o.kind for o in out]
        # another row's read is now ahead of the first row's write (program order had them in lockstep)
        self.assertGreater(kinds[:kinds.index('acc_write')].count('acc_read'), 1)
        self.assertEqual(kinds.count('acc_read'), 8)
        self.assertEqual(kinds.count('acc_write'), 8)

    def test_same_row_keeps_its_order(self):
        kernel = make_kernel('acc_same')
        b = Builder(kernel, kernel.role(0).region)
        acc = b.accumulator()
        b.acc_zero(acc)
        row = b.const(3)
        one = b.splat(b.const(1), dtype='f32')
        v = b.acc_read(acc, row)
        b.acc_write(acc, row, b.vbin('add', v, one, dtype='f32'))
        w = b.acc_read(acc, row)                    # reads what the write put there
        b.acc_write(acc, row, b.vbin('add', w, one, dtype='f32'))
        b.exit()
        kinds = [o.kind for o in self.scheduled(kernel) if o.kind in ('acc_read', 'acc_write')]
        self.assertEqual(kinds, ['acc_read', 'acc_write', 'acc_read', 'acc_write'])

    def test_an_effect_still_orders_every_access(self):
        kernel = make_kernel('acc_fence')
        b = Builder(kernel, kernel.role(0).region)
        acc = b.accumulator()
        b.acc_zero(acc)
        bar = b.barrier()
        tok = b.barrier_arm(bar, arrivals=0, ops=1)
        b.barrier_wait(tok)                         # a wait: what an MMA's result is read after
        v = b.acc_read(acc, b.const(1))
        b.acc_write(acc, b.const(2), v)
        b.exit()
        kinds = [o.kind for o in self.scheduled(kernel)]
        self.assertLess(kinds.index('barrier_wait'), kinds.index('acc_read'))


class AdaptiveBudget(unittest.TestCase):
    def test_a_block_with_free_registers_gets_slack_and_a_full_one_does_not(self):
        kernel = accumulator_rows(4)
        ops = kernel.role(0).region.ops
        target = TargetInfo.default()
        last = schedule.last_uses(ops)
        budget = schedule._adaptive_budget(kernel, target, ops, last)
        self.assertIsNotNone(budget)
        free = budget(0, len(ops) - 1, 4)
        self.assertGreater(free, 0)
        self.assertLessEqual(free, schedule.ADAPT_MAX)
        self.assertEqual(budget(0, len(ops) - 1, target.vregs_per_rctx), 0)    # program order already fills the file


if __name__ == '__main__':
    unittest.main()
