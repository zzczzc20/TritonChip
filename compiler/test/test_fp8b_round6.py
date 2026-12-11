"""R42 round 6 (fp8b worker): divisible remainder, restoring-division start bit, argument divisibility.

Structure only (no RTL): what the lowering emits for `(u + arange) % N` with a run-time N that `tt.divisibility` says is a multiple
of the lane count, when it does not apply, and the printed-signature parser. The values are checked on the single-core RTL by
tools/r42/fp8b/rem_probe.py (sim)."""
from pathlib import Path
import os
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'compiler/python'), str(ROOT/'compiler/test')]
from tnca_cc.frontend import TTIRImporter
from tnca_cc.target import TargetInfo


class Value:
    def __init__(self, key, ty='tensor<16xi32>'):
        self.key, self.ty = key, ty

    def id(self):
        return self.key

    def get_type(self):
        return self.ty


class Op:
    def __init__(self, a='sum', d='div', res='res'):
        self.a, self.d, self.res = a, d, res

    def get_operand(self, i):
        return Value(self.a if i == 0 else self.d)

    def get_result(self, i):
        return Value(self.res)


class Fn:
    def __init__(self, text):
        self.text = text

    def str_nodebug(self):
        return self.text


def importer(divisible=True, base_multiple=128, start=16, x8=False):
    """Chunk `start` of `(pid * 128 + arange) % N` as the extended lowering leaves it."""
    imp = TTIRImporter(TargetInfo.default(), scratch_addr=0x3000, index_opt=True)
    imp._x8_possible = x8
    imp._v['pid'] = imp.b.program_id(0)
    imp._v['N'] = imp.b.special('arg_base')
    imp._offsets['div'] = ('uniform', 'N')
    if divisible:
        imp._multiple['N'] = 16
    imp._multiple['pid'] = base_multiple
    imp._offsets['sum'] = ('contiguous', 'sum')
    imp._multiple['sum'] = 16
    imp._uscalar['sum'] = ('plus', 'pid', start)
    return imp


def kinds(imp):
    return [o.kind for o in imp.b.region.ops]


class DivisibleRemainder(unittest.TestCase):
    def test_lowered_without_a_division_loop_and_with_one_check(self):
        imp = importer()
        self.assertTrue(imp._contiguous_div(Op(), True, None))
        ops = imp.b.region.ops
        traps = [o for o in ops if o.kind == 'trap']
        self.assertEqual([o.attrs['code'] for o in traps], [TTIRImporter.ASSUME_TRAP_CODE])
        # the scalar remainder of chunk 0 is one restoring loop (sdiv) on scalars, never a vector loop (idiv)
        self.assertTrue(any(o.kind == 'label' and o.attrs['name'].startswith('sdiv') for o in ops))
        self.assertFalse(any(o.kind == 'label' and o.attrs['name'].startswith('idiv') for o in ops))
        self.assertIn('res', imp._v)
        self.assertNotIn('res', imp._offsets)           # an opaque data vector for the consumers

    def test_chunks_of_one_tensor_share_the_check_and_the_remainder(self):
        imp = importer(start=16)
        imp._contiguous_div(Op(), True, None)
        n_traps = kinds(imp).count('trap')
        n_loops = sum(1 for o in imp.b.region.ops if o.kind == 'label' and o.attrs['name'].startswith('sdiv_'))
        for start, key in ((32, 'sum2'), (48, 'sum3'), (0, 'sum0')):
            imp._offsets[key] = ('contiguous', key)
            imp._multiple[key] = 16
            imp._uscalar[key] = ('plus', 'pid', start)
            self.assertTrue(imp._contiguous_div(Op(a=key, res='r' + key), True, None))
        self.assertEqual(kinds(imp).count('trap'), n_traps)
        self.assertEqual(sum(1 for o in imp.b.region.ops if o.kind == 'label' and o.attrs['name'].startswith('sdiv_')), n_loops)

    def test_not_divisible_keeps_the_general_lowering(self):
        imp = importer(divisible=False)
        before = len(imp.b.region.ops)
        self.assertFalse(imp._contiguous_div(Op(), True, None))
        self.assertEqual(len(imp.b.region.ops), before)

    def test_unaligned_chunk_or_base_keeps_the_general_lowering(self):
        self.assertFalse(importer(start=7)._contiguous_div(Op(), True, None))
        self.assertFalse(importer(base_multiple=8)._contiguous_div(Op(), True, None))

    def test_the_quotient_is_not_handled(self):
        self.assertFalse(importer()._contiguous_div(Op(), False, None))

    def test_off_knob(self):
        os.environ['TNCA_CONTIG_REM'] = '0'
        try:
            self.assertFalse(importer()._contiguous_div(Op(), True, None))
        finally:
            del os.environ['TNCA_CONTIG_REM']

    def test_fp8_kernels_collect_the_start_rows_of_the_chunks(self):
        imp = importer(x8=True)
        self.assertTrue(imp._contiguous_div(Op(), True, None))
        self.assertEqual(len(imp._contig_info), 1)
        (group, lane, scalar), = imp._contig_info.values()
        self.assertEqual(lane, 1)                       # start 16 = chunk 1
        self.assertIn(group, imp._contig_rows)
        self.assertEqual(kinds(importer(x8=False)).count('vinsert'), 0)


class DivisionStart(unittest.TestCase):
    def test_scalar_start_is_31_minus_clz_with_the_zero_divisor_guard(self):
        imp = TTIRImporter(TargetInfo.default(), scratch_addr=0x3000, index_opt=True)
        ua, ub = imp.b.program_id(0), imp.b.program_id(1)
        imp._restoring_start_scalar(ua, ub)
        self.assertTrue(any(o.kind == 'vun' and o.attrs['op'] == 'clz' for o in imp.b.region.ops))
        self.assertTrue(any(o.kind == 'scmp' and o.attrs['cc'] == 'eq' for o in imp.b.region.ops))

    def test_off_knob_starts_at_31(self):
        os.environ['TNCA_DIV_CLZ'] = '0'
        try:
            imp = TTIRImporter(TargetInfo.default(), scratch_addr=0x3000, index_opt=True)
            imp._restoring_start_scalar(imp.b.program_id(0), imp.b.program_id(1))
            self.assertFalse(any(o.kind == 'vun' for o in imp.b.region.ops))
        finally:
            del os.environ['TNCA_DIV_CLZ']


class ImmediateOffsets(unittest.TestCase):
    def imp(self):
        return TTIRImporter(TargetInfo.default(), scratch_addr=0x3000, index_opt=True)

    def test_constant_part_goes_into_the_immediate(self):
        from tnca_cc.separable import Sep2D, Emitter
        imp = self.imp()
        em = Emitter(imp)
        base = imp.b.special('arg_base')
        sep = Sep2D([('one', None, 3, ()), ('row', None, 2, ()), ('col', None, 1, ())])
        self.assertEqual(em.scalar(sep, 2, scale=2, split=True), (None, 3 * 2 + 2 * 2 * 2))
        before = len(imp.b.region.ops)
        at, imm = imp._sep_address_imm(em, base, sep, 2, 2)
        self.assertIs(at, base)
        self.assertEqual(imm, 14)
        self.assertEqual(len(imp.b.region.ops), before)           # no add emitted

    def test_runtime_part_stays_in_the_register(self):
        from tnca_cc.separable import Sep2D, Emitter
        imp = self.imp()
        em = Emitter(imp)
        base = imp.b.special('arg_base')
        stride = imp.b.special('arg_base')
        sep = Sep2D([('one', None, 1, (stride,)), ('col', None, 1, ())])
        at, imm = imp._sep_address_imm(em, base, sep, 0, 2)
        self.assertEqual(imm, 0)
        kinds_ = [o.kind for o in imp.b.region.ops]
        self.assertEqual((kinds_.count('sbini'), kinds_.count('sbin')), (1, 1))   # stride * 2 and base + that

    def test_off_knob_and_out_of_range(self):
        from tnca_cc.separable import Sep2D, Emitter
        imp = self.imp()
        em = Emitter(imp)
        base = imp.b.special('arg_base')
        far = Sep2D([('one', None, 40000, ()), ('col', None, 1, ())])
        at, imm = imp._sep_address_imm(em, base, far, 0, 1)
        self.assertEqual(imm, 0)
        self.assertIsNot(at, base)
        os.environ['TNCA_SEP_IMM'] = '0'
        try:
            near = Sep2D([('one', None, 4, ()), ('col', None, 1, ())])
            at, imm = imp._sep_address_imm(em, base, near, 0, 1)
            self.assertEqual(imm, 0)
            self.assertIsNot(at, base)
        finally:
            del os.environ['TNCA_SEP_IMM']


class ArgumentDivisibility(unittest.TestCase):
    TEXT = ('module {\n  tt.func public @k(%A: !tt.ptr<f16>, %C: !tt.ptr<f16> {tt.divisibility = 16 : i32}, '
            '%M: i32 {tt.divisibility = 16 : i32}, %N: i32, %K: i32 {tt.divisibility = 16 : i32}) '
            'attributes {noinline = false} {\n    tt.return\n  }\n}\n')

    def test_reads_the_printed_signature(self):
        self.assertEqual(TTIRImporter._argument_divisibility(Fn(self.TEXT), 5), {1: 16, 2: 16, 4: 16})

    def test_a_count_mismatch_gives_nothing(self):
        self.assertEqual(TTIRImporter._argument_divisibility(Fn(self.TEXT), 4), {})
        self.assertEqual(TTIRImporter._argument_divisibility(Fn('no function here'), 1), {})


if __name__ == '__main__':
    unittest.main()
