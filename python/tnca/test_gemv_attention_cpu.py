"""Host-side checks of attention on the matrix-vector path: the packed cache layouts against the addresses the
kernel writes, the plan's refusals, the layer selection, and that both kernels compile. No device."""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / 'compiler/python', ROOT / 'tools/asm'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tnca_cc import gemv as GV                                             # noqa: E402
from tnca_cc.diagnostics import Diagnostic                                 # noqa: E402


def halfwords(data):
    return [int.from_bytes(data[i:i + 2], 'little') for i in range(0, len(data), 2)]


class Layouts(unittest.TestCase):
    def setUp(self):
        self.plan = GV.AttentionPlan(4, 2, 64, 32)

    def test_a_key_row_is_where_the_scatter_puts_it(self):
        t, d = self.plan.bucket, self.plan.head_dim
        keys = [1 + row * d + col for row in range(t) for col in range(d)]
        packed = halfwords(GV.pack_keys(keys, self.plan))
        for row in (0, 5, 16, 31):
            block = (row >> 4) * (d // 2 * 64) // 2                       # in halfwords
            for col in range(d):
                chunk, lane = divmod(col, 16)
                pattern = (lane >> 1) * 32 + (lane & 1) * 16              # _scatter_pattern
                at = block + chunk * 8 * 64 // 2 + pattern + (row & 15)
                self.assertEqual(packed[at], keys[row * d + col])

    def test_a_value_row_is_half_lines_a_block_apart(self):
        t, d = self.plan.bucket, self.plan.head_dim
        values = [1 + row * d + col for row in range(t) for col in range(d)]
        packed = halfwords(GV.pack_values(values, self.plan))
        for row in (0, 5, 16, 31):
            for block in range(d // 16):
                at = (row * 32 + block * (t // 2) * 64) // 2
                self.assertEqual(packed[at:at + 16], values[row * d + block * 16:row * d + block * 16 + 16])

    def test_the_packed_sizes_are_the_plans(self):
        plan = GV.AttentionPlan(16, 8, 128, 64)
        self.assertEqual(plan.key_bytes, 256 * 128 * 2)                    # positions padded to a 256-output step
        self.assertEqual(plan.value_bytes, 256 * 64 * 2)                   # outputs padded from 128 to 256
        self.assertEqual(len(plan.maps(0x10000, 0x200000)), 2 * 8 * 256)
        self.assertEqual(plan.stage_p % 64, 0)
        self.assertLessEqual(plan.stage_s + plan.bucket * 4, GV.STAGE_BYTES)

    def test_what_is_not_planned_is_refused(self):
        for shape in ((16, 8, 128, 48), (16, 8, 128, 320), (16, 8, 100, 64), (16, 6, 128, 64), (16, 8, 128, 4096)):
            with self.assertRaises(Diagnostic, msg=shape):
                GV.AttentionPlan(*shape)
        with self.assertRaises(Diagnostic):
            GV.AttentionPlan(16, 8, 128, 64).maps(0x10008, 0x200000)


class Kernels(unittest.TestCase):
    def test_both_kernels_compile_for_the_machine(self):
        from tnca import aot
        import tempfile
        plan = GV.AttentionPlan(16, 8, 128, 256)
        with tempfile.TemporaryDirectory() as tmp:
            for name, build, signature in (('attention', GV.build_attention, GV.ATTENTION_SIGNATURE),
                                           ('pack', GV.build_attention_pack, GV.PACK_SIGNATURE)):
                def program(b, target, build=build):
                    build(b, plan, programs=3)
                    b.exit()
                art = aot.compile_aot(program, kernel_name=name, signature=dict(signature), source_kind='tnca-ir',
                                      profile='core-r42-gemv', options={'opt_level': 2},
                                      output=os.path.join(tmp, f'{name}.tnca'))
                self.assertGreater(len(art.asm['hex'].splitlines()), 50)
        with self.assertRaises(Diagnostic):
            GV.build_attention(None, plan, programs=9)

    def test_the_rms_norm_compiles_and_refuses_a_ragged_width(self):
        from tnca import aot
        import tempfile

        def program(b, target):
            GV.build_rms_norm(b, 2048, eps=1e-6)
            b.exit()
        with tempfile.TemporaryDirectory() as tmp:
            art = aot.compile_aot(program, kernel_name='norm', signature=dict(GV.NORM_SIGNATURE),
                                  source_kind='tnca-ir', profile='core-r42-gemv', options={'opt_level': 2},
                                  output=os.path.join(tmp, 'norm.tnca'))
        words = len(art.asm['hex'].splitlines())
        self.assertGreater(words, 50)
        self.assertLess(words, 800)             # two loops over windows, not 64 lines unrolled
        self.assertEqual(len(GV.norm_maps(2048)), 3)
        with self.assertRaises(Diagnostic):
            GV.build_rms_norm(None, 2000)


class Stream(unittest.TestCase):
    def test_the_linear_kernels_compile_on_the_stream(self):
        from tnca import aot
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            for dtype, scaled, n, k in (('e4m3', True, 1024, 2048), ('bf16', False, 768, 2048)):
                plan = GV.stream_plan(n, k, dtype)
                self.assertEqual(plan.k_per_command, GV.STREAM_COMMAND_K[dtype])

                def program(b, target, plan=plan, scaled=scaled):
                    GV.build_linear(b, plan, programs=3, scaled=scaled)
                    b.exit()
                art = aot.compile_aot(program, kernel_name=f'lin_{dtype}', signature=dict(GV.LINEAR_SIGNATURE),
                                      source_kind='tnca-ir', profile='core-r42-stream', options={'opt_level': 2},
                                      output=os.path.join(tmp, f'{dtype}.tnca'))
                self.assertGreater(len(art.asm['hex'].splitlines()), 50)
        self.assertEqual(len(GV.runtime_block(4096)), GV.RT_SCALES)

    def test_the_host_packing_is_the_stream_order(self):
        try:
            import numpy as np
            from tnca import gemv_linear as L
        except ModuleNotFoundError as missing:
            self.skipTest(str(missing))
        saved = os.environ.get('TNCA_GEMV_STREAM')
        try:
            os.environ['TNCA_GEMV_STREAM'] = '1'
            for group, dtype, name in ((4, np.uint8, 'e4m3'), (2, np.uint16, 'bf16')):
                n, k = 512, 64
                codes = (np.arange(n * k, dtype=np.uint32) * 2654435761 >> 7).astype(dtype).reshape(n, k)
                self.assertEqual(L._pack(codes, n, k, group),
                                 GV.pack_weights_stream(codes.reshape(-1).tolist(), n, k, name))
            os.environ['TNCA_GEMV_STREAM'] = '0'
            self.assertEqual(L._pack(codes, n, k, 2), GV.pack_weights(codes.reshape(-1).tolist(), n, k, 'bf16'))
        finally:
            if saved is None:
                os.environ.pop('TNCA_GEMV_STREAM', None)
            else:
                os.environ['TNCA_GEMV_STREAM'] = saved


class Selection(unittest.TestCase):
    def test_layers(self):
        try:
            from tnca import gemv_attention as A
        except ModuleNotFoundError as missing:                             # the host module needs numpy
            self.skipTest(str(missing))
        saved = os.environ.get('TNCA_GEMV_LAYERS')
        try:
            everything = {'fp8', 'head', 'attention', 'norm'}
            for text, want in ((None, everything), ('all', everything), ('linear', {'fp8', 'head'}),
                               ('fp8', {'fp8'}), ('head,attention', {'head', 'attention'}),
                               ('linear,norm', {'fp8', 'head', 'norm'})):
                if text is None:
                    os.environ.pop('TNCA_GEMV_LAYERS', None)
                else:
                    os.environ['TNCA_GEMV_LAYERS'] = text
                self.assertEqual(A.layers(), want)
            os.environ['TNCA_GEMV_LAYERS'] = 'everything'
            with self.assertRaises(ValueError):
                A.layers()
        finally:
            if saved is None:
                os.environ.pop('TNCA_GEMV_LAYERS', None)
            else:
                os.environ['TNCA_GEMV_LAYERS'] = saved


if __name__ == '__main__':
    unittest.main()
