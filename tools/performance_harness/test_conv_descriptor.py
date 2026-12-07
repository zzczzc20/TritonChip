"""2-D convolution through the descriptor template (tnca.conv_template): geometries, dtypes, bias, fallbacks.

Run on the native `tnca` device against the SystemC model (the same environment as test_depthwise.py):

    TNCA_TORCH_DEVICE=native TNCA_BACKEND=systemc-tlm-grid TNCA_TLM_BINARY=<tnca-chip> \
        python -m unittest tools.performance_harness.test_conv_descriptor

Every case compares the compiled result with PyTorch's CPU convolution, requires that nothing stays on the host,
and checks which lowering Inductor chose: the descriptor template for the supported geometries (one weight
re-layout kernel and one template kernel, no layout copy of the activation), upstream's template (with its
activation and weight copies) for the rest.
"""
from pathlib import Path
import os
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'python'), str(ROOT/'compiler/python'),
               str(ROOT/'tools/asm'), str(ROOT/'tools/performance_harness/systemc')]


class ConvDescriptorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import triton   # noqa: F401
        import tnca.torch_device as device
        if os.environ.get('TNCA_BACKEND', '').startswith('systemc-tlm'):
            import tlm_backend
            tlm_backend.register()
        device.register()
        cls.torch = torch
        torch.manual_seed(2026)

    def run_case(self, batch, cin, h, w, cout, kernel, stride, padding, dilation, groups, bias, dtype,
                 descriptor):
        torch = self.torch
        import torch.nn.functional as F
        from torch._inductor.utils import run_and_get_code
        from tnca.inductor import host_fallbacks, triton_kernels
        x = (torch.randn(batch, cin, h, w)*.5).to(dtype)
        weight = (torch.randn(cout, cin//groups, *kernel)*(cin*kernel[0]*kernel[1])**-.5).to(dtype)
        b = (torch.randn(cout)*.5).to(dtype) if bias else None
        fn = lambda a, k, c: F.conv2d(a, k, c, stride=stride, padding=padding, dilation=dilation,
                                       groups=groups)
        compiled = torch.compile(fn, backend='inductor', fullgraph=True, dynamic=False)
        actual, code = run_and_get_code(compiled, x.to('tnca'), weight.to('tnca'),
                                        b.to('tnca') if bias else None)
        self.assertFalse(host_fallbacks(code))
        names = triton_kernels(code)
        templates = [n for n in names if 'tem' in n]
        self.assertEqual(len(templates), 1, names)
        if descriptor:
            # the weight re-layout and the template: nothing else touches the activation
            self.assertEqual(len(names), 2, names)
        else:
            self.assertGreater(len(names), 2, names)
        ref = fn(x.float(), weight.float(), b.float() if bias else None)
        tol = 2e-4 if dtype == torch.float32 else 2e-2
        scale = max(float(ref.abs().max()), 1.0)
        self.assertLess(float((actual.cpu().float() - ref).abs().max())/scale, tol)

    def test_resnet_style_3x3_same_padding(self):
        torch = self.torch
        self.run_case(1, 16, 16, 16, 16, (3, 3), (1, 1), (1, 1), (1, 1), 1, False, torch.float32, True)
        self.run_case(2, 20, 12, 20, 20, (3, 3), (1, 1), (1, 1), (1, 1), 1, False, torch.float32, True)

    def test_bias_is_applied(self):
        torch = self.torch
        self.run_case(1, 16, 16, 16, 16, (3, 3), (1, 1), (1, 1), (1, 1), 1, True, torch.float32, True)

    def test_other_kernel_shapes_dilation_and_row_stride(self):
        torch = self.torch
        self.run_case(1, 8, 10, 10, 8, (5, 5), (1, 1), (2, 2), (1, 1), 1, True, torch.float32, True)
        self.run_case(1, 16, 12, 18, 16, (3, 3), (1, 1), (2, 2), (2, 2), 1, False, torch.float32, True)
        self.run_case(1, 16, 12, 16, 16, (3, 3), (2, 1), (1, 1), (1, 1), 1, False, torch.float32, True)
        self.run_case(1, 16, 10, 18, 24, (1, 3), (1, 1), (0, 1), (1, 1), 1, False, torch.float32, True)

    def test_channels_that_are_not_a_tile(self):
        torch = self.torch
        self.run_case(1, 5, 9, 11, 7, (3, 3), (1, 1), (1, 1), (1, 1), 1, True, torch.float32, True)

    def test_half_precision(self):
        torch = self.torch
        self.run_case(1, 16, 16, 16, 16, (3, 3), (1, 1), (1, 1), (1, 1), 1, True, torch.float16, True)

    def test_unsupported_geometries_keep_upstream_lowering(self):
        torch = self.torch
        # stride along the width, grouped
        self.run_case(1, 16, 16, 16, 16, (3, 3), (2, 2), (1, 1), (1, 1), 1, False, torch.float32, False)
        self.run_case(1, 16, 8, 8, 16, (3, 3), (1, 1), (1, 1), (1, 1), 2, False, torch.float32, False)


if __name__ == '__main__':
    unittest.main()
