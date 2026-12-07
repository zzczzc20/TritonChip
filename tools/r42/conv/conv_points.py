"""Convolution probes of the R42 `conv` study (correctness / measurement probes, not registered in any suite).

Loaded as a points module (kfuse_speed_tlm_run.py --points-module, or imported before archbench.run) so that the
descriptor convolution of tnca.conv_template meets what the ArchBench points never ask for: a bias, a width that
is not a multiple of the tile, a channel count that is not, stride, dilation, other kernel shapes, a half-precision
dtype, a grouped convolution (upstream's template), a 1x1 convolution (upstream's matmul). Each point compares with
PyTorch's CPU convolution at the point's own tolerance, like every ArchBench point; the family is `conv2dp`.
"""
import torch
import archbench.ops as O
from archbench.registry import Demand

DONE = set()

# name: (dtype, n, cin, h, w, cout, kh, kw, stride, padding, dilation, groups, bias)
PROBES = {
    'bias3x3':     ('fp32', 1, 16, 16, 16, 16, 3, 3, (1, 1), (1, 1), (1, 1), 1, True),
    'ragged3x3':   ('fp32', 2, 20, 12, 20, 20, 3, 3, (1, 1), (1, 1), (1, 1), 1, False),
    'oddc':        ('fp32', 1, 5, 9, 11, 7, 3, 3, (1, 1), (1, 1), (1, 1), 1, True),
    'narrow3x3':   ('fp32', 1, 8, 5, 5, 8, 3, 3, (1, 1), (1, 1), (1, 1), 1, True),
    'rowstride':   ('fp32', 1, 16, 12, 16, 16, 3, 3, (2, 1), (1, 1), (1, 1), 1, False),
    'dilated':     ('fp32', 1, 16, 12, 18, 16, 3, 3, (1, 1), (2, 2), (2, 2), 1, False),
    'k5x5':        ('fp32', 1, 8, 10, 10, 8, 5, 5, (1, 1), (2, 2), (1, 1), 1, True),
    'valid3x3':    ('fp32', 1, 16, 14, 18, 16, 3, 3, (1, 1), (0, 0), (1, 1), 1, False),
    'k1x3':        ('fp32', 1, 16, 10, 18, 24, 1, 3, (1, 1), (0, 1), (1, 1), 1, False),
    'stride2':     ('fp32', 1, 16, 16, 16, 16, 3, 3, (2, 2), (1, 1), (1, 1), 1, False),
    'grouped':     ('fp32', 1, 16, 8, 8, 16, 3, 3, (1, 1), (1, 1), (1, 1), 2, False),
    'pointwise':   ('fp32', 1, 16, 8, 8, 16, 1, 1, (1, 1), (0, 0), (1, 1), 1, True),
    'half3x3':     ('fp16', 1, 16, 16, 16, 16, 3, 3, (1, 1), (1, 1), (1, 1), 1, True),
}


def probe(name):
    pid_dtype, n, cin, h, w, cout, kh, kw, stride, padding, dilation, groups, bias = PROBES[name]
    oh = (h + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    ow = (w + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1

    def mk(seed):
        g = O.gen(seed)
        m = torch.nn.Conv2d(cin, cout, (kh, kw), stride=stride, padding=padding, dilation=dilation,
                            groups=groups, bias=bias)
        with torch.no_grad():
            m.weight.copy_(O.randn(g, m.weight.shape, 'fp32', (kh * kw * cin // groups) ** -0.5))
            if bias:
                m.bias.copy_(O.randn(g, m.bias.shape, 'fp32', 0.5))
        if pid_dtype != 'fp32':
            m = m.to(torch.float16)
        return m, (O.randn(g, (n, cin, h, w), pid_dtype),)
    params = dict(name=name)
    pid = f'op.conv2dp/small/{pid_dtype}-{name}'
    if pid in DONE:
        return pid
    DONE.add(pid)
    O.op('conv2dp', 'small', pid_dtype, params, mk,
         Demand(macs=n * cout * (cin // groups) * kh * kw * oh * ow,
                read_bytes=(n * cin * h * w + cout * (cin // groups) * kh * kw) * (4 if pid_dtype == 'fp32' else 2),
                write_bytes=n * cout * oh * ow * (4 if pid_dtype == 'fp32' else 2)),
         note='conv probe')    # the registry's default tolerance of the dtype (fp32 2e-4, fp16 2e-2)
    return pid


for _name in PROBES:
    probe(_name)
