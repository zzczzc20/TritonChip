"""The model's RMS norm of one row as one hand-written kernel.

Token-by-token decode normalises one row of hidden states twice a layer and once before the vocabulary
projection. Compiled from the model's own arithmetic that is a reduction kernel of 24-37 thousand cycles for
2048 elements; `tnca_cc.gemv.build_rms_norm` is the same arithmetic (binary32 mean and scaling, the scaled row
rounded to bfloat16, the product with the weight rounded to bfloat16) laid out for the transfer engine and
the vector unit: the row moves as whole lines into windows, not as vector loads.

    rms_norm(x, weight, eps)        x [.., width] with one row, weight [width], both bfloat16

`rms_norm` is a custom operator, one launch; inside a compiled graph it is one call. TNCA_GEMV=1 with 'norm'
among TNCA_GEMV_LAYERS selects it (tnca.gemv_attention.layers).
"""
import os

from . import gemv_attention as A
from . import gemv_linear as L


def selected():
    return L.enabled() and 'norm' in A.layers()


def supported(width):
    """The widths the kernel is planned for (whole loop bodies)."""
    from tnca_cc import gemv as GV
    return width > 0 and (width * 2) % (GV.LINE * 2 * GV.NORM_LINES) == 0


def _maps(state, width):
    """The kernel's three TensorMaps for this width, on the device once a session (the kernel writes the bases)."""
    import struct
    from tnca_cc import gemv as GV
    key = ('rms_norm maps', width)
    buf = state.maps.get(key)
    if buf is None:
        buf = state.session.allocate(3 * 256, name='gemv norm maps')
        state.session.upload(buf, b''.join(struct.pack('<Q', word) for m in GV.norm_maps(width) for word in m))
        state.maps[key] = buf
    return buf


def _module(state, width, eps):
    from tnca import aot
    from tnca.triton_backend.driver import _load
    from tnca_cc import gemv as GV
    key = ('rms_norm', width, eps)
    path = state.modules.get(key)
    if path is None:
        name = f'gemv_rms_norm_w{width}_e' + float(eps).hex().replace('.', '').replace('+', '').replace('-', 'm')

        def program(b, target):
            GV.build_rms_norm(b, width, eps=eps)
            b.exit()
        root = os.path.join(os.environ.get('TNCA_GEMV_CACHE') or
                            os.path.join(os.path.expanduser('~'), '.cache', 'tnca-gemv'), L.profile())
        os.makedirs(root, exist_ok=True)
        path = aot.compile_aot(program, kernel_name=name, signature=dict(GV.NORM_SIGNATURE), source_kind='tnca-ir',
                               profile=L.profile(), options={'opt_level': 2},
                               output=os.path.join(root, f'{name}.{os.getpid()}.tnca')).path
        state.modules[key] = path
    _session, module = _load(state.session, path)
    return module, os.path.basename(path).split('.')[0]


def launch(x, weight, eps):
    """One row's norm on the tnca device; the result has x's shape."""
    import time
    import torch
    from tnca.torch_device import MEMORY
    from tnca.torch_device.queue import submit_queued
    started = time.perf_counter()
    width = weight.numel()
    for name, tensor in (('x', x), ('weight', weight)):
        if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous() or tensor.numel() != width:
            raise RuntimeError(f'tnca gemv norm: {name} must be one contiguous bfloat16 row of {width}, '
                               f'not {tuple(tensor.shape)} {tensor.dtype}')
    session = MEMORY.session()
    state = A._state(session)
    with state.lock:
        module, name = _module(state, width, float(eps))
        maps = _maps(state, width)
    out = torch.empty(width, dtype=torch.bfloat16, device=x.device)
    bound = A._bind(dict(x=L._ref(x, session), out=L._ref(out, session), w=L._ref(weight, session)))
    bound['maps'] = maps
    grid = (1, 1, 1)
    submitted = time.perf_counter()
    event = submit_queued(session, module, bound, grid, label=name)
    L.record(name, session, module, bound, grid, (x, weight, out), event, 0, submitted - started)
    return out.view(x.shape)


_operator = None


def operator():
    """`tnca_gemv::rms_norm(x, weight, eps) -> out`, defined on first use (before any graph that uses it is
    traced)."""
    global _operator
    if _operator is None:
        import torch

        @torch.library.custom_op('tnca_gemv::rms_norm', mutates_args=())
        def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
            return launch(x, weight, eps)

        @rms_norm.register_fake
        def _(x, weight, eps):
            return x.new_empty(x.shape)

        _operator = rms_norm
    return _operator


def rms_norm(x, weight, eps):
    return _operator(x, weight, eps)
