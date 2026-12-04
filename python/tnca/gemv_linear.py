"""Linear layers at one row of activations on the matrix-vector path.

Token-by-token decode makes every linear layer a matrix-vector product: each
weight byte is used once. `m.mmv.dp.async` (capability `matrix_mv`, image
parameter MTX_GEMV) reads a fresh 64-byte register of weights every row cycle,
and the weights reach it packed so that the line-wide transfer engine moves
them (compiler/python/tnca_cc/gemv.py). This module is what a model calls:

    pack_fp8(weight) / pack_bf16(weight)   host, once per weight, before the model is placed
    scale_table(scales, n)                 the FP8 layer's weight scales as the kernel reads them
    linear(x, packed, wscale, n, kind)     the product, on the device, inside a compiled graph

`linear` is a custom operator, so torch.compile keeps it as one call in the
graph; its implementation submits one launch of a kernel built by
`tnca_cc.gemv.build_linear` through the same code store and launch queue as
the Triton kernels. Nothing is read back from the device.

The kernels are compiled for the profile named by TNCA_GEMV_PROFILE (default
core-r42-gemv). The session must be that machine: TNCA_SESSION_PROFILE names
it while TNCA_PROFILE stays the profile the Triton kernels are compiled for
(the machine executes their artifacts, spec/r1_profiles.json
`executes_artifacts_of`).
"""
import os
import threading

import numpy as np

KIND_FP8 = 0
KIND_BF16 = 1
_ELEMENT = {KIND_FP8: ('e4m3', 1, 4), KIND_BF16: ('bf16', 2, 2)}     # format, bytes, elements per rounding group
STEP = 256                                                           # outputs per matrix command
BLOCK = 128


def enabled():
    return os.environ.get('TNCA_GEMV') == '1'


def stream():
    """TNCA_GEMV_STREAM=1: the weights are packed in the matrix stream's order and the linear kernels take them
    from the stream (capability matrix_stream, image parameter MTX_GEMV 2). Read when a weight is packed and
    when a kernel is built: set it before the model is installed and leave it."""
    return os.environ.get('TNCA_GEMV_STREAM') == '1'


def outlets(n_pad):
    """TNCA_GEMV_OUTLETS=<memory outlets of the image>, with the stream, on an image whose home slice is the line
    number modulo that count: a layer of at least that many 256-output steps keeps each step's lines on one
    outlet, and each core reads through its own (tnca_cc.gemv.StreamPlan). 1 (default) is the packed layout.
    Read when a weight is packed and when a kernel is built, like `stream`."""
    count = int(os.environ.get('TNCA_GEMV_OUTLETS') or 1)
    return count if stream() and count > 1 and n_pad // STEP >= count else 1


def profile():
    return os.environ.get('TNCA_GEMV_PROFILE', 'core-r42-stream' if stream() else 'core-r42-gemv')


def padded(n):
    return -(-n // STEP) * STEP


# ---- host: packing -----------------------------------------------------------
def _pack(codes, n, k, group):
    """W[n][k] element patterns -> Wp[nb][s][j * 16 + lane] = W[nb * 16 + lane][s * group + j], as bytes.
    For the matrix stream (`stream()`): Wp[step][s][row][j * 16 + lane] = W[(step * 16 + row) * 16 + lane][s * group + j],
    a step's lines in the order the matrix unit takes them, placed as `outlets` has them."""
    n_pad = padded(n)
    if n_pad != n:
        codes = np.concatenate([codes, np.zeros((n_pad - n, k), dtype=codes.dtype)])
    if stream():
        packed = np.ascontiguousarray(codes.reshape(n_pad // STEP, 16, 16, k // group, group)
                                      .transpose(0, 3, 1, 4, 2)).tobytes()
        if outlets(n_pad) == 1:
            return packed
        from tnca_cc import gemv as GV
        return GV.place_stream(packed, GV.stream_plan(n_pad, k, {4: 'e4m3', 2: 'bf16'}[group], outlets(n_pad)))
    return np.ascontiguousarray(codes.reshape(n_pad // 16, 16, k // group, group).transpose(0, 2, 3, 1)).tobytes()


def pack_fp8(weight):
    """A float8_e4m3fn weight [N, K] on the host -> the packed bytes as a uint8 tensor (N rounded up to 256)."""
    import torch
    n, k = weight.shape
    if k % BLOCK:
        raise ValueError(f'K = {k} is not a multiple of {BLOCK}')
    codes = weight.detach().contiguous().view(torch.uint8).numpy()
    return torch.frombuffer(bytearray(_pack(codes, n, k, 4)), dtype=torch.uint8)


def pack_bf16(weight):
    """A bfloat16 weight [N, K] on the host -> the packed bytes as a uint8 tensor (N rounded up to 256)."""
    import torch
    n, k = weight.shape
    if k % 32:
        raise ValueError(f'K = {k} is not a multiple of 32')
    codes = weight.detach().contiguous().view(torch.int16).numpy().view(np.uint16)
    return torch.frombuffer(bytearray(_pack(codes, n, k, 2)), dtype=torch.uint8)


def scale_table(scales, n):
    """The [N/128, K/128] weight scales as binary32, rows padded with zeros to the padded N."""
    import torch
    table = scales.detach().to(torch.float32)
    rows = padded(n) // BLOCK
    if table.shape[0] < rows:
        table = torch.cat([table, torch.zeros(rows - table.shape[0], table.shape[1])])
    return table.contiguous()


# ---- device: one launch --------------------------------------------------------
class _State:
    """What one device session holds for these launches: the runtime block, the weight maps, the kernels."""

    def __init__(self, session):
        from tnca_cc import gemv as GV
        self.session = session
        self.GV = GV
        self.lock = threading.Lock()
        self.maps = {}
        self.modules = {}
        self.block = session.allocate(GV.RT_BYTES + 64, name='gemv runtime block')
        self.block_offset = -self.block.addr % 64
        session.upload(self.block, GV.runtime_block(self.block.addr + self.block_offset), offset=self.block_offset)
        active = getattr(session, 'active_cores', None)
        self.cores = max(1, bin(active).count('1')) if active else 1

    def weight_map(self, address, n_pad, k, kind):
        key = (address, n_pad, k, kind, stream(), outlets(n_pad))
        buf = self.maps.get(key)
        if buf is None:
            if address % 64:
                raise RuntimeError(f'tnca gemv: packed weights at {address:#x} are not on a 64-byte line')
            plan = self.plan(n_pad, k, kind)
            buf = self.session.allocate(256, name='gemv weight map')
            self.session.upload(buf, b''.join(int(w).to_bytes(8, 'little') for w in plan.w_map(address)))
            self.maps[key] = buf
        return buf

    def plan(self, n_pad, k, kind):
        if stream():
            return self.GV.stream_plan(n_pad, k, _ELEMENT[kind][0], outlets(n_pad))
        return self.GV.GemvPlan(n_pad, k, _ELEMENT[kind][0], 1)

    def weight_bytes(self, n_pad, k, kind):
        return self.plan(n_pad, k, kind).weight_bytes if stream() else n_pad * k * _ELEMENT[kind][1]

    def module(self, n_pad, k, kind):
        from tnca import aot
        from tnca.triton_backend.driver import _load
        programs = min(self.cores, n_pad // STEP, self.GV.MAX_PROGRAMS)
        spread = outlets(n_pad)
        key = (n_pad, k, kind, programs, stream(), spread)
        path = self.modules.get(key)
        if path is None:
            GV, plan = self.GV, self.plan(n_pad, k, kind)
            name = (f'gemv_linear_{_ELEMENT[kind][0]}_{n_pad}x{k}_p{programs}' + ('_sx' if stream() else '')
                    + (f'_o{spread}' if spread > 1 else ''))

            def program(b, target):
                GV.build_linear(b, plan, programs=programs, scaled=kind == KIND_FP8)
                b.exit()
            root = os.path.join(os.environ.get('TNCA_GEMV_CACHE') or
                                os.path.join(os.path.expanduser('~'), '.cache', 'tnca-gemv'), profile())
            os.makedirs(root, exist_ok=True)
            path = aot.compile_aot(program, kernel_name=name, signature=dict(GV.LINEAR_SIGNATURE),
                                   source_kind='tnca-ir', profile=profile(), options={'opt_level': 2},
                                   output=os.path.join(root, f'{name}.{os.getpid()}.tnca')).path
            self.modules[key] = path
        _session, module = _load(self.session, path)
        return module, programs, os.path.basename(path).split('.')[0]


_states = {}
_states_lock = threading.Lock()


def _state(session):
    key = (session.id, session.epoch)
    with _states_lock:
        state = _states.get(key)
        if state is None:
            state = _states[key] = _State(session)
        return state


def _ref(tensor, session):
    from tnca.torch_device import MEMORY, storage_address
    buf, base = MEMORY.locate(storage_address(tensor))
    if buf.session_id != session.id or buf.epoch != session.epoch:
        raise RuntimeError('tnca gemv: a tensor belongs to another session or epoch')
    offset = base + tensor.storage_offset() * tensor.element_size()
    return buf, offset


def record(name, session, module, bound, grid, tensors, event, resident_bytes, host_seconds, *, capture=True):
    """A launch of this path into what the Triton driver keeps for its own: the launch summaries, the launch
    logs, and (with `capture`) the graph being captured, so that a launch plan made of it replays the launch
    like any other. `tensors` are kept alive with the captured launch."""
    from tnca.triton_backend import driver
    moved = dict(upload_bytes=0, download_bytes=0, resident_bytes=resident_bytes)
    for summary in driver._active_summaries():
        summary.record(name, session, event, moved)
    if capture:
        from tnca.torch_device.graph import active_capture
        captured = active_capture()
        if captured is not None:
            captured._append((session, module, dict(bound), grid, tuple(tensors)),
                             dict(kernel=name, grid=grid, profile=profile(), backend=session.backend_name))
    if driver._active_logs():
        entry = dict(kernel=name, grid=grid, profile=profile(), backend=session.backend_name, stream_id=None,
                     artifact=None, artifact_path=None, device_cycles=event.device_cycles,
                     program_cycles=list(event.program_cycles or []), device_timing=event.device_timing,
                     counters=event.counters,
                     host_seconds=dict(upload=round(host_seconds, 6), run=0.0, download=0.0),
                     _event=event, _session=session, **moved)
        for log in driver._active_logs():
            log.append(entry)


def launch(x, packed, wscale, n, kind):
    """y[..., n] = W . x for one row of bfloat16 activations `x` [..., K] on the tnca device."""
    import time
    import torch
    from tnca.torch_device import MEMORY
    from tnca.torch_device.queue import submit_queued
    if kind not in _ELEMENT:
        raise ValueError(f'tnca gemv: unknown layer kind {kind}')
    k = x.shape[-1]
    if x.numel() != k or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise RuntimeError(f'tnca gemv: activations must be one contiguous bfloat16 row, not {tuple(x.shape)} {x.dtype}')
    _fmt, element, _group = _ELEMENT[kind]
    n_pad = padded(n)
    started = time.perf_counter()
    session = MEMORY.session()
    state = _state(session)
    if state.weight_bytes(n_pad, k, kind) != packed.numel():
        raise RuntimeError(f'tnca gemv: {packed.numel()} packed bytes are not a padded {n} x {k} weight as '
                           f'TNCA_GEMV_STREAM and TNCA_GEMV_OUTLETS have it now')
    with state.lock:
        wbuf, woff = _ref(packed, session)
        wmap = state.weight_map(wbuf.addr + woff, n_pad, k, kind)
        module, programs, name = state.module(n_pad, k, kind)
    out = torch.empty(n_pad, dtype=torch.bfloat16, device=x.device)
    refs = dict(x=_ref(x, session), out=_ref(out, session), wscale=_ref(wscale, session))
    bound = {key: (buf if not off else (buf, off)) for key, (buf, off) in refs.items()}
    bound['wmap'] = wmap
    bound['rt'] = (state.block, state.block_offset) if state.block_offset else state.block
    grid = (programs, 1, 1)
    submitted = time.perf_counter()
    event = submit_queued(session, module, bound, grid, label=name)
    record(name, session, module, bound, grid, (x, packed, wscale, out), event,
           x.untyped_storage().nbytes() + packed.untyped_storage().nbytes(), submitted - started)
    return out[:n].view(*x.shape[:-1], n)


# ---- the operator a compiled graph calls --------------------------------------
_operator = None


def operator():
    """`tnca_gemv::linear(x, packed, wscale, n, kind) -> y`, defined on first use."""
    global _operator
    if _operator is None:
        import torch

        @torch.library.custom_op('tnca_gemv::linear', mutates_args=())
        def linear(x: torch.Tensor, packed: torch.Tensor, wscale: torch.Tensor, n: int, kind: int) -> torch.Tensor:
            return launch(x, packed, wscale, n, kind)

        @linear.register_fake
        def _(x, packed, wscale, n, kind):
            return x.new_empty((*x.shape[:-1], n))

        _operator = linear
    return _operator


def linear(x, packed, wscale, n, kind):
    """The operator, for a model's forward. Call `operator()` once before any graph that uses it is traced:
    an operator cannot be defined from inside a trace."""
    return _operator(x, packed, wscale, n, kind)
