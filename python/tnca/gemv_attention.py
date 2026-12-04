"""Attention at one row of queries on the matrix-vector path.

Token-by-token decode attends with one query row, so for each head both
products of attention are matrix-vector products: the scores are the key cache
against the query, the output is the value cache (transposed) against the
probabilities. `m.mmv.dp.async` takes them when the caches are packed the way
it takes weights (compiler/python/tnca_cc/gemv.py, "attention at one query
row"). This module is what a model calls:

    packed_caches(heads, keys)                  two zeroed byte tensors beside one layer's key and value caches
    attention(q, k, v, q_weight, k_weight, cos, sin, keys, values, pk, pv, length, eps)
                                                 one token, from its three projections: the query and key norms
                                                 and rotary embedding, its row into the caches, the attention
                                                 output
    pack(keys, values, pk, pv, length, heads)    the rows a prefill wrote, into the packed caches

`attention` is a custom operator, one launch; inside a compiled graph it is
one call. It writes the token's row into the model's caches as well, so a later
prefill reads them as it always did, and it reads `length` (the model's
`cumulative_length`) without writing it: the graph advances it.

The packed caches are current only while every write to the model's caches
since the last `pack` came from `attention`. A prefill, a rewind or a restore
leaves them stale, and the caller runs `pack` before the next `attention`
(tools/models/chat.py keeps that flag on the cache).
"""
import os
import threading

from . import gemv_linear as L


def selected():
    """TNCA_GEMV=1 and 'attention' among TNCA_GEMV_LAYERS (default: all)."""
    return L.enabled() and 'attention' in layers()


def layers():
    """The parts of the model TNCA_GEMV_LAYERS puts on the path: a comma-separated subset of fp8, head,
    attention and norm (the RMS norms of one row, tnca.gemv_norm); 'all' (the default) is the four, 'linear'
    the two linear kinds."""
    names = set()
    for word in os.environ.get('TNCA_GEMV_LAYERS', 'all').split(','):
        word = word.strip()
        if word == 'all':
            names |= {'fp8', 'head', 'attention', 'norm'}
        elif word == 'linear':
            names |= {'fp8', 'head'}
        elif word in ('fp8', 'head', 'attention', 'norm'):
            names.add(word)
        elif word:
            raise ValueError(f'TNCA_GEMV_LAYERS={os.environ["TNCA_GEMV_LAYERS"]!r}')
    return names


def plan_for(heads, kv_heads, head_dim, bucket):
    from tnca_cc import gemv as GV
    return GV.AttentionPlan(heads, kv_heads, head_dim, bucket)


def packed_caches(heads, keys):
    """Zeroed packed caches for a layer whose key cache is `keys` [1, kv_heads, bucket, head_dim], on its device.
    Raises tnca_cc's Diagnostic for a shape the kernels are not planned for."""
    import torch
    _batch, kv_heads, bucket, head_dim = keys.shape
    plan = plan_for(heads, kv_heads, head_dim, bucket)
    return (torch.zeros(kv_heads * plan.key_bytes + 64, dtype=torch.uint8, device=keys.device),
            torch.zeros(kv_heads * plan.value_bytes + 64, dtype=torch.uint8, device=keys.device))


class _State:
    """What one device session holds for these launches, beside gemv_linear's: the cache maps and the kernels."""

    def __init__(self, session):
        self.linear = L._state(session)
        self.session = session
        self.lock = threading.Lock()
        self.maps = {}
        self.modules = {}

    def cache_maps(self, plan, key_base, value_base):
        key = (key_base, value_base, plan.heads, plan.kv_heads, plan.head_dim, plan.bucket)
        buf = self.maps.get(key)
        if buf is None:
            buf = self.session.allocate(2 * plan.kv_heads * 256, name='gemv attention maps')
            self.session.upload(buf, plan.maps(key_base, value_base))
            self.maps[key] = buf
        return buf

    def module(self, plan, which, eps=None):
        from tnca import aot
        from tnca.triton_backend.driver import _load
        from tnca_cc import gemv as GV
        programs = min(self.linear.cores, plan.kv_heads, GV.MAX_PROGRAMS)
        key = (which, plan.heads, plan.kv_heads, plan.head_dim, plan.bucket, programs, eps)
        path = self.modules.get(key)
        if path is None:
            build, signature = {'attention': (GV.build_attention, GV.ATTENTION_SIGNATURE),
                                'pack': (GV.build_attention_pack, GV.PACK_SIGNATURE)}[which]
            name = f'gemv_{which}_h{plan.heads}x{plan.kv_heads}_d{plan.head_dim}_t{plan.bucket}_p{programs}'
            options = {}
            if eps is not None:
                # the norms' epsilon is a constant of the kernel
                options['eps'] = eps
                name += '_e' + float(eps).hex().replace('.', '').replace('+', '').replace('-', 'm')

            def program(b, target):
                build(b, plan, programs=programs, **options)
                b.exit()
            root = os.path.join(os.environ.get('TNCA_GEMV_CACHE') or
                                os.path.join(os.path.expanduser('~'), '.cache', 'tnca-gemv'), L.profile())
            os.makedirs(root, exist_ok=True)
            path = aot.compile_aot(program, kernel_name=name, signature=dict(signature), source_kind='tnca-ir',
                                   profile=L.profile(), options={'opt_level': 2},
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


def _bind(refs):
    return {key: (buf if not off else (buf, off)) for key, (buf, off) in refs.items()}


def _caches(session, state, heads, keys, values, packed_keys, packed_values):
    """The plan of a layer's caches and the launch arguments that name them."""
    import torch
    if keys.dim() != 4 or keys.shape[0] != 1 or keys.shape != values.shape or keys.dtype != torch.bfloat16 \
            or values.dtype != torch.bfloat16 or not keys.is_contiguous() or not values.is_contiguous():
        raise RuntimeError(f'tnca gemv attention: caches must be contiguous bfloat16 [1, heads, positions, dim], '
                           f'not {tuple(keys.shape)} {keys.dtype}')
    _batch, kv_heads, bucket, head_dim = keys.shape
    plan = plan_for(heads, kv_heads, head_dim, bucket)
    if packed_keys.numel() != kv_heads * plan.key_bytes + 64 or packed_values.numel() != kv_heads * plan.value_bytes + 64:
        raise RuntimeError('tnca gemv attention: the packed caches are not this layer\'s (packed_caches)')
    kbuf, koff = L._ref(packed_keys, session)
    vbuf, voff = L._ref(packed_values, session)
    key_base, value_base = kbuf.addr + koff, vbuf.addr + voff
    maps = state.cache_maps(plan, key_base + -key_base % 64, value_base + -value_base % 64)
    return plan, dict(_bind(dict(keys=L._ref(keys, session), values=L._ref(values, session))), maps=maps)


def launch(q, k, v, q_weight, k_weight, cos, sin, keys, values, packed_keys, packed_values, length, eps):
    """One token's attention on the tnca device from its projections: q [.., heads * D], k and v
    [.., kv_heads * D], the norm weights and the position's rotary tables [.., D], all bfloat16; the result is
    [1, 1, heads * D] bfloat16."""
    import time
    import torch
    from tnca.torch_device import MEMORY
    from tnca.torch_device.queue import submit_queued
    started = time.perf_counter()
    head_dim = keys.shape[-1]
    for name, tensor in (('q', q), ('k', k), ('v', v), ('q_weight', q_weight), ('k_weight', k_weight),
                         ('cos', cos), ('sin', sin)):
        if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous() or tensor.numel() % head_dim:
            raise RuntimeError(f'tnca gemv attention: {name} must be contiguous bfloat16 rows of {head_dim}, '
                               f'not {tuple(tensor.shape)} {tensor.dtype}')
    heads = q.numel() // head_dim
    if k.numel() != keys.shape[1] * head_dim or v.numel() != k.numel():
        raise RuntimeError('tnca gemv attention: one row of keys and values for each key/value head')
    if any(tensor.numel() != head_dim for tensor in (q_weight, k_weight, cos, sin)):
        raise RuntimeError('tnca gemv attention: the norm weights and the rotary tables are one head wide')
    if length.numel() != 1 or length.dtype != torch.int64:
        raise RuntimeError('tnca gemv attention: the length is one int64')
    session = MEMORY.session()
    state = _state(session)
    with state.lock:
        plan, bound = _caches(session, state, heads, keys, values, packed_keys, packed_values)
        module, programs, name = state.module(plan, 'attention', float(eps))
    out = torch.empty(heads * head_dim, dtype=torch.bfloat16, device=q.device)
    bound.update(_bind(dict(q=L._ref(q, session), k=L._ref(k, session), v=L._ref(v, session),
                            out=L._ref(out, session), length=L._ref(length, session),
                            qw=L._ref(q_weight, session), kw=L._ref(k_weight, session),
                            cos=L._ref(cos, session), sin=L._ref(sin, session))))
    block = state.linear
    bound['rt'] = (block.block, block.block_offset) if block.block_offset else block.block
    grid = (programs, 1, 1)
    submitted = time.perf_counter()
    event = submit_queued(session, module, bound, grid, label=name)
    L.record(name, session, module, bound, grid,
             (q, k, v, q_weight, k_weight, cos, sin, keys, values, packed_keys, packed_values, length, out),
             event, keys.untyped_storage().nbytes() + values.untyped_storage().nbytes(), submitted - started)
    return out.view(1, 1, heads * head_dim)


def pack(keys, values, packed_keys, packed_values, length, heads):
    """Rows 0 .. length - 1 of a layer's caches into its packed caches: one launch, outside any captured graph."""
    import time
    from tnca.torch_device import MEMORY
    from tnca.torch_device.queue import submit_queued
    started = time.perf_counter()
    session = MEMORY.session()
    state = _state(session)
    with state.lock:
        plan, bound = _caches(session, state, heads, keys, values, packed_keys, packed_values)
        module, programs, name = state.module(plan, 'pack')
    bound.update(_bind(dict(length=L._ref(length, session))))
    grid = (programs, 1, 1)
    event = submit_queued(session, module, bound, grid, label=name)
    L.record(name, session, module, bound, grid, (), event,
             keys.untyped_storage().nbytes() + values.untyped_storage().nbytes(), time.perf_counter() - started,
             capture=False)
    return event


# ---- the operator a compiled graph calls --------------------------------------
_operator = None


def operator():
    """`tnca_gemv::attention(q, k, v, q_weight, k_weight, cos, sin, keys, values, packed_keys, packed_values,
    length, eps) -> out`, defined on first use (before any graph that uses it is traced)."""
    global _operator
    if _operator is None:
        import torch

        @torch.library.custom_op('tnca_gemv::attention',
                                 mutates_args=('keys', 'values', 'packed_keys', 'packed_values'))
        def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, q_weight: torch.Tensor,
                      k_weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, keys: torch.Tensor,
                      values: torch.Tensor, packed_keys: torch.Tensor, packed_values: torch.Tensor,
                      length: torch.Tensor, eps: float) -> torch.Tensor:
            return launch(q, k, v, q_weight, k_weight, cos, sin, keys, values, packed_keys, packed_values, length, eps)

        @attention.register_fake
        def _(q, k, v, q_weight, k_weight, cos, sin, keys, values, packed_keys, packed_values, length, eps):
            return q.new_empty((1, 1, q.numel()))

        _operator = attention
    return _operator


def attention(q, k, v, q_weight, k_weight, cos, sin, keys, values, packed_keys, packed_values, length, eps):
    return _operator(q, k, v, q_weight, k_weight, cos, sin, keys, values, packed_keys, packed_values, length, eps)
