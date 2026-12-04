"""A fixed list of launches over fixed buffers, run without the interpreter between them.

A decode step of a whole model is several hundred launches, and from one token
to the next nothing about them changes but the data: the same kernels, the same
buffers, the same argument blocks. Submitted one at a time, each costs the
compiled wrapper, the launcher, an admission, an argument-block upload and a
worker round, about 1.5 ms with the device idle for most of it. A Plan pays
that once:

    plan = Plan(session, commands)        # commands: [(module, arguments, grid)], e.g. Plan.from_graph(graph)
    event = session.run_plan(plan, 16)    # sixteen passes, queued behind everything already submitted
    session.wait(event)                   # event.plan_results: one record per entry per pass
    plan.close()

Building it checks every launch exactly as `Session.submit` does and writes each
argument block to an allocation the plan keeps. A pass is then the same
requests the per-launch path makes, in the same order, each checked before the
next -- from one foreign call where the transport has one (backends/fastio.c
`tnca_run_list`).

What a pass still writes:

  argument blocks with scratch   a kernel is promised its scratch zeroed, so such a block is handed to the
                                 host and written again before each of its launches; a block without scratch
                                 is written once, when the plan is built
  code                           the kernels of a step need not fit the code store together, and where the
                                 session happened to put them is not where a repeated step wants them. Code
                                 is position independent, so the plan lays the store out itself (`layout`):
                                 the kernels that cost most to bring back (launches a pass x bytes) stay
                                 resident, the others share a swap area at its end and are written there
                                 before use. Before the first pass the store is brought to the state a pass
                                 ends in, and after the last it is given back as the session knows it, so
                                 nothing outside a plan task ever sees the difference.
                                 TNCA_PLAN_LAYOUT=session keeps every kernel where the session has it.

A plan takes no lease on the buffers it names, so they can be read between runs; its owner keeps them alive
and `run_plan` refuses a plan whose buffers are gone. A plan is one session's and one epoch's.
"""
import hashlib
import os

from . import runtime as _runtime
from .errors import AdmissionError

WORD = 8


class Plan:
    def __init__(self, session, commands, *, name='plan', code_layout=None):
        if not session.physical_grid:
            raise AdmissionError('a launch plan needs a session with physical grid dispatch')
        commands = list(commands)
        if not commands:
            raise AdmissionError('a launch plan with no launches')
        session.drain()
        self.session, self.epoch, self.name = session, session.epoch, name
        self.closed = False
        # TNCA_PLAN_SCRATCH=reuse leaves a block with scratch as its last launch left it. That is outside the
        # launch contract (scratch arrives zeroed). It is right when what a kernel leaves in its scratch depends
        # only on its arguments -- the TensorMaps it builds there, and spill slots it writes before it reads --
        # which is a property of the compiler's output that nothing here checks; a measurement switch.
        self.scratch = os.environ.get('TNCA_PLAN_SCRATCH', 'rewrite')
        if self.scratch not in ('rewrite', 'reuse'):
            raise AdmissionError(f'TNCA_PLAN_SCRATCH={self.scratch!r}')
        self.layout_policy = code_layout or os.environ.get('TNCA_PLAN_LAYOUT', 'plan')
        if self.layout_policy not in ('plan', 'session'):
            raise AdmissionError(f'code layout {self.layout_policy!r}: plan or session (TNCA_PLAN_LAYOUT)')
        self._tasks, self._launches, self._code, self._keys = [], [], {}, {}
        try:
            for module, arguments, grid in commands:
                self._tasks.append(session._admit(module, arguments, grid=grid, depends_on=(), enqueue=False))
            dev = session.dev
            # a launch that enters through a guard stub names an address inside its own code: such a plan keeps
            # the session's placement
            if self.layout_policy == 'plan' and not any(task.get('guarded_pc') is not None for task in self._tasks):
                store = session._code
                placed = layout([self._code_key(task['module']) for task in self._tasks], store.base, store.limit)
            else:
                placed = {}
            # the request words are what a device's own list runner sends; a device without one (the simulators,
            # the SystemC model) gets the same launches through launch_grid, one call each
            request = dev.grid_request if hasattr(dev, 'launch_list') else None
            for task in self._tasks:
                module = task['module']
                launch = session._grid_launch(task)
                key = self._code_key(module)
                if key in placed:
                    key = (placed[key], key[1], key[2])
                    self._code[key] = self._code[self._code_key(module)]
                    launch['pc'] = key[0]
                entry = dict(kind='launch', name=module.name, launch=launch,
                             args=request(**launch) if request else None, code=key)
                if task['block']:
                    reply = dev.upload(task['upload_addr'], task['block'])
                    if not reply.ok:
                        raise AdmissionError(f'{module.name}: its argument block could not be written')
                    if task['scratch'] and self.scratch == 'rewrite':
                        # zeroed scratch is part of the launch contract: this block is written before every launch
                        pieces = getattr(dev, 'dma_pieces', lambda addr, data: None)(task['upload_addr'], task['block'])
                        entry.update(block=task['block'], upload_addr=task['upload_addr'], pieces=pieces,
                                     handoff=(task['upload_addr'], len(task['block'])))
                self._launches.append(entry)
        except BaseException:
            self.close()
            raise

    # ---- construction from a captured graph ----------------------------------
    @classmethod
    def from_graph(cls, graph, *, extra=(), name='plan', code_layout=None):
        """A plan of a `tnca.Graph` capture's launches, then `extra` [(module, arguments, grid)]."""
        if not graph.ready or graph.invalid_reason:
            raise AdmissionError('the graph has not been captured')
        session = graph.commands[0][0]
        commands = [(module, bound, grid) for _s, module, bound, grid, *_rest in graph.commands]
        plan = cls(session, commands + list(extra), name=name, code_layout=code_layout)
        plan._graph = graph                   # the capture holds every tensor its launches name
        return plan

    # ---- code ------------------------------------------------------------------
    def _code_key(self, module):
        """(address, reserved bytes, digest) of a kernel's code where its launch expects it."""
        resident = getattr(module, '_resident', module)
        key = self._keys.get(id(resident))
        if key is None:
            code = _text(module)
            key = self._keys[id(resident)] = (resident.code_addr, resident.code_size,
                                              hashlib.sha256(code).hexdigest())
            self._code[key] = code
        return key

    def _code_entry(self, key, name):
        addr, _size, _digest = key
        code = self._code[key]
        data = code + b'\x00' * (-len(code) % WORD)
        words = [int.from_bytes(data[i:i + WORD], 'little') for i in range(0, len(data), WORD)]
        return dict(kind='code', name=name, addr=addr, data=data, words=words)

    def schedule(self):
        """(prime, pass, restore): the code writes that bring the store to the state a pass ends in, the
        entries of one pass, and the code writes that give the store back as the session knows it."""
        session = self.session
        with session._lock:
            resident = [m for m in session._modules if m.alive]
        initial, owners = {}, {}
        for module in resident:
            key = self._code_key(module)          # read and hashed once per module, not once per run
            initial[module.code_addr] = key
            owners[key] = module

        def one_pass(state):
            """Run the list over `state` (address -> key); returns the indices of launches that need their code."""
            needed = []
            for index, entry in enumerate(self._launches):
                addr, size, _digest = key = entry['code']
                if state.get(addr) == key:
                    continue
                for other in [a for a, k in state.items() if a < addr + size and addr < a + k[1]]:
                    del state[other]
                state[addr] = key
                needed.append(index)
            return needed

        # A pass that starts and ends in the same state can be repeated; the writes of the passes before it
        # bring the store there.
        state, before, steady = dict(initial), [], None
        for _ in range(8):
            start = dict(state)
            needed = one_pass(state)
            if state == start:
                steady = needed
                break
            before.extend(needed)
        if steady is None:
            raise AdmissionError(f'launch plan {self.name}: its code does not settle into a periodic schedule')
        # of the writes that led there, only those whose code is still in place when the repeating pass starts
        prime, seen = [], set()
        for index in before:
            key = self._launches[index]['code']
            if start.get(key[0]) == key and key not in seen:
                seen.add(key)
                prime.append(self._code_entry(key, self._launches[index]['name']))
        writes = set(steady)
        entries = []
        for index, entry in enumerate(self._launches):
            if index in writes:
                entries.append(self._code_entry(entry['code'], entry['name']))
            entries.append(entry)
        restore = [self._code_entry(key, owners[key].name) for addr, key in sorted(initial.items())
                   if state.get(addr) != key]
        return prime, entries, restore

    def native(self, entries):
        """The entries as a fastio.NativeList, or None when the transport has no native path or an argument
        block cannot be moved by it."""
        dev = self.session.dev
        if not hasattr(dev, 'launch_list') or getattr(dev, '_native_io', lambda: None)() is None:
            return None
        if any(entry['kind'] == 'launch' and entry.get('block') is not None and not entry.get('pieces')
               for entry in entries):
            return None
        from .backends import fastio
        return fastio.NativeList(entries)

    def buffers_alive(self):
        """Every buffer a launch of the plan names is still allocated and valid. The plan takes no lease on
        them (they stay readable between runs); whoever built it keeps them alive -- `from_graph` keeps the
        graph, which keeps every tensor of the capture."""
        return all(buf.alive and buf.valid and buf.epoch == self.epoch
                   for task in self._tasks for buf in task['leased'])

    # ---- facts ---------------------------------------------------------------
    @property
    def launches(self):
        return len(self._launches)

    def describe(self):
        rewritten = [e for e in self._launches if e.get('block') is not None]
        prime, entries, restore = self.schedule()
        code = [e for e in entries if e['kind'] == 'code']
        with_scratch = [task for task in self._tasks if task['scratch']]
        return dict(name=self.name, launches=len(self._launches), kernels=len({e['name'] for e in self._launches}),
                    scratch=self.scratch, blocks_with_scratch=len(with_scratch),
                    block_bytes_with_scratch=sum(len(task['block']) for task in with_scratch),
                    blocks_rewritten_per_pass=len(rewritten),
                    block_bytes_rewritten_per_pass=sum(len(e['block']) for e in rewritten),
                    code_writes_per_pass=len(code), code_bytes_per_pass=sum(len(e['data']) for e in code),
                    code_writes_before=len(prime), code_writes_after=len(restore),
                    code_layout=self.layout_policy,
                    code_bytes=sum(size for _addr, size, _digest in {e['code'] for e in self._launches}))

    def close(self):
        if self.closed:
            return
        self.closed = True
        session = self.session
        if session.epoch != self.epoch or session.closed:
            return
        session.drain()
        with session._lock:
            for task in self._tasks:
                allocation = task.pop('allocation', None)      # its argument block
                if allocation is not None:
                    session._heap.release(*allocation)
        self._tasks = []


def layout(keys, base, limit):
    """Addresses in the code store [base, limit) for a pass's kernels. `keys` are the launches' code keys
    (address, reserved bytes, digest) in launch order; returns {key: address}.

    If the distinct kernels fit, they are laid end to end and a pass writes no code. Otherwise the kernels
    that cost most to bring back -- launches in a pass x bytes -- are resident from `base`, and what is left
    of the store is a swap area the others share: they are packed into as many images of that area as it
    takes (first fit, in order of first use), a kernel's address being its place in its image. Kernels of one
    image coexist; a launch whose kernel belongs to another image than the one last used there writes it
    first, which is what `schedule` works out."""
    order, uses = [], {}
    for key in keys:
        if key not in uses:
            order.append(key)
        uses[key] = uses.get(key, 0) + 1
    capacity = limit - base
    size = {key: -(-key[1] // 64) * 64 for key in order}
    if any(size[key] > capacity for key in order):
        raise AdmissionError('a kernel of the plan is larger than the code store')
    placed, cursor = {}, base
    if sum(size.values()) <= capacity:
        for key in order:
            placed[key], cursor = cursor, cursor + size[key]
        return placed
    # residents: by cost of bringing back, while the largest kernel left out still fits beside them
    ranked = sorted(order, key=lambda key: (-uses[key] * size[key], order.index(key)))
    resident, used, left_out = [], 0, 0             # left_out: the largest kernel already refused a place
    for index, key in enumerate(ranked):
        swap = max([left_out] + [size[other] for other in ranked[index + 1:]])
        if used + size[key] + swap <= capacity:
            resident.append(key)
            used += size[key]
        else:
            left_out = max(left_out, size[key])
    for key in order:
        if key in resident:
            placed[key], cursor = cursor, cursor + size[key]
    swap_base, swap = cursor, limit - cursor
    images = []                                     # bytes used in each image of the swap area
    for key in order:
        if key in placed:
            continue
        for index, filled in enumerate(images):
            if filled + size[key] <= swap:
                placed[key], images[index] = swap_base + filled, filled + size[key]
                break
        else:
            placed[key] = swap_base
            images.append(size[key])
    return placed


def _text(module):
    _manifest, segments = _runtime._load_artifact(module.path)
    code = segments.get('text')
    if not code:
        raise AdmissionError(f'{module.name}: the artifact has no code segment')
    return bytes(code)


# ---- token feedback on the device ---------------------------------------------
FEEDBACK_SIGNATURE = {'token': '*i64', 'candidate': '*i64', 'positions': '*i64', 'history': '*i64', 'count': '*i64'}


def decode_feedback(token, candidate, positions, history, count):
    """(module, arguments, grid) of the launch that closes a decode step on the device:

        token[0] = candidate[0]      the chosen token is the next step's input
        history[count[0]] = candidate[0];  count[0] += 1
        positions[i] += 1            every element

    All five are tensors on the tnca device: `token`, `candidate`, `history` and `count` int64, `positions`
    int32 or int64. Appended to a captured decode step it makes the plan a whole token: no value crosses to
    the host between steps, and the tokens are read from `history` afterwards."""
    import os
    import torch
    from . import aot, device
    from .torch_device import MEMORY, storage_address
    from .triton_backend.driver import _load
    for name, tensor in (('token', token), ('candidate', candidate), ('history', history), ('count', count)):
        if tensor.device.type != 'tnca' or tensor.dtype != torch.int64:
            raise AdmissionError(f'decode feedback: {name} must be an int64 tensor on the tnca device')
    if positions.device.type != 'tnca' or positions.dtype not in (torch.int32, torch.int64) \
            or not positions.is_contiguous():
        raise AdmissionError('decode feedback: positions must be a contiguous int32 or int64 device tensor')
    elements, size = positions.numel(), positions.element_size()
    session = MEMORY.session()

    def program(b, target):
        args = b.special('arg_base')
        p_token, p_candidate, p_positions, p_history, p_count = (b.sload(args, 8 * i) for i in range(5))
        chosen = b.sload(p_candidate, 0)
        b.sstore(p_token, chosen)
        n = b.sload(p_count, 0)
        b.sstore(b.sbin('add', p_history, b.sbini('shl', n, 3)), chosen)
        b.sstore(p_count, b.sbini('add', n, 1))
        for i in range(elements):
            width = 'd' if size == 8 else 'w'
            value = b.sload(p_positions, offset=i * size, size=width)
            b.sstore(p_positions, b.sbini('add', value, 1), offset=i * size, size=width)
        b.fence()
        b.exit()

    profile = device.base_profile(session.profile)
    root = os.path.join(os.environ.get('TNCA_GEMV_CACHE') or
                        os.path.join(os.path.expanduser('~'), '.cache', 'tnca-gemv'), profile)
    os.makedirs(root, exist_ok=True)
    name = f'decode_feedback_p{elements}x{size}'
    path = aot.compile_aot(program, kernel_name=name, signature=dict(FEEDBACK_SIGNATURE), source_kind='tnca-ir',
                           profile=profile, options={'opt_level': 2},
                           output=os.path.join(root, f'{name}.{os.getpid()}.tnca')).path
    _session, module = _load(session, path)

    def ref(tensor):
        buf, base = MEMORY.locate(storage_address(tensor))
        offset = base + tensor.storage_offset() * tensor.element_size()
        return (buf, offset) if offset else buf
    arguments = dict(token=ref(token), candidate=ref(candidate), positions=ref(positions), history=ref(history),
                     count=ref(count))
    return module, arguments, (1, 1, 1)
