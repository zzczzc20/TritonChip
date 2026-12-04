"""
The runtime session -- doc/phase2_tasks_and_acceptance.md R2-08.

    allocate -> upload -> load -> submit -> wait -> download -> free

One session owns one device, one address space, one queue and one event table.
The state machine is section 3.4's, and the states are not decoration: they
are the difference between "the task finished" and "the host stopped looking".

    SUBMITTED -> VALIDATED -> QUEUED -> RUNNING -> DRAINING -> SUCCEEDED
                        a fault -> FAILING -> DRAINING -> FAILED
                    undrainable -> DEVICE_LOST  (the session is POISONED)

Four rules live here because nowhere else can enforce them.

**Admission happens before anything starts.** A bad argument, a buffer that is
too small, an artifact for another profile -- each is refused with no RUNNING
event and no side effect on the device. A runtime that starts a kernel and
then notices is a runtime whose failures have already written somewhere.

**The argument block is a snapshot.** It is encoded at submit and never read
again, so a caller who mutates their dict afterwards -- or reuses a scratch
object for the next submit -- cannot change a task that has already been
accepted (ABI-04).

**A lease is counted, not guessed.** A buffer an unfinished task named may not
be freed, uploaded to, or downloaded from; it answers BUFFER_BUSY and does not
wait, because implicitly waiting turns a programming error into a hang.

**A host wait is not a verdict.** `wait(timeout=...)` expiring means the host
stopped looking. The task keeps running, it is not cancelled, and it is
certainly not successful. The device has its own, separate deadline, and that
one is a fault.
"""
import json
import os
import operator
import struct
import threading
import time
import weakref
from contextlib import contextmanager
from collections import OrderedDict
from functools import lru_cache

from . import _data, abi, artifact, manifest as M
from . import transport as T
from . import hostpath as _hostpath
from .tensor import TensorDescriptor
from .errors import (AdmissionError, ArgumentError, ArtifactError,
                     BufferBusy, BufferError, CapabilityError, DependencyFailed,
                     DeviceLost, ProfileMismatch, QueueFull, SessionBusy,
                     SessionPoisoned, TncaError, Timeout, VersionError)

WORD = 8
MAX_UNFINISHED = 8          # default and contract floor
DEFAULT_ALIGN = 64
# All shipped NUCA images decode this 4 KiB page before external memory.
# A host DMA can write its backing BO, but a core load reads TMU registers.
# Keep the hole even when the allocated HBM window extends beyond 2 GiB.
DEVICE_RESERVED_RANGES = ((0x7fff0000, 0x7fff1000),)


def _requested_queue_depth():
    """Keep the default contract while allowing a bounded batched queue."""
    raw = os.environ.get('TNCA_QUEUE_DEPTH')
    if raw is None:
        return MAX_UNFINISHED
    try:
        depth = int(raw)
    except ValueError as error:
        raise ValueError('TNCA_QUEUE_DEPTH must be an integer from 8 to 128') from error
    if not MAX_UNFINISHED <= depth <= 128:
        raise ValueError('TNCA_QUEUE_DEPTH must be an integer from 8 to 128')
    return depth

# States
SUBMITTED, VALIDATED, QUEUED = 'SUBMITTED', 'VALIDATED', 'QUEUED'
RUNNING, DRAINING = 'RUNNING', 'DRAINING'
SUCCEEDED, FAILING, FAILED = 'SUCCEEDED', 'FAILING', 'FAILED'
TERMINAL = {SUCCEEDED, FAILED}

class Buffer:
    """A device allocation. The handle a pointer argument takes."""

    __slots__ = ('id', 'addr', 'size', 'reserved', 'session_id', 'epoch',
                 'alive', 'leases', 'valid', 'name')

    def __init__(self, bid, addr, size, session_id, epoch, name=None,
                 reserved=None):
        self.id = bid
        self.addr = addr
        self.size = size
        # What the allocator actually set aside, which is `size` rounded up
        # to the alignment. Kept so `free` returns the whole block rather
        # than leaking the padding on every allocation.
        self.reserved = reserved if reserved is not None else size
        self.session_id = session_id
        self.epoch = epoch
        self.alive = True
        self.leases = 0
        # Written by a task that FAILED. The contract does not promise a
        # rollback; it promises that such a buffer is not silently consumed
        # as if it held a result.
        self.valid = True
        self.name = name or f"buf{bid}"

    def __repr__(self):
        return (f"<Buffer {self.name} {self.size}B @{self.addr:#x}"
                f"{'' if self.alive else ' FREED'}"
                f"{'' if self.valid else ' INVALID'}>")


def _active_core_mask(physical_grid, explicit_mask):
    """Frozen ablation knob is a core count; transport uses a low-bit mask."""
    value = os.environ.get('TNCA_ACTIVE_CORES')
    if value is None:
        return explicit_mask
    if not physical_grid:
        raise ValueError('TNCA_ACTIVE_CORES requires a physical-grid backend')
    try:
        count = int(value)
    except ValueError:
        raise ValueError('TNCA_ACTIVE_CORES must be a count in 1..16') from None
    if not 1 <= count <= 16:
        raise ValueError('TNCA_ACTIVE_CORES must be a count in 1..16')
    mask = (1 << count) - 1
    if explicit_mask is not None and explicit_mask != mask:
        raise ValueError('TNCA_ACTIVE_CORES conflicts with explicit active_cores mask')
    return mask


def _replicate_physical_arguments(block, stride, cores):
    """Replicate a position-independent argument block with exact zero padding."""
    if stride < len(block) or stride < 0 or cores < 1:
        raise ValueError('invalid physical argument table dimensions')
    return (bytearray(block) + bytearray(stride - len(block))) * cores


@lru_cache(maxsize=512)
def _argument_pack_plan(signature):
    """Reuse layout and scalar dispatch for repeated kernel signatures."""
    plan = []
    for index, (name, kind) in enumerate(signature):
        if kind == 'f32':
            operation = 0
        elif kind in ('i32', 'u32'):
            operation = 1
        elif kind in ('i64', 'u64', 'device_ptr64'):
            operation = 2
        else:
            operation = 3
        plan.append((name, kind, abi.offset_of(index), operation))
    return tuple(plan)


@lru_cache(maxsize=512)
def _argument_offsets(signature):
    return {name: offset for name, _kind, offset, _operation in _argument_pack_plan(signature)}


@lru_cache(maxsize=512)
def _argument_names(signature):
    names = tuple(name for name, _kind in signature)
    return names, frozenset(names)


def _first_undeclared_alias(spans, allowed):
    """Find the same first forbidden pair without comparing disjoint spans."""
    if len(spans) <= 8:
        for i, (name, start, end, _buffer) in enumerate(spans):
            for other, other_start, other_end, _other_buffer in spans[i + 1:]:
                if start < other_end and other_start < end and tuple(sorted((name, other))) not in allowed:
                    return name, other
        return None
    active, best = [], None
    # Keep original argument indices so diagnostics still name the same
    # pair as the original nested-order check, including equal starts.
    for index, span in sorted(enumerate(spans), key=lambda item: (item[1][1], item[0])):
        name, start, end, _buffer = span
        active = [(old_index, old) for old_index, old in active if old[2] > start]
        for old_index, old in active:
            if old[1] < end and tuple(sorted((name, old[0]))) not in allowed:
                pair = (min(index, old_index), max(index, old_index))
                if best is None or pair < best:
                    best = pair
        active.append((index, span))
    if best is None:
        return None
    return spans[best[0]][0], spans[best[1]][0]


def _encode_resolved_arguments(params, values):
    """Encode values already checked by Session._resolve without rechecking names."""
    if abi.SLOT_BYTES != 8:
        return abi.encode_block(params, values)
    out = bytearray(abi.block_size(len(params)))
    for name, kind, at, operation in _argument_pack_plan(tuple(params)):
        value = values[name]
        # _resolve checks scalar types and handle bounds. Descriptor pointers
        # are filled afterwards, so retain the ABI's 64-bit address check.
        if kind in abi.POINTER_TYPES:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ArgumentError(f'parameter {name!r}: resolved pointer must be an integer address, '
                                    f'got {type(value).__name__}')
            if not 0 <= value <= abi.TYPES['u64']['max']:
                raise ArgumentError(f'parameter {name!r}: address {value} is outside 64 bits')
        if operation == 0:
            struct.pack_into('<f', out, at, float(value))
        elif operation == 1:
            struct.pack_into('<I', out, at, value & 0xFFFFFFFF)
        elif operation == 2:
            struct.pack_into('<Q', out, at, value & 0xFFFFFFFFFFFFFFFF)
        else:
            out[at:at + abi.SLOT_BYTES] = abi.encode_slot(kind, value)
    return bytes(out)


def _physical_argument_table(block, stride, cores, *, arg_addr, params, maps,
                             map_start, scratch, scratch_start):
    """Replicate validated arguments and patch only core-local addresses."""
    if not maps and not scratch:
        return _replicate_physical_arguments(block, stride, cores)
    # Copy the already validated template once. Descriptor payloads and all
    # ordinary arguments are identical; only a few pointer slots differ.
    table = _replicate_physical_arguments(block, stride, cores)
    descriptor_slots = _argument_offsets(tuple(params))
    for core in range(cores):
        core_base = arg_addr + core * stride
        for index, (name, _data) in enumerate(maps):
            pointer = core_base + map_start + 256 * index
            if not 0 <= pointer <= abi.TYPES['u64']['max']:
                raise ArgumentError(f'parameter {name!r}: address {pointer} is outside 64 bits')
            struct.pack_into('<Q', table, core * stride + descriptor_slots[name], pointer)
        if scratch:
            struct.pack_into('<Q', table, core * stride + abi.block_size(len(params)), core_base + scratch_start)
    return table


def _build_argument_block(params, resolved, maps, *, arg_addr, arg_stride, cores,
                          map_start, scratch, scratch_start):
    """Build a complete launch block after its heap reservation succeeds."""
    slots = abi.block_size(len(params)) + (8 if scratch else 0)
    block = bytearray(scratch_start + scratch if scratch else (scratch_start if maps else slots))
    for index, (name, data) in enumerate(maps):
        offset = map_start + 256 * index
        resolved[name] = arg_addr + offset
        block[offset:offset + 256] = data
    block[:abi.block_size(len(params))] = _encode_resolved_arguments(params, resolved)
    if scratch:
        struct.pack_into('<Q', block, abi.block_size(len(params)), arg_addr + scratch_start)
    if cores:
        # The ABI was validated once above. Most kernels have no core-local
        # addresses; the remaining kernels patch only descriptor/scratch slots.
        block = _physical_argument_table(block, arg_stride, cores, arg_addr=arg_addr,
            params=params, maps=maps, map_start=map_start, scratch=scratch, scratch_start=scratch_start)
    return block


_ARTIFACTS = OrderedDict()


def _load_artifact(path):
    """`artifact.load`, once per file state.

    A decode step reloads the same few kernels after every eviction and a
    prompt chunk reloads hundreds; reading and parsing the file again each
    time cost more host time than placing a small kernel. The key is the
    file's identity and stamp, so a replaced artifact is read again.
    """
    try:
        stat = os.stat(path)
    except OSError:
        return artifact.load(path)
    key = (os.fspath(path), stat.st_ino, stat.st_size, stat.st_mtime_ns)
    found = _ARTIFACTS.get(key)
    if found is None:
        found = _ARTIFACTS[key] = artifact.load(path)
        if len(_ARTIFACTS) > 512:
            _ARTIFACTS.popitem(last=False)
    else:
        _ARTIFACTS.move_to_end(key)
    return found


class Event:
    """One submitted task. Exactly one terminal state, ever."""

    def __init__(self, job_id, epoch, kernel):
        self.job_id = job_id
        self.epoch = epoch
        self.kernel = kernel
        self.state = SUBMITTED
        self.error = None
        self.history = [(SUBMITTED, time.time())]
        self.device_cycles = None
        # One entry per program, in linear order. `device_cycles` is their
        # sum because the runtime launches a grid one program at a time;
        # that sum is serial-grid time. Physical-grid sessions instead report
        # the global makespan and leave program_cycles unset.
        self.program_cycles = None
        self.device_timing = None
        # Session(counters=True): {'available', 'programs', 'total'}; None
        # when counters were not asked for. See _counter_summary.
        self.counters = None
        self.done = threading.Event()

    def _to(self, state, error=None):
        if self.state in TERMINAL:
            # The one invariant worth an assertion: a second terminal state
            # would mean two answers to "did it work?".
            raise TncaError(
                f"job {self.job_id} is already {self.state}; refusing to "
                f"move it to {state}", code='INTERNAL')
        self.state = state
        if error is not None:
            self.error = error
        self.history.append((state, time.time()))
        if state in TERMINAL:
            self.done.set()

    @property
    def terminal(self):
        return self.state in TERMINAL

    @property
    def ok(self):
        return self.state == SUCCEEDED

    def __repr__(self):
        return (f"<Event job={self.job_id} epoch={self.epoch} "
                f"{self.kernel!r} {self.state}"
                + (f" {self.error.code}" if self.error else '') + ">")


class Module:
    """A loaded artifact: its code is on the device and its manifest checked."""

    def __init__(self, path, manifest, code_addr, params, epoch):
        self.path = path
        self.manifest = manifest
        self.code_addr = code_addr
        self.params = params
        self.epoch = epoch
        self.name = manifest['identity']['kernel_name']
        self.code_size = 0           # bytes reserved in the code region
        self.alive = True            # False once unloaded

    def __repr__(self):
        return f"<Module {self.name!r} @{self.code_addr:#x}>"


class _Allocator:
    """A first-fit allocator over the device's address space.

    Freed blocks are reused, first fit by address, and a freed block is
    merged with any free neighbour -- or, if it ends where the untouched top
    of the heap begins, given back to it. A stale handle is caught at the
    handle (Session marks a freed buffer dead and refuses it), not by keeping
    its address out of circulation.

    The merging is not tidiness. The Triton driver allocates every argument
    storage of a launch and frees them after it, so a model is a long run of
    allocate-all/free-all cycles in sizes that differ launch to launch.
    Without merging, the free list fills with pieces sized by earlier
    launches, the top of the heap creeps upward past all of them, and a
    request fails with the space it needs free but in pieces: on the U280,
    2026-10-08, a long model run could not place one of its larger weights,
    with part of the heap never touched and the free space below it split
    along earlier launches' storages.
    """

    def __init__(self, base, limit, *, reserved=()):
        self.base = base
        self.limit = limit
        self.reserved = tuple((max(base, lo), min(limit, hi))
                              for lo, hi in sorted(reserved)
                              if lo < limit and hi > base)
        if any(lo >= hi for lo, hi in self.reserved) or any(
                a[1] > b[0] for a, b in zip(self.reserved, self.reserved[1:])):
            raise ValueError('invalid or overlapping reserved address ranges')
        self.next = base
        self.free_list = []
        self.high_water = 0

    @property
    def used(self):
        excluded = sum(max(0, min(self.next, hi) - lo) for lo, hi in self.reserved)
        return self.next - self.base - excluded - sum(size for _addr, size in self.free_list)

    @property
    def capacity(self):
        return self.limit - self.base - sum(hi - lo for lo, hi in self.reserved)

    def alloc(self, size, align=DEFAULT_ALIGN):
        if size <= 0:
            raise BufferError(
                f"allocation of {size} bytes",
                remedy='a zero-byte buffer has no address that means '
                       'anything; allocate at least one byte')
        need = (size + align - 1) // align * align
        for i, (addr, blocksize) in enumerate(self.free_list):
            aligned = (addr + align - 1) // align * align
            prefix = aligned - addr
            if blocksize >= prefix + need:
                # What is left of the block stays where it was, so the list
                # stays in address order and release() can merge neighbours.
                rest = []
                if prefix:
                    rest.append((addr, prefix))
                if blocksize > prefix + need:
                    rest.append((aligned + need, blocksize - prefix - need))
                self.free_list[i:i + 1] = rest
                self.high_water = max(self.high_water, self.used)
                return aligned, need
        addr = (self.next + align - 1) // align * align
        # An allocation must fit wholly within one ordinary-memory interval.
        # Preserve usable prefixes for smaller future allocations. Compute
        # first so an out-of-memory request cannot change allocator state.
        for lo, hi in self.reserved:
            if addr < hi and addr + need > lo:
                addr = (hi + align - 1) // align * align
        if addr + need > self.limit:
            raise BufferError(
                f"out of device memory: {size} bytes needs {need} and "
                f"{self.limit - addr} remain",
                remedy='free a buffer, or use a profile with more memory')
        cursor = self.next
        for lo, hi in self.reserved:
            if hi <= cursor:
                continue
            if lo >= addr:
                break
            if cursor < lo:
                self.free_list.append((cursor, lo - cursor))
            cursor = min(addr, hi)
        if addr > cursor:
            # The bytes skipped to align are free too. Left out, they would
            # sit between two blocks and stop them ever merging.
            self.free_list.append((cursor, addr - cursor))
        self.next = addr + need
        self.high_water = max(self.high_water, self.used)
        return addr, need

    def can_alloc_at(self, size, addr, align=DEFAULT_ALIGN):
        """Can an aligned allocation be placed without touching live ranges?"""
        if size <= 0 or addr < self.base or addr % align:
            return False
        need = (size + align - 1) // align * align
        end = addr + need
        if end > self.limit:
            return False
        if any(addr < hi and end > lo for lo, hi in self.reserved):
            return False
        if any(lo <= addr and end <= lo + length for lo, length in self.free_list):
            return True
        # A gap above the current top may become a reusable free interval;
        # do not construct one across an MMIO-reserved address range.
        return (addr >= self.next and not any(self.next < hi and end > lo
                                              for lo, hi in self.reserved))

    def free_candidates(self, size, align=DEFAULT_ALIGN):
        """First-fit and end-aligned positions from each free code interval."""
        need = (size + align - 1) // align * align
        candidates = []
        for start, length in self.free_list:
            first = (start + align - 1) // align * align
            last = (start + length - need) // align * align
            if first <= last:
                candidates.append(first)
                if last != first:
                    candidates.append(last)
        tail = (self.next + align - 1) // align * align
        if self.can_alloc_at(size, tail, align):
            candidates.append(tail)
        return candidates

    def alloc_at(self, size, addr, align=DEFAULT_ALIGN):
        """Reserve a previously checked free address, or return None."""
        if not self.can_alloc_at(size, addr, align):
            return None
        need = (size + align - 1) // align * align
        end = addr + need
        for index, (start, length) in enumerate(self.free_list):
            stop = start + length
            if start <= addr and end <= stop:
                pieces = []
                if start < addr:
                    pieces.append((start, addr - start))
                if end < stop:
                    pieces.append((end, stop - end))
                self.free_list[index:index + 1] = pieces
                self.high_water = max(self.high_water, self.used)
                return addr, need
        if addr > self.next:
            self.free_list.append((self.next, addr - self.next))
        self.next = end
        self.high_water = max(self.high_water, self.used)
        return addr, need

    def release(self, addr, size):
        # The common single-launch case releases the heap's last block.
        # There is nothing to sort or merge when no older holes exist.
        if not self.free_list and addr + size == self.next:
            self.next = addr
            while True:
                prior = next((lo for lo, hi in self.reserved if hi == self.next), None)
                if prior is None:
                    return
                self.next = prior
        merged = []
        for a, n in sorted(self.free_list + [(addr, size)]):
            if merged and merged[-1][0] + merged[-1][1] == a:
                merged[-1] = (merged[-1][0], merged[-1][1] + n)
            else:
                merged.append((a, n))
        while True:
            if merged and merged[-1][0] + merged[-1][1] == self.next:
                self.next = merged.pop()[0]
                continue
            prior = next((lo for lo, hi in self.reserved if hi == self.next), None)
            if prior is None:
                break
            self.next = prior
        self.free_list = merged


def _open_device(name, bench, **kwargs):
    """The one place the runtime learns which device it is talking to.

    Phase 3.6 R36-BE-01: the general runtime holds no simulator or board
    startup logic. It names a backend and the registry resolves it, so
    an external branch registers an implementation rather than editing
    the state machine below.
    """
    from . import backend as _backend
    return _backend.open_backend(name, bench=bench, **kwargs)


def _counter_spec():
    with open(_data.path('spec', 'r38', 'counters.json')) as fh:
        spec = json.load(fh)
    return sorted(spec['counters'], key=lambda c: c['index'])


def _counter_summary(deltas):
    """Per-program counter differences and their sum over the grid.

    The sum of a counter over programs is a total of events. For the
    cycle-like counters it is serial-grid time, like device_cycles, and
    not the makespan of a device that runs programs concurrently.
    """
    total = {}
    for d in deltas:
        for k, v in d.items():
            total[k] = total.get(k, 0) + v
    return {'available': True, 'timing': 'serial-grid',
            'programs': deltas, 'total': total}


class Session:
    """One device, one address space, one queue."""

    _counter = 0

    def __init__(self, profile='core-sim', *, bench=None, workdir=None,
                 code_base=0, heap_base=0x20000, heap_limit=None,
                 deadline_cycles=2_000_000, host_timeout=600.0, trace=False,
                 backend='sim-file', counters=False, large_grid=None, physical_grid=None,
                 active_cores=None, **backend_kwargs):
        Session._counter += 1
        self.id = Session._counter
        self.profile = profile
        self.max_unfinished = _requested_queue_depth()
        if large_grid is None:
            value = os.environ.get('TNCA_LARGE_GRID', '0')
            if value not in ('0', '1'):
                raise ValueError('TNCA_LARGE_GRID must be 0 or 1')
            large_grid = value == '1'
        if not isinstance(large_grid, bool):
            raise ValueError('large_grid must be a bool')
        self.large_grid = large_grid
        from . import backend as _backend
        if physical_grid is None:
            physical_grid = _backend.physical_grid(backend)
        if _backend.physical_grid(backend) and not physical_grid:
            raise ValueError('this backend requires physical_grid=True')
        if not isinstance(physical_grid, bool):
            raise ValueError('physical_grid must be a bool')
        active_cores = _active_core_mask(physical_grid, active_cores)
        if active_cores is not None and not physical_grid:
            raise ValueError('active_cores requires physical_grid=True')
        self.physical_grid = physical_grid
        self._requested_active_cores = active_cores
        self._physical_core_count = 1
        self.active_cores = None
        # Phase 3.6 section 3.1: the profile is a COMPILE target and the
        # backend is how this host reaches a device. They were one thing
        # and are now two, because a target that meant "this simulator
        # executable" could never describe a board.
        self.backend_name = backend
        # What the backend needs and this session cannot know. The named
        # arguments above are the ones every binding has an opinion about;
        # these are the rest, and they are not interpreted here. A board
        # has to be told which .xclbin the card is running -- that fact
        # exists in no profile and no artifact, and without a way to state
        # it `Session(backend='fpga-u50')` could name the board and never
        # open it. Passed through untouched, so that a backend's own
        # requirement is raised by the backend, which is the thing that
        # knows it, rather than re-stated here where it would be a second
        # copy free to drift.
        self._backend_kwargs = backend_kwargs
        self.epoch = 0
        self.poisoned = False
        self.closed = False

        # Located, never built. R2-02 allows the simulator to be built at
        # install time or by an explicit `prepare`, and forbids building it
        # per launch; `device.locate` looks and `device.prepare` builds, so
        # there is no flag that could default the wrong way.
        #
        # Resolved only for a backend that reads it. A board is reached
        # over PCIe and has no simulator build; `device.require` raises
        # when there is none, so asking on the board's behalf left
        # `Session(backend='fpga-u50')` unusable on exactly the machines
        # it exists for -- the ones with a board and no simulator. An
        # explicit `bench=` is honoured whatever the backend says, so a
        # caller who has one keeps passing it.
        from . import backend as _backend
        from . import device as _device
        self.bench = bench
        if bench is None and _backend.needs_elaborator(self.backend_name):
            self.bench = _backend.prepare_bench(self.backend_name, profile, **backend_kwargs)

        self._workdir = workdir
        self._deadline = deadline_cycles
        # Recorded rather than derived: a replay has to be told what the
        # original run was given, and a seed nobody wrote down is a seed
        # nobody can reuse.
        self.seeds = {}
        self._host_timeout = host_timeout
        self._trace = trace
        # Off by default. On, every program's launch is bracketed by a read
        # of each device counter and the event carries the differences.
        # The reads happen while the device is idle, outside the window
        # done_cycles measures, so they add host time and no device cycles.
        self._counters = _counter_spec() if counters else None
        self._lock = threading.RLock()
        self._measurement_owner = None
        self._buffers = OrderedDict()
        self._modules = []
        self._queue = []
        # Callers keep event handles for as long as they need them. The
        # session needs strong ownership only for unfinished work and the
        # latest event; retaining every completed launch indefinitely grows
        # without bound in a long-running chat process.
        self._events = weakref.WeakValueDictionary()
        self._last_event = None
        self._stop_guard_local = threading.local()
        self._stop_guard_pc = None
        self._stop_probe_module = None
        self._stop_probe_calibration = None
        self._stop_probe_preparing = False
        # Unfinished jobs retain their events even if the caller drops them.
        self._active_events = OrderedDict()
        self._next_buffer = 0
        self._next_job = 0
        explicit_limit = heap_limit is not None
        if heap_limit is None:
            # The profile's memory: 512 KiB on chip, or an /hbm memory mode's
            # AXI window (R40-04).
            heap_limit = _device.memory_limit(profile)
        self._code = _Allocator(code_base, heap_base, reserved=DEVICE_RESERVED_RANGES)
        # An unloaded module leaves its code words in the FPGA's code RAM.
        # Remember locations, but only reuse them when the backend can prove
        # every word still matches and the allocator says the range is free.
        self._code_address_hints = OrderedDict()
        self._heap = _Allocator(heap_base, heap_limit, reserved=DEVICE_RESERVED_RANGES)
        self._worker = None
        self._stop = threading.Event()
        self._queue_wake = threading.Event()

        self.dev = _open_device(self.backend_name, self.bench,
                                workdir=self._workdir,
                                deadline_cycles=deadline_cycles,
                                host_timeout=host_timeout, trace=trace,
                                epoch=self.epoch, **self._backend_kwargs)
        self.dev.start()
        self._negotiate_physical_grid()
        # A board with external memory says how much it gave the device
        # (R40-04: the AXI window's buffer); that, not the profile's simulated
        # size, is where the heap ends.
        mem = getattr(self.dev, 'memory_bytes', None)
        if mem and not explicit_limit:
            self._heap = _Allocator(heap_base, mem, reserved=DEVICE_RESERVED_RANGES)
        self._start_worker()

    def _negotiate_physical_grid(self):
        if not self.physical_grid:
            return
        try:
            query = getattr(self.dev, 'physical_grid_capability', None)
            capability = query() if query else None
            if capability is None:
                raise AdmissionError('image does not support physical grid dispatch')
            cores, _limit = capability
            mask = ((1 << cores) - 1 if self._requested_active_cores is None
                    else operator.index(self._requested_active_cores))
            if mask <= 0 or mask >= 1 << cores:
                raise AdmissionError('active_cores exceeds the physical grid capability')
            self._physical_core_count = cores
            self.active_cores = mask
        except Exception:
            self.dev.stop()
            raise

    # ---- housekeeping -----------------------------------------------------
    def _snapshot(self):
        """Every counter the device has now, by name; None if it has none.

        A device built before a counter was added does not have it, and
        leaves it out rather than losing the rest: perf_x_frontend (R39)
        made every older image report no counters at all.
        """
        out = {}
        for c in self._counters:
            v = self.dev.perf_read(c['index'])
            if v is not None:
                out[c['name']] = v
        return out or None

    def _check_usable(self):
        if self.closed:
            raise TncaError('this session is closed', code='SESSION_BUSY')
        if self.poisoned:
            raise SessionPoisoned(
                'the device was lost and this session is poisoned',
                detail={'epoch': self.epoch},
                remedy='call recover() to start a new epoch; every handle '
                       'from this one is invalid')

    def _start_worker(self):
        self._stop.clear()
        self._worker = threading.Thread(target=self._run_queue, daemon=True,
                                        name=f"tnca-session-{self.id}")
        self._worker.start()

    @property
    def unfinished(self):
        with self._lock:
            return [e for e in self._active_events.values() if not e.terminal]

    @property
    def unfinished_count(self):
        """Count live admissions without rebuilding the event list per launch."""
        with self._lock:
            # Terminal transitions and removal use this same lock.
            return len(self._active_events)

    @property
    def oldest_unfinished(self):
        """The first admitted live event, or None after the queue drains."""
        with self._lock:
            return next(iter(self._active_events.values()), None)

    @property
    def memory_stats(self):
        """Actual reserved bytes, including retired leases and task scratch."""
        with self._lock:
            return dict(epoch=self.epoch, heap_capacity_bytes=self._heap.capacity,
                        heap_reserved_ranges=list(self._heap.reserved),
                        heap_allocated_bytes=self._heap.used, heap_peak_bytes=self._heap.high_water,
                        code_allocated_bytes=self._code.used, code_peak_bytes=self._code.high_water)

    @property
    def latest_event(self):
        with self._lock:
            if hasattr(self, '_last_event'):
                return self._last_event
            return next(reversed(self._events.values()), None)

    # ---- buffers ----------------------------------------------------------
    def allocate(self, nbytes, *, name=None):
        self._check_usable()
        with self._lock:
            addr, size = self._heap.alloc(nbytes)
            self._next_buffer += 1
            buf = Buffer(self._next_buffer, addr, nbytes, self.id,
                         self.epoch, name, reserved=size)
            self._buffers[buf.id] = buf
            return buf

    def _validate_buffer(self, buf, *, why):
        if not isinstance(buf, Buffer):
            raise BufferError(f"{why}: not a buffer handle")
        if buf.session_id != self.id:
            raise BufferError(
                f"{why}: that handle belongs to session {buf.session_id}, "
                f"this is session {self.id}")
        if buf.epoch != self.epoch:
            raise BufferError(
                f"{why}: that handle is from epoch {buf.epoch} and this "
                f"session is on epoch {self.epoch}",
                remedy='every handle from before recover() is invalid')
        if not buf.alive:
            raise BufferError(f"{why}: {buf.name} has been freed")
        if buf.leases:
            raise BufferBusy(
                f"{why}: {buf.name} is named by {buf.leases} unfinished "
                f"task(s)",
                remedy='wait for them; this does not wait implicitly, '
                       'because doing so turns a mistake into a hang')

    def upload(self, buf, data, offset=0):
        self._check_usable()
        with self._lock:
            self._validate_buffer(buf, why='upload')
            if offset < 0 or offset + len(data) > buf.size:
                raise BufferError(
                    f"upload of {len(data)} bytes at offset {offset} runs "
                    f"past {buf.name} ({buf.size} bytes)")
            reply = self.dev.upload(buf.addr + offset, data)
            if not reply.ok:
                raise TncaError(f"upload refused: {reply}",
                                code='BUFFER_INVALID')
            buf.valid = True
            return len(data)

    def download(self, buf, nbytes=None, offset=0):
        self._check_usable()
        with self._lock:
            self._validate_buffer(buf, why='download')
            if not buf.valid:
                raise BufferError(f'download: {buf.name} was written by a failed task')
            nbytes = buf.size - offset if nbytes is None else nbytes
            if nbytes < 0 or offset < 0 or offset + nbytes > buf.size:
                raise BufferError(
                    f"download of {nbytes} bytes at offset {offset} runs "
                    f"past {buf.name} ({buf.size} bytes)")
            reply, data = self.dev.download(buf.addr + offset, nbytes)
            if not reply.ok:
                raise TncaError(f"download refused: {reply}",
                                code='BUFFER_INVALID')
            return data

    def free(self, buf):
        self._check_usable()
        with self._lock:
            self._validate_buffer(buf, why='free')
            buf.alive = False
            self._heap.release(buf.addr, buf.reserved)
            return True

    def retire(self, buf):
        """Drop storage ownership; recycle its bytes after the final lease.

        Unlike free(), this is for an allocator destructor while asynchronous
        tasks still reference the storage. Queued tasks retain their leases;
        new submissions cannot use the retired handle.
        """
        self._check_usable()
        with self._lock:
            if not isinstance(buf, Buffer) or buf.session_id != self.id or buf.epoch != self.epoch or not buf.alive:
                raise BufferError('retire: not a live buffer of this session and epoch')
            buf.alive = False
            if not buf.leases:
                self._heap.release(buf.addr, buf.reserved)
            return True

    # ---- modules ----------------------------------------------------------
    @property
    def deadline_cycles(self):
        """What a launch is given before it is declared stuck."""
        return self._deadline

    def task_of(self, event):
        """The task record behind an event, or None.

        Events are handed to the caller; tasks are not. This is the one way
        back, and it is here so `failure.capture` does not have to reach
        into the queue.
        """
        # Not a search through the queue: a finished task is popped from
        # it, and a failure is captured after the failure. The event keeps
        # the reference, and the session still checks the event is its own
        # -- events are not portable between sessions.
        with self._lock:
            if (not isinstance(event, Event) or event.epoch != self.epoch
                    or self._events.get(event.job_id) is not event):
                return None
            return getattr(event, '_task', None)

    def capture_failure(self, event, outdir, *, note=None):
        """Save this launch as a replayable bundle. See tnca.failure."""
        from . import failure
        return failure.capture(self, event, outdir, note=note)

    def _known_code_address(self, code_hash, code):
        """Prefer free code RAM that already holds the requested words.

        The backend's shadow contains only successful device writes. A match
        changes placement, never content: upload still checks every word and
        writes all differences. Limit candidate locations to both ends of
        free intervals plus the last exact location to bound host overhead.
        """
        if (not code_hash or os.environ.get('TNCA_CODE_REUSE', '1') != '1'
                or not getattr(self.dev, 'code_payload_shadow', False)):
            return None
        shadow = getattr(self.dev, '_code_window_shadow', None)
        limit = getattr(self.dev, 'local_limit', None)
        if not isinstance(shadow, dict) or not shadow or limit is None:
            return None
        candidates = self._code.free_candidates(len(code), align=64)
        hint = self._code_address_hints.get(code_hash)
        if hint is not None and self._code.can_alloc_at(len(code), hint, align=64):
            candidates.append(hint)
        candidates = list(dict.fromkeys(addr for addr in candidates
                                        if addr + len(code) <= limit))
        if len(candidates) < 2:
            return None
        padded = bytes(code) + b'\0' * (-len(code) % WORD)
        words = tuple(value[0] for value in struct.iter_unpack('<Q', padded))
        def score(addr):
            return sum(shadow.get(addr + index * WORD) == word
                       for index, word in enumerate(words))
        # An exact previous location is worth keeping even for a short code
        # block. Stop on the first changed word instead of scoring it all.
        if hint in candidates and hint != candidates[0] and all(
                shadow.get(hint + index * WORD) == word for index, word in enumerate(words)):
            return hint
        # Probe a small, uniformly distributed sample before examining full
        # payloads. Otherwise a fragmented code store could spend more CPU
        # searching than the XRT writes it saves.
        step = max(1, (len(words) + 15) // 16)
        sample = tuple(range(0, len(words), step))
        ranked = sorted(candidates[1:], key=lambda addr: sum(
            shadow.get(addr + index * WORD) == words[index] for index in sample), reverse=True)
        first_score = score(candidates[0])
        best, best_score = candidates[0], first_score
        for addr in ranked[:3]:
            matches = score(addr)
            if matches > best_score:
                best, best_score = addr, matches
                if matches == len(words):
                    break
        # Favour first-fit unless the saved writes cover the search cost and
        # the possibility that a different placement fragments the free list.
        if best_score - first_score < max(128, len(words) // 8):
            return None
        return best

    def load(self, path):
        """Check an artifact against THIS device, then place its code."""
        self._check_usable()
        man, segments = _load_artifact(path)

        want = man['identity']['abi_version']
        if not abi.supports(tuple(want)):
            raise VersionError(
                f"artifact wants argument ABI {want[0]}.{want[1]}, and this "
                f"runtime implements {abi.ABI_VERSION[0]}.{abi.ABI_VERSION[1]}",
                where=f"{os.path.basename(path)} "
                      f"({man['identity'].get('kernel_name', '?')})",
                detail={'artifact': list(want),
                        'runtime': list(abi.ABI_VERSION)},
                remedy='recompile the kernel with this toolchain. A higher '
                       'major means the argument block is laid out '
                       'differently, and reading it anyway would put the '
                       'wrong bytes in every parameter')
        # A memory mode is a condition of the run, not another machine:
        # 'core-sim/slow' loads artifacts compiled for 'core-sim'. The
        # architecture, the resources and the fingerprint are the base
        # profile's, and the comparison is about those.
        from . import device as _device
        from . import profiles as _profiles
        _profiles.check_executes(_device.base_profile(self.profile), man,
                                 where=os.path.basename(path))

        params = [(p['name'], p['type'])
                  for p in man['parameters']['signature']]
        code = segments.get('text')
        if not code:
            raise ArtifactError('the artifact has no code segment')

        code_hash = next((entry.get('sha256') for entry in man.get('code', {}).get('segments', ())
                          if entry.get('name') == 'text'), None)
        with self._lock:
            # Preserve a code-RAM hit only if its old address is currently
            # free and all confirmed device words still match the artifact.
            hint = self._known_code_address(code_hash, code)
            try:
                placed = self._code.alloc_at(len(code), hint, align=64) if hint is not None else None
                addr, size = placed if placed is not None else self._code.alloc(len(code), align=64)
            except BufferError:
                raise BufferError('compiled code overlaps the device heap; increase heap_base') \
                    from None
            try:
                with _hostpath.span('submit.code_load'):
                    reply = self.dev.upload(addr, code)
                if not reply.ok:
                    raise TncaError(f"could not place code: {reply}", code='ARTIFACT_INVALID')
            except BaseException:
                self._code.release(addr, size)
                raise
            if code_hash and getattr(self.dev, 'code_payload_shadow', False):
                self._code_address_hints[code_hash] = addr
                self._code_address_hints.move_to_end(code_hash)
                if len(self._code_address_hints) > 1024:
                    self._code_address_hints.popitem(last=False)
            mod = Module(path, man, addr, params, self.epoch)
            mod.code_size = size
            self._modules.append(mod)
            return mod

    def unload(self, module, *, allow_unrelated_tasks=False):
        """Give a module's code space back. Refused while a task of it is
        unfinished; the module may not be submitted afterwards."""
        self._check_usable()
        with self._lock:
            # Equivalent artifacts can expose distinct provenance views of
            # one resident allocation. Releasing a view releases that one
            # allocation and invalidates every view of it.
            module = getattr(module, '_resident', module)
            if module.epoch != self.epoch or not module.alive:
                return False
            if (allow_unrelated_tasks and self._active_events and
                    not getattr(self.dev, 'serialized_code_uploads', False)):
                raise CapabilityError('queued code eviction requires serialized device code uploads')
            if self._active_events and (not allow_unrelated_tasks or any(
                    getattr(event._task['module'], '_resident', event._task['module']) is module
                    for event in self._active_events.values())):
                # Keep the default all-task barrier for public callers. The
                # optional path checks physical allocations, including views,
                # while holding the same lock used for task admission.
                raise BufferBusy(f'{module.name}: tasks are unfinished; unload waits for none')
            module.alive = False
            self._modules.remove(module)
            self._code.release(module.code_addr, module.code_size)
            return True

    # ---- submission -------------------------------------------------------
    def submit(self, module, args, *, grid=(1, 1, 1), depends_on=()):
        return self._admit(module, args, grid=grid, depends_on=depends_on)

    def _admit(self, module, args, *, grid=(1, 1, 1), depends_on=(), enqueue=True):
        """Check a launch and build its task. `enqueue=False` returns the task instead of queueing it: the
        argument block is built and its allocation and buffer leases are held by the caller (tnca.plan.Plan),
        which also places the kernel's code, so the module need not be resident now."""
        self._check_usable()
        with self._lock:
            if (self._measurement_owner is not None and
                    self._measurement_owner != threading.get_ident()):
                raise SessionBusy('another thread owns the bounded measurement scope')
            if module.epoch != self.epoch:
                raise AdmissionError(
                    'that module was loaded in a previous epoch')
            if not module.alive and enqueue:
                raise AdmissionError(f'{module.name} has been unloaded')
            limit = getattr(self, 'max_unfinished', MAX_UNFINISHED)
            if enqueue and len(self._active_events) >= limit:
                raise QueueFull(
                    f"{limit} tasks are already unfinished",
                    detail={'limit': limit},
                    remedy='wait for one to finish; this does not block and '
                           'does not discard an older task')

            if self.physical_grid:
                try:
                    gx, gy, gz = (operator.index(g) for g in grid)
                except (TypeError, ValueError) as exc:
                    raise AdmissionError('physical grid must contain three integer axes') from exc
            else:
                gx, gy, gz = (int(g) for g in grid)
            for axis, g in zip('xyz', (gx, gy, gz)):
                if g < 0 or g > 0xFFFFFFFF:
                    raise AdmissionError(
                        f"grid.{axis} = {g} is outside 0..2**32-1")
            total = gx * gy * gz
            if not self.physical_grid and module.manifest.get('execution', {}).get('dynamic_constraints', {}).get('program_partition') == 'physical-x-chunk-v1':
                raise AdmissionError('physical chunk artifact requires physical grid dispatch')
            limit = 4096
            if self.physical_grid:
                limit = self.dev.physical_grid_capability()[1]
                p2r = module.manifest.get('execution', {}).get('program_to_role', {'0': ['role0']})
                partition=module.manifest.get('execution', {}).get('dynamic_constraints', {}).get('program_partition')
                if partition == 'physical-x-chunk-v1':
                    width=len(p2r)
                    roles_per_program=len(p2r.get('0', []))
                    expected={str(i):[f'role{j}' for j in range(i*roles_per_program,(i+1)*roles_per_program)] for i in range(width)}
                    capability=self.dev.physical_chunk_capability()
                    if width not in (1,2,4) or roles_per_program not in (1,2) or width*roles_per_program>4 or p2r!=expected or capability is None or width>capability:
                        raise AdmissionError('physical chunk partition does not match the device capability')
                elif partition is not None or p2r != {'0': ['role0']}:
                    raise AdmissionError('physical dispatch requires a per-program artifact or negotiated physical-x-chunk-v1 partition')
            if total > limit and self.large_grid:
                query = getattr(self.dev, 'large_grid_limit', None)
                if query is not None:
                    try:
                        limit = query() or limit
                    except DeviceLost:
                        self.poisoned = True
                        raise
            if total > limit:
                raise AdmissionError(
                    f"{total} programs exceeds the {limit} limit",
                    where=f"{module.manifest['identity']['kernel_name']} "
                          f"grid {gx}x{gy}x{gz}",
                    detail={'requested': total, 'limit': limit,
                            'grid': [gx, gy, gz]},
                    remedy='large grids require large_grid=True and an image '
                           'advertising the R40 GRID_CAP extension')

            # Resolve and validate every argument BEFORE anything starts.
            resolved, leased = self._resolve(module, args)
            guard_local = getattr(self, '_stop_guard_local', None)
            guard = getattr(guard_local, 'flag', None) if guard_local is not None else None
            if guard is not None:
                flag_buffer, flag_offset = guard
                if (not self.physical_grid or flag_buffer.session_id != self.id
                        or flag_buffer.epoch != self.epoch or not flag_buffer.alive or not flag_buffer.valid):
                    raise AdmissionError('device stop flag is stale or physical dispatch is unavailable')
                if flag_buffer not in leased:
                    leased.append(flag_buffer)

            self._next_job += 1
            ev = Event(self._next_job, self.epoch, module.name)
            ev._to(VALIDATED)

            for dep in depends_on:
                # IDENTITY, not the job id. Job ids start at 1 in every
                # session, so `dep.job_id in self._events` was true for
                # another session's first task and a cross-session
                # dependency was accepted -- which would have made this
                # session wait on an event it does not own and cannot see
                # fail.
                if not isinstance(dep, Event) or \
                        self._events.get(dep.job_id) is not dep:
                    raise AdmissionError(
                        'a dependency must be an event this session has '
                        'already submitted',
                        detail={'given': repr(dep)[:60]},
                        remedy='events are not portable between sessions')
                if dep.epoch != self.epoch:
                    raise AdmissionError(
                        'a dependency from a previous epoch')

            scratch = module.manifest['resources'].get('scratch_bytes', 0)
            scratch = scratch if isinstance(scratch, int) and scratch > 0 else 0
            # R39-05: a kernel that runs a program on each of several Role
            # Contexts at once gives each its own scratch, at ROLE_ID *
            # scratch_bytes from the base (tnca_cc.rctx_spmd).
            scratch *= len(module.manifest.get('execution', {})
                           .get('program_to_role', {'0': ['role0']}))
            maps = []
            for name, value in args.items():
                if isinstance(value, TensorDescriptor):
                    buf, offset = value.buffer if isinstance(value.buffer, tuple) else (value.buffer, 0)
                    maps.append((name, value.pack(resolved[name], buf.size-offset)))
            slots = abi.block_size(len(module.params)) + (8 if scratch else 0)
            map_start = (slots + 255) // 256 * 256
            scratch_start = map_start + 256 * len(maps)
            arg_size = max(scratch_start + scratch, slots, WORD)
            header = 256 if guard is not None else 0
            arg_stride = (arg_size + header + 255) // 256 * 256 if self.physical_grid else 0
            alloc_addr, reserved = self._heap.alloc(arg_stride * self._physical_core_count
                                                    if self.physical_grid else arg_size, align=256)
            arg_addr = alloc_addr + header
            # A rejected encoding must not leak its argument-heap reservation.
            # Scratch stays zero-filled for sparse TensorMap construction.
            try:
                block = _build_argument_block(module.params, resolved, maps, arg_addr=arg_addr,
                    arg_stride=arg_stride, cores=self._physical_core_count if self.physical_grid else 0,
                    map_start=map_start, scratch=scratch, scratch_start=scratch_start)
                if guard is not None:
                    from .eos_guard import argument_table
                    block = argument_table(block, arg_stride, self._physical_core_count,
                                           module.code_addr, flag_buffer.addr + flag_offset)
            except BaseException:
                self._heap.release(alloc_addr, reserved)
                raise

            task, leased_count = None, 0
            try:
                task = dict(event=ev, module=module, block=block, arg_stride=arg_stride,
                            arg_addr=arg_addr, upload_addr=alloc_addr,
                            guarded_pc=self._stop_guard_pc if guard is not None else None,
                            allocation=(alloc_addr, reserved), grid=(gx, gy, gz),
                            depends_on=list(depends_on), leased=leased, scratch=scratch,
                            # Retain readable arguments for a failure replay.
                            args=dict(resolved))
                ev._task = task
                if not enqueue:
                    # No lease: a lease says an unfinished task names the buffer, and a plan would then keep
                    # its buffers unreadable for as long as it exists. The plan's owner keeps them alive, and
                    # run_plan checks that they are.
                    return task
                for buf in leased:
                    buf.leases += 1
                    leased_count += 1
                self._events[ev.job_id] = ev
                self._active_events[ev.job_id] = ev
                self._queue.append(task)
                self._queue_wake.set()
                ev._to(QUEUED)
                self._last_event = ev
                return ev
            except BaseException:
                # The admission lock prevents the worker from seeing a
                # partially constructed task. Restore all ownership if host
                # allocation or queue bookkeeping fails before publication.
                if self._queue and self._queue[-1] is task:
                    self._queue.pop()
                self._active_events.pop(ev.job_id, None)
                self._events.pop(ev.job_id, None)
                for buf in leased[:leased_count]:
                    buf.leases -= 1
                if task is not None:
                    task.pop('allocation', None)
                self._heap.release(alloc_addr, reserved)
                raise

    def _resolve(self, module, args):
        """Arguments -> device values, with every check done here.

        Returns (values, buffers named). Raises before anything is queued.
        """
        names, name_set = _argument_names(tuple(module.params))
        missing = [n for n in names if n not in args]
        extra = [k for k in args if k not in name_set]
        if missing or extra:
            raise ArgumentError(
                f"argument mismatch: missing {missing}, unexpected {extra}",
                detail={'signature': [f"{n}:{t}" for n, t in module.params]})

        out, leased, leased_seen, spans = {}, [], set(), []
        for name, kind in module.params:
            value = args[name]
            if isinstance(value, TensorDescriptor):
                if kind != 'device_ptr64':
                    raise ArgumentError(f'{name!r} is not a descriptor pointer parameter')
                value = value.buffer
            if kind == 'device_ptr64':
                buf, offset = (value if isinstance(value, tuple)
                               else (value, 0))
                if not isinstance(buf, Buffer):
                    raise ArgumentError(
                        f"{name!r} is a device pointer and needs a buffer "
                        f"handle, got {type(buf).__name__}",
                        remedy='pass a handle from this session; a host '
                               'address is not a device address')
                if buf.session_id != self.id or buf.epoch != self.epoch \
                        or not buf.alive or not buf.valid:
                    raise ArgumentError(
                        f"{name!r}: {buf.name} is not a live buffer of this "
                        f"session and epoch")
                if isinstance(offset, bool) or not isinstance(offset, int) \
                        or offset < 0 or offset >= buf.size:
                    raise ArgumentError(
                        f"{name!r}: byte offset {offset} is outside "
                        f"{buf.name} (0..{buf.size - 1})")
                out[name] = buf.addr + offset
                # Several arguments can refer to a declared alias. Lease each
                # backing allocation once while retaining every span for the
                # independent overlap check below.
                if buf not in leased_seen:
                    leased_seen.add(buf)
                    leased.append(buf)
                spans.append((name, buf.addr + offset,
                              buf.addr + buf.size, buf))
            else:
                abi.check_value(name, kind, value)
                out[name] = value

        # Undeclared overlap. The manifest lists the pairs that may alias;
        # anything else overlapping is refused here rather than left to the
        # schedule to be accidentally safe (ABI-05).
        allowed = {tuple(sorted(p)) for p in
                   module.manifest['parameters'].get('alias_allowed') or []}
        conflict = _first_undeclared_alias(spans, allowed)
        if conflict is not None:
            na, nb = conflict
            raise TncaError(
                f"{na!r} and {nb!r} overlap and the manifest does "
                f"not declare them as aliases",
                code='ALIAS_UNDECLARED',
                detail={'declared': sorted(allowed)},
                remedy='declare the alias at compile time, or use '
                       'separate buffers')
        return out, leased

    # ---- the queue --------------------------------------------------------
    def prepare_device_stop_guard(self):
        """Reserve the shared guard before compiled kernels fill code RAM."""
        from .eos_guard import guard_code
        with self._lock:
            self._check_usable()
            if not self.physical_grid:
                raise AdmissionError('device stop guard requires physical grid dispatch')
            if self._active_events:
                raise SessionBusy('device stop guard must be installed on an idle session')
            if self._stop_guard_pc is None:
                code = guard_code()
                address, size = self._code.alloc(len(code), align=64)
                try:
                    reply = self.dev.upload(address, code)
                    if not reply.ok:
                        raise TncaError('could not place device stop guard', code='ARTIFACT_INVALID')
                except BaseException:
                    self._code.release(address, size)
                    raise
                self._stop_guard_pc = address
            return self._stop_guard_pc

    def prepare_device_stop_probe(self):
        """Reserve and calibrate the optional timing-based stop signal.

        The host observes only a normal launch's completion-cycle counter;
        it never downloads the device flag or a model tensor. A too-short or
        missing calibration disables the probe and preserves normal chat.
        Call while idle and before entering the guarded submission scope.
        """
        from .eos_guard import PROBE_BUSY_MIN_CYCLES, stop_probe_code
        with self._lock:
            self._check_usable()
            if not self.physical_grid or self._active_events:
                raise SessionBusy('device stop probe requires an idle physical-grid session')
            if getattr(self._stop_guard_local, 'flag', None) is not None:
                raise SessionBusy('device stop probe calibration must be unguarded')
            if self._stop_probe_preparing:
                raise SessionBusy('another thread is calibrating the device stop probe')
            if self._stop_probe_module is not None:
                return self._stop_probe_module, self._stop_probe_calibration
            code = stop_probe_code()
            address, size = self._code.alloc(len(code), align=64)
            try:
                reply = self.dev.upload(address, code)
                if not reply.ok:
                    raise TncaError('could not place device stop probe', code='ARTIFACT_INVALID')
                manifest = {'identity': {'kernel_name': 'tnca_eos_stop_probe'},
                            'parameters': {'signature': [], 'alias_allowed': []},
                            'resources': {}, 'execution': {'program_to_role': {'0': ['role0']}}}
                module = Module('<internal-eos-stop-probe>', manifest, address, [], self.epoch)
                module.code_size = size
                self._modules.append(module)
                self._stop_probe_preparing = True
            except BaseException:
                self._code.release(address, size)
                raise
        try:
            event = self.submit(module, {}, grid=(1, 1, 1))
            self.wait(event)
            if not event.ok:
                raise TncaError('device stop probe calibration failed', code='KERNEL_FAULT')
            cycles = event.device_cycles
            if type(cycles) is not int or cycles < PROBE_BUSY_MIN_CYCLES:
                self.unload(module)
                return None, cycles
            with self._lock:
                self._stop_probe_module, self._stop_probe_calibration = module, cycles
            return module, cycles
        except BaseException:
            if module.alive and not self.unfinished and not self.poisoned:
                self.unload(module)
            raise
        finally:
            with self._lock:
                self._stop_probe_preparing = False

    @contextmanager
    def device_stop_guard(self, buffer, offset=0):
        """Skip physical programs after a device flag becomes nonzero.

        Every guarded task leases the flag. Admission is thread-local, FIFO
        execution is unchanged, and the flag is never transferred to host.
        """
        with self._lock:
            self._check_usable()
            if (not isinstance(buffer, Buffer) or buffer.session_id != self.id
                    or buffer.epoch != self.epoch or not buffer.alive or not buffer.valid
                    or not isinstance(offset, int) or offset < 0 or offset % WORD
                    or offset + WORD > buffer.size):
                raise ArgumentError('device stop flag must be a live aligned 64-bit buffer')
            self.prepare_device_stop_guard()
            local = self._stop_guard_local
            previous = getattr(local, 'flag', None)
            local.flag = (buffer, offset)
        try:
            yield
        finally:
            local.flag = previous

    def _run_queue(self):
        while not self._stop.is_set():
            task = None
            with self._lock:
                if self._queue:
                    task = self._queue[0]
                else:
                    # Clearing under the same lock used by submit avoids
                    # losing a wakeup when a new launch arrives.
                    self._queue_wake.clear()
            if task is None:
                # New work wakes the worker immediately. The timeout keeps
                # direct _stop.set() users and recovery responsive too.
                waited = _hostpath.now()
                self._queue_wake.wait(timeout=0.002)
                _hostpath.add('worker.starved', _hostpath.now() - waited, 0)
                continue
            _hostpath.count('worker.starved')
            started = _hostpath.now()
            self._run_one(task)
            _hostpath.add('worker.task', _hostpath.now() - started)
            with self._lock:
                if self._queue and self._queue[0] is task:
                    self._queue.pop(0)

    def run_plan(self, plan, repeat=1):
        """Queue `repeat` passes of a tnca.plan.Plan behind everything already submitted. Returns its event;
        when it has succeeded `event.plan_results` holds one record per entry of every pass."""
        self._check_usable()
        if plan.session is not self or plan.epoch != self.epoch or plan.closed:
            raise AdmissionError('that plan belongs to another session or epoch, or is closed')
        if operator.index(repeat) < 1:
            raise AdmissionError('a plan runs at least once')
        if not plan.buffers_alive():
            raise AdmissionError('a buffer the plan names has been freed or invalidated; build the plan again')
        with self._lock:
            self._next_job += 1
            ev = Event(self._next_job, self.epoch, plan.name)
            ev._to(VALIDATED)
            previous = self._last_event
            task = dict(event=ev, module=None, plan=plan, repeat=operator.index(repeat), leased=[],
                        depends_on=[previous] if previous is not None else [], grid=(1, 1, 1), block=b'')
            ev._task = task
            self._events[ev.job_id] = ev
            self._active_events[ev.job_id] = ev
            self._queue.append(task)
            self._queue_wake.set()
            ev._to(QUEUED)
            self._last_event = ev
            return ev

    def _grid_launch(self, task):
        """launch_grid's arguments for a physical-grid task."""
        execution = task['module'].manifest.get('execution', {})
        mapping = execution.get('program_to_role', {'0': ['role0']})
        width = len(mapping)
        rpp = len(mapping['0'])
        mask = (1 << (width * rpp)) - 1
        if rpp == 2:
            mask |= 1 << 28
        if width > 1:
            mask |= (1 << 31) | ((width.bit_length() - 1) << 29)
        pc = task.get('guarded_pc')
        if pc is None:
            pc = task['module'].code_addr
        return dict(pc=pc, arg_base=task['arg_addr'], grid=task['grid'], arg_stride=task['arg_stride'],
                    active_cores=self.active_cores, role_mask=mask, group_width=width)

    def _launch_list(self, entries, repeat, native_list=None):
        """The device's own list runner, or the same requests made one at a time on a device without one."""
        runner = getattr(self.dev, 'launch_list', None)
        if runner is not None:
            return runner(entries, repeat, native_list=native_list)
        results = []
        for _ in range(repeat):
            for entry in entries:
                began = _hostpath.now()
                if entry['kind'] == 'code':
                    reply = self.dev.upload(entry['addr'], entry['data'])
                    results.append(dict(status=reply.status, cycles=0, seconds=_hostpath.now() - began))
                    if not reply.ok:
                        return results, True
                    continue
                if entry.get('block') is not None and not self.dev.upload(entry['upload_addr'], entry['block']).ok:
                    results.append(dict(status=T.ST_REFUSED, cycles=0, seconds=_hostpath.now() - began))
                    return results, True
                reply = self.dev.launch_grid(**entry['launch'])
                results.append(dict(status=reply.status,
                                    cycles=(reply.r0 & 0xFFFFFFFF) | ((reply.r1 & 0xFFFFFFFF) << 32),
                                    seconds=_hostpath.now() - began))
                if reply.status != T.ST_OK:
                    return results, True
                if not self.dev.quiesce().ok:
                    raise DeviceLost('a launch of a plan did not quiesce the device')
        return results, False

    def _run_plan(self, task):
        ev, plan = task['event'], task['plan']
        ev._to(RUNNING)
        prime, entries, restore = plan.schedule()
        results, failed = [], False
        try:
            if prime:
                _, failed = self._launch_list(prime, 1)
            if not failed:
                started = _hostpath.now()
                results, failed = self._launch_list(entries, task['repeat'], plan.native(entries))
                _hostpath.add('worker.plan', _hostpath.now() - started, len(results))
        finally:
            # The code store is the session's again before anything else runs, whatever happened.
            if restore and not self.poisoned and self.dev.alive():
                self._launch_list(restore, 1)
        if failed:
            ev._to(FAILING)
            if not self.dev.quiesce().ok:
                raise DeviceLost('a launch plan fault did not quiesce the device')
            ev._to(DRAINING)
            bad = results[-1] if results else {}
            with self._lock:
                self._finish(task, FAILED, TncaError(
                    f'launch plan {plan.name}: entry {len(results) - 1} of a pass was refused or faulted',
                    code='KERNEL_FAULT', detail={'status': bad.get('status'), 'attempted': len(results)}))
            return
        ev._to(DRAINING)
        ev.plan_results = results
        ev.plan_entries = [(entry['kind'], entry['name']) for entry in entries]
        ev.device_cycles = sum(r['cycles'] for r in results)
        _hostpath.count('device.cycles', ev.device_cycles)
        with self._lock:
            self._finish(task, SUCCEEDED)

    def _run_one(self, task):
        ev = task['event']
        try:
            failed_dep = next((d for d in task['depends_on']
                               if d.state == FAILED), None)
            if failed_dep is not None:
                # No role starts. The contract is explicit that a dependent
                # task does not run, rather than running and being ignored.
                with self._lock:
                    self._finish(task, FAILED, DependencyFailed(
                        f"job {failed_dep.job_id} failed, so job "
                        f"{ev.job_id} did not start",
                        detail={'predecessor': failed_dep.job_id}))
                return
            for d in task['depends_on']:
                # The predecessor's own completion event, not a 2 ms poll: a
                # FIFO worker normally finds it terminal already.
                while not d.terminal and not self._stop.is_set():
                    d.done.wait(0.002)
                if d.state == FAILED:
                    with self._lock:
                        self._finish(task, FAILED, DependencyFailed(
                            f"job {d.job_id} failed, so job {ev.job_id} "
                            f"did not start"))
                    return

            if task.get('plan') is not None:
                self._run_plan(task)
                return
            gx, gy, gz = task['grid']
            if gx * gy * gz == 0:
                # An empty grid is a real task with a real terminal state and
                # no work: no role starts and the kernel writes nothing.
                with self._lock:
                    ev._to(RUNNING)
                    ev._to(DRAINING)
                    self._finish(task, SUCCEEDED)
                return

            # A kernel with no arguments has an empty block, and
            # uploading nothing is not a request. The transport refuses a
            # zero-length transfer -- both bindings, one shared rule --
            # because a transfer of nothing is a mistake everywhere
            # except here, where it is the correct amount of argument
            # data to write.
            if task['block']:
                with _hostpath.span('worker.arg_upload'):
                    self.dev.upload(task.get('upload_addr', task['arg_addr']), task['block'])
            ev._to(RUNNING)
            if self.physical_grid:
                self._run_physical_grid(task)
                return
            # R39-05 Mode B: a kernel whose manifest maps programs onto
            # `per` Role Contexts runs a whole row of the grid in one launch,
            # context r looping over programs r, r + per, ... (the kernel
            # does the looping), so a row is one launch with min(per, gx)
            # contexts started and pid.x = 0.
            p2r = (task['module'].manifest.get('execution', {})
                   .get('program_to_role', {'0': ['role0']}))
            per = len(p2r)
            # R39-12 Mode A: each program is a producer and a consumer on a
            # Role Context pair -- contexts 2k and 2k+1 -- and the kernel
            # loops over its programs even when there is one pair.
            rpp = len(p2r.get('0', ['role0']))
            launches_x = 1 if per > 1 or rpp > 1 else gx
            total = launches_x * gy * gz
            cycles = 0
            per_program = []
            device_times = []
            probe = self._counters is not None
            deltas = []
            for linear in range(total):
                # The contract's mapping, inverted: linear = x + gx*(y+gy*z).
                # A program's identity is its (x, y, z), not its linear id --
                # passing the linear id as pid.x made a 2x3 grid look like a
                # 6x1 one to the kernel, and `num_programs(0)` came back as
                # the total rather than gx.
                x = linear % launches_x
                y = (linear // launches_x) % gy
                z = linear // (launches_x * gy)
                mask = (1 << (min(per, gx) * rpp)) - 1
                if rpp == 2:
                    # Bit 28: pair 2k and 2k+1 -- one vector base, one slice
                    # (RPAIR). The compiler pairs only where the target has it.
                    mask |= 1 << 28
                if per > 1:
                    # Bit 31: each started context gets its own slice of the
                    # core's accumulators, barriers, descriptors and windows
                    # (RSLICE), bits 30:29 the log2 of the number of slices --
                    # `per`, which may be fewer than the core's contexts. A
                    # machine without RSLICE ignores them, and the compiler
                    # only relies on them where the target has it.
                    mask |= (1 << 31) | ((per.bit_length() - 1) << 29)
                first = x + gx * (y + gy * z)
                before = self._snapshot() if probe else None
                if probe and before is None:
                    probe = False            # this device has no op 7
                reply = self.dev.launch(task['module'].code_addr,
                                        task['arg_addr'], role_mask=mask,
                                        pid=(x, y, z), npid=(gx, gy, gz))
                cycles += reply.r0
                per_program.append(reply.r0)
                stamp = getattr(reply, 'device_timing', None)
                device_times.append(dict(stamp, session_id=self.id) if stamp else None)
                if probe and reply.status == T.ST_OK:
                    after = self._snapshot()
                    deltas.append(dict(
                        {k: (after[k] - before[k]) & 0xFFFFFFFFFFFFFFFF
                         for k in after},
                        done_cycles=reply.r0, done_retired=reply.r1))
                if reply.status == T.ST_FAULT:
                    ev._to(FAILING)
                    with self._lock:
                        self.dev.quiesce()
                        ev._to(DRAINING)
                        self._finish(task, FAILED, TncaError(
                            f"kernel trapped: code {reply.r0:#04x} at pc "
                            f"{reply.r1:#x}", code='KERNEL_FAULT',
                            detail={'trap': reply.r0, 'pc': reply.r1,
                                    'program': first}))
                    return
                if reply.status == T.ST_TIMEOUT:
                    ev._to(FAILING)
                    self.poisoned = True
                    with self._lock:
                        self._finish(task, FAILED, DeviceLost(
                            f"the device deadline expired with work "
                            f"outstanding after {reply.r0} cycles",
                            detail={'program': first}))
                    self._poison_rest()
                    return
            ev._to(DRAINING)
            self.dev.quiesce()
            ev.device_cycles = cycles
            ev.program_cycles = per_program
            from .device_timing import clock_span
            ev.device_timing = clock_span(device_times)
            if self._counters is not None:
                ev.counters = (_counter_summary(deltas) if probe
                               else {'available': False})
            with self._lock:
                self._finish(task, SUCCEEDED)
        except DeviceLost as e:
            self.poisoned = True
            with self._lock:
                if not ev.terminal:
                    if ev.state not in (FAILING,):
                        ev._to(FAILING)
                    self._finish(task, FAILED, e)
            self._poison_rest()
        except TncaError as e:
            with self._lock:
                if not ev.terminal:
                    self._finish(task, FAILED, e)

    def _run_physical_grid(self, task):
        ev = task['event']
        launched = _hostpath.now()
        reply = self.dev.launch_grid(**self._grid_launch(task))
        _hostpath.add('worker.launch', _hostpath.now() - launched)
        if reply.status == T.ST_TIMEOUT:
            raise DeviceLost('physical grid deadline expired; epoch must be recovered')
        if reply.status != T.ST_OK:
            ev._to(FAILING)
            if not self.dev.quiesce().ok:
                raise DeviceLost('physical grid fault did not quiesce the device')
            ev._to(DRAINING)
            with self._lock:
                self._finish(task, FAILED, TncaError('physical grid refused or faulted',
                                                   code='KERNEL_FAULT', detail={'status': reply.status}))
            return
        ev._to(DRAINING)
        with _hostpath.span('worker.quiesce'):
            if not self.dev.quiesce().ok:
                raise DeviceLost('physical grid completion did not quiesce the device')
        ev.device_cycles = (reply.r0 & 0xFFFFFFFF) | ((reply.r1 & 0xFFFFFFFF) << 32)
        _hostpath.count('device.cycles', ev.device_cycles)
        ev.program_cycles = None  # global makespan; no fabricated per-program samples
        stamp = getattr(reply, 'device_timing', None)
        from .device_timing import clock_span
        ev.device_timing = clock_span([dict(stamp, session_id=self.id)] if stamp else [None])
        if self._counters is not None:
            ev.counters = {'available': False}
        with self._lock:
            self._finish(task, SUCCEEDED)

    def _finish(self, task, state, error=None):
        ev = task['event']
        if not ev.terminal:
            ev._to(state, error)
        if self._active_events.get(ev.job_id) is ev:
            del self._active_events[ev.job_id]
        allocation = task.pop('allocation', None)
        if allocation is not None:
            self._heap.release(*allocation)
        for buf in task['leased']:
            buf.leases = max(0, buf.leases - 1)
            if not buf.leases and not buf.alive:
                self._heap.release(buf.addr, buf.reserved)
            if state == FAILED:
                # Not a rollback -- the contract does not promise one. A
                # marker, so an ordinary read cannot consume it as a result.
                buf.valid = False
        # A finished event can still be inspected or used as a dependency,
        # but it no longer needs to retain the whole predecessor chain.
        task['dependency_jobs'] = tuple(dep.job_id for dep in task['depends_on'])
        task['depends_on'] = ()

    def _poison_rest(self):
        with self._lock:
            for task in list(self._queue):
                ev = task['event']
                if not ev.terminal:
                    self._finish(task, FAILED, DeviceLost(
                        'the device was lost before this task ran',
                        detail={'epoch': self.epoch}))
            self._queue.clear()

    # ---- waiting ----------------------------------------------------------
    def wait(self, event, timeout=None):
        """Block until the task reaches a terminal state.

        Idempotent, and a timeout is NOT a verdict: it says the host stopped
        looking. The task is not cancelled and is certainly not successful.
        """
        if not isinstance(event, Event):
            raise TncaError('wait() takes an event', code='ARGUMENT_INVALID')
        if event.done.wait(timeout if timeout is not None
                           else self._host_timeout):
            return event
        raise Timeout(
            f"job {event.job_id} is still {event.state} after "
            f"{timeout if timeout is not None else self._host_timeout}s",
            detail={'job': event.job_id, 'state': event.state},
            remedy='the task has not been cancelled and has not succeeded; '
                   'wait again, or let the device deadline decide')

    def drain(self, timeout=None):
        with _hostpath.span('submit.drain'):
            for ev in self.unfinished:
                if not ev.terminal:
                    self.wait(ev, timeout)
        return True

    def wait_for_module(self, module, timeout=None):
        """Wait only for admitted tasks that reference this code allocation."""
        module = getattr(module, '_resident', module)
        with self._lock:
            self._check_usable()
            blocker = next((event for event in reversed(self._active_events.values())
                            if getattr(event._task['module'], '_resident', event._task['module']) is module), None)
        # The session executes admitted events in FIFO order. Completion of
        # the last matching event implies completion of all earlier matches.
        if blocker is not None and not blocker.terminal:
            self.wait(blocker, timeout)
        return True

    @contextmanager
    def measurement_scope(self, *, wall_seconds, clock_hz):
        """Bound tuning launches on an idle Session without changing epochs.

        Host expiry never cancels a launch. Reserve time for a real device
        drain, and poison the Session if it cannot drain by the scope limit.
        The caller must then recover explicitly and recreate old handles.
        Other threads cannot submit while this scope owns launch limits.
        """
        import math
        if (type(wall_seconds) not in (int, float) or not math.isfinite(wall_seconds)
                or wall_seconds <= 0 or type(clock_hz) is not int or clock_hz <= 0):
            raise ArgumentError('bounded measurement needs positive finite time and clock')
        deadline = time.monotonic()+wall_seconds
        with self._lock:
            self._check_usable()
            if self._measurement_owner is not None or self.unfinished:
                raise SessionBusy('bounded measurement requires an idle unowned Session')
            if (getattr(self.dev, 'bounded_launch_limits', False) is not True or
                    not all(hasattr(self.dev, key) for key in ('deadline_cycles', 'host_timeout'))):
                raise CapabilityError('backend cannot apply bounded launch limits')
            saved = (self._deadline, self._host_timeout,
                     self.dev.deadline_cycles, self.dev.host_timeout)
            self._measurement_owner = threading.get_ident()
            self._deadline = self.dev.deadline_cycles = min(
                saved[0], saved[2], max(1, int(clock_hz*wall_seconds/4)))
            self._host_timeout = self.dev.host_timeout = min(
                saved[1], saved[3], wall_seconds/2)
        try:
            yield self
        finally:
            try:
                # There is no successful fallback while a candidate still
                # owns device work. Device faults retain their poison flag.
                remaining = deadline-time.monotonic()
                if self.unfinished:
                    if remaining <= 0:
                        raise Timeout('bounded measurement exhausted its drain budget')
                    self.drain(timeout=remaining)
            except Timeout as error:
                self.poisoned = True
                raise DeviceLost('bounded measurement could not drain; recover and recreate handles') from error
            finally:
                with self._lock:
                    self._deadline, self._host_timeout = saved[:2]
                    self.dev.deadline_cycles, self.dev.host_timeout = saved[2:]
                    self._measurement_owner = None

    # ---- recovery and shutdown --------------------------------------------
    def recover(self):
        """A new epoch: a new device, and every old handle invalid."""
        with self._lock:
            self._stop.set()
            self._queue_wake.set()
        if self._worker:
            self._worker.join(timeout=30)
        try:
            self.dev.stop()
        except Exception:
            pass
        with self._lock:
            for ev in list(self._events.values()):
                if not ev.terminal:
                    ev._to(FAILED, DeviceLost(
                        'the session was recovered before this task ran'))
            self.epoch += 1
            self._events.clear()
            self._last_event = None
            self._stop_guard_pc = None
            self._stop_probe_module = None
            self._stop_probe_calibration = None
            self._stop_probe_preparing = False
            self._stop_guard_local = threading.local()
            self._active_events.clear()
            self._queue.clear()
            self._buffers.clear()
            self._modules.clear()
            self._next_job = 0
            self._code = _Allocator(self._code.base, self._code.limit, reserved=self._code.reserved)
            self._code_address_hints.clear()
            self._heap = _Allocator(self._heap.base, self._heap.limit, reserved=self._heap.reserved)
            self.poisoned = False
            self.dev = _open_device(self.backend_name, self.bench,
                                    workdir=self._workdir,
                                    deadline_cycles=self._deadline,
                                    host_timeout=self._host_timeout,
                                    trace=self._trace, epoch=self.epoch,
                                    **self._backend_kwargs)
            self.dev.start()
            self._negotiate_physical_grid()
        self._start_worker()
        return self.epoch

    def close(self):
        """Idempotent. Refuses while work is unfinished, unless lost."""
        if self.closed:
            return True
        if self.unfinished and not self.poisoned:
            raise SessionBusy(
                f"{len(self.unfinished)} task(s) are unfinished",
                detail={'jobs': [e.job_id for e in self.unfinished]},
                remedy='wait for them, or accept the loss and recover(); '
                       'close() does not discard a task')
        self._stop.set()
        self._queue_wake.set()
        if self._worker:
            self._worker.join(timeout=30)
        try:
            self.dev.stop()
        except Exception:
            pass
        self.closed = True
        return True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.drain(timeout=5)
        except Exception:
            pass
        try:
            self.close()
        except SessionBusy:
            self.poisoned = True
            self.close()
        return False
