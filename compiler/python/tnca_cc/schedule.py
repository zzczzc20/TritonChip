"""Instruction scheduling over TNCA IR (R39-01).

The core issues one instruction per cycle, in order, and an instruction that
reads a register still being written waits at issue (the scoreboard). The
emitter used to keep program order, so every dependence the importer wrote
next to its producer stalled for the producer's whole latency -- 32.6 % of
all cycles on the standard path were that stall (doc/r39_tasks_and_acceptance
.md sec 0.2). This pass reorders each basic block of a role so independent
work fills those cycles.

What it may move, and what it may not:

  * Pure operations (`PURE`: arithmetic, compares, splats, constants,
    reductions) move freely subject to their data dependences.
  * Memory reads (`load`, `gather`, `sload`) may pass each other and pure
    operations, never a fence, a barrier, a transfer or anything else with an
    effect other than a memory write; and never a write that may touch the
    same bytes (R42, below).
  * Memory writes (`store`, `scatter`, `sstore`) keep their order relative to
    every access that may touch the same bytes, and to every other effect.
    Which accesses may is decided by `memory_locations`: the launch's scratch
    buffer is never a tensor argument, and two accesses at constant distances
    from the same base are disjoint when their byte ranges are. A kernel that
    spills a tile row by row to scratch and loads other rows of it, or other
    tensors, between the stores no longer serialises on them.
  * Everything else keeps its order relative to every other effectful
    operation and to the reads.
  * `vinsert` and `assign` write an operand in place: they are ordered after
    every earlier reader of it, and later readers after them.
  * A value that aliases a window register (`window_reg`, `view`) can change
    under a transfer, so a reader of one stays ahead of the next effectful
    operation it preceded.
  * Labels, branches and exits end a block; nothing crosses them.

The machine model is measured, not assumed: spec/r39_sched_model.json, from
tools/r39/latency_probe.py on the profile's register file. A block is a list
schedule against it -- each step issues, among the operations whose inputs
are scheduled, the one that can issue earliest, ties to the longest latency
path to the end of the block, then to program order. A pressure guard keeps
the number of live vector values near what program order had, because the
allocator has no spill.
"""
import json

from ._datapath import find
from .ir import PRED, SCALAR, VECTOR

PURE = frozenset({
    'const', 'program_id', 'num_programs', 'special', 'sbin', 'sbini', 'scmp',
    'arange', 'splat', 'vmovi', 'vbin', 'vun', 'vfma', 'vfms', 'vcvt',
    'vextract', 'vshuffle', 'vcmp', 'pbin', 'pun', 'vselect', 'reduce',
})
MEMREAD = frozenset({'load', 'gather', 'sload'})
MEMWRITE = frozenset({'store', 'scatter', 'sstore'})
_BYTES = {'b': 1, 'h': 2, 'w': 4, 'd': 8}
VLEN = 16
# Operations that write the register of an operand rather than a result.
MUTATES = {'vinsert': (0,), 'assign': (0,)}
# Operations whose result names a register something else can write.
ALIASES = frozenset({'window_reg', 'view'})
BLOCK_END = frozenset({'branch_nz', 'exit'})

_SFU = frozenset({'exp2', 'rcp', 'rsqrt', 'log2'})
_FP = frozenset({'f32', 'f16', 'bf16'})


def _values_in(op):
    from .optimization import _values_in as v
    return v(op)


class Model:
    """Latency and issue cost of an IR operation on one register file."""

    def __init__(self, name, data):
        self.name = name
        self.lat = data['latency']
        self.issue = data['issue']
        self.lsu = data['lsu']

    @classmethod
    def for_target(cls, target):
        with open(find('spec', 'r39_sched_model.json')) as fh:
            spec = json.load(fh)
        name = cls.model_name(spec, getattr(target, 'name', None))
        return cls(name, spec['models'][name])

    @staticmethod
    def model_name(spec, target_name):
        """The target's model, else the model of the longest listed target its
        name extends (a resized profile, e.g. tnca-sim-vrf-v5-x8-g2c4, keeps its
        base's pipeline and register file, so it keeps its base's latencies),
        else the default. Before this, a resized profile fell to the default
        model and was scheduled for a different register file."""
        by = spec['by_target']
        if target_name in by:
            return by[target_name]
        base = max((k for k in by if target_name and target_name.startswith(k + '-')), key=len, default=None)
        return by[base] if base else spec['default']

    def klass(self, op):
        k = op.kind
        if k in ('sbin', 'sbini'):
            return 'smul' if op.attrs.get('op') in ('mul', 'mulhu') else 'salu'
        if k in ('const', 'program_id', 'num_programs', 'special', 'scmp', 'assign'):
            return 'salu'
        if k == 'sload':
            return 'sload'
        if k in ('load', 'gather'):
            return 'vload'
        if k == 'vun' and op.attrs.get('op') in _SFU:
            return 'sfu'
        if k in ('vbin', 'vun', 'vfma', 'vfms', 'vcvt'):
            res = op.results[0] if op.results else None
            fp = (res is not None and res.dtype in _FP) or k in ('vfma', 'vfms', 'vcvt')
            return 'vfp' if fp else 'valu'
        if k == 'vcmp':
            return 'vcmp'
        if k in ('pbin', 'pun'):
            return 'pred'
        if k == 'reduce':
            return 'reduce_b' if op.attrs.get('broadcast') else 'reduce'
        if k == 'vextract':
            return 'vextract'
        if k in ('arange', 'splat', 'vmovi', 'vselect', 'vshuffle'):
            return 'valu'
        if k in ('vinsert', 'acc_read'):
            return k
        if k in ALIASES:
            return 'alias'
        return 'other'

    def latency(self, op):
        """Cycles from this operation's issue to the issue of one that reads
        its result. A load's result is there when the unit lets it go."""
        if op.kind in MEMREAD:
            return self.lsu_busy(op)
        if op.kind == 'vcvt' and op.attrs.get('preserve_fp8_nan_sign'):
            issue = int(self.issue['vector_reads_vrf'])
            return max(int(self.lat['vfp']), issue + int(self.lat['vcmp'])) + int(self.lat['valu'])
        return int(self.lat.get(self.klass(op), self.lat['other']))

    _BYTES = {'b': 1, 'h': 2, 'w': 4, 'd': 8}

    def lsu_busy(self, op):
        """Cycles a memory access holds the load/store unit: a fixed cost
        and one per beat of the data port."""
        size = self._BYTES.get(op.attrs.get('size'), 4)
        lanes = 1 if op.kind in ('sload', 'sstore', 'atomic', 'atomic_cas') else 16
        beats = -(-size * lanes // int(self.lsu['bytes_per_beat']))
        return int(self.lsu['base']) + max(1, beats)

    def occupancy(self, op):
        """Issue cycles: a vector operation that reads the register file
        holds issue for the read on the banked file."""
        if op.kind in ('comment', 'label') or self.klass(op) == 'alias':
            return 0
        if op.kind == 'vcvt' and op.attrs.get('preserve_fp8_nan_sign'):
            # The checked signed conversion emits a comparison, a conversion,
            # and a predicated vector update; none is an ISA macro-op. Under
            # predicate pressure codegen falls back to four vector operations.
            return 3 * int(self.issue['vector_reads_vrf'])
        if any(getattr(v, 'kind', None) == VECTOR for v in _values_in(op)):
            return int(self.issue['vector_reads_vrf'])
        if any(getattr(r, 'kind', None) == VECTOR for r in op.results):
            return int(self.issue['vector_no_vrf_read'])
        return int(self.issue['scalar'])

    def uses_lsu(self, op):
        return op.kind in ('load', 'gather', 'sload', 'store', 'scatter', 'sstore',
                           'atomic', 'atomic_cas')


def memory_locations(ops, acc=None):
    """Where each memory access of a flat op list goes: op id -> (region, root, lo, hi).

    `region` is 'scratch' for an address built on the launch's scratch base (the importer tags that load or
    constant `region=scratch`; a sum with it, as the Role Context passes make, is scratch too) and 'other'
    for everything else. `root` is the id of the base value after the constant sums (`sbini add/sub`) and the
    access's own displacement are taken off, and `lo`, `hi` the byte range [lo, hi) from it; root is None, and
    so are the bounds, when the base is not a value defined once and never written in place, or the access has
    no constant extent (a gather or a scatter).
    """
    defs, written = {}, set()
    for i, o in enumerate(ops):
        for r in o.results:
            defs.setdefault(id(r), []).append(i)
        for k in MUTATES.get(o.kind, ()):
            if k < len(o.operands) and hasattr(o.operands[k], 'kind'):
                written.add(id(o.operands[k]))

    def ssa(v):
        return len(defs.get(id(v), ())) == 1 and id(v) not in written

    cls_memo = {}

    def region(v, depth=0):
        key = id(v)
        if key in cls_memo:
            return cls_memo[key]
        out = 'other'
        if ssa(v) and depth < 32:
            d = ops[defs[key][0]]
            if d.attrs.get('region') == 'scratch' and d.kind in ('sload', 'const'):
                out = 'scratch'
            elif d.kind in ('sbini', 'sbin') and d.attrs.get('op') in ('add', 'sub') and d.operands:
                out = region(d.operands[0], depth + 1)
        cls_memo[key] = out
        return out

    def root_of(v):
        total = 0
        while ssa(v):
            d = ops[defs[id(v)][0]]
            if d.kind != 'sbini' or d.attrs.get('op') not in ('add', 'sub') or len(d.operands) != 1:
                break
            imm = int(d.attrs['imm'])
            total += imm if d.attrs['op'] == 'add' else -imm
            v = d.operands[0]
        return v, total

    locs = {}
    for o in ops:
        if o.kind in ('acc_read', 'acc_write') and len(o.operands) >= 2 and (
                acc if acc is not None else _os.environ.get('TNCA_SCHED_ACC_LOCS', '1') != '0'):
            # R42 fp8: an accumulator row is its own storage. Rows of one accumulator, and different accumulators, are
            # independent; the matrix commands and their waits (effects) still order every access against them.
            acc, row = o.operands[0], o.operands[1]
            at = defs.get(id(row), ())
            rv = None
            if len(at) == 1 and id(row) not in written and ops[at[0]].kind == 'const' and 'value' in ops[at[0]].attrs:
                rv = int(ops[at[0]].attrs['value'])
            if rv is not None and id(acc) not in written:
                locs[id(o)] = (('acc', id(acc)), id(acc), rv, rv + 1)
            else:
                locs[id(o)] = (('acc', id(acc)), None, None, None)
            continue
        if o.kind not in MEMREAD and o.kind not in MEMWRITE or not o.operands:
            continue
        base = o.operands[0]
        cls = region(base)
        root, const = root_of(base)
        size = _BYTES.get(o.attrs.get('size'), 4)
        if o.kind in ('gather', 'scatter') or not ssa(root):
            locs[id(o)] = (cls, None, None, None)
            continue
        lo = const + int(o.attrs.get('offset', 0) or 0)
        n = size if o.kind in ('sload', 'sstore') else size * VLEN
        locs[id(o)] = (cls, id(root), lo, lo + n)
    return locs


def may_alias(a, b):
    """May two accesses (memory_locations entries) touch a common byte?"""
    if a is None or b is None:
        return True
    if a[0] != b[0]:
        return False
    if a[1] is not None and a[1] == b[1] and a[2] is not None and b[2] is not None:
        return a[2] < b[3] and b[2] < a[3]
    return True


def _blocks(ops):
    """Split a flat op list into basic blocks: a label starts one, a branch
    or an exit ends one."""
    out, cur = [], []
    for op in ops:
        if op.kind == 'label' and cur:
            out.append(cur)
            cur = []
        cur.append(op)
        if op.kind in BLOCK_END:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


class _Node:
    __slots__ = ('ops', 'op', 'idx', 'preds', 'succs', 'height', 'kind')

    def __init__(self, ops, idx):
        self.ops = ops            # the op and the comments that precede it
        self.op = ops[-1]
        self.idx = idx
        self.preds = {}           # node -> latency
        self.succs = []
        self.height = 0


def _units(block):
    """Comments travel with the operation after them; a label stays first and
    a branch or exit last."""
    units, pending = [], []
    for op in block:
        if op.kind == 'comment':
            pending.append(op)
            continue
        units.append(pending + [op])
        pending = []
    tail = pending
    return units, tail


def _edge(a, b, lat):
    if a is b:
        return
    if b.preds.get(a, -1) < lat:
        if a not in b.preds:
            a.succs.append(b)
        b.preds[a] = lat


def _graph(units, model, aliased, locs=None):
    nodes = [_Node(u, i) for i, u in enumerate(units)]
    writer = {}          # value id -> node that last defined or wrote it
    readers = {}         # value id -> nodes that read it since that write
    last_effect = None   # last operation that orders everything: with `locs`, the last synchronisation
    reads_since = []     # memory reads since last_effect
    alias_readers = []   # nodes reading an aliased value, waiting for the next effect
    mem_since = []       # with `locs`: (node, is_write, location) of the memory accesses since last_effect
    for n in nodes:
        op = n.op
        if op.kind == 'label':
            n.kind = 'fixed'
        elif op.kind in PURE:
            n.kind = 'pure'
        elif op.kind in MEMREAD:
            n.kind = 'read'
        elif locs is not None and op.kind in MEMWRITE:
            n.kind = 'write'
        elif locs is not None and op.kind in ('acc_read', 'acc_write') and id(op) in locs:
            n.kind = 'read' if op.kind == 'acc_read' else 'write'
        else:
            n.kind = 'effect'
        reads = [v for v in _values_in(op) if hasattr(v, 'kind')]
        mut = [op.operands[i] for i in MUTATES.get(op.kind, ())
               if i < len(op.operands)]
        for v in reads:
            w = writer.get(id(v))
            if w is not None:
                _edge(w, n, model.latency(w.op))
            readers.setdefault(id(v), []).append(n)
        for v in mut:
            for r in readers.get(id(v), []):
                _edge(r, n, 0)
            w = writer.get(id(v))
            if w is not None:
                _edge(w, n, 0)
        for v in list(op.results) + mut:
            writer[id(v)] = n
            readers[id(v)] = []
        if n.kind in ('effect', 'fixed'):
            if last_effect is not None:
                _edge(last_effect, n, 0)
            for r in reads_since:
                _edge(r, n, 0)
            for m, _w, _loc in mem_since:
                _edge(m, n, 0)
            for r in alias_readers:
                _edge(r, n, 0)
            reads_since, alias_readers, mem_since = [], [], []
            last_effect = n
        elif n.kind in ('read', 'write'):
            if last_effect is not None:
                _edge(last_effect, n, 0)
            if locs is None:
                reads_since.append(n)
            else:
                here = locs.get(id(op))
                is_write = n.kind == 'write'
                for m, m_write, there in mem_since:
                    if (is_write or m_write) and may_alias(here, there):
                        _edge(m, n, 0)
                mem_since.append((n, is_write, here))
        if n.kind not in ('effect', 'write') and any(id(v) in aliased for v in reads):
            alias_readers.append(n)
    # The first node of a block that starts with a label stays first; the
    # last one, a branch or an exit, stays last.
    if nodes and nodes[0].op.kind == 'label':
        for m in nodes[1:]:
            _edge(nodes[0], m, 0)
    if nodes and nodes[-1].op.kind in BLOCK_END:
        for m in nodes[:-1]:
            _edge(m, nodes[-1], 0)
    # Heights: the longest latency path from a node to the end of the block.
    for n in reversed(nodes):
        h = model.occupancy(n.op)
        for s in n.succs:
            h = max(h, s.preds[n] + s.height)
        n.height = h
    return nodes


_FILES = (VECTOR, SCALAR, PRED)
# How far past program order's peak a block may go, per register file, on
# the first attempt. aot._emit retries with none before giving up on
# scheduling a kernel.
import os as _os
SLACK = {VECTOR: int(_os.environ.get('TNCA_SCHED_VSLACK', 4)), SCALAR: 4, PRED: 1}
# How far ahead of the oldest unscheduled operation, in program order, an
# operation may be taken. Enough to cover the longest latency the model has
# with independent work; small enough that a block of thousands of
# independent operations is not hoisted wholesale (which no register file
# survives).
WINDOW = int(_os.environ.get('TNCA_SCHED_WINDOW', 48))


class _Pressure:
    """Live values per register file, as the allocator will see them.

    The allocator (codegen.CodeGen._compute_last_uses) frees a value after
    its last use in the final order, and keeps a value defined before a loop
    and used inside it until the loop's closing branch. What a block's order
    can change is when the values that DIE in it die: those defined here and
    those live into it, whose last use (so extended) is here. They are
    counted -- the live-ins from the block's start -- and nothing else is,
    because everything else is live across the whole block whatever the
    order.
    """

    def __init__(self, nodes, dies_here):
        self.remaining = {}
        kinds = {}
        for n in nodes:
            for v in _values_in(n.op):
                if getattr(v, 'kind', None) in _FILES:
                    self.remaining[id(v)] = self.remaining.get(id(v), 0) + 1
                    kinds[id(v)] = v.kind
        defined = {id(r) for n in nodes for r in n.op.results}
        self.dies = dies_here
        # Live into the block and dying in it: live from the start.
        self.live_in = {v: k for v, k in kinds.items() if v not in defined and v in dies_here}
        self.reset()

    def _keeps(self, vid):
        return vid not in self.dies or self.rem.get(vid, 0) > 0

    def reset(self):
        self.rem = dict(self.remaining)
        self.defined = dict(self.live_in)
        self.live = {k: 0 for k in _FILES}
        for k in self.live_in.values():
            self.live[k] += 1

    def _uses(self, op):
        uses = {}
        for x in _values_in(op):
            if getattr(x, 'kind', None) in _FILES:
                uses[id(x)] = uses.get(id(x), 0) + 1
        return uses

    def growth(self, op):
        """Live values per file after `op` minus before it."""
        g = {k: 0 for k in _FILES}
        for r in op.results:
            k = getattr(r, 'kind', None)
            if k in _FILES and self._keeps(id(r)):
                g[k] += 1
        for v, k in self._uses(op).items():
            if v in self.defined and self.rem[v] == k and v in self.dies:
                g[self.defined[v]] -= 1
        return g

    def step(self, op):
        for v, k in self._uses(op).items():
            if v in self.rem:
                self.rem[v] -= k
            if v in self.defined and self.rem.get(v, 0) == 0 and v in self.dies:
                self.live[self.defined.pop(v)] -= 1
        for r in op.results:
            k = getattr(r, 'kind', None)
            if k in _FILES and self._keeps(id(r)):
                self.live[k] += 1
                self.defined[id(r)] = k

    def peaks(self, nodes):
        self.reset()
        best = {k: 0 for k in _FILES}
        for n in nodes:
            self.step(n.op)
            for k in _FILES:
                best[k] = max(best[k], self.live[k])
        self.reset()
        return best


def schedule_block(block, model, dies_here, aliased, slack=None, window=None, locs=None, vector_slack=None):
    """One basic block, list-scheduled. Returns the new op list.

    Each step issues, among the operations whose predecessors are all
    issued, the one that can issue soonest, ties to the longest path to the
    end of the block, then to program order. While a register file is at its
    cap -- program order's peak plus `slack` -- an operation that would add a
    live value to that file goes last.
    """
    slack = SLACK if slack is None else slack
    if vector_slack is not None and vector_slack > slack[VECTOR]:
        slack = dict(slack)
        slack[VECTOR] = vector_slack
    window = WINDOW if window is None else window
    units, tail = _units(block)
    if len(units) < 3:
        return block
    nodes = _graph(units, model, aliased, locs)
    pressure = _Pressure(nodes, dies_here)
    peaks = pressure.peaks(nodes)
    cap = {k: peaks[k] + slack[k] for k in _FILES}

    unscheduled_preds = {n: len(n.preds) for n in nodes}
    ready = [n for n in nodes if not n.preds]
    issue_at = {}
    t, lsu_free = 0, 0
    order = []
    while ready:
        def start(n):
            s = t
            for p, lat in n.preds.items():
                s = max(s, issue_at[p] + lat)
            if model.uses_lsu(n.op):
                s = max(s, lsu_free)
            return s

        full = [k for k in _FILES if pressure.live[k] >= cap[k]]

        def over(n):
            if not full:
                return False
            g = pressure.growth(n.op)
            return any(g[k] > 0 for k in full)

        # Every predecessor of the oldest unscheduled node is older, so it is
        # ready and the candidates are never empty.
        oldest = min(n.idx for n in ready)
        cands = [n for n in ready if n.idx < oldest + window]
        best = min(cands, key=lambda n: (over(n), start(n), -n.height, n.idx))
        s = start(best)
        issue_at[best] = s
        t = s + model.occupancy(best.op)
        if model.uses_lsu(best.op):
            lsu_free = s + model.lsu_busy(best.op)
        order.append(best)
        ready.remove(best)
        pressure.step(best.op)
        for s_ in best.succs:
            unscheduled_preds[s_] -= 1
            if unscheduled_preds[s_] == 0:
                ready.append(s_)
    if len(order) != len(nodes):
        raise AssertionError('schedule: a dependence cycle in a basic block')
    # The guard steers; it cannot always hold the cap (when every ready
    # operation adds a live value, one of them goes). A block whose peak
    # went over keeps program order.
    after = pressure.peaks(order)
    if any(after[k] > cap[k] for k in _FILES):
        return block
    out = []
    for n in order:
        out.extend(n.ops)
    return out + tail


def estimate(block, model, locs=None):
    """Issue cycles of a block in the given order under the model -- what the
    scheduler minimises, for reports and tests."""
    units, _ = _units(block)
    nodes = _graph(units, model, set(), locs)
    issue_at, t, lsu_free = {}, 0, 0
    for n in nodes:
        s = t
        for p, lat in n.preds.items():
            s = max(s, issue_at[p] + lat)
        if model.uses_lsu(n.op):
            s = max(s, lsu_free)
        issue_at[n] = s
        t = s + model.occupancy(n.op)
        if model.uses_lsu(n.op):
            lsu_free = s + model.lsu_busy(n.op)
    return t


def last_uses(ops):
    """Value id -> position of its last use, as the allocator computes it
    (codegen.CodeGen._compute_last_uses): operands and the mask, with a
    value defined before a loop and used in it kept to the loop's branch.
    A value that is never used dies where it is defined."""
    defined_at, last = {}, {}
    for i, op in enumerate(ops):
        for v in op.results:
            defined_at.setdefault(id(v), i)
            last.setdefault(id(v), i)
    for i, op in enumerate(ops):
        for v in list(op.operands) + [op.attrs.get('mask')]:
            if v is not None and getattr(v, 'kind', None):
                last[id(v)] = max(last.get(id(v), -1), i)
    labels = {op.attrs['name']: i for i, op in enumerate(ops) if op.kind == 'label'}
    loops = [(labels[op.attrs['target']], i) for i, op in enumerate(ops)
             if op.kind == 'branch_nz' and op.attrs.get('target') in labels]
    for start, end in sorted(loops, key=lambda p: p[1] - p[0]):
        for key, at in list(last.items()):
            if defined_at.get(key, -1) < start and start <= at <= end:
                last[key] = end
    return last


def drop_unread_argument_loads(ops):
    """Remove loads from the argument block whose value nothing reads.

    The importer loads every declared argument at entry, used or not (an
    elementwise kernel never reads `xnumel` once its mask is folded). Each
    is a memory instruction, and the load/store unit takes one at a time --
    about nine cycles on the board -- in every program of the grid. A load
    from the argument block cannot fault (the runtime wrote that block for
    this launch), so one nobody reads has no effect to keep.
    """
    arg_base = {id(r) for op in ops if op.kind == 'special' and op.attrs.get('name') == 'arg_base'
                for r in op.results}
    read = {id(v) for op in ops for v in _values_in(op)}
    keep = [op for op in ops
            if not (op.kind == 'sload' and op.operands and id(op.operands[0]) in arg_base
                    and not any(id(r) in read for r in op.results))]
    return keep, len(ops) - len(keep)


ACC_GAIN = float(_os.environ.get('TNCA_SCHED_ACC_GAIN', 0.9))        # accumulator-row freedom must cut the block's estimate to this fraction
ADAPT_MARGIN = int(_os.environ.get('TNCA_SCHED_ADAPT_MARGIN', 6))     # vector registers kept back from the budget
ADAPT_MAX = int(_os.environ.get('TNCA_SCHED_ADAPT_MAX', 8))           # the most vector slack a block gets over program order's peak


def _window_peak(spans, lengths, lo, hi):
    """Most window registers live at once inside operations [lo, hi] (spans: window id -> (first, last) use)."""
    events = []
    for key, (a, b) in spans.items():
        if b < lo or a > hi:
            continue
        events.append((max(a, lo), 0, lengths[key]))
        events.append((min(b, hi), 1, -lengths[key]))
    now = best = 0
    for _t, _o, d in sorted(events):
        now += d
        best = max(best, now)
    return best


def _adaptive_budget(kernel, target, ops, last):
    """A function (lo, hi, peak_vectors) -> vector slack for a block, from the register file's size: what the file holds
    minus the window registers live in the block, the vector values live across it and program order's own peak, less
    a margin. None when the kernel's windows cannot be analysed (more than one role, an unusual layout): the default."""
    try:
        from . import resource_lifetime as rl
        spans = {}
        lengths = {}
        if kernel.windows:
            uses = rl._uses(kernel, 'window')
            if uses is None:
                return None
            spans = rl._intervals(kernel, uses)
            lengths = {id(w): w.length for w in kernel.windows}
        vregs = int(target.vregs_per_rctx)
    except Exception:
        return None
    defined_at, kinds = {}, {}
    for i, op in enumerate(ops):
        for r in op.results:
            defined_at.setdefault(id(r), i)
            kinds[id(r)] = getattr(r, 'kind', None)
    vec = [(vid, defined_at[vid], at) for vid, at in last.items() if kinds.get(vid) == VECTOR and vid in defined_at]

    def budget(lo, hi, peak):
        through = sum(1 for _v, d, at in vec if d < lo and at > hi)
        free = vregs - _window_peak(spans, lengths, lo, hi) - through - peak
        return max(0, min(free - ADAPT_MARGIN, ADAPT_MAX))
    return budget


def schedule_kernel(kernel, target, *, model=None, slack=None, window=None, disambiguate=None, adaptive=None):
    """Reorder every basic block of every role. Returns a report:
    {'model', 'blocks', 'moved', 'estimate_before', 'estimate_after',
    'dropped_argument_loads'}."""
    model = model or Model.for_target(target)
    if disambiguate is None:
        import os
        disambiguate = os.environ.get('TNCA_SCHED_ALIAS', '1') != '0'
    report = dict(model=model.name, blocks=0, moved=0, estimate_before=0, estimate_after=0,
                  dropped_argument_loads=0)
    for role in kernel.roles:
        role.region.ops, dropped = drop_unread_argument_loads(role.region.ops)
        report['dropped_argument_loads'] += dropped
        ops = role.region.ops
        aliased = set()
        for op in ops:
            if op.kind in ALIASES:
                aliased.update(id(r) for r in op.results)
        locs = memory_locations(ops, acc=False) if disambiguate else None
        # R42 fp8: a block that reads or writes accumulator rows is scheduled twice, once with the accumulator accesses
        # ordered as before and once with a row an independent location; the second is kept only where the model says it
        # is at least ACC_GAIN better. (On the FP8 matmul's dequantise-and-accumulate block it halves the block; on a
        # GEMM epilogue of a few rows the gain is a few percent and the transfer-level model has measured worse.)
        locs_acc = memory_locations(ops, acc=True) if disambiguate and _os.environ.get('TNCA_SCHED_ACC_LOCS', '1') != '0' else None
        blocks = _blocks(ops)
        last = last_uses(ops)
        budget = _adaptive_budget(kernel, target, ops, last) if adaptive and slack is None else None
        new = []
        pos = 0
        for bi, blk in enumerate(blocks):
            lo, hi = pos, pos + len(blk) - 1
            pos += len(blk)
            dies_here = {vid for vid, at in last.items() if lo <= at <= hi}
            before = estimate(blk, model, locs)
            extra = None
            if budget is not None and len(blk) >= 24:
                nodes = _graph(_units(blk)[0], model, aliased, locs)
                peak = _Pressure(nodes, dies_here).peaks(nodes)[VECTOR]
                extra = budget(lo, hi, peak)
                if _os.environ.get('TNCA_SCHED_DEBUG'):
                    print(f'sched block {bi} ops {lo}-{hi} peak {peak} extra {extra}', file=__import__('sys').stderr)
            out = schedule_block(blk, model, dies_here, aliased, slack, window, locs, vector_slack=extra)
            after = estimate(out, model, locs)
            if locs_acc is not None and any(o.kind in ('acc_read', 'acc_write') for o in blk):
                out2 = schedule_block(blk, model, dies_here, aliased, slack, window, locs_acc, vector_slack=extra)
                after2 = estimate(out2, model, locs_acc)
                if after2 <= ACC_GAIN * after:
                    out, after = out2, after2
            if after > before:
                out = blk                      # never worse than program order
                after = before
            report['blocks'] += 1
            report['moved'] += sum(1 for a, b in zip(blk, out) if a is not b)
            report['estimate_before'] += before
            report['estimate_after'] += after
            new.extend(out)
        role.region.ops = new
    return report
