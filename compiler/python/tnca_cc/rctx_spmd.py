"""R39-05 Mode B: every Role Context of the core runs programs of one grid row.

A launch starts each context in its role mask at the same PC with the same
pid (rtl/core/tnca_core.v), and each reads ROLE_ID. The kernel body becomes
a loop over its programs on the x axis,

    x = ROLE_ID
    do { body with program_id(0) = x;  x += R } while (x < num_programs(0))

with R the contexts the target has, so context r runs programs r, r + R,
r + 2R, ... and one launch runs a whole row of the grid. The runtime
launches each (y, z) once, starting min(R, gx) contexts (manifest
execution.program_to_role). The contexts interleave instruction by
instruction, each with its own registers, so one issues while another waits.

What the loop does not depend on is computed once before it: the scalar
argument loads, constants and the other axes' ids, from the kernel's entry
block. Vector values stay where they are -- hoisting one keeps a register
live across the whole loop, and the allocator has no spill.

Accumulators, barriers, descriptors and windows are per core and named by
immediates every context would use alike, and the scratch the kernel builds
its TensorMaps in is one buffer per launch. On a target with `rctx_slice`
(RSLICE) a launch gives each context its own slice of each file -- the
hardware ORs the context number into the top bits of every index -- so a
kernel whose counts fit a slice is eligible, and its scratch is offset by
ROLE_ID * scratch_bytes into a buffer the runtime makes that many times
larger. Without the capability only a kernel that uses none of them is.
"""
from .ir import Op, Value, SCALAR, VECTOR

# Operations on per-core resources two concurrent programs would share.
SHARED = frozenset({
    'acc_zero', 'acc_write', 'acc_read', 'mma_async',
    'window_def', 'window_reg', 'window_put', 'dma_load', 'dma_store',
    'barrier_init', 'barrier_arm', 'barrier_wait', 'barrier_token',
    'barrier_token_dyn', 'barrier_arrive', 'desc_snapshot',
})

_BODY, _LATCH = '__rctx_program', '__rctx_next'
_CONTROL = frozenset({'label', 'branch_nz', 'exit'})
_PURE_SCALAR = frozenset({'sbin', 'sbini', 'scmp'})
# Operations that write an operand in place (tnca_cc.schedule.MUTATES).
_MUTATES = {'vinsert': (0,), 'assign': (0,)}


def slices(target, contexts):
    """{kind: how many a context may use} when the files are cut into
    `contexts` slices (RSLICE), or None without it. Descriptors and windows
    share the slicing of the smaller file."""
    caps = target.capabilities if isinstance(target.capabilities, dict) \
        else dict(target.capabilities)
    if not caps.get('rctx_slice'):
        return None
    res = min(target.num_descriptors, target.num_windows)
    return {'accumulators': target.num_accumulators // contexts,
            'barriers': target.num_barriers // contexts,
            'descriptors': res // contexts, 'windows': res // contexts}


def ineligible(kernel, scratch_bytes=0, slice_sizes=None):
    """Why this kernel cannot run its programs on every context, or None.
    `slice_sizes` is slices(target, contexts)."""
    if len(kernel.roles) != 1:
        return 'the kernel has more than one role'
    used = {'accumulators': len(kernel.accumulators), 'barriers': len(kernel.barriers),
            'descriptors': len(kernel.descriptors), 'windows': len(kernel.windows)}
    if slice_sizes is None:
        if scratch_bytes:
            return 'the kernel uses scratch memory (one buffer per launch)'
        if any(used.values()):
            return 'the kernel holds per-core resources and the target cannot slice them'
    else:
        for kind, n in used.items():
            if n > slice_sizes[kind]:
                return f'the kernel uses {n} {kind}, more than a slice of {slice_sizes[kind]}'
    ops = kernel.roles[0].region.ops
    for op in ops:
        if slice_sizes is None and op.kind in SHARED:
            return f'the kernel uses {op.kind}'
        if op.kind in ('barrier_token', 'barrier_token_dyn'):
            # A token that names an epoch counted from the kernel's start
            # (the pipelined lowering's) is wrong for the second program on
            # a context: the barrier's epochs carry on from the first.
            return 'the kernel names barrier epochs counted from its start'
        if op.kind == 'label' and op.attrs.get('name') in (_BODY, _LATCH):
            return f'the kernel already has a label {op.attrs["name"]}'
    if not any(op.kind == 'program_id' and op.attrs.get('dim', 0) == 0 for op in ops):
        return 'the kernel never reads program_id(0)'
    return None


# R42 fp8: pure vector operations (no memory, no ownership, no fault) that may also be computed once when `hoist_vectors`
# asks for it: the lane-index vectors, the constant splats and the reciprocals of constants every program rebuilt.
_PURE_VECTOR = frozenset({'arange', 'splat', 'vmovi', 'vbin', 'vun', 'vfma', 'vfms', 'vcvt', 'vselect', 'reduce', 'vextract'})
# At most this many hoisted vector values may stay live across the loop (the allocator has no spill, a context has 64).
VECTOR_HOIST_CAP = int(__import__('os').environ.get('TNCA_RCTX_VHOIST_CAP', '24'))


def _hoistable(op, invariant, arg_base, mutated, vectors=False):
    """Whether `op`, in the entry block, gives the same result for every
    program of a launch and may be computed once before the loop.

    Not a value something writes in place (`assign`, `vinsert`): a loop
    counter's `const 0` computed once would start the second program's
    loop where the first one's ended."""
    if any(id(v) not in invariant for v in op.operands) or op.attrs.get('mask') is not None:
        return False
    if vectors and op.kind in _PURE_VECTOR:
        return not any(id(r) in mutated or r.kind not in (SCALAR, VECTOR) for r in op.results)
    if any(r.kind != SCALAR or id(r) in mutated for r in op.results):
        return False
    k = op.kind
    if k == 'const' or k == 'num_programs':
        return True
    if k == 'special':
        return op.attrs.get('name') != 'role_id'
    if k == 'program_id':
        return op.attrs.get('dim', 0) != 0
    if k in _PURE_SCALAR:
        return True
    # An argument: read from the launch's argument block, which nothing
    # writes while the kernel runs.
    return k == 'sload' and id(op.operands[0]) in arg_base


def apply(kernel, contexts, scratch_slot=None, scratch_bytes=0, hoist=True,
          pair=False, physical_chunk=False, hoist_vectors=None):
    """Wrap the role's body in the loop over its programs. Returns the number
    of operations computed once before the loop.

    `pair` (R39-12, RPAIR): the launch pairs contexts 2k and 2k+1, which run
    the same programs as two roles of one -- so the program index, and the
    scratch, are the pair's: ROLE_ID >> 1. `contexts` is then the number of
    pairs.

    `scratch_slot` is the byte offset in the argument block of the scratch
    base (the slot after the declared arguments). Every load of it -- the
    importer loads it again after a loop, where an earlier load does not
    dominate -- is offset here by ROLE_ID * scratch_bytes, so each context
    builds its TensorMaps and repacks its tiles in a buffer of its own.

    `physical_chunk=True` uses the dispatcher's global pid.x as the first
    lane, runs at most one program per context/pair, preserves global
    num_programs, and exits inactive tail lanes before invariant stores.
    The runtime must negotiate physical-x-chunk-v1 and the dispatcher must
    advance its global x coordinate by `contexts`, without crossing rows.

    `hoist=False` computes nothing once: every value the loop would have
    carried across programs is recomputed in each, which is what a kernel
    whose scalars do not fit otherwise needs (the allocator has no spill)."""
    if physical_chunk and contexts not in (1, 2, 4):
        raise ValueError('physical chunks require 1, 2 or 4 program contexts')
    region = kernel.roles[0].region
    ops = region.ops
    entry = next((i for i, op in enumerate(ops) if op.kind in _CONTROL), len(ops)) \
        if hoist else 0
    if hoist_vectors is None:
        hoist_vectors = __import__('os').environ.get('TNCA_RCTX_VHOIST', '1') != '0'
    mutated = {id(op.operands[i]) for op in ops
               for i in _MUTATES.get(op.kind, ()) if i < len(op.operands)}
    # A TensorMap the entry block builds from invariant values -- Inductor's
    # are built from the arguments, and the tile's place is given at each
    # load -- is built once per context too: its stores into the context's
    # scratch, and the snapshot once every store to that map has moved. Only
    # snapshots read a map, so moving its stores reorders nothing observable.
    maps = {id(op.operands[0]) for op in ops if op.kind == 'desc_snapshot'}

    def split(vectors):
        invariant, arg_base = set(), set()
        left = {}                  # map address -> its stores still in the body
        before, body = [], []
        for i, op in enumerate(ops):
            if i < entry and _hoistable(op, invariant, arg_base, mutated, vectors):
                before.append(op)
                invariant.update(id(r) for r in op.results)
                if op.kind == 'special' and op.attrs.get('name') == 'arg_base':
                    arg_base.add(id(op.results[0]))
            elif (i < entry and op.kind == 'sstore' and id(op.operands[0]) in maps
                  and all(id(v) in invariant for v in op.operands)):
                before.append(op)
            elif (i < entry and op.kind == 'desc_snapshot' and id(op.operands[0]) in invariant
                  and not left.get(id(op.operands[0]))):
                before.append(op)
            else:
                if op.kind == 'sstore' and id(op.operands[0]) in maps:
                    left[id(op.operands[0])] = left.get(id(op.operands[0]), 0) + 1
                body.append(op)
        return before, body

    vectors = bool(hoist and hoist_vectors)
    before, body = split(vectors)
    if vectors:
        # R42 fp8: each hoisted vector value the body still reads holds a register across the whole loop and the
        # allocator has no spill, so past the cap nothing vector is hoisted (the scalar hoisting is unchanged), and
        # with none hoisted the result is exactly what this function always produced.
        hoisted_vectors = {id(r) for op in before for r in op.results if r.kind == VECTOR}
        held = {id(v) for op in body for v in list(op.operands) + [op.attrs.get('mask')]
                if v is not None and id(v) in hoisted_vectors}
        if not hoisted_vectors or len(held) > VECTOR_HOIST_CAP:
            before, body = split(False)

    # The loop variable is the first program_id(0)'s own value, so the body
    # reads it where it read the program id; any other read is a copy.
    pids = [op for op in body if op.kind == 'program_id' and op.attrs.get('dim', 0) == 0]
    x = pids[0].results[0]
    npid = Value(name='rctx_programs', kind=SCALAR, dtype='i32')
    one = Value(name='rctx_one', kind=SCALAR, dtype='i64')
    out = []
    for op in body:
        if op is pids[0]:
            continue
        if op.kind == 'program_id' and op.attrs.get('dim', 0) == 0:
            out.append(Op('sbini', op.results, [x], {'op': 'add', 'imm': 0,
                                                    'comment': 'this program'}))
        elif op.kind == 'exit':
            out.append(Op('branch_nz', [], [one], {'target': _LATCH}))
        else:
            out.append(op)
    # The exits at the end fall through to the latch (the importer ends a
    # function with two: tt.return's and its own).
    while True:
        last = next((i for i in range(len(out) - 1, -1, -1) if out[i].kind != 'comment'), None)
        if last is None or out[last].kind != 'branch_nz' or out[last].attrs.get('target') != _LATCH:
            break
        del out[last]
    if pair:
        rid = Value(name='rctx_context', kind=SCALAR, dtype='i64')
        head = [Op('special', [rid], [], {'name': 'role_id'}),
                Op('sbini', [x], [rid], {'op': 'lshr', 'imm': 1,
                                         'comment': 'the pair runs the program'})]
    else:
        head = [Op('special', [x], [], {'name': 'role_id'})]
    head.append(Op('num_programs', [npid], [], {'dim': 0}))
    if any(op.kind == 'branch_nz' and op.attrs.get('target') == _LATCH for op in out):
        head.append(Op('const', [one], [], {'value': 1}))
    head.append(Op('label', [], [], {'name': _BODY}))
    nxt = Value(name='rctx_next', kind=SCALAR, dtype=x.dtype)
    more = Value(name='rctx_more', kind=SCALAR, dtype='i32')
    # The compare reads the incremented value, not the copy, so it does not
    # wait for the `assign`.
    tail = [Op('label', [], [], {'name': _LATCH}),
            Op('sbini', [nxt], [x], {'op': 'add', 'imm': contexts,
                                     'comment': f'the next program of this context: + {contexts}'}),
            Op('scmp', [more], [nxt, npid], {'cc': 'lt'}),
            Op('assign', [], [x, nxt]),
            Op('branch_nz', [], [more], {'target': _BODY}),
            Op('exit', [], [])]
    if physical_chunk:
        # Preserve num_programs as the global logical dimension. The physical
        # dispatcher owns row traversal; each context executes only its lane.
        start = Value(name='rctx_chunk_start', kind=SCALAR, dtype=x.dtype)
        lane = Value(name='rctx_chunk_lane', kind=SCALAR, dtype=x.dtype)
        outside = Value(name='rctx_chunk_outside', kind=SCALAR, dtype='i32')
        head = [Op('special', [lane], [], {'name': 'role_id'})]
        if pair:
            raw = lane
            lane = Value(name='rctx_chunk_pair', kind=SCALAR, dtype=x.dtype)
            head.append(Op('sbini', [lane], [raw], {'op': 'lshr', 'imm': 1}))
        head += [Op('program_id', [start], [], {'dim': 0}),
                 Op('sbin', [x], [start, lane], {'op': 'add'}),
                 Op('num_programs', [npid], [], {'dim': 0}),
                 Op('scmp', [outside], [x, npid], {'cc': 'ge'}),
                 Op('branch_nz', [], [outside], {'target': _LATCH})]
        if any(op.kind == 'branch_nz' and op.attrs.get('target') == _LATCH for op in out):
            head.append(Op('const', [one], [], {'value': 1}))
        head.append(Op('label', [], [], {'name': _BODY}))
        tail = [Op('label', [], [], {'name': _LATCH}), Op('exit', [], [])]
    if scratch_slot is not None and scratch_bytes:
        bases = {id(op.results[0]) for op in before + out
                 if op.kind == 'special' and op.attrs.get('name') == 'arg_base'}
        before = _own_scratch(before, bases, scratch_slot, scratch_bytes, 'pre', pair)
        out = _own_scratch(out, bases, scratch_slot, scratch_bytes, 'body', pair)
    # Hoisting the invariant map words can leave only the dynamic base store
    # beside td.load. The LSU and descriptor engine are independent requesters:
    # without publication the snapshot can read the old base (including zero)
    # before that last store commits. Preserve ordering in both loop regions.
    written_maps = {id(op.operands[0]) for op in ops
                    if op.kind == 'sstore' and id(op.operands[0]) in maps}
    def publish_maps(block):
        published = []
        for op in block:
            if op.kind == 'desc_snapshot' and id(op.operands[0]) in written_maps:
                published.append(Op('fence', [], [], {'order':'release','scope':'device'}))
            published.append(op)
        return published
    before, out = publish_maps(before), publish_maps(out)
    # Inactive tail lanes must exit before descriptor/scratch side effects.
    region.ops = head + before + out + tail if physical_chunk else before + head + out + tail
    return len(before)


def _own_scratch(ops, bases, slot, nbytes, tag, pair=False):
    """After each load of the scratch base in `ops` (an sload at `slot` from
    one of the `bases`, the arg_base values), the base plus ROLE_ID * nbytes
    under the loaded value's name, so every use is the context's -- the
    pair's, ROLE_ID >> 1, under `pair`."""
    out = []
    for i, op in enumerate(ops):
        out.append(op)
        if not (op.kind == 'sload' and op.attrs.get('offset') == slot
                and op.operands and id(op.operands[0]) in bases):
            continue
        base = op.results[0]
        raw = Value(name=f'{base.name}_launch', kind=SCALAR, dtype=base.dtype)
        op.results = [raw]
        rid = Value(name=f'rctx_{tag}{i}_role', kind=SCALAR, dtype='i64')
        size = Value(name=f'rctx_{tag}{i}_bytes', kind=SCALAR, dtype='i64')
        off = Value(name=f'rctx_{tag}{i}_off', kind=SCALAR, dtype='i64')
        out.append(Op('special', [rid], [], {'name': 'role_id'}))
        if pair:
            ctx = rid
            rid = Value(name=f'rctx_{tag}{i}_pair', kind=SCALAR, dtype='i64')
            out.append(Op('sbini', [rid], [ctx], {'op': 'lshr', 'imm': 1}))
        out += [Op('const', [size], [], {'value': nbytes}),
                Op('sbin', [off], [rid, size], {'op': 'mul'}),
                Op('sbin', [base], [raw, off],
                   {'op': 'add', 'comment': "this context's own scratch"})]
    return out


def publish_scratch_maps(kernel):
    """A fence before every snapshot of a TensorMap the kernel wrote since the
    last fence, in every role -- with or without the program loop above.

    The LSU writes a map and the transfer engine snapshots it; they are
    independent requesters, so without the fence the snapshot can read words
    the stores have not written yet. `apply` already publishes the maps it
    moves; a kernel it does not wrap (not eligible, or not asked) had no fence
    at all, which only a slow word-by-word snapshot hid (R41 G4: the line-wide
    snapshot read a stale rank/dtype word). Returns the fences added."""
    added = 0
    for role in kernel.roles:
        maps = {id(op.operands[0]) for op in role.region.ops if op.kind == 'desc_snapshot'}
        written, out = set(), []
        for op in role.region.ops:
            if op.kind == 'fence':
                written.clear()
            elif op.kind == 'sstore' and op.operands and id(op.operands[0]) in maps:
                written.add(id(op.operands[0]))
            elif op.kind == 'desc_snapshot' and id(op.operands[0]) in written:
                out.append(Op('fence', [], [], {'order': 'release', 'scope': 'device'}))
                written.clear()
                added += 1
            out.append(op)
        role.region.ops = out
    return added
