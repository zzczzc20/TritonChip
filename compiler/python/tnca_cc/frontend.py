"""
Triton frontend: TTIR -> the TNCA IR.

compiler_overview.md sec 3.1 puts the Triton frontend in the first category --
直接复用，尽量不修改 -- so nothing here reimplements Python tracing, tensor
semantics or TTIR construction. Triton builds the module; this walks it.

The walk uses Triton's own traversal API rather than parsing the printed IR,
so operand identity comes from the compiler rather than from matching SSA
names in text.

Two rules govern what is *not* here:

  sec 11.1  资源不够可以先明确报错，不能为了快速"支持"而偷偷破坏异步生命周期.
            An operation with no lowering raises, naming the operation, rather
            than being skipped.

  sec 12    the lowering boundaries: a tensor wider than one register, a
            64-bit tensor pointer, gather offsets past signed 32-bit, an
            absent SFU, absent atomics. Each is a diagnostic, never a quiet
            substitution.
"""
import contextlib
import math
import os
import re
import struct

from . import mathlib
from .diagnostics import Diagnostic
from .ir import Builder, VECTOR, SCALAR, PRED, make_kernel
from .tiles import (Affine2D, Tile, TileError, TENSORMAP_BYTES,
                    check_geometry, tensormap_words)
from .separable import Sep2D, Emitter as _SepEmitter

# TTIR arithmetic -> our binary op names.
_INT_BIN = {'arith.addi': 'add', 'arith.subi': 'sub', 'arith.muli': 'mul',
            'arith.andi': 'and', 'arith.ori': 'or', 'arith.xori': 'xor',
            'arith.shli': 'shl', 'arith.maxsi': 'max', 'arith.minsi': 'min'}
_FP_BIN = {'arith.addf': 'add', 'arith.subf': 'sub', 'arith.mulf': 'mul',
           'arith.maximumf': 'max', 'arith.minimumf': 'min'}

# Predicates as MLIR spells them in arith.cmpi/cmpf attributes.
_CMP_I = {0: 'eq', 1: 'ne', 2: 'lt', 3: 'le', 4: 'gt', 5: 'ge',
          6: 'ltu', 7: 'leu', 8: 'gtu', 9: 'geu'}
# 'uo', not 'u': the assembler's condition codes (ISA sec 8.3). The old
# spelling was never reached until `arith.cmpf uno` (an isnan) arrived from
# Inductor, and then failed at assembly rather than at import.
_CMP_F = {1: 'eq', 2: 'gt', 3: 'ge', 4: 'lt', 5: 'le', 6: 'ne',
          7: 'o', 8: 'uo', 13: 'ne'}

_TENSOR_RE = re.compile(r'tensor<((?:\d+x)+)(.+)>')
_PTR_RE = re.compile(r'!tt\.ptr<(.+?)>')

_FP8_FORMATS = {'f8E4M3FN': 'e4m3', 'f8E5M2': 'e5m2'}

_DTYPE_BYTES = {'f32': 4, 'i32': 4, 'f16': 2, 'bf16': 2, 'i16': 2,
                'i8': 1, 'i64': 8, 'f64': 8,
                'f8E4M3FN': 1, 'f8E5M2': 1}
_SIZE_SUFFIX = {1: 'b', 2: 'h', 4: 'w', 8: 'd'}

# Integer element types narrower than a lane. ISA sec 9.1 mod[3] decides
# whether such a load sign-extends, and the assembler spells the
# extending form `.sb` / `.sh`.
_NARROW_SIGNED = {'i8', 'i16'}


def _load_suffix(size, elem):
    """The access-size suffix for a LOAD of `elem`.

    A store has nothing to extend, so it keeps the plain form; a load of
    a narrow signed integer does not. Loading INT8 as `.b` zero-extends,
    which turned every negative weight in a dequantisation into itself
    plus 256 -- a wrong answer with no symptom, since the arithmetic
    that followed was perfectly happy with it.
    """
    if elem in _NARROW_SIGNED and size in ('b', 'h'):
        return 's' + size
    return size


def _parse_type(text):
    r"""(shape, element type) for a TTIR type string.

    A 1-D tensor reports its length as an int, which is what every
    caller here wants and what the whole importer was written against.
    A tensor of rank 2 or more reports its dimensions as a tuple, so
    that `_check_block` can refuse it by name.

    The distinction is not cosmetic. The pattern used to be
    `tensor<(\d+)x(.+)>`, and `tensor<16x16xf16>` matched it -- as a
    16-element tensor of element type "16xf16". Nothing downstream
    looked at the element type closely enough to notice, so a 2-D block
    was silently compiled as the first row of itself.
    """
    text = re.sub(r'\bsi(8|16|32|64)\b', r'i\1', text)
    text = re.sub(r'\bui(8|16|32|64)\b', r'u\1', text)
    m = _TENSOR_RE.fullmatch(text.strip())
    if m:
        dims = tuple(int(d) for d in m.group(1).rstrip('x').split('x'))
        elem = m.group(2).strip()
        if re.fullmatch(r'si[0-9]+', elem):
            elem = elem[1:]
        return (dims[0] if len(dims) == 1 else dims), elem
    return None, text.strip()


def _pointee(text):
    text = re.sub(r'\bsi(8|16|32|64)\b', r'i\1', text)
    m = _PTR_RE.fullmatch(text.strip())
    return m.group(1).strip() if m else None


class _Descriptor:
    """A TensorMap this compiler built, and what it says.

    The slot alone is not enough: an accumulator drains to memory
    through the vector unit rather than through a transfer, and doing
    that needs the base and the row stride that went INTO the map, not
    a handle to the snapshot of it.
    """

    __slots__ = ('value', 'base', 'byte_strides', 'block', 'elem', 'address', 'extents',
                 'pad', 'host')

    def __init__(self, value, *, base, byte_strides, block, elem, address=None, extents=None,
                 pad=0, host=False):
        self.value = value
        self.base = base
        self.byte_strides = list(byte_strides)
        self.block = list(block)
        self.elem = elem
        self.address = address
        self.extents = extents
        # ISA sec 9D.3 padding mode, when this kernel built the map; a host
        # descriptor's is read from its TensorMap where it matters.
        self.pad = pad
        # A TensorMap the host built (a `TensorDescriptor` argument): its
        # geometry is known only at run time, and it need not satisfy the
        # transfer engine's alignment, so it is read through the LSU.
        self.host = host


class Unsupported(Diagnostic):
    """A TTIR construct with no TNCA lowering yet."""


class _LaneTerm:
    """The per-lane part of a loop-carried 1-D pointer, as a chain link.

    A carried pointer is a scalar address in a register (`ptr_carry`).
    What every lane adds to it -- the lane index of `p + arange`, or the
    general offsets of `p + idx` -- does not fit in that register, and it
    is loop-invariant unless the loop adds per-lane offsets. It stands in
    the carried pointer's `_ptr_chain` as this value, which `_address`
    reads like any other offset: an 'arange' entry for a contiguous
    pointer, a held index vector for an indexed one.
    """

    _seq = 0

    def __init__(self, width):
        _LaneTerm._seq += 1
        self._id = ('ptr-lane', _LaneTerm._seq)
        self._type = f'tensor<{width}xi32>'

    def id(self):
        return self._id

    def get_type(self):
        return self._type


# Integer operations a lane-uniform value keeps through (_uniform_scalar).
_UNIFORM_SBIN = frozenset({'add', 'sub', 'mul', 'and', 'or', 'xor'})


class _DeferredLoad:
    """A chunk of a K-wide tl.dot operand whose transfer is held back (see
    TTIRImporter._defer_matrix_load)."""
    __slots__ = ('name', 'elem', 'aff', 'shape', 'xpose', 'row', 'col')

    def __init__(self, name, elem, aff, shape, xpose, row, col):
        self.name, self.elem, self.aff, self.shape = name, elem, aff, shape
        self.xpose, self.row, self.col = xpose, row, col


class TTIRImporter:
    """Walk a TTIR module and build the TNCA IR for it."""

    def __init__(self, target, name='kernel', scratch_addr=None,
                 scratch_stride=None, index_opt=False, sparse_maps=False):
        self.target = target
        # R39: the launch path hands scratch over zero-filled (tnca.runtime),
        # so a TensorMap's zero words need no store -- 7 of 32 for rank 2.
        self.sparse_maps = sparse_maps
        # R39-02: track lane-uniform 1-D integer values through arithmetic
        # (_uniform_scalar), so `64 * xindex + r0_index` stays a contiguous
        # access. A compile option; off, the importer is what it was.
        self.index_opt = index_opt
        # With literal arguments, programs that run AT THE SAME TIME -- one
        # per tile on the 2x2 system -- must not share one scratch area:
        # each would rebuild its TensorMaps and repacks on top of the
        # others'. `scratch_stride` gives program x its own,
        # scratch_addr + pid.x * scratch_stride.
        self.scratch_stride = scratch_stride
        # Where a kernel compiled for LITERAL arguments puts its
        # TensorMaps and its repacks. In dynamic mode the address
        # arrives in an argument slot; in static mode there are no
        # argument slots, so the caller that placed the buffers places
        # this too.
        self.scratch_addr = scratch_addr
        self.kernel = make_kernel(name)
        self.b = Builder(self.kernel, self.kernel.role(0).region)
        self.name = name
        self._packed = set()
        self._wide = {}
        self._v = {}            # TTIR value id -> our Value
        self._const = {}        # TTIR value id -> python constant
        self._ptr_base = {}     # TTIR value id -> (arg name, element type)
        # TTIR pointer id -> the offsets added to it, oldest first. The
        # offset table alone cannot say which pointer an offset belonged
        # to, and reading only the last link is what made `p + row*N +
        # offs` load from `p + offs`.
        self._ptr_chain = {}
        self._scalar_ptrs = {}  # scalar `p + k`: TTIR id -> (p, k), see _op_tt_addptr
        # The scalar that a lane-uniform 1-D value (every lane equal) is,
        # for one computed from others rather than splatted from a scalar
        # the TTIR names: TTIR id -> scalar Value (_uniform_scalar).
        self._uscalar = {}
        self._uniform_vectors = set()  # lane-uniform data proofs
        self._fused_add = {}    # addf result id -> the tile _fuse_dot_add made
        self._aff_cache = {}    # parts of affine rows, see _affine_row_opt
        # Facts about scalar values (index_opt): TTIR id -> known non-negative,
        # TTIR id -> a constant it is known to be a multiple of, and the
        # comparisons `x >= 0` a later `assume` turns into the first.
        self._nonneg = set()
        self._multiple = {}
        self._ge0 = {}
        # `(u + arange) % N` with a run-time N (tt.divisibility): the scalar remainders of the register chunks
        # of one (u, N) -- (u id, N id) -> {chunk start: scalar} -- and what the lowering proved of the
        # vector it made (id(vector value) -> (group, lane, scalar start row)); see _contiguous_rem_dynamic.
        self._rem_cache = {}
        self._contig_info = {}
        self._contig_rows = {}
        self._x8_possible = False
        self._offsets = {}  # TTIR value id -> our offset Value (elements)
        self._bodies = {}   # region id -> the operations inside that region
        self._args = {}         # arg index -> (name, our Value)
        self._pending_const = {}  # TTIR value id -> constant not yet emitted
        self._scalar_cache = {}   # constant -> our Value, so BLOCK is emitted once
        self._byte_offsets = {}   # (offset value, shift) -> byte offset Value
        self._fconst_cache = {}   # (f32 bit pattern, type) -> our Value
        self._affine = {}   # TTIR value id -> Affine2D, for a 2-D index
        # The extended lowering (aot: a kernel the default lowering cannot
        # compile is lowered again with this set). Separable indices
        # (tnca_cc.separable) live here; the default path never makes one.
        self.large_tiles = False
        self.tiled_pointwise = 0  # option tiled_pointwise (pointwise_tiles.py), default off
        self.ieee_div = False   # option `ieee_div`: IEEE-exact arith.divf everywhere
        self._sep = {}      # TTIR value id -> Sep2D
        self._ptr2d = {}    # TTIR value id -> (arg name, elem, Affine2D)
        self._tiles = {}    # TTIR value id -> Tile
        # Descriptor loads whose only use is tl.trans, lowered at the trans
        # as ONE transposed transfer (ISA sec 9E mod[5]); see _plan_transposes.
        self._xpose_loads = set()
        self._deferred = {}
        self._descs = {}    # TTIR value id -> our descriptor Value
        self._scratch = None      # the descriptor scratch base, read once
        self.scratch_maps = 0     # how many TensorMaps this kernel builds
        self.scratch_used = 0     # bytes of scratch handed out, ever
        self._force_vector = 0    # depth inside a region body
        self._control_seq = 0
        self._atomic_seq = 0      # unique labels for CAS retry loops
        self._lane0_mask = None     # the mask that selects only lane 0
        # [R, 1] -> [R, C] broadcasts: lane 0 copied to every lane, or rows
        # already proven replicated (Tile.replicated) and used as they are.
        self._column_broadcasts = {'lane0': 0, 'replicated': 0}
        self.arg_names = []
        self.arg_abi_types = []   # parallel to arg_names, in dynamic mode
        self.dynamic_args = False  # set by run(); see _load_argument
        self._fn = None           # the tt.func being lowered

    # ---- entry point ------------------------------------------------------
    def run(self, module, func_name, arg_values, *, param_names=None,
            dynamic_args=False, dco=None):
        """Lower ONE function of a TTIR module.

        `arg_values` maps parameter name -> a literal the kernel is compiled
        for (an address for a pointer, an integer for an i32). `param_names`
        is the function's DECLARED parameter order -- from the @triton.jit
        function's `arg_names`, minus the constexprs, which do not become
        MLIR arguments. Without it the binding falls back to the order the
        caller happened to build the dict in, which is the audit's F07: two
        dicts with the same contents and different insertion order compiled
        to two different kernels, silently.

        `dynamic_args` switches parameter binding from "materialise the
        literal" to "load the slot from the argument block". The literals are
        still required and still type-checked, because the compiler needs to
        know the SHAPE of each argument -- but in dynamic mode no literal
        reaches the code, which is what lets one artifact run with different
        addresses and scalars (R2-06 ABI-02).

        `dco`, when given, is {'grid': (x, y, z)}: the grid the kernel will be
        launched on. The kernel then registers its input tensors with the
        Tensor Management Unit -- nAcc, bypass and the tile granule -- before
        its first load (tnca_cc/dco.py, doc/DCO.pdf sec IV). The counts come
        from the literal arguments, so they describe the shape compiled for.
        """
        self.dynamic_args = bool(dynamic_args)
        self.dco_plan = None
        self.dco_note = None
        # MLIR's get_function returns a null handle for a name that is not in
        # the module, and the next call on it segfaults the interpreter with no
        # message at all. A wrong kernel name is an ordinary mistake -- the
        # Triton function is `add_kernel` and someone writes `add` -- and it
        # has to produce a diagnostic, not a crash with nothing to read.
        if not module.has_function(func_name):
            raise Diagnostic(
                f"no function {func_name!r} in the module",
                because='the name must match the @triton.jit function exactly',
                remedy='pass the kernel function name, e.g. "add_kernel"',
                source='compiler_overview.md sec 11.1')
        fn = module.get_function(func_name)
        self._fn = fn
        self._bind_args(fn, func_name, arg_values, param_names, module)
        # Where operations built once for the whole kernel go (index_opt:
        # _hoisted_tile_descriptor): after the arguments are bound, before
        # anything that could be inside a loop.
        self._prologue_pos = len(self.b.region.ops)
        self._hoisted = {}
        # The bases a hoisted map may name: values bound before the prologue.
        # A pointer formed later (a 2-D splat of `p + k`, a loop-carried or
        # selected pointer) is defined after it, so a map built at entry
        # cannot read it; `_origin_const` says which of those are an argument
        # plus a constant and can be rebuilt there.
        self._entry_args = {n for n, _v in self._args.values()}
        self._origin_const = {}
        # Where DCO's registrations go: after the arguments, before anything
        # the kernel loads.
        dco_mark = len(self.b.region.ops)

        # ONLY this function's operations.
        #
        # `module.walk` visits every operation in the module. On a
        # single-function module that is the same set; on a module with a
        # second `tt.func` -- a @triton.jit helper called with noinline=True,
        # say -- it is not, and the extra operations were lowered into this
        # kernel as though they belonged to it. The walk does not report which
        # function it is in, so membership is decided by region identity:
        # climb from the operation's block out to the function's own region.
        ops = []
        module.walk(lambda op: ops.append(op))
        ops = [op for op in ops if self._in_function(op, fn)]
        if not ops:
            raise Diagnostic(
                f"function {func_name!r} has no operations to lower",
                because='an empty body means the walk found nothing inside '
                        'this function, not that the kernel is trivial',
                source='compiler_overview.md sec 11.1')
        self._float_constants(module, ops)
        self._value_users = self._users(ops)
        self._value_def = {op.get_result(i).id(): op for op in ops
                           for i in range(op.get_num_results())}
        self._all_ops = ops
        self._op_pos = {id(o): i for i, o in enumerate(ops)}
        records = [o for o in ops if o.get_name() == 'proton.record']
        self._proton_phases = {}
        if records:
            # UnitAttr queries are absent from the pinned Python bindings.
            # Read only start/end from this function's dialect printer; names
            # and operation identity still come from the actual MLIR objects.
            printed = str(module)
            match = re.search(r'(?m)^  tt.func[^\n]*@' + re.escape(func_name) + r'\(', printed)
            if match is None:
                raise Unsupported('cannot locate Proton function effects')
            body = re.split(r'(?m)^  }', printed[match.start():], maxsplit=1)[0]
            phases = re.findall(r'(?m)^\s*proton\.record\s+(start|end)\s+"', body)
            if len(phases) != len(records):
                raise Unsupported('Proton printed effects do not match function operation identities')
            self._proton_phases = {id(o): p for o, p in zip(records, phases)}
        self._trans_orders = self._read_trans_orders(module, func_name, ops)
        self._plan_transposes(ops)

        ops, self._bodies = self._split_regions(ops)
        # Triton's public Python binding exposes block identity but not
        # successors. Read only successor labels from the printed CFG;
        # values and instructions still come from the MLIR objects.
        self._cfg_edges = []
        cfg_blocks = {}
        if any(op.get_name().startswith('cf.') for op in ops):
            printed = str(module)
            match = re.search(r'(?m)^  tt.func[^\n]*@' + re.escape(func_name) + r'\(', printed)
            if match is None:
                raise Unsupported('cannot locate the function CFG')
            body_text = printed[match.start():]
            body_text = re.split(r'(?m)^  }', body_text, maxsplit=1)[0]
            labels = ['0'] + re.findall(r'(?m)^  \^bb(\d+)', body_text)
            blocks = []
            for op in ops:
                if op.get_name() in ('tt.func', 'builtin.module'):
                    continue
                block = op.get_block()
                if block.id() not in blocks:
                    if block.get_num_arguments() and blocks:
                        raise Unsupported('CFG successor block arguments')
                    blocks.append(block.id())
            if len(blocks) != len(labels):
                raise Unsupported('CFG block labels do not match MLIR traversal')
            cfg_blocks = {bid: 'bb' + label for bid, label in zip(blocks, labels)}
            for line in body_text.splitlines():
                if re.search(r'\bcf\.(?:cond_br|br)\b', line):
                    if re.search(r'\^bb\d+\(', line):
                        raise Unsupported('CFG edge arguments')
                    self._cfg_edges.append(re.findall(r'\^bb(\d+)', line))
        current_block = None
        entry_caches = {n: dict(getattr(self, n)) for n in
                        ('_scalar_cache', '_fconst_cache', '_byte_offsets')}
        self.row_split = None
        self.tiled_pointwise_plan = None
        if getattr(self, 'tiled_pointwise', 0) and not cfg_blocks and not self._bodies:
            # Option tiled_pointwise (default off): a 1-D element-wise program
            # as a loop over register tiles (pointwise_tiles.py).
            from .pointwise_tiles import plan as _pt_plan, run as _pt_run
            body = [o for o in ops if o.get_name() not in ('tt.func', 'builtin.module', 'tt.return')]
            pt = _pt_plan(self, body, str(module), func_name)
            if pt is not None:
                _pt_run(self, pt, self._dispatch)
                ops = [o for o in ops if o.get_name() == 'tt.return']
                self.tiled_pointwise_plan = pt.summary()
        if getattr(self, 'tiled_pointwise', 0) and self.tiled_pointwise_plan is None:
            from .pointwise_tiles import widest
            if widest(self._all_ops) > 128:
                # The block grew only because tiling was asked for (inductor.py
                # TILED_POINTWISE_BLOCK); a program that cannot be tiled takes
                # Inductor's 16-lane configuration instead.
                raise Unsupported('a block wider than 128 lanes that is not a tileable '
                                  '1-D element-wise program (pointwise_tiles.py refusal '
                                  f'{getattr(self, "tiled_pointwise_refused", None)})')
        if self.large_tiles and not cfg_blocks and self.tiled_pointwise_plan is None:
            # Extended lowering: a program whose rows are independent runs as
            # a loop over 16-row chunks (row_split), emitted once.
            from .row_split import plan as _rs_plan, run as _rs_run
            rs = _rs_plan(self, self._all_ops, self._bodies)
            if rs is not None:
                _rs_run(self, rs, [o for o in ops if o.get_name() not in
                                   ('tt.func', 'builtin.module', 'tt.return')], self._dispatch)
                ops = [o for o in ops if o.get_name() == 'tt.return']
                self.row_split = rs.size

        for op in ops:
            name = op.get_name()
            if name in ('tt.func', 'builtin.module'):
                continue
            if cfg_blocks and op.get_block().id() != current_block:
                current_block = op.get_block().id()
                self.b.label(cfg_blocks[current_block])
                for key, cache in entry_caches.items():
                    setattr(self, key, dict(cache))
            if name == 'tt.return':
                self.b.exit()
                continue
            from .packed import lower
            from .wide import lower as lower_wide
            from .register_blocks import lower as lower_blocks
            if lower_blocks(self, op) or lower_wide(self, op) or lower(self, op):
                continue
            handler = getattr(self, '_op_' + name.replace('.', '_'), None)
            if handler is None:
                raise Unsupported(
                    f"no TNCA lowering for TTIR operation {name!r}",
                    because='every operation must lower explicitly; skipping '
                            'one silently changes the program',
                    remedy='add a lowering, or reject the kernel',
                    source='compiler_overview.md sec 11.1, sec 12')
            handler(op)

        if dco is not None:
            from . import dco as _dco
            try:
                self.dco_plan = _dco.plan(self, fn, ops, self._bodies, arg_values,
                                          grid=dco.get('grid', (1, 1, 1)))
                _dco.emit(self, self.dco_plan, dco_mark)
                self.dco_note = self.dco_plan.note
            except _dco.Refused as e:
                self.dco_note = f'no DCO registration: {e}'
        self.b.exit()
        return self.kernel, self.b

    @staticmethod
    def _constant_value(op):
        """`op.get_constant_value()`, where the binding has it.

        It does not exist before Triton 3.8, and calling it raised
        AttributeError -- an interpreter error where the importer already had
        a working fallback: the printed module, which is where float
        constants come from anyway. The locked version has the method; this
        keeps an older one from failing in a way that looks like a compiler
        bug rather than a missing binding.
        """
        fn = getattr(op, 'get_constant_value', None)
        if fn is None:
            return None
        try:
            return fn()
        except Exception:
            return None

    # ---- function membership ----------------------------------------------
    @staticmethod
    def _in_function(op, fn):
        """Is `op` inside `fn`'s body?

        Region identity, climbing outwards. An operation in an `scf.for` body
        is two regions deep and still belongs to the function; an operation in
        a different `tt.func` never reaches this region at all.
        """
        try:
            target = fn.get_region(0).id()
            region = op.get_block().get_parent()
        except Exception:
            # A binding without the accessors. Refusing would be wrong -- the
            # single-function case was always correct -- but claiming the
            # filter ran would be worse, so say which one happened.
            return True
        seen = 0
        while region is not None and seen < 64:
            if region.id() == target:
                return True
            try:
                region = region.get_parent_region()
            except Exception:
                return False
            seen += 1
        return False

    @staticmethod
    def _split_regions(ops):
        """Separate the function body from the bodies of region operations.

        `module.walk` does not stop at a region boundary: the combinator
        inside a `tt.reduce` arrives in the same flat list as the reduce
        that owns it. Dispatched there it would be lowered twice -- once
        as part of the reduction, and once as a stray scalar
        `arith.maxnumf` over two block arguments that were never bound to
        anything, which is a wrong answer rather than an error.

        Returns (top-level ops, {region id: [ops inside it]}). The bodies
        stay in walk order, which is program order, because the operation
        that owns them has to read them as a sequence.
        """
        owned = set()
        for op in ops:
            if op.get_name() in ('tt.func', 'builtin.module'):
                continue
            for i in range(op.get_num_regions()):
                owned.add(op.get_region(i).id())
        if not owned:
            return ops, {}

        top, bodies = [], {}
        for op in ops:
            rid = None
            try:
                region = op.get_block().get_parent()
            except Exception:                             # noqa: BLE001
                region = None
            seen = 0
            while region is not None and seen < 64:
                if region.id() in owned:
                    rid = region.id()
                    break
                try:
                    region = region.get_parent_region()
                except Exception:                         # noqa: BLE001
                    break
                seen += 1
            if rid is None:
                top.append(op)
            else:
                bodies.setdefault(rid, []).append(op)
        return top, bodies

    # ---- structured control flow -----------------------------------------
    def _control_label(self, prefix):
        self._control_seq += 1
        return f"{prefix}_{self._control_seq}"

    def _uniform_sload(self, addr, size, elem, mask=None, other=0, safe=None):
        """One element a lane-invariant address holds, in a scalar register.

        `mask` (a predicate over the block's lanes, or None) says which lanes
        read it. The address is one for every lane, so the load is needed only
        when some lane is active; the value is then the element, and otherwise
        not defined (Triton gives a masked-off lane `other` only when it is
        passed) -- `other` is used when a branch skips the load.

        With `safe`, an address that is valid whenever the tensor exists (the
        base pointer), the load is not branched around: a block with no active
        lane reads `safe` instead of `addr`, so the basic block is not cut
        (the scheduler overlaps the load with its neighbours), and the value
        is the one nothing reads. That is the load of a masked broadcast,
        which would otherwise be a gather of sixteen identical addresses.
        """
        size = _load_suffix(size, elem)
        if mask is None:
            return self.b.sload(addr, size=size, dtype=elem,
                                comment='one element, the same in every lane')
        active = self.b.reduce('or', self.b.vmovi(1), dtype='i32', mask=mask)
        if safe is not None and other is None:
            keep = self.b.sbin('sub', self.b.const(0), active)       # all ones when some lane reads
            at = self.b.sbin('add', safe, self.b.sbin('and', self.b.sbin('sub', addr, safe), keep))
            return self.b.sload(at, size=size, dtype=elem,
                                comment='one element, the same in every lane')
        value = self._copy_value(self.b.const(other or 0))
        skip = self._control_label('uload')
        self.b.branch_nz(self.b.scmp('eq', active, self.b.const(0)), skip)
        loaded = self.b.sload(addr, size=size, dtype=elem,
                              comment='one element, the same in every lane')
        self.b._emit('assign', [], [value, loaded])
        self.b.label(skip)
        return value

    def _copy_value(self, value):
        if value.kind == SCALAR:
            return self.b.sbini('add', value, 0)
        if value.kind == VECTOR:
            out = self.b.vmovi(0, dtype=value.dtype)
            self.b._emit('assign', [], [out, value])
            return out
        if value.kind == PRED:
            # A mask carried around a loop (Inductor's running `any` in an
            # attention softmax): its own predicate register, p.mov'd.
            return self.b.pun('mov', value)
        raise Unsupported('a loop-carried pointer tensor')

    def _condition_scalar(self, value):
        if value.kind == PRED:
            value = self.b.vselect(value, self.b.vmovi(1), self.b.vmovi(0))
        return self.b.vextract(value, 0) if value.kind == VECTOR else value

    def _op_cf_cond_br(self, op):
        yes, no = self._cfg_edges.pop(0)
        self.b.branch_nz(self._condition_scalar(self._value(op.get_operand(0))), 'bb'+yes)
        self.b.branch_nz(self.b.const(1), 'bb'+no)

    def _op_cf_br(self, op):
        dest, = self._cfg_edges.pop(0)
        self.b.branch_nz(self.b.const(1), 'bb'+dest)

    def _op_scf_while(self, op):
        before = self._bodies[op.get_region(0).id()]
        after = self._bodies[op.get_region(1).id()]
        before_block, after_block = before[0].get_block(), after[0].get_block()
        carried = [self._copy_value(self._value(op.get_operand(i)))
                   for i in range(op.get_num_operands())]
        for i, val in enumerate(carried):
            self._v[before_block.get_argument(i).id()] = val
        start, end = self._control_label('while'), self._control_label('endwhile')
        saved = {n: dict(getattr(self, n)) for n in
                 ('_scalar_cache', '_fconst_cache', '_byte_offsets', '_rem_cache', '_contig_rows')}
        saved_single = (self._scratch, self._lane0_mask)
        pending_values = {k for k in self._pending_const if k in self._v}
        self.b.label(start)
        for inner in before:
            name = inner.get_name()
            if name == 'scf.condition':
                for i in range(op.get_num_results()):
                    val = self._copy_value(self._value(inner.get_operand(i+1)))
                    self._v[op.get_result(i).id()] = val
                    self._v[after_block.get_argument(i).id()] = val
                cond = self._condition_scalar(self._value(inner.get_operand(0)))
                self.b.branch_nz(self.b.scmp('eq', cond, self.b.const(0)), end)
            else:
                self._dispatch(inner)
        for inner in after:
            if inner.get_name() == 'scf.yield':
                values = [self._copy_value(self._value(inner.get_operand(i)))
                          for i in range(len(carried))]
                for dst, val in zip(carried, values):
                    self.b._emit('assign', [], [dst, val])
            else:
                self._dispatch(inner)
        self.b.branch_nz(self.b.const(1), start)
        self.b.label(end)
        for key, cache in saved.items():
            setattr(self, key, cache)
        self._scratch, self._lane0_mask = saved_single
        for key in self._pending_const.keys() - pending_values:
            self._v.pop(key, None)

    # Operations a branch of an if-converted `scf.if` may not contain: both
    # branches run, so neither may touch memory, fault, synchronise or loop.
    _IFCONV_IMPURE = ('tt.load', 'tt.store', 'tt.descriptor_load', 'tt.descriptor_store',
                      'tt.atomic_rmw', 'tt.atomic_cas', 'tt.call', 'tt.dot', 'tt.dot_scaled',
                      'tt.assert', 'tt.print', 'tt.descriptor_gather', 'tt.descriptor_scatter',
                      'arith.divsi', 'arith.divui', 'arith.remsi', 'arith.remui',
                      'arith.ceildivsi', 'arith.ceildivui', 'arith.floordivsi')

    class _SelectView:
        """`arith.select(cond, then_i, else_i)` for the i-th result of an
        if-converted `scf.if`, presented with the operation interface
        _op_arith_select reads (operands, result, name)."""

        def __init__(self, cond, a, b, result):
            self._ops, self._result = (cond, a, b), result

        def get_name(self):
            return 'arith.select'

        def get_operand(self, i):
            return self._ops[i]

        def get_num_operands(self):
            return 3

        def get_result(self, i):
            return self._result

        def get_num_results(self):
            return 1

    def _branch_integer_if(self, op, cond, then_ops, else_ops):
        """Lower integer division branches without speculating either arm.

        Initially this supports scalar and single-register i32 results. Other
        result representations and effects retain the existing refusal.
        """
        divs = {'arith.divsi', 'arith.divui', 'arith.remsi', 'arith.remui'}
        body = list(then_ops) + list(else_ops)
        if not self.target.has('matrix_dp') or not any(x.get_name() in divs for x in body):
            return False
        if any((x.get_name() in self._IFCONV_IMPURE and x.get_name() not in divs)
               or (x.get_name() != 'scf.yield' and x.get_num_regions()) for x in body):
            return False
        results = []
        for i in range(op.get_num_results()):
            shape, elem = _parse_type(str(op.get_result(i).get_type()))
            if elem != 'i32' or (shape is not None and
                                 (not isinstance(shape, int) or shape > self.target.vlen)):
                return False
            results.append(self.b.sbini('add', self.b.const(0), 0) if shape is None
                           else self.b.vmovi(0, dtype='i32'))
        caches = ('_scalar_cache', '_fconst_cache', '_byte_offsets', '_aff_cache', '_rem_cache', '_contig_rows')
        saved = {name: dict(getattr(self, name)) for name in caches}
        saved_single = (self._scratch, self._lane0_mask)
        pending_values = {k for k in self._pending_const if k in self._v}

        def reset_caches():
            for name, cache in saved.items():
                setattr(self, name, dict(cache))
            self._scratch, self._lane0_mask = saved_single
            for key in self._pending_const.keys() - pending_values:
                self._v.pop(key, None)

        def emit_arm(ops):
            yielded = False
            for inner in ops:
                if inner.get_name() == 'scf.yield':
                    if inner.get_num_operands() != len(results):
                        raise Unsupported('scf.if region without a yield of every result')
                    for i, dst in enumerate(results):
                        self.b._emit('assign', [], [dst, self._value(inner.get_operand(i))])
                    yielded = True
                else:
                    self._dispatch(inner)
            if not yielded:
                raise Unsupported('scf.if region without a yield of every result')

        otherwise, end = self._control_label('else'), self._control_label('endif')
        c = self._condition_scalar(self._value(cond))
        self.b.branch_nz(self.b.scmp('eq', c, self.b.const(0)), otherwise)
        emit_arm(then_ops)
        self.b.branch_nz(self.b.const(1), end)
        self.b.label(otherwise)
        reset_caches()
        emit_arm(else_ops)
        self.b.label(end)
        reset_caches()
        for i, value in enumerate(results):
            self._v[op.get_result(i).id()] = value
        return True

    def _op_scf_if(self, op):
        """`scf.if` on a scalar condition.

        With results -- Inductor's Welford reduction, `if roffset == 0`
        choosing between starting the running mean/M2 and updating them --
        it is if-converted: both regions are pure (no memory access, no
        possible fault, no loop), so both are lowered and each result is
        `arith.select(cond, then, else)`, which is what `tl.where` would be.
        Without results it is a branch around its region: there the region
        is the point (a store under a condition), and nothing is selected.
        """
        then_ops = self._bodies.get(op.get_region(0).id(), [])
        else_ops = (self._bodies.get(op.get_region(1).id(), [])
                    if op.get_num_regions() > 1 else [])
        cond = op.get_operand(0)
        if op.get_num_results() == 0:
            if else_ops and any(o.get_name() != 'scf.yield' for o in else_ops):
                raise Unsupported('scf.if with an else region and no results')
            caches = ('_scalar_cache', '_fconst_cache', '_byte_offsets', '_aff_cache', '_rem_cache', '_contig_rows')
            saved = {n: dict(getattr(self, n)) for n in caches if hasattr(self, n)}
            saved_single = (self._scratch, self._lane0_mask)
            pending_values = {k for k in self._pending_const if k in self._v}
            end = self._control_label('endif')
            c = self._condition_scalar(self._value(cond))
            self.b.branch_nz(self.b.scmp('eq', c, self.b.const(0)), end)
            for inner in then_ops:
                if inner.get_name() != 'scf.yield':
                    self._dispatch(inner)
            self.b.label(end)
            for n, cache in saved.items():
                setattr(self, n, cache)
            self._scratch, self._lane0_mask = saved_single
            for key in self._pending_const.keys() - pending_values:
                self._v.pop(key, None)
            return
        if self._branch_integer_if(op, cond, then_ops, else_ops):
            return
        for inner in list(then_ops) + list(else_ops):
            name = inner.get_name()
            if name in self._IFCONV_IMPURE or (name != 'scf.yield' and inner.get_num_regions()):
                raise Unsupported(
                    f'scf.if whose branch contains {name}',
                    because='an scf.if with results is lowered by running both branches and '
                            'selecting, which is only right when neither touches memory, '
                            'can fault or loops')
        yields = []
        for ops in (then_ops, else_ops):
            out = None
            for inner in ops:
                if inner.get_name() == 'scf.yield':
                    out = [inner.get_operand(i) for i in range(inner.get_num_operands())]
                else:
                    self._dispatch(inner)
            if out is None or len(out) != op.get_num_results():
                raise Unsupported('scf.if region without a yield of every result')
            yields.append(out)
        for i in range(op.get_num_results()):
            self._op_arith_select(self._SelectView(cond, yields[0][i], yields[1][i],
                                                   op.get_result(i)))

    def _dispatch(self, op):
        from .packed import lower
        from .wide import lower as lower_wide
        from .register_blocks import lower as lower_blocks
        if lower_blocks(self, op) or lower_wide(self, op) or lower(self, op):
            return
        handler = getattr(self, '_op_' + op.get_name().replace('.', '_'), None)
        if handler is None:
            raise Unsupported(f'no TNCA lowering for {op.get_name()}')
        handler(op)

    def _op_proton_record(self, op):
        """Preserve upstream Proton effects until explicit TNCA capture lowering.

        The pinned Python binding exposes StringAttr but not UnitAttr queries;
        use the dialect's printed start/end syntax for isStart (a UnitAttr).
        """
        phase = self._proton_phases.get(id(op))
        if phase is None:
            raise Unsupported('unrecognised upstream proton.record syntax')
        self.b.proton_record(op.get_str_attr('name'), start=phase == 'start')

    # Operations whose row r of the result depends on row r of each tile operand and on nothing else of it.
    _ROWWISE = frozenset({
        'arith.addf', 'arith.subf', 'arith.mulf', 'arith.divf', 'arith.negf', 'arith.maximumf', 'arith.minimumf',
        'arith.maxnumf', 'arith.minnumf', 'arith.extf', 'arith.truncf', 'arith.select', 'arith.cmpf',
        'tt.fp_to_fp'})

    def _carry_updated_in_place(self, loop, block, i):
        """May carry `i` of this loop be updated in place at the yield?

        Yes when the old value of the carry reaches nothing but the chain of row-wise operations that make its own
        new value: every user of the block argument is such an operation, so is every user of their results, and
        the only other user anywhere is the yield, at this carry's own position. Row r of the new value then reads
        row r of the old one and nothing else of it, the rows are written in order, and no other carry's new value
        reads the old one -- the snapshot a parallel update takes is not needed.
        """
        if not self.index_opt or os.environ.get('TNCA_CARRY_INPLACE', '1') == '0':
            return False
        body_block = block
        while hasattr(body_block, 'block'):
            body_block = body_block.block
        layout = getattr(loop, 'layout', None)
        index = layout[i][0] if layout is not None else i
        arg = block.get_argument(i + 1)
        arg = getattr(arg, 'value', arg)
        seen, stack = set(), [arg]
        while stack:
            value = stack.pop()
            for user, k in self._value_users.get(value.id(), []):
                name = user.get_name()
                if name == 'scf.yield':
                    # this loop's own yield (not an inner loop's), at this carry's own position
                    if user.get_block().id() != body_block.id() or k != index:
                        return False
                    continue
                if name not in self._ROWWISE:
                    return False
                result = user.get_result(0)
                if result.id() not in seen:
                    seen.add(result.id())
                    stack.append(result)
        return True

    def _op_scf_for(self, op):
        block, body = self._region_block(op)
        lo, hi, step = [self._value(op.get_operand(i)) for i in range(3)]
        iv = self._copy_value(lo)
        self._v[block.get_argument(0).id()] = iv
        carried = []
        carried_lanes = {}      # result index -> (address kind, _LaneTerm)
        sep_carries = {}        # result index -> (carried scalar, Sep2D of the carry)
        affine_carries = {}     # result index -> (carried scalar, Affine2D of the carry)
        scalar_shares, shared_scalars = {}, {}
        pointer_tiles = set()
        mask_tiles = set()
        wide_carry = set()
        for i in range(op.get_num_results()):
            src = op.get_operand(3 + i)
            shape, elem = _parse_type(str(src.get_type()))
            if elem == 'i64' and shape is not None:
                # A 64-bit block carried round the loop (a looped int64 scan's
                # running total, an int64 sum): its low and high words in two
                # vector registers of their own, assigned by the yield exactly
                # as any other carry (tnca_cc.wide holds 64-bit blocks so).
                from .wide import carried_pair
                pair = tuple(self._copy_value(x) for x in carried_pair(self, src))
                for dest in (block.get_argument(i + 1), op.get_result(i)):
                    self._wide[dest.id()] = pair
                wide_carry.add(i)
                carried.append(pair)
                continue
            if isinstance(shape, tuple) and _pointee(elem):
                name, pelem, offset = self._ptr2d[src.id()]
                if self.large_tiles and isinstance(offset, (Affine2D, Sep2D)):
                    # The lane and row parts are loop-invariant registers;
                    # only what the loop adds is carried, one scalar shared by
                    # every register chunk of the pointer (separable.py).
                    result = op.get_result(i)
                    share = (id(op if not hasattr(op, 'op') else op.op),
                             getattr(result, 'value', result).id())
                    sep, delta = self._sep_carry(offset, share)
                    for dest in (block.get_argument(i + 1), result):
                        self._ptr2d[dest.id()] = (name, pelem, sep)
                    sep_carries[i] = (delta, sep, share)
                    carried.append(delta)
                    continue
                if (self.index_opt and isinstance(offset, Affine2D)
                        and self._uniform_pointer_advance(block, body, i)):
                    # The loop adds the same element count to every row and
                    # lane (a GEMM template's `A += BLOCK_K * stride`): the
                    # index stays affine, and what the loop has added so far
                    # is ONE scalar, a runtime term of it. The tile is then
                    # loaded as before the loop -- a transfer through a
                    # TensorMap -- where the index tile below was sixteen
                    # rows in scratch, gathered and rewritten every iteration.
                    delta = self._copy_value(self.b.const(0))
                    aff = offset.plus(Affine2D(dynamic=[(delta, 1)]))
                    for dest in (block.get_argument(i + 1), op.get_result(i)):
                        self._ptr2d[dest.id()] = (name, pelem, aff)
                    affine_carries[i] = (delta, aff)
                    carried.append(delta)
                    continue
                val = self._materialise(self._offset_row(offset), shape[0], shape[1], 'i32')
                for dest in (block.get_argument(i + 1), op.get_result(i)):
                    self._ptr2d[dest.id()] = (name, pelem, val)
                pointer_tiles.add(i)
            elif isinstance(shape, tuple) and elem == 'i1':
                # A mask carried round the loop. An i1 tile is a rule
                # recomputed on every read (_materialise), so it has no
                # storage a yield could write: carry it as 0/1 words and
                # read it back as a comparison.
                get = self._row_getter(src, shape[0], 'i1')
                store = self._materialise(
                    lambda r, get=get: self.b.vselect(self._as_pred(get(r)), self.b.vmovi(1),
                                                      self.b.vmovi(0)),
                    shape[0], shape[1], 'i32')
                sget = self._tile_row_getter(store)
                val = Tile('lazy', lambda r, sget=sget: self.b.vcmp('ne', sget(r), self.b.vmovi(0)),
                           shape[0], shape[1], 'i1')
                self._tiles[block.get_argument(i + 1).id()] = val
                self._tiles[op.get_result(i).id()] = val
                mask_tiles.add(i)
                val = store
            elif isinstance(shape, tuple):
                if (self.index_opt and self._is_zero_tensor(src)
                        and self._ELEM_BYTES.get(elem) == 4 and elem != 'i32'
                        and len(self.kernel.accumulators) < 8):
                    # A matmul's `acc = tl.zeros(...)`: one m.zero, where
                    # _materialise wrote sixteen rows of zeros through the
                    # matrix unit -- measured, 64 of the 80 commands a
                    # linear layer's tiny point gave it, about 77 cycles
                    # each, more of its time than the MMAs themselves.
                    acc = self.b.accumulator(name=f"acc{len(self.kernel.accumulators)}")
                    self.b.comment('a zero tile carried round the loop: one m.zero (ISA sec 9C)')
                    self.b.acc_zero(acc)
                    val = Tile('accumulator', acc, shape[0], shape[1], elem)
                else:
                    get = self._row_getter(src, shape[0], elem)
                    val = self._materialise(get, shape[0], shape[1], elem)
                self._tiles[block.get_argument(i + 1).id()] = val
                self._tiles[op.get_result(i).id()] = val
            else:
                pointer = _pointee(elem)
                lane = None
                if pointer:
                    init, _size, _pelem, akind, index = self._address(src)
                    if akind in ('contiguous', 'indexed'):
                        # A pointer tensor whose lanes differ: the scalar
                        # carries the common address, and the lane offsets
                        # ride along in the chain (_LaneTerm). Carrying the
                        # scalar alone made every lane load lane 0's address.
                        lane = (akind, index)
                else:
                    init = self._value(src)
                if elem == 'i1':
                    # A mask is carried in a predicate register whatever its
                    # initial value arrived as (`dense<false>` is a vector).
                    init = self._as_pred(init)
                share = None
                if self.large_tiles and pointer and hasattr(op, 'op'):
                    # Register chunks of one pointer with one scalar address
                    # carry it once (their lane offsets differ, not it).
                    result = op.get_result(i)
                    share = ('ptr', id(op.op), getattr(result, 'value', result).id(), id(init))
                    val = scalar_shares.get(share)
                    if val is None:
                        val = scalar_shares[share] = self._copy_value(init)
                    shared_scalars[i] = share
                else:
                    val = self._copy_value(init)
                self._v[block.get_argument(i + 1).id()] = val
                self._v[op.get_result(i).id()] = val
                if pointer:
                    name = self._control_label('ptr_carry')
                    self._args[len(self._args)] = (name, val)
                    for dest in (block.get_argument(i + 1), op.get_result(i)):
                        self._ptr_base[dest.id()] = (name, pointer)
                    if lane is not None:
                        akind, index = lane
                        term = _LaneTerm(shape if isinstance(shape, int) else self.target.vlen)
                        if akind == 'contiguous':
                            self._offsets[term.id()] = ('arange', None)
                            self._v[term.id()] = self.b.arange()
                        else:
                            # Loop-invariant unless the loop adds per-lane
                            # offsets, which the yield refuses.
                            self._v[term.id()] = index
                        for dest in (block.get_argument(i + 1), op.get_result(i)):
                            self._ptr_chain[dest.id()] = [term]
                        carried_lanes[i] = (akind, term)
            carried.append(val)
        start, end = self._control_label('for'), self._control_label('endfor')
        # A loop may execute zero times. Constants cached inside its body
        # must not be reused afterwards as if they had run unconditionally.
        caches = ('_scalar_cache', '_fconst_cache', '_byte_offsets', '_aff_cache', '_rem_cache', '_contig_rows')
        saved = {name: dict(getattr(self, name)) for name in caches}
        saved_single = (self._scratch, self._lane0_mask)
        pending_values = {k for k in self._pending_const if k in self._v}
        self.b.label(start)
        self.b.branch_nz(self.b.scmp('ge', iv, hi), end)
        for inner in body:
            name = inner.get_name()
            if name == 'scf.yield':
                # Snapshot every yielded value before assigning any carry;
                # parallel SSA updates include swaps and cross-dependencies.
                values = [None] * len(carried)
                lane_updates = []
                yielded_shares = set()
                in_place = []        # (carried accumulator, row getter): written row by row after the loop below
                order = range(len(carried))
                if self.large_tiles:
                    # Tiles first: the scalar snapshots then live for a few
                    # instructions instead of across every tile's rows.
                    order = sorted(order, key=lambda i: not isinstance(carried[i], Tile))
                for i in order:
                    dst = carried[i]
                    src = inner.get_operand(i)
                    if i in wide_carry:
                        from .wide import carried_pair
                        values[i] = tuple(self._copy_value(x) for x in carried_pair(self, src))
                        continue
                    if i in sep_carries:
                        delta, carried_sep, share = sep_carries[i]
                        if share in yielded_shares:
                            continue     # the same scalar, already advanced
                        yielded_shares.add(share)
                        values[i] = self._copy_value(
                            self._sep_advance(self._ptr2d[src.id()][2], delta, carried_sep))
                        continue
                    if i in affine_carries:
                        delta, carried_aff = affine_carries[i]
                        values[i] = self._copy_value(
                            self._affine_advance(self._ptr2d[src.id()][2], delta, carried_aff))
                        continue
                    held = self._tiles.get(src.id())
                    if self.index_opt and isinstance(dst, Tile) and held is not None \
                            and held.kind == dst.kind == 'accumulator' and held.handle is dst.handle:
                        # Already where the carry lives (_fuse_dot_add).
                        continue
                    if isinstance(dst, Tile):
                        if (dst.kind == 'accumulator' and i not in pointer_tiles and i not in mask_tiles
                                and self._carry_updated_in_place(op, block, i)):
                            # The new value goes straight into the carried accumulator, row by row, as it is
                            # computed: no operation of the iteration reads this carry's old value except the
                            # chain that makes the new one, so each row is read before it is overwritten and
                            # there is no snapshot to take (a store, a fence and a load a row, then the copy).
                            in_place.append((dst, self._tile_row_getter(self._tile_of(src))))
                            self._carried_in_place = getattr(self, '_carried_in_place', 0) + 1
                            continue
                        if i in pointer_tiles:
                            get = self._offset_row(self._ptr2d[src.id()][2])
                        elif i in mask_tiles:
                            mget = self._row_getter(src, dst.rows, 'i1')
                            get = (lambda r, mget=mget: self.b.vselect(
                                self._as_pred(mget(r)), self.b.vmovi(1), self.b.vmovi(0)))
                        else:
                            get = self._tile_row_getter(self._tile_of(src))
                        values[i] = self._materialise(get, dst.rows, dst.cols, dst.dtype)
                    else:
                        _, elem = _parse_type(str(src.get_type()))
                        if _pointee(elem):
                            v, _size, _pelem, akind, index = self._address(src)
                            lane = carried_lanes.get(i)
                            if lane is None and akind != 'broadcast':
                                raise Unsupported(
                                    'a loop-carried pointer that becomes lane-varying in the loop',
                                    because='its initial value has the same address in every lane',
                                    remedy='add the per-lane offsets before the loop')
                            if lane is not None:
                                if lane[0] == 'contiguous' and akind != 'contiguous':
                                    raise Unsupported(
                                        'a loop-carried contiguous pointer advanced by per-lane offsets',
                                        remedy='advance it by a lane-uniform amount')
                                held = self._v[lane[1].id()]
                                if akind == 'indexed' and index is not held:
                                    raise Unsupported(
                                        'a loop-carried pointer advanced by per-lane offsets',
                                        remedy='advance it by a lane-uniform amount')
                        else:
                            v = self._value(src)
                        if elem == 'i1':
                            v = self._as_pred(v)
                        if i in shared_scalars:
                            if shared_scalars[i] in yielded_shares:
                                continue
                            yielded_shares.add(shared_scalars[i])
                        values[i] = self._copy_value(v)
                if in_place:
                    # Row by row across the carried chunks of a tile (the chunks of one row together, TNCA_ROW_MAJOR_YIELD=0
                    # restores chunk by chunk): a per-row value the chunks share, such as the row's activation scale
                    # splatted across the columns, is then formed once for the row (`_row_splats`) instead of once
                    # per chunk. Each chunk's chain reads only its own old rows, so the order across chunks is free.
                    import os as _os2
                    if _os2.environ.get('TNCA_ROW_MAJOR_YIELD', '1') == '0':
                        for d, g in in_place:
                            for r in range(d.rows):
                                self.b.acc_write(d.handle, self.b.const(r), g(r))
                    else:
                        for r in range(max(d.rows for d, _ in in_place)):
                            with self._row_splats():
                                for d, g in in_place:
                                    if r < d.rows:
                                        self.b.acc_write(d.handle, self.b.const(r), g(r))
                for held, index in lane_updates:
                    self.b._emit('assign', [], [held, index])
                for i, (dst, src) in enumerate(zip(carried, values)):
                    if src is None:
                        continue
                    if i in wide_carry:
                        for d, v in zip(dst, src):
                            self.b._emit('assign', [], [d, v])
                    elif isinstance(dst, Tile):
                        get = self._tile_row_getter(src)
                        for r in range(dst.rows):
                            if dst.kind == 'spilled':
                                at = self.b.sbini('add', self._scratch_base(), dst.handle + r*self.target.vlen*4)
                                self.b.store(at, get(r), size='w')
                            else:
                                self.b.acc_write(dst.handle, self.b.const(r), get(r))
                        if dst.kind == 'spilled':
                            self.b.fence()
                    else:
                        self.b._emit('assign', [], [dst, src])
            else:
                self._dispatch(inner)
        nxt = self.b.sbin('add', iv, step)
        self.b._emit('assign', [], [iv, nxt])
        self.b.branch_nz(self.b.const(1), start)
        self.b.label(end)
        for name, cache in saved.items():
            setattr(self, name, cache)
        self._scratch, self._lane0_mask = saved_single
        for key in self._pending_const.keys() - pending_values:
            self._v.pop(key, None)

    # ---- reductions -------------------------------------------------------
    # The combinator inside a `tt.reduce` region, as the reduction it is.
    # `maximumf`/`minimumf` propagate NaN, and ISA sec 8.7 does not say what
    # `vf.reduce.max` does with one, so they are NOT mapped onto it: they
    # become 'max_prop'/'min_prop', which _reduce_vec lowers from what the
    # ISA does specify (see there).
    _COMBINATOR = {
        'arith.addf': 'add', 'arith.addi': 'add',
        'arith.maxnumf': 'max', 'arith.minnumf': 'min',
        'arith.maximumf': 'max_prop', 'arith.minimumf': 'min_prop',
        'arith.maxsi': 'max', 'arith.minsi': 'min',
        'arith.maxui': 'maxu', 'arith.minui': 'minu',
        'arith.andi': 'and', 'arith.ori': 'or', 'arith.xori': 'xor',
    }

    def _op_tt_reduce(self, op):
        """A whole-vector reduction to a scalar.

        The masked lanes need no handling here. Triton has already put
        `other=` into the loaded vector, and ISA sec 8.7 makes an
        inactive lane contribute the operation's identity -- which is the
        same value. Adding a second mask would be harmless for `add` and
        wrong for nothing, but it would also be untrue: the mask this
        reduction would want is the load's, and by this point the load
        has consumed it.
        """
        if op.get_num_operands() != 1 or op.get_num_results() != 1:
            # An argmax or an argmin: a value and an index folded
            # together. ISA sec 8.7 reduces one vector to one scalar, so
            # there is no instruction for this -- but the body says what
            # the step is, and fifteen steps of it is the answer.
            shape, _ = _parse_type(str(op.get_operand(0).get_type()))
            if isinstance(shape, tuple) and op.get_int_attr('axis') != 1:
                raise Unsupported('a multi-operand reduction along a row block\'s rows')
            return self._fold(op, keep_partials=False)

        axis = op.get_int_attr('axis')
        src = op.get_operand(0)
        shape, elem = _parse_type(str(src.get_type()))
        if isinstance(shape, tuple):
            if axis >= len(shape):
                raise Unsupported(
                    f"a reduction along axis {axis} of a {len(shape)}-D "
                    f"tile")
            _, rtype = _parse_type(str(op.get_result(0).get_type()))
            self._op_tt_reduce_2d(op, self._combinator(op), rtype or elem)
            return
        if shape is None:
            raise Unsupported('a reduction over a scalar')
        rank = len(shape) if isinstance(shape, tuple) else 1
        if rank != 1 or axis != 0:
            raise Unsupported(
                f"a reduction over axis {axis} of a {rank}-D tensor",
                because='only the lane axis of a 1-D block reduces to a '
                        'scalar in one instruction',
                source='doc/isa/TNCA-ISA-v0.1.md sec 8.7')

        kind = self._combinator(op)
        _, rtype = _parse_type(str(op.get_result(0).get_type()))
        rtype = rtype or elem
        self._v[op.get_result(0).id()] = self._reduce_vec(
            kind, self._value(src), dtype=rtype, mask=self._shape_mask(shape),
            broadcast=rtype.startswith('f'))

    def _reduce_vec(self, kind, v, *, dtype, mask, broadcast):
        """One ISA sec 8.7 reduction, or a NaN-propagating max/min built from
        specified behaviour.

        `vf.reduce.max` over a vector with no NaN is fully defined whatever the
        hardware does with a NaN. So 'max_prop' is that reduction, plus an OR
        reduction of `x unordered x` over the SAME active lanes; if any lane
        was NaN the result is the canonical qNaN. That is `arith.maximumf`
        folded over the lanes, except for the order of +0 and -0, which the
        plain 'max' path leaves to the hardware as well.
        """
        if kind not in ('max_prop', 'min_prop'):
            return self.b.reduce(kind, v, dtype=dtype, mask=mask, broadcast=broadcast)
        base = kind[:3]
        r = self.b.reduce(base, v, dtype=dtype, mask=mask, broadcast=True)
        nan = self.b.vcmp('uo', v, v)
        if mask is not None:
            nan = self.b.pbin('and', nan, mask)
        flags = self.b.vselect(nan, self.b.vmovi(1), self.b.vmovi(0))
        any_nan = self.b.reduce('or', flags, dtype='i32', broadcast=True)
        is_nan = self.b.vcmp('ne', any_nan, self.b.vmovi(0))
        out = self.b.vselect(is_nan, self._fconst(float('nan'), dtype), r)
        if not broadcast:
            raise Unsupported(f'a NaN-propagating {base} reduction of {dtype} to a scalar register')
        return out

    # ---- atomics ----------------------------------------------------------
    #
    # ISA sec 9.2's atomics are scalar and 4 or 8 bytes wide: there is
    # no vector atomic and no sub-word one, because the memory's word is
    # eight bytes and a narrower read-modify-write would need a path
    # nothing else in the design has. So an atomic over a tensor is one
    # atomic per element, and there is nothing cheaper to lower it to.

    # Triton's ATOMIC_OP, to the ISA's names. FADD is deliberately
    # absent: sec 9.2 has no floating-point atomic and says so -- "FP32
    # `atom.add` is expanded to a `atom.cas` loop by the compiler in
    # v0.1" -- so it is expanded here rather than mapped to an
    # instruction that does something else.
    _ATOMIC_OP = {1: 'and', 2: 'or', 3: 'xor', 4: 'add', 6: 'max',
                  7: 'min', 8: 'maxu', 9: 'minu', 10: 'xchg'}
    _ATOMIC_SEM = {1: 'relaxed', 2: 'acquire', 3: 'release',
                   4: 'acq_rel'}
    _ATOMIC_SCOPE = {1: 'device', 2: 'core', 3: 'system'}

    def _op_llvm_intr_assume(self, op):
        """`tl.assume(cond)`: a fact the program promises, for the optimiser.

        It changes no value -- a program whose assumption is false is already
        undefined -- so lowering it to nothing is exact. It is listed here
        rather than skipped so that "every operation lowers explicitly" stays
        true: an unknown operation is still refused.

        With index_opt the promise is also kept as a fact: `x >= 0`
        (Inductor's matmul template asserts it of its program ids) lets a
        remainder of a contiguous range stay contiguous (_contiguous_div).
        """
        x = self._ge0.get(op.get_operand(0).id())
        if self.index_opt and x is not None:
            self._nonneg.add(x)
        return

    # TRAP_USER code a failed `tl.device_assert` raises (ISA sec 10:
    # `trap #imm24`, code in TRAP_CODE[23:0]). The runtime reports it as a
    # FAULT with this code, so an assertion is told apart from a hardware
    # fault by its number.
    ASSERT_TRAP_CODE = 0xA55E7

    def _op_tt_assert(self, op):
        """`tl.device_assert(cond)`: trap if any active element is false.

        Inductor emits one for every indirect index (`0 <= idx < size` on
        an embedding lookup), so it is on the path of every language
        model. It is a check, not a hint: lowering it to nothing would let
        an out-of-range index read whatever memory it lands on. Lanes past
        the block's length are not elements and are not checked.
        """
        cond = op.get_operand(0)
        shape, _elem = _parse_type(str(cond.get_type()))

        def failing(v, width):
            """A scalar, non-zero if any of the first `width` lanes is false."""
            if v.kind == PRED:
                # The lanes that are false, ones reduced under that mask (inactive lanes
                # contribute 0): where `v.sel` of two constants and a reduction did the same.
                bad = self.b.pun('not', v)
                if width < self.target.vlen:
                    bad = self.b.pbin('and', bad, self._shape_mask(width, None))
                return self.b.reduce('or', self.b.vmovi(1), dtype='i32', mask=bad)
            elif v.kind == VECTOR:
                bad = self.b.vselect(self.b.vcmp('eq', v, self.b.vmovi(0)),
                                     self.b.vmovi(1), self.b.vmovi(0))
            else:
                return self.b.scmp('eq', v, self.b.const(0))
            return self.b.reduce('or', bad, dtype='i32',
                                 mask=self._shape_mask(width, None))

        if isinstance(shape, tuple):
            # A 2-D condition: each row of its tile is one register.
            if len(shape) != 2 or shape[1] > self.target.vlen:
                raise Unsupported(
                    f"a tl.device_assert over a {'x'.join(map(str, shape))} block",
                    source='compiler_overview.md sec 12')
            tile = self._tiles.get(cond.id())
            if tile is not None:
                get = self._tile_row_getter(tile)
                any_bad = None
                for r in range(shape[0]):
                    f = failing(get(r), shape[1])
                    any_bad = f if any_bad is None else self.b.sbin('or', any_bad, f)
            elif shape[0] * shape[1] <= self.target.vlen:
                any_bad = failing(self._value(cond), shape[0] * shape[1])
            else:
                raise Unsupported(
                    f"a tl.device_assert over a {'x'.join(map(str, shape))} block "
                    f"held neither as a tile nor in one register")
        else:
            any_bad = failing(self._value(cond), shape if shape is not None else 1)
        ok = self._control_label('assert_ok')
        self.b.branch_nz(self.b.scmp('eq', any_bad, self.b.const(0)), ok)
        self.b._emit('trap', [], [], code=self.ASSERT_TRAP_CODE)
        self.b.label(ok)

    def _op_ttg_barrier(self, op):
        """`tl.debug_barrier`, as ISA sec 9.2's fence.

        A kernel that exchanges values between lanes through memory --
        which is what a `tl.load` from a lane-varying index is, whatever
        the SHUF family could have done instead -- depends on the store
        before it being visible to that load. The ISA does not state
        that for the same address from the same context, so the barrier
        is not decoration: it is the ordering the kernel depends on,
        made explicit.
        """
        self.b.fence(order='acq_rel', scope='device')

    def _op_tt_atomic_rmw(self, op):
        kind = op.get_int_attr('atomic_rmw_op')
        sem = self._ATOMIC_SEM.get(op.get_int_attr('sem'), 'relaxed')
        scope = self._ATOMIC_SCOPE.get(op.get_int_attr('scope'), 'device')
        ptr, value = op.get_operand(0), op.get_operand(1)
        shape, elem = _parse_type(str(value.get_type()))
        esize = self._ELEM_BYTES.get(elem)
        if esize not in (4, 8):
            raise Unsupported(f'an atomic on {elem}: ISA supports only 4/8 bytes')
        if elem.startswith('f') and (kind != 5 or elem != 'f32'):
            raise Unsupported(f'floating atomic operation {kind} on {elem}')
        size = _SIZE_SUFFIX[esize]
        mask = op.get_operand(2) if op.get_num_operands() > 2 else None
        if mask is not None and self._is_all_true(mask):
            mask = None
        if isinstance(shape, tuple):
            rows, cols = shape
            name, _, offset = self._ptr2d[ptr.id()]
            base = self._arg_value(name)
            get_index = self._offset_row(offset)
            get_value = self._row_getter(value, rows, elem)
            get_mask = self._row_getter(mask, rows, 'i1') if mask is not None else lambda r: None
        else:
            rows, cols = 1, shape or 1
            base, _, _, address_kind, index = self._address(ptr)
            if address_kind == 'contiguous':
                index = self.b.arange()
            elif address_kind == 'broadcast':
                index = self.b.vmovi(0)
            get_index = lambda r: index
            v = self._vec(value, elem)
            get_value = lambda r: v
            pred = self._value(mask) if mask is not None else None
            get_mask = lambda r: pred

        def atomic_row(r):
            values, offsets, pred = get_value(r), get_index(r), get_mask(r)
            active = (self.b.vselect(pred, self.b.vmovi(1), self.b.vmovi(0))
                      if pred is not None else None)
            result = self.b.vmovi(0, dtype=elem)
            for c in range(cols):
                old = self.b.const(0)
                end = self._control_label('atomic_skip')
                if active is not None:
                    enabled = self.b.vextract(active, c)
                    self.b.branch_nz(self.b.scmp('eq', enabled, self.b.const(0)), end)
                off = self.b.vextract(offsets, c)
                off = self.b.sbini('shl', off, 32)
                off = self.b.sbini('ashr', off, 32)
                addr = self.b.sbin('add', base, self.b.sbini('mul', off, esize))
                v = self.b.vextract(values, c, dtype=elem)
                if elem.startswith('f'):
                    got = self._atomic_fadd(addr, v, elem, sem, scope, size, f'{r},{c}')
                else:
                    got = self.b.atomic(self._ATOMIC_OP[kind], addr, v, size=size,
                                        order=sem, scope=scope, dtype=elem)
                self.b._emit('assign', [], [old, got])
                if active is not None:
                    self.b.label(end)
                self.b.vinsert(result, c, old)
            return result

        if isinstance(shape, tuple):
            self._tiles[op.get_result(0).id()] = self._materialise(atomic_row, rows, cols, elem)
        else:
            result = atomic_row(0)
            self._v[op.get_result(0).id()] = (self.b.vextract(result, 0, dtype=elem)
                                            if shape is None and not elem.startswith('f') else result)

    def _atomic_fadd(self, addr, value, elem, sem, scope, size, label):
        """A floating-point add, as ISA sec 9.2 says to do it.

        There is no FP atomic. The compare-and-swap loop is the
        expansion the ISA names, and the add inside it runs in the
        vector unit because there is no scalar floating point either --
        so each attempt broadcasts the old value, adds, and reads lane
        zero back out with `v.extract`.
        """
        tag = f"amo{self._atomic_seq}"
        self._atomic_seq += 1
        self.b.comment(f"atomic fadd [{label}]: a CAS loop (ISA sec 9.2 "
                       f"has no FP atomic)")
        old = self.b.sload(addr, size=size, dtype=elem,
                           comment='the value to add to')
        addend = self.b.splat(value, dtype=elem)
        self.b.label(tag)
        vsum = self.b.vbin('add', self.b.splat(old, dtype=elem), addend,
                           dtype=elem,
                           comment='the add, in the only unit that has one')
        new = self.b.vextract(vsum, 0, dtype=elem)
        got = self.b.atomic_cas(addr, old, new, size=size, order=sem,
                                scope=scope, dtype=elem)
        again = self.b.scmp('ne', got, old)
        self.b._emit('assign', [], [old, got])
        self.b.branch_nz(again, tag)
        return old

    def _is_all_true(self, value):
        pending = self._pending_const.get(value.id())
        return pending is not None and int(pending[1]) != 0

    # ---- folds with a body -----------------------------------------------
    #
    # `tt.reduce` with one input and a single-instruction combinator is
    # an ISA sec 8.7 reduction. Everything else that carries a region --
    # an argmax, which folds a value and an index together, and
    # `tt.scan`, which keeps every partial result -- is a sequential
    # fold, and the body is the step.
    #
    # The step is evaluated by BINDING the region's block arguments and
    # dispatching the body through the ordinary lowerings. That is why
    # an argmax needs no pattern-matching against the shape Triton's
    # `tl.argmax` happens to expand to: whatever the body computes, the
    # same handlers that lower it anywhere else lower it here.
    #
    # Everything in the fold is a broadcast vector, including the
    # integers. The body's operands have scalar types and there is no
    # scalar floating point, no scalar predicate and no scalar select
    # of a float -- so running it in the vector unit is not a choice
    # between two working forms, it is the one that exists.

    def _region_block(self, op):
        body = self._bodies.get(op.get_region(0).id(), [])
        if not body:
            raise Unsupported(f"{op.get_name()} with an empty body")
        return body[0].get_block(), body

    def _eval_region(self, op, args):
        """Run the region body once, on `args`. Returns its results."""
        block, body = self._region_block(op)
        n = block.get_num_arguments()
        if n != len(args):
            raise Unsupported(
                f"{op.get_name()} whose body takes {n} arguments and was "
                f"given {len(args)}")
        for i, value in enumerate(args):
            self._v[block.get_argument(i).id()] = value

        self._force_vector += 1
        try:
            out = None
            for inner in body:
                name = inner.get_name()
                if name in ('tt.reduce.return', 'tt.scan.return'):
                    out = [self._value(inner.get_operand(i))
                           for i in range(inner.get_num_operands())]
                    continue
                handler = getattr(self, '_op_' + name.replace('.', '_'),
                                  None)
                if handler is None:
                    raise Unsupported(
                        f"no TNCA lowering for {name!r} inside a "
                        f"{op.get_name()} body")
                handler(inner)
        finally:
            self._force_vector -= 1
        if out is None:
            raise Unsupported(f"a {op.get_name()} body that does not return")
        return out

    def _one_row(self, value):
        """(vector, length) for a 1-D block or a one-row 2-D block (1, n).

        Inductor's reductions run one row per program (tnca.inductor), so
        what they fold arrives as `(1, n)`, reduced along axis 1 -- the
        lanes of one register, the same as a 1-D block along axis 0.
        """
        shape, elem = _parse_type(str(value.get_type()))
        if isinstance(shape, tuple):
            if len(shape) != 2 or shape[0] != 1 or shape[1] > self.target.vlen:
                raise Unsupported(f"a fold over a {'x'.join(map(str, shape))} block")
            return self._row_getter(value, 1, elem)(0), shape[1]
        return self._value(value), shape

    def _lanes_of(self, value):
        """Every lane of a 1-D (or one-row) value, each broadcast to a whole vector."""
        _, elem = _parse_type(str(value.get_type()))
        v, n = self._one_row(value)
        col = self._vector_to_col(v, elem, n)
        get = self._tile_row_getter(col, elem)
        return [get(r) for r in range(n)]

    def _fold(self, op, *, keep_partials):
        """A sequential fold over the lanes, body-defined.

        Sixteen lanes and fifteen steps, unrolled. A loop would need the
        running value to live across a back edge in a register the body
        does not name, and the body is inlined rather than called.
        """
        shape, _ = _parse_type(str(op.get_operand(0).get_type()))
        if isinstance(shape, tuple) and shape[0] > 1:
            if keep_partials:
                raise Unsupported('multi-row scan requires row scan result mapping')
            from .wide import _RowValue, _RowOp
            rows, cols = shape
            shapes = getattr(self, '_reduction_tiles', set())
            shapes.add((rows, cols, 1))
            self._reduction_tiles = shapes
            outputs = [[] for _ in range(op.get_num_results())]
            for row in range(rows):
                mapped = {}
                for i in range(op.get_num_operands()):
                    src = op.get_operand(i)
                    sshape, elem = _parse_type(str(src.get_type()))
                    view = _RowValue(src, row, sshape)
                    val = self._row_getter(src, rows, elem)(row)
                    self._tiles[view.id()] = Tile('lazy', lambda r, val=val: val, 1, cols, elem)
                    mapped[src.id()] = view
                for i in range(op.get_num_results()):
                    dst = op.get_result(i)
                    mapped[dst.id()] = dst
                self._fold(_RowOp(op, mapped), keep_partials=False)
                for i in range(op.get_num_results()):
                    outputs[i].append(self._v[op.get_result(i).id()])
            for i in range(op.get_num_results()):
                dst = op.get_result(i)
                _, elem = _parse_type(str(dst.get_type()))
                self._tiles[dst.id()] = Tile('col', tuple(outputs[i]), rows, 1, elem)
                self._v.pop(dst.id(), None)
            return
        nin = op.get_num_operands()
        lanes = [self._lanes_of(op.get_operand(i)) for i in range(nin)]
        vlen = len(lanes[0])

        running = [lanes[i][0] for i in range(nin)]
        partials = [list(running)]
        for r in range(1, vlen):
            running = self._eval_region(
                op, running + [lanes[i][r] for i in range(nin)])
            partials.append(list(running))

        if not keep_partials:
            for i in range(op.get_num_results()):
                self._v[op.get_result(i).id()] = running[i]
            return
        for i in range(op.get_num_results()):
            rshape, elem = _parse_type(str(op.get_result(i).get_type()))
            col = Tile('col', tuple(p[i] for p in partials), vlen, 1, elem)
            v = self._col_to_vector(col, elem)
            if isinstance(rshape, tuple):
                # A one-row scan: the result is a one-row tile.
                self._tiles[op.get_result(i).id()] = Tile('rows', [v], 1, rshape[1], elem)
            else:
                self._v[op.get_result(i).id()] = v

    def _op_tt_scan(self, op):
        """An inclusive scan.

        ISA sec 8.7 has a reduction and no scan. This is the fold
        above with every partial result kept, taken apart and put back
        together with `v.extract` and `v.insert`.
        """
        shape, _ = _parse_type(str(op.get_operand(0).get_type()))
        lanes_axis = 1 if (isinstance(shape, tuple) and len(shape) == 2 and shape[0] == 1) else 0
        if op.get_int_attr('axis') != lanes_axis:
            raise Unsupported('a scan along an axis other than the lanes')
        if op.get_bool_attr('reverse'):
            raise Unsupported('a reversed scan')
        if not (isinstance(shape, tuple) and shape[0] > 1):
            self._scan_steps(op)
            return
        self._fold(op, keep_partials=True)

    def _scan_steps(self, op):
        """An inclusive scan along the lanes of one register in log2(n) steps.

        Step d (1, 2, 4, 8): every lane i >= d combines the value d lanes
        below it with its own, `v.shuffle.up` (ISA sec 8.6) bringing the
        lower lane over and `v.sel` leaving the lanes below d alone (the
        Hillis-Steele scan). `tl.associative_scan` states no order for its
        combiner, only that it is associative -- the body is evaluated
        lane-wise on whole vectors with the earlier operands first, so a
        combiner that is not commutative is still right -- where the
        sequential fold took n - 1 dependent steps and an extract and an
        insert a lane (about 100 instructions and a 15-deep chain for 16
        lanes; this is about 20 and a 4-deep one).
        """
        nin = op.get_num_operands()
        held = [self._one_row(op.get_operand(i)) for i in range(nin)]
        n = held[0][1]
        xs = [h[0] for h in held]
        d = 1
        while d < n:
            amount = self._const_scalar(d)
            ge = self.b.vcmp('ge', self.b.arange(), self.b.splat(amount))
            below = [self.b.vshuffle('up', x, amount, dtype=x.dtype) for x in xs]
            both = self._eval_region(op, below + xs)
            xs = [self.b.vselect(ge, self._vec_of(c, x), x) for c, x in zip(both, xs)]
            d *= 2
        for i in range(op.get_num_results()):
            rshape, elem = _parse_type(str(op.get_result(i).get_type()))
            if isinstance(rshape, tuple):
                self._tiles[op.get_result(i).id()] = Tile('rows', [xs[i]], 1, rshape[1], elem)
            else:
                self._v[op.get_result(i).id()] = xs[i]

    def _vec_of(self, value, like):
        """A region result as a vector (a scalar result is splat)."""
        return value if value.kind == VECTOR else self.b.splat(value, dtype=like.dtype)

    def _combinator(self, op):
        """Which reduction the region body computes.

        Read out of the region rather than assumed: `tt.reduce` is a
        generic fold and the body is the only thing that says whether it
        is a sum, a maximum or something this backend has no instruction
        for. Guessing from the operator name would be guessing from the
        Python that produced it, which the IR no longer contains.
        """
        body = self._bodies.get(op.get_region(0).id(), [])
        body = [b for b in body if b.get_name() != 'tt.reduce.return']
        rets = self._bodies.get(op.get_region(0).id(), [])
        rets = [b for b in rets if b.get_name() == 'tt.reduce.return']

        if len(body) != 1 or len(rets) != 1:
            raise Unsupported(
                f"a reduction whose body is {len(body)} operations",
                because='a single ISA reduction computes a single '
                        'associative combinator; a longer body is a fold '
                        'that has to be written out as a loop',
                source='doc/isa/TNCA-ISA-v0.1.md sec 8.7')

        inner, ret = body[0], rets[0]
        name = inner.get_name()
        kind = self._COMBINATOR.get(name)
        if kind is None:
            raise Unsupported(
                f"a reduction combined with {name!r}",
                because='ISA sec 8.7 has add, max, min, and, or and xor, '
                        'and a combinator outside that set is not one '
                        'instruction',
                remedy='use tl.sum, tl.max or tl.min',
                source='doc/isa/TNCA-ISA-v0.1.md sec 8.7')

        # The body must fold its two block arguments and return that.
        # Anything else -- a captured outer value, a returned constant --
        # is a different function that happens to contain the right
        # operator, and lowering it as this reduction would be wrong.
        if inner.get_num_operands() != 2:
            raise Unsupported(f"a reduction combined with a "
                              f"{inner.get_num_operands()}-operand {name!r}")
        a, b = inner.get_operand(0).id(), inner.get_operand(1).id()
        if a == b or a in self._v or b in self._v:
            raise Unsupported(
                'a reduction whose body captures a value from outside it',
                because='the body must fold its own two arguments; one that '
                        'reads an outer value is not the fold this lowers',
                source='doc/isa/TNCA-ISA-v0.1.md sec 8.7')
        if (ret.get_num_operands() != 1
                or ret.get_operand(0).id() != inner.get_result(0).id()):
            raise Unsupported(
                'a reduction that returns something other than its '
                'combinator')
        return kind

    # ---- arguments --------------------------------------------------------
    def _bind_args(self, fn, func_name, arg_values, param_names, module):
        """Bind by the DECLARED signature, never by dict insertion order."""
        n = fn.get_num_args()

        if param_names is None:
            # Insertion order is not a signature. It is accepted only where it
            # cannot be wrong: one parameter, or none.
            if len(arg_values) > 1:
                raise Diagnostic(
                    f"no declared parameter order for {sorted(arg_values)}",
                    because='binding by dict insertion order made two calls '
                            'with identical arguments compile to different '
                            'kernels depending on the order the caller built '
                            'the dict in',
                    remedy='pass param_names: the @triton.jit function\'s '
                           'arg_names, minus the constexprs',
                    source='compiler_overview.md sec 11.1')
            param_names = list(arg_values)

        param_names = list(param_names)
        # Triton flattens a descriptor argument into its handle, shape and
        # strides. Keep the host-facing descriptor record together until this
        # ABI boundary, then bind every actual MLIR argument explicitly.
        self.argument_slots = len(param_names)
        descriptor_fields = {}
        argument_indices = {}
        expanded_names, expanded_values = [], {}
        cursor = 0
        for slot, name in enumerate(param_names):
            if cursor >= n:
                break
            ty = str(fn.args(cursor).get_type())
            if ty.startswith('!tt.tensordesc<'):
                record = arg_values.get(name)
                if self.dynamic_args:
                    shape, elem = _parse_type(ty.replace('!tt.tensordesc<', 'tensor<'))
                    rank = len(shape)
                    record = dict(address=record, shape=[0]*rank, strides=[0]*rank)
                    size = 1 if elem.startswith('f8') or elem == 'i8' else 2 if elem in ('f16', 'bf16') else 4
                    for j in range(rank):
                        descriptor_fields[f'{name}.shape{j}'] = (slot, 8+8*j, 1)
                        descriptor_fields[f'{name}.stride{j}'] = (slot, 48+8*j, size)
                if not isinstance(record, dict):
                    raise Unsupported(f"descriptor argument {name!r} needs "
                                      "address, shape and strides")
                rank = len(record['shape'])
                names = [name] + [f'{name}.shape{i}' for i in range(rank)]
                names += [f'{name}.stride{i}' for i in range(rank)]
                values = [record['address']] + list(record['shape']) + list(record['strides'])
                argument_indices[name] = slot
                expanded_names.extend(names)
                expanded_values.update(zip(names, values))
                cursor += len(names)
            else:
                argument_indices[name] = slot
                expanded_names.append(name)
                if name in arg_values:
                    expanded_values[name] = arg_values[name]
                cursor += 1
        if len(expanded_names) != len(param_names):
            param_names, arg_values = expanded_names, expanded_values
        if len(param_names) != n:
            raise Diagnostic(
                f"{func_name!r} takes {n} argument(s), but "
                f"{len(param_names)} parameter name(s) were given: "
                f"{param_names}",
                because='the MLIR signature is the authority on how many '
                        'values the kernel takes, and a constexpr is not '
                        'among them',
                remedy='drop the constexprs from param_names',
                source='compiler_overview.md sec 11.1')

        missing = [p for p in param_names if p not in arg_values]
        extra = [k for k in arg_values if k not in param_names]
        if missing or extra:
            raise Diagnostic(
                f"argument mismatch: missing {missing}, unexpected {extra}",
                because='every declared parameter needs a value and nothing '
                        'else may be passed; an unexpected name is a typo '
                        'that would otherwise bind nothing and be ignored',
                source='compiler_overview.md sec 11.1')

        try:
            sig = module.get_function_signature(fn)
        except Exception:
            sig = [None] * n

        # The argument block's base, read once. Only in dynamic mode: a
        # kernel compiled for literals never touches ARG_BASE, and emitting a
        # read it does not use would be a difference between the two modes
        # that shows up in the code rather than in what the code does.
        arg_base = self.b.special('arg_base') if self.dynamic_args else None
        arg_div = self._argument_divisibility(fn, n)
        if os.environ.get('TNCA_DEBUG_REM'):
            print('argument divisibility:', arg_div, 'index_opt', self.index_opt)
        try:
            ftext = fn.str_nodebug()
        except Exception:
            ftext = ''
        # An FP8 operand in the kernel: `_x8_dot` may want the chunk start rows of `(u + arange) % N`.
        self._x8_possible = 'f8E4M3' in ftext or 'f8E5M2' in ftext

        for i in range(n):
            arg = fn.args(i)
            ty = str(arg.get_type())
            name = param_names[i]
            value = arg_values[name]
            self._check_arg_type(name, ty, sig[i] if i < len(sig) else None,
                                 value, dynamic=self.dynamic_args)
            self.arg_names.append(name)
            if self.dynamic_args:
                if name in descriptor_fields:
                    slot, offset, size = descriptor_fields[name]
                    address = self.b.sload(arg_base, offset=8*slot, size='d')
                    v = self.b.sload(address, offset=offset, size='d')
                    if size > 1:
                        v = self.b.sbini('ashr', v, size.bit_length()-1)
                else:
                    v = self._load_argument(arg_base, argument_indices[name], name, ty)
            else:
                literal = self._literal_argument(value, ty, sig, i, name)
                v = self._scalar_cache.get(literal)
                if v is None:
                    v = self.b.const(literal)
                    self._scalar_cache[literal] = v
            self._v[arg.id()] = v
            if not self.dynamic_args and ty.startswith('i'):
                self._pending_const[arg.id()] = ('scalar', literal, ty)
            if (self.index_opt and arg_div.get(i, 1) > 1 and ty.startswith('i')
                    and os.environ.get('TNCA_ARG_DIVISIBILITY', '1') != '0'):
                # The launcher only runs this binary with an argument that is a multiple of what the
                # signature says (Triton's specialisation: `tt.divisibility`, a multiple of 16).
                self._multiple[arg.id()] = arg_div[i]
            self._args[i] = (name, v)
            if _pointee(ty):
                self._ptr_base[arg.id()] = (name, _pointee(ty))
            elif ty.startswith('!tt.tensordesc<'):
                shape, elem = _parse_type(ty.replace('!tt.tensordesc<', 'tensor<'))
                block = list(shape) if isinstance(shape, tuple) else [shape or 1]
                if not 1 <= len(block) <= 5:
                    raise Unsupported(f'external descriptor type {ty}')
                self._descs[arg.id()] = _Descriptor(
                    self.b.descriptor(v), base=self.b.sload(v, size='d'),
                    byte_strides=[self.b.sload(v, offset=48 + 8*j, size='d')
                                  for j in range(len(block))],
                    block=block, elem=elem, address=v, host=True)

    @staticmethod
    def _argument_divisibility(fn, n):
        """{argument index: d} for the arguments of `fn` whose signature carries `tt.divisibility = d`
        (Triton's specialisation of an integer argument that is a multiple of 16); {} when the printed
        signature cannot be matched to the n arguments."""
        try:
            text = fn.str_nodebug()
        except Exception:
            return {}
        start = text.find('tt.func')
        if start < 0:
            return {}
        at = text.find('(', text.find('@', start))
        if at < 0:
            return {}
        depth, pieces, cur = 0, [], []
        for ch in text[at:]:
            if ch in '(<{[':
                depth += 1
                if depth == 1:
                    continue
            elif ch in ')>}]':
                depth -= 1
                if depth == 0:
                    pieces.append(''.join(cur))
                    break
            elif ch == ',' and depth == 1:
                pieces.append(''.join(cur))
                cur = []
                continue
            cur.append(ch)
        else:
            return {}
        pieces = [p for p in pieces if p.strip()]
        if len(pieces) != n:
            return {}
        out = {}
        for i, piece in enumerate(pieces):
            m = re.search(r'tt\.divisibility\s*=\s*(\d+)', piece)
            if m:
                out[i] = int(m.group(1))
        return out

    @staticmethod
    def _literal_argument(value, ty, sig, index, name):
        """One argument as the bits a scalar register would hold.

        For everything but a float that is the value itself. For a
        float it is the binary32 pattern, which is what the dynamic
        path's `s.ld.w` puts in the register -- the two modes must
        differ in where the number comes from and not in what it is.
        """
        declared = str(sig[index] if index < len(sig) and sig[index]
                       else ty).strip()
        if declared in ('f32', 'fp32', 'float32'):
            return struct.unpack('<I', struct.pack('<f', float(value)))[0]
        return value

    # MLIR type -> (ABI type, the scalar load that reads its slot).
    #
    # ISA sec 9.1 mod[3] sign-extends an integer load, and that bit is the
    # whole reason `i32` reads as `.sw`: the ABI puts a 32-bit value in the
    # LOW four bytes with the high four ZERO, so a 64-bit load of -5 would
    # produce 4294967291. Reading the slot at the declared width, with the
    # declared signedness, is what makes the two halves of the contract --
    # the encoder and the kernel -- agree.
    _ARG_LOAD = {
        'ptr': ('device_ptr64', 'd'),
        'i64': ('i64', 'd'),
        'i32': ('i32', 'sw'),
        'f32': ('f32', 'w'),
    }

    def _load_argument(self, arg_base, index, name, ty):
        """Emit the load of one argument slot.

        doc/phase2_tasks_and_acceptance.md R2-06: the kernel loads dynamic
        parameters from the block at ARG_BASE. Embedding an address or a
        scalar in the code, or patching an instruction per launch, is
        forbidden -- and R2M-01 exists to catch a compiler that goes back to
        doing it.
        """
        kind = 'ptr' if _pointee(ty) or ty.startswith('!tt.tensordesc<') else str(ty).strip()
        if kind not in self._ARG_LOAD:
            raise Unsupported(
                f"parameter {name!r} has type {ty!r}, which the v1 argument "
                "ABI does not carry",
                because='spec/r2_abi_v1.json lists the six types a slot may '
                        'hold',
                remedy='pass it through a buffer element',
                source='doc/phase2_tasks_and_acceptance.md R2-06')
        abi_type, size = self._ARG_LOAD[kind]
        self.arg_abi_types.append(abi_type)
        return self.b.sload(arg_base, offset=8 * index, size=size,
                            comment=f"{name}: {abi_type} at arg_base+"
                                    f"{8 * index}")

    @staticmethod
    def _check_arg_type(name, ty, sig_ty, value, *, dynamic=False):
        """The value must fit the declared parameter type.

        A float where the signature says i32 is not a narrowing the compiler
        may perform quietly: the kernel would be compiled for a different
        number from the one the caller passed.

        What "fits" means depends on the mode, and this is the one place the
        two differ. Compiling FOR a literal bakes the value into the code, so
        it has to be an address or an integer -- there is no instruction that
        materialises a float operand from an immediate here. Compiling for a
        DYNAMIC argument bakes in nothing; the value is a shape declaration,
        and an f32 parameter is exactly where a Python float belongs. Refusing
        it there rejected a kernel the frontend had already accepted, and said
        so by naming the type rather than the mode.
        """
        declared = (sig_ty or ty or '').strip()
        is_float = declared in ('f32', 'fp32', 'float32')

        if is_float:
            # A float parameter takes a number in BOTH modes. Refusing
            # one in static mode was wrong rather than strict: the
            # dynamic path loads the slot's four bytes into a scalar
            # register and the register then holds the f32 bit pattern,
            # so the static path materialising that same pattern is the
            # identical kernel with the load folded away.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise Diagnostic(
                    f"argument {name!r} is {type(value).__name__} {value!r}, "
                    f"and the kernel declares it {declared}",
                    because='an f32 parameter takes a number',
                    source='doc/phase2_tasks_and_acceptance.md R2-06')
            return

        if isinstance(value, bool) or not isinstance(value, int):
            raise Diagnostic(
                f"argument {name!r} is {type(value).__name__} {value!r}, "
                f"and the kernel declares it {sig_ty or ty}",
                because=('a kernel compiled for literal arguments takes an '
                         'address or an integer, never a float or an object'
                         if not dynamic else
                         'this parameter is not a float in the signature'),
                remedy=('pass an integer address for a pointer and an '
                        'integer for an i32' if not dynamic else
                        'check the signature: only an f32 parameter takes a '
                        'float'),
                source='compiler_overview.md sec 11.1')
        if _pointee(ty) and value < 0:
            raise Diagnostic(
                f"argument {name!r} is a pointer and was given {value}",
                because='a negative address is not one',
                source='compiler_overview.md sec 11.1')

    # ---- constants --------------------------------------------------------
    def _float_constants(self, module, ops):
        """Pair float constants with their printed values.

        get_constant_value() returns integers but not floats, so the printed
        module supplies those. The pairing is checked against the integers it
        can read: if the two disagree the order is wrong and we refuse rather
        than guess.
        """
        # THIS function's text, not the module's. `ops` is already filtered
        # to the target function, so pairing it against a module-wide list of
        # printed constants would line up the wrong ones as soon as a second
        # tt.func existed -- and the check below would then reject a perfectly
        # good kernel for "constant order does not match".
        fn = self._fn
        if fn is not None and hasattr(fn, 'str_nodebug'):
            text = fn.str_nodebug()
        elif hasattr(module, 'str_nodebug'):
            text = module.str_nodebug()
        else:
            text = module.str()
        # `\S+` up to the first blank, not up to ` :` -- a boolean prints as
        # `arith.constant true` with no type after it, and requiring the
        # colon dropped it from the list, which then no longer lined up with
        # the walk and left every float constant in the kernel unreadable.
        printed = re.findall(r'=\s*arith\.constant\s+(\S+)', text)
        walked = [op for op in ops if op.get_name() == 'arith.constant']
        if len(printed) != len(walked):
            self._printed_consts = None
            return
        self._printed_consts = {}
        for op, literal in zip(walked, printed):
            self._printed_consts[op.get_result(0).id()] = literal
            iv = self._constant_value(op)
            if iv is not None:
                m = re.fullmatch(r'(-?\d+)', literal)
                if m and int(m.group(1)) != iv:
                    raise Diagnostic(
                        'constant order from the printed module does not '
                        'match the walk; refusing to guess float values',
                        source='compiler_overview.md sec 11.1')

    @staticmethod
    def _literal_value(literal, elem):
        """One printed MLIR literal -> the bits the hardware will hold.

        MLIR prints a float whose decimal form would not round-trip as a raw
        hexadecimal bit pattern: NaN is `0x7FC00000`, positive infinity is
        `0x7F800000`. Those went through `float(lit)`, which raises
        ValueError -- an interpreter traceback where the contract asks for a
        diagnostic, and the sort of thing that later gets "fixed" by a
        fallback that reads the value as something else.

        Two rules here. A hexadecimal pattern is taken as bits, exactly, so
        the sign of a zero and the payload of a NaN survive; and a literal
        this cannot read is refused by name rather than approximated.
        """
        lit = literal.strip()
        m = re.fullmatch(r'dense<(.+)>', lit)
        if m:
            lit = m.group(1)
        lit = lit.strip()

        is_hex = re.fullmatch(r'[+-]?0[xX][0-9a-fA-F]+', lit) is not None

        if elem.startswith('f'):
            if is_hex:
                # A raw bit pattern. `struct` must not see it: reinterpreting
                # 0x7FC00000 as the integer 2143289344 and rounding it to f32
                # gives a large finite number, which is exactly the "read as
                # another value" the contract forbids.
                bits = int(lit, 16)
                if not 0 <= bits <= 0xFFFFFFFF:
                    raise Diagnostic(
                        f"float constant {lit} does not fit 32 bits",
                        because='the vector element type is 32 bits wide',
                        source='compiler_overview.md sec 11.1')
                return bits
            try:
                # float() accepts 'inf', '-inf' and 'nan' as MLIR spells them,
                # and -0.0 keeps its sign bit through struct.pack.
                value = float(lit)
            except ValueError:
                raise Diagnostic(
                    f"cannot read the float literal {lit!r}",
                    because='the printed module is the only source of float '
                            'constant values, and a literal that does not '
                            'parse has no value to use',
                    remedy='report the literal form so the frontend can '
                           'learn it; it must not be guessed',
                    source='compiler_overview.md sec 11.1')
            return struct.unpack('<I', struct.pack('<f', value))[0]

        if is_hex:
            return int(lit, 16)
        try:
            if '.' in lit or 'e' in lit.lower():
                return int(float(lit))
            return int(lit)
        except ValueError:
            raise Diagnostic(
                f"cannot read the integer literal {lit!r}",
                source='compiler_overview.md sec 11.1')

    def _op_arith_constant(self, op):
        rid = op.get_result(0).id()
        shape, elem = _parse_type(str(op.get_result(0).get_type()))
        iv = self._constant_value(op)
        if iv is None:
            printed = (self._printed_consts or {}).get(rid)
            if printed is None:
                raise Unsupported(
                    f"cannot read the value of an {elem} constant",
                    source='compiler_overview.md sec 11.1')
            iv = self._literal_value(printed, elem)
        self._const[rid] = iv
        # Materialised lazily. A tt.load's `other` operand is a constant that
        # becomes an attribute of our load rather than a value, and emitting
        # it eagerly would leave a dead `.li` and a dead register in every
        # masked access.
        if isinstance(shape, tuple):
            # A 2-D constant is not a vector register's worth of
            # anything. It is either an index term -- `dense<16>`, the
            # row stride in every `A[m, k]` -- or the zero accumulator
            # `tt.dot` is given. Both are read by whatever consumes
            # them; neither is materialised here, and `_value` refuses
            # to invent a 1-D register for one.
            self._pending_const[rid] = ('tile', iv, elem)
            if not elem.startswith('f'):
                self._affine[rid] = Affine2D(const=iv)
            return
        if shape is None and not elem.startswith('f'):
            self._pending_const[rid] = ('scalar', iv, elem)
        else:
            # A float constant goes in a vector register even when TTIR
            # calls it a scalar: `s.li` would put it in a register no
            # floating-point instruction can read.
            if shape is not None:
                self._check_block(shape)
            self._pending_const[rid] = ('vector', iv, elem)

    # ---- shape rules ------------------------------------------------------
    def _check_block(self, shape):
        vlen = self.target.vlen
        if isinstance(shape, tuple):
            raise Unsupported(
                f"a {len(shape)}-D block of {'x'.join(map(str, shape))}",
                because='a vector register is one dimension; a 2-D tile '
                        'needs the register-blocking that sec 12 describes '
                        'and this importer does not build yet',
                remedy='use a 1-D block, or a tl.dot whose operands the '
                       'matrix lowering handles',
                source='compiler_overview.md sec 12')
        if isinstance(shape, int) and 0 < shape <= vlen:
            return
        if shape % vlen:
            raise Unsupported(
                f"a block of {shape} is not a multiple of VLEN={vlen}",
                because='a partial register would need a lane mask on every '
                        'operation, not just the boundary ones',
                remedy=f"use a multiple of {vlen}",
                source='compiler_overview.md sec 12')
        if shape != vlen:
            raise Unsupported(
                f"a block of {shape} spans {shape // vlen} vector registers",
                because='sec 12 wants a wide tensor split across registers '
                        'with its index mapping intact; that is not built yet',
                remedy=f"use BLOCK={vlen} for now",
                source='compiler_overview.md sec 12')

    # ---- TTIR operations --------------------------------------------------
    def _op_tt_get_program_id(self, op):
        axis = op.get_int_attr('axis') or 0
        self._v[op.get_result(0).id()] = self.b.program_id(axis)
        if self.index_opt:
            # A program id is an index into the grid: never negative. That is
            # the fact `(pid * BLOCK + arange) // N` and `% N` need to stay
            # affine / lane-uniform (_contiguous_div).
            self._nonneg.add(op.get_result(0).id())

    def _op_tt_get_num_programs(self, op):
        axis = op.get_int_attr('axis') or 0
        self._v[op.get_result(0).id()] = self.b.num_programs(axis)

    def _op_tt_make_range(self, op):
        shape, _ = _parse_type(str(op.get_result(0).get_type()))
        self._check_block(shape)
        v = self.b.arange()
        start = op.get_int_attr('start') or 0
        if start:
            v = self.b.vbin('add', v, self.b.vmovi(start))
        self._v[op.get_result(0).id()] = v
        rid = op.get_result(0).id()
        self._offsets[rid] = ('arange' if not start else 'indexed', None)
        if start and self.index_opt and getattr(op, '_register_chunk', False):
            # The extended lowering keeps the start as a number until an
            # address or an index needs it (frontend._address folds it).
            self._uscalar[rid] = start if self.large_tiles else self._const_scalar(start)
            self._offsets[rid] = ('contiguous', rid)
            # Later register chunks are still nonnegative aligned ranges.
            # Retain that proof so (pid*BLOCK + chunk + lane) % N stays
            # affine when N and the chunk origin are VLEN multiples.
            if start >= 0:
                self._nonneg.add(rid)
            self._multiple[rid] = abs(start)

    def _op_tt_splat(self, op):
        src = op.get_operand(0)
        rid = op.get_result(0).id()
        shape, elem = _parse_type(str(op.get_result(0).get_type()))
        if isinstance(shape, tuple):
            # Stretching one value over a tile. For a pointer that is
            # the start of a tile access; for an integer it is a
            # constant term in the index. Neither materialises anything
            # -- there is no 2-D register to put it in.
            if _pointee(elem):
                if src.id() not in self._ptr_base:
                    raise Unsupported('splat of a non-argument pointer')
                name, pelem = self._ptr_base[src.id()]
                if self._ptr_chain.get(src.id()):
                    address, _, _, kind, _ = self._address(src)
                    if kind != 'broadcast':
                        raise Unsupported('2-D splat of a lane-varying pointer')
                    origin = self._constant_origin(src.id(), name, pelem)
                    name = self._control_label('ptr_origin')
                    self._args[len(self._args)] = (name, address)
                    if origin is not None:
                        self._origin_const[name] = origin
                self._ptr2d[rid] = (name, pelem, Affine2D())
                return
            if elem.startswith('f'):
                # `sm_scale` over the whole tile. Broadcast once; every
                # row names the same register.
                held = self._value(src)
                if self.large_tiles and held.kind == SCALAR:
                    # One broadcast register for every register chunk.
                    key = ('splat', id(held), elem)
                    v = self._aff_cache.get(key)
                    if v is None:
                        v = self._aff_cache[key] = self._broadcast_scalar(held, elem)
                else:
                    v = self._broadcast_scalar(held, elem)
                # A scalar register is splatted; a vector one is used as held.
                self._tiles[rid] = Tile('lazy', lambda r: v, shape[0],
                                        shape[1], elem, replicated=held.kind == SCALAR)
                return
            if elem == 'i1':
                # A condition over the whole tile -- `idx_q < BATCH` in
                # Inductor's batched-GEMM store mask. It is a predicate,
                # not a term of an index: taken as one (below) its rows
                # came back as 0/1 integers, and ANDed into the mask they
                # turned every lane off, so the tile was never stored.
                v = self._value(src)
                held = v.kind
                if v.kind == PRED:
                    p = v
                else:
                    if v.kind != VECTOR:
                        v = self.b.splat(v, dtype='i32')
                    p = self.b.vcmp('ne', v, self.b.vmovi(0))
                self._tiles[rid] = Tile('lazy', lambda r, p=p: p, shape[0],
                                        shape[1], 'i1', replicated=held == SCALAR)
                return
            k = self._scalar_const(src.id())
            if k is not None:
                self._affine[rid] = Affine2D(const=k)
                return
            if src.id() in self._v and self._v[src.id()].kind != VECTOR:
                self._affine[rid] = Affine2D(dynamic=[self._v[src.id()]])
                return
            raise Unsupported(
                'a 2-D splat of a value that is neither a pointer nor a '
                'scalar index',
                because='a tile has no register to be broadcast into; only '
                        'a term of the index it is addressed by')
        self._check_block(shape)
        if _pointee(elem):
            # A splat pointer is a uniform base. sec 12: recognise a uniform
            # base with a bounded offset rather than materialising 16 pointers.
            if src.id() not in self._ptr_base:
                raise Unsupported('splat of a non-argument pointer')
            self._ptr_base[rid] = self._ptr_base[src.id()]
            self._ptr_chain[rid] = list(self._ptr_chain.get(src.id(), []))
            return
        v = self._value(src)
        if v.kind in (VECTOR, PRED):
            # Already broadcast to every lane -- a reduced float, or a
            # float constant. Splatting it again would emit a `v.splat`
            # that reads a vector register, which is not what that
            # instruction does.
            self._v[rid] = v
        else:
            self._v[rid] = self.b.splat(v, dtype=elem)
        k = self._scalar_const(src.id())
        if k is not None and elem.startswith('i'):
            self._pending_const[rid] = ('vector', k, elem)
        self._offsets[rid] = ('uniform', src.id())

    def _op_tt_addptr(self, op):
        base, offs = op.get_operand(0), op.get_operand(1)
        rid = op.get_result(0).id()
        if self._try_addptr_2d(rid, base, offs):
            return
        if base.id() not in self._ptr_base:
            raise Unsupported(
                'a pointer that is not a uniform base plus an offset',
                because='sec 12 asks for uniform base + bounded offset to be '
                        'recognised; a general tensor of pointers would need '
                        'per-lane addressing',
                source='compiler_overview.md sec 12')
        self._ptr_base[rid] = self._ptr_base[base.id()]
        self._offsets[rid] = ('ptr', offs.id())
        # The offsets this pointer accumulated, oldest first. Kept
        # explicitly because the offset table alone cannot say which
        # pointer an offset belonged to.
        #
        # The TTIR values, not their ids: an offset can be a constant
        # that has not been materialised yet, and only the value can ask
        # for it to be. Keeping ids here meant a chain containing a
        # constant vector -- `x[row*N + col + dx]`, every unrolled
        # convolution tap -- died in a KeyError instead of loading.
        self._ptr_chain[rid] = self._ptr_chain.get(base.id(), []) + [offs]
        # A scalar pointer is also an address in its own right: Inductor
        # builds a descriptor over a slice of an argument as
        # `tl.make_tensor_descriptor(p + k, ...)`, and the descriptor takes
        # the pointer as a value, not through a load's chain walk. The
        # address is computed when something asks for it (_value), so a
        # pointer only ever loaded through costs nothing.
        if not str(op.get_result(0).get_type()).startswith('tensor<'):
            self._scalar_ptrs[rid] = (base, offs)

    def _op_arith_addi(self, op):
        if self._try_affine(op, 'add'):
            return
        self._binary(op, _INT_BIN['arith.addi'])

    def _op_arith_subi(self, op):
        if self._try_affine(op, 'sub'):
            return
        self._binary(op, 'sub')

    def _op_arith_muli(self, op):
        if self._try_affine(op, 'mul'):
            return
        self._binary(op, 'mul')

    def _integer_division(self, op, signed, remainder):
        """Exact restoring division; never round indices through floats."""
        divisor_const = self._scalar_const(op.get_operand(1).id())
        pending = self._pending_const.get(op.get_operand(1).id())
        if pending is not None:
            divisor_const = int(pending[1])
        if self.index_opt and self._contiguous_div(op, remainder, divisor_const):
            return
        rshape, relem = _parse_type(str(op.get_result(0).get_type()))
        if rshape is None and relem == 'i64':
            # GEMM's INDEX_DTYPE also widens scalar grid arithmetic. Keep
            # it in scalar registers; the vector divider is only 32 bits.
            from .wide import _divide, _divide_dynamic
            n = self._value(op.get_operand(0))
            self._v[op.get_result(0).id()] = (
                _divide(self.b, n, divisor_const, signed, remainder)
                if divisor_const is not None and 0 < divisor_const < (1 << 63) else
                _divide_dynamic(self, n, self._value(op.get_operand(1)), signed, remainder))
            return
        if self.index_opt and rshape is None and relem in ('i32', 'i16', 'i8'):
            self._v[op.get_result(0).id()] = self._scalar_divide(
                self._value(op.get_operand(0)), self._value(op.get_operand(1)),
                signed, remainder, divisor_const)
            return
        if self.index_opt and isinstance(rshape, int) and relem == 'i32' \
                and divisor_const is not None and divisor_const > 2 \
                and divisor_const & (divisor_const - 1):
            # (A power of two stays two vector instructions below: in scalar
            # registers its sign handling is a longer dependent chain, which a
            # latency-bound softmax row measured as +25 %.)
            ua = self._uniform_scalar(op.get_operand(0))
            if ua is not None:
                # Every lane holds the same value (Inductor's `xindex // n`,
                # `xindex % n` with xindex the program id: which row and
                # which column of a reduction this program is). Divided once,
                # in scalar registers, by the reciprocal multiply a scalar
                # divide by a constant already uses -- the lane-wise
                # restoring loop below is 32 iterations of vector work per
                # divide, in every program, whenever n is not a power of two.
                if signed:
                    ua = self.b.sbini('ashr', self.b.sbini('shl', ua, 32), 32)
                else:
                    ua = self.b.sbini('lshr', self.b.sbini('shl', ua, 32), 32)
                rid = op.get_result(0).id()
                sc = self._scalar_divide(ua, self._const_scalar(divisor_const), signed,
                                         remainder, divisor_const)
                self._uscalar[rid] = sc
                self._offsets[rid] = ('uniform', rid)
                self._v[rid] = self.b.splat(sc, dtype=relem)
                return

        def divide(xs, elem):
            if elem not in ('i32', 'i8', 'i16'):
                raise Unsupported(f'integer vector division on {elem}')
            a, divisor = xs
            zero, one = self.b.vmovi(0), self.b.vmovi(1)
            if signed:
                aneg = self.b.vcmp('lt', a, zero)
                bneg = self.b.vcmp('lt', divisor, zero)
                a = self.b.vselect(aneg, self.b.vbin('sub', zero, a), a)
                divisor = self.b.vselect(bneg, self.b.vbin('sub', zero, divisor), divisor)
            if (divisor_const is not None and divisor_const > 0
                    and divisor_const & (divisor_const - 1) == 0):
                result = (self.b.vbin('and', a, self.b.vmovi(divisor_const-1))
                          if remainder else self.b.vbin('lshr', a,
                              self.b.vmovi(divisor_const.bit_length()-1)))
                return (self.b.vselect(aneg, self.b.vbin('sub', zero, result), result)
                        if signed else result)
            if (self.index_opt and elem == 'i32' and divisor_const is not None
                    and 2 < divisor_const < (1 << 31)):
                # Any other constant: the unsigned quotient by a reciprocal
                # multiply (Granlund and Montgomery, N = 32; exact for every
                # 32-bit magnitude), as _scalar_udiv_const does in scalar
                # registers -- four vector instructions where the restoring
                # loop below is 32 iterations of thirteen.
                d = divisor_const
                l = (d - 1).bit_length()
                m = ((1 << 32) * ((1 << l) - d)) // d + 1
                t1 = self.b.vbin('mulhu', a, self.b.vmovi(m), dtype='i32')
                t = self.b.vbin('add', t1, self.b.vbin(
                    'lshr', self.b.vbin('sub', a, t1, dtype='i32'), one, dtype='i32'), dtype='i32')
                result = self.b.vbin('lshr', t, self.b.vmovi(l - 1), dtype='i32') if l > 1 else t
                if remainder:
                    result = self.b.vbin('sub', a, self.b.vbin(
                        'mul', result, self.b.vmovi(d), dtype='i32'), dtype='i32')
                return (self.b.vselect(aneg, self.b.vbin('sub', zero, result), result)
                        if signed else result)
            q, rem = self.b.vmovi(0), self.b.vmovi(0)
            bit = self._restoring_start_vector(a, divisor, divisor_const, one)
            label = self._control_label('idiv')
            self.b.label(label)
            shift = self.b.splat(bit)
            digit = self.b.vbin('and', self.b.vbin('lshr', a, shift), one)
            r = self.b.vbin('or', self.b.vbin('shl', rem, one), digit)
            overflow = self.b.vcmp('lt', rem, zero)
            take = self.b.pbin('or', overflow, self.b.vcmp('geu', r, divisor))
            rnext = self.b.vselect(take, self.b.vbin('sub', r, divisor), r)
            qnext = self.b.vbin('or', q, self.b.vselect(
                take, self.b.vbin('shl', one, shift), zero))
            self.b._emit('assign', [], [rem, rnext])
            self.b._emit('assign', [], [q, qnext])
            self.b._emit('assign', [], [bit, self.b.sbini('sub', bit, 1)])
            self.b.branch_nz(self.b.scmp('ge', bit, self.b.const(0)), label)
            result = rem if remainder else q
            if signed:
                neg = aneg if remainder else self.b.pbin('xor', aneg, bneg)
                result = self.b.vselect(neg, self.b.vbin('sub', zero, result), result)
            return result
        if self._is_2d(op):
            self._tile_binary(op, divide)
            return
        shape, elem = _parse_type(str(op.get_result(0).get_type()))
        result = divide([self._vec(op.get_operand(i), elem) for i in range(2)], elem)
        if shape is None:
            result = self.b.vextract(result, 0)
            if signed:
                result = self.b.sbini('ashr', self.b.sbini('shl', result, 32), 32)
        self._v[op.get_result(0).id()] = result

    def _restoring_start_scalar(self, ua, ub):
        """The loop variable of a scalar restoring division, at its first bit.

        The loop walks the dividend's bits from 31 down. Every bit above the
        dividend's highest set one shifts a zero into the running remainder,
        which stays below any nonzero divisor, so those iterations change
        nothing: starting at `31 - clz(dividend)` gives the same quotient and
        remainder in as many iterations as the dividend has bits (14 for an
        index below 12416, not 32). A zero divisor keeps the full walk, so its
        quotient (all ones, as before) is unchanged too. TNCA_DIV_CLZ=0 =
        the old start.
        """
        b_ = self.b
        if os.environ.get('TNCA_DIV_CLZ', '1') == '0':
            return self._copy_value(b_.const(31))
        zero = b_.scmp('eq', ub, b_.const(0))
        top = b_.sbin('or', ua, b_.sbini('shl', zero, 31))
        lz = b_.vextract(b_.vun('clz', b_.splat(top, dtype='i32'), dtype='i32'), 0)
        return self._copy_value(b_.sbin('sub', b_.const(31), lz))

    def _restoring_start_vector(self, a, divisor, divisor_const, one):
        """The same start bit for the 16-lane restoring loop: the highest bit
        set in any lane's dividend (a lane with a zero divisor counts as having
        bit 31 set)."""
        b_ = self.b
        if os.environ.get('TNCA_DIV_CLZ', '1') == '0':
            return b_.const(31)
        if divisor_const is not None and divisor_const != 0:
            top = a
        else:
            top31 = b_.vbin('shl', one, b_.vmovi(31), dtype='i32')
            top = b_.vselect(b_.vcmp('eq', divisor, b_.vmovi(0)), top31, a)
        union = b_.reduce('or', top, dtype='i32')
        lz = b_.vextract(b_.vun('clz', b_.splat(union, dtype='i32'), dtype='i32'), 0)
        return self._copy_value(b_.sbin('sub', b_.const(31), lz))

    def _contiguous_div(self, op, remainder, m):
        """`(u + arange(L)) % M` and `// M`, without a per-lane division.

        With u a non-negative multiple of L and M a multiple of L, the range
        never crosses a multiple of M: the remainder is `u % M + arange(L)`,
        still contiguous, and the quotient is `u // M` in every lane. Inductor's
        matmul template indexes its rows as `rm % M` (with `tl.multiple_of`
        and `tl.max_contiguous` saying the same thing), so this is what keeps
        its operand tiles affine -- one transfer each instead of sixteen
        gathers.
        """
        a = op.get_operand(0)
        kind, key = self._offsets.get(a.id(), (None, None))
        shape, elem = _parse_type(str(a.get_type()))
        if kind == 'contiguous' and isinstance(shape, int) and m is None and remainder:
            return self._contiguous_rem_dynamic(op, key, shape, elem)
        if kind != 'contiguous' or not isinstance(shape, int) or m is None or m <= 0:
            return False
        if key not in self._nonneg or self._multiple.get(key, 1) % shape or m % shape:
            return False
        u = self._key_scalar(key)
        rid = op.get_result(0).id()
        if m & (m - 1) == 0:
            sr = self.b.sbini('and', u, m - 1) if remainder else \
                self.b.sbini('lshr', u, m.bit_length() - 1)
        else:
            q = self._scalar_udiv_const(u, m)
            sr = self.b.sbin('sub', u, self.b.sbini('mul', q, m)) if remainder else q
        self._uscalar[rid] = sr
        if remainder:
            self._offsets[rid] = ('contiguous', rid)
            self._v[rid] = self.b.vbin('add', self.b.splat(sr, dtype=elem), self.b.arange(),
                                       dtype=elem)
        else:
            self._offsets[rid] = ('uniform', rid)
            self._v[rid] = self.b.splat(sr, dtype=elem)
        return True

    # TRAP_USER code of a failed compiler-inserted assumption (doc/architecture_overview.md).
    ASSUME_TRAP_CODE = 0xA5A15

    def _contiguous_rem_dynamic(self, op, key, shape, elem):
        """`(u + arange(L)) % N` for a run-time N that is a multiple of the lane count L.

        With u a multiple of L and N a multiple of L (Triton says so for an argument: `tt.divisibility`, a
        multiple of 16 = L), 0 <= u and 0 < N, the L lanes never cross a multiple of N: the remainder is
        `u % N + arange`, still contiguous. The general lowering is a 32-step restoring loop of vector work
        for every register chunk (9 loops, 11k cycles in the prologue of a Hub FP8 matmul program).
        Here: ONE scalar remainder per (u, N) -- the chunks of one tensor are u + 16 c, so chunk c's
        remainder is chunk c-1's plus 16, minus N when that reaches N (N >= 16 and both are multiples of 16,
        so one subtraction is enough) -- and the vector is `splat + arange`.

        What the TTIR does not say is the sign: a program id is never negative, but the swizzled indices
        derived from it are only for a grid that matches the shape. The facts the result needs (0 <= u < 2^31
        and 0 < N < 2^31) are checked once, in scalar registers, and a failure raises TRAP_USER
        (ASSUME_TRAP_CODE) instead of reading with a negative index. TNCA_CONTIG_REM=0 = the lowering above.
        """
        b = self.b
        vlen = self.target.vlen

        def no(why):
            if os.environ.get('TNCA_DEBUG_REM'):
                print('divisible remainder refused:', why, 'key', key, 'uscalar', type(self._uscalar.get(key)).__name__,
                      'multiples', {k: v for k, v in self._multiple.items()})
            return False
        if os.environ.get('TNCA_CONTIG_REM', '1') == '0' or elem != 'i32' or shape != vlen:
            return no(f'type {elem} x {shape}')
        if self._multiple.get(key, 1) % shape:
            return no(f'dividend multiple {self._multiple.get(key, 1)}')
        dkind, dkey = self._offsets.get(op.get_operand(1).id(), (None, None))
        if dkind != 'uniform' or self._multiple.get(dkey, 1) % shape:
            return no(f'divisor {dkind} multiple {self._multiple.get(dkey, 1)}')
        s = self._uscalar.get(key)
        if isinstance(s, tuple) and s[0] == 'plus' and isinstance(s[2], int):
            base_key, start = s[1], s[2]
        elif not isinstance(s, tuple):
            base_key, start = key, 0
        else:
            return no('chunk start')
        if start < 0 or start % shape or self._multiple.get(base_key, 1) % shape:
            return no(f'start {start} or base multiple {self._multiple.get(base_key, 1)}')
        group = (base_key, dkey)
        # A flat dict, saved and restored by every region (a scalar made inside a loop body is not there after it).
        cache = self._rem_cache
        if (group, 'checked') not in cache:
            base_u, n = self._key_scalar(base_key), self._key_scalar(dkey)
            if base_u.kind != SCALAR or n.kind != SCALAR:
                return False
            bad = b.sbini('lshr', b.sbin('or', base_u, b.sbini('sub', n, 1)), 31)
            ok = self._control_label('assume_ok')
            b.branch_nz(b.scmp('eq', bad, b.const(0)), ok)
            # The trap sits in a loop that is never taken twice: window reuse (window_lifetime) accepts a
            # forward branch only around a loop, and this is the shape the fallback arm of `_x8_dot` has.
            once = self._copy_value(b.const(0))
            with b.loop(once, 1, self._control_label('assume_trap')):
                b._emit('trap', [], [], code=self.ASSUME_TRAP_CODE)
            b.label(ok)
            cache[group, 'checked'] = (base_u, n)
        base_u, n = cache[group, 'checked']

        def remainder_at(st):
            r = cache.get((group, st))
            if r is None:
                if st == 0:
                    r = self._scalar_divide(base_u, n, False, True, None)
                else:
                    t = b.sbini('add', remainder_at(st - shape), shape)
                    take = b.sbin('sub', b.const(0), b.scmp('geu', t, n))
                    r = b.sbin('sub', t, b.sbin('and', n, take))
                cache[group, st] = r
            return r
        sr = remainder_at(start)
        rid = op.get_result(0).id()
        vec = b.vbin('add', b.splat(sr, dtype=elem), b.arange(), dtype=elem)
        # The result stays an opaque data vector for the consumers (no `_offsets` entry): what the general
        # lowering made of it is what an address or a Sep2D built from it keeps being ('colvec'). `_x8_dot` is told
        # what it is, below.
        self._v[rid] = vec
        lane = start // shape
        if self._x8_possible and lane < vlen:
            rows = self._contig_rows.get(group)
            if rows is None:
                rows = self._contig_rows[group] = b.vmovi(0)
            b.vinsert(rows, lane, sr)
            self._contig_info[id(vec)] = (group, lane, sr)
        return True

    def _scalar_udiv_const(self, n, d):
        """floor(n / d) for 0 <= n < 2**32 and a constant d >= 2 (Granlund and
        Montgomery: a multiply by a reciprocal and two shifts)."""
        l = (d - 1).bit_length()
        m = ((1 << 32) * ((1 << l) - d)) // d + 1
        t1 = self.b.sbini('lshr', self.b.sbin('mul', n, self.b.const(m)), 32)
        t = self.b.sbin('add', t1, self.b.sbini('lshr', self.b.sbin('sub', n, t1), 1))
        return self.b.sbini('lshr', t, l - 1) if l > 1 else t

    def _scalar_divide(self, a, b, signed, remainder, divisor_const):
        """Scalar integer division in scalar registers (index_opt).

        The vector restoring loop ran for scalars too, 32 iterations of
        sixteen-lane work and an extract -- in every program of a matmul,
        which divides its program id twice. Here: a power-of-two or other
        constant divisor is shifts or a reciprocal multiply; otherwise a
        scalar restoring loop over 32 bits, skipped entirely when the
        divisor is 1 (Inductor's GROUP_M = 1 grid arithmetic).
        Truncating, as arith.divsi/remsi are; signed operands are divided
        as magnitudes and the signs put back. 32-bit operands only: the loop
        covers 32 bits.
        """
        b_ = self.b
        if signed:
            ma = b_.sbin('sub', b_.const(0), b_.scmp('lt', a, b_.const(0)))   # all ones if a < 0
            mb = b_.sbin('sub', b_.const(0), b_.scmp('lt', b, b_.const(0)))
            ua = b_.sbin('sub', b_.sbin('xor', a, ma), ma)
            ub = b_.sbin('sub', b_.sbin('xor', b, mb), mb)
        else:
            ua, ub = a, b
        if divisor_const is not None and divisor_const > 0:
            d = divisor_const
            if d & (d - 1) == 0:
                uq = b_.sbini('lshr', ua, d.bit_length() - 1)
            else:
                uq = self._scalar_udiv_const(ua, d)
            ur = b_.sbin('sub', ua, b_.sbini('mul', uq, d))
        else:
            uq, ur = b_.const(0), b_.const(0)
            uq = self._copy_value(uq)
            ur = self._copy_value(ur)
            done = self._control_label('sdiv_done')
            one = b_.scmp('eq', ub, b_.const(1))
            b_._emit('assign', [], [uq, ua])
            b_.branch_nz(one, done)
            b_._emit('assign', [], [uq, b_.const(0)])
            bit = self._restoring_start_scalar(ua, ub)
            loop = self._control_label('sdiv')
            b_.label(loop)
            digit = b_.sbini('and', b_.sbin('lshr', ua, bit), 1)
            r1 = b_.sbin('or', b_.sbini('shl', ur, 1), digit)
            take = b_.sbin('sub', b_.const(0), b_.scmp('geu', r1, ub))
            b_._emit('assign', [], [ur, b_.sbin('sub', r1, b_.sbin('and', ub, take))])
            b_._emit('assign', [], [uq, b_.sbin('or', uq,
                                               b_.sbin('and', b_.sbin('shl', b_.const(1), bit), take))])
            b_._emit('assign', [], [bit, b_.sbini('sub', bit, 1)])
            b_.branch_nz(b_.scmp('ge', bit, b_.const(0)), loop)
            b_.label(done)
        if not signed:
            return ur if remainder else uq
        if remainder:
            return b_.sbin('sub', b_.sbin('xor', ur, ma), ma)
        mq = b_.sbin('xor', ma, mb)
        return b_.sbin('sub', b_.sbin('xor', uq, mq), mq)

    def _op_arith_divsi(self, op):
        self._integer_division(op, True, False)

    def _op_arith_divui(self, op):
        self._integer_division(op, False, False)

    def _op_arith_remsi(self, op):
        self._integer_division(op, True, True)

    def _op_arith_remui(self, op):
        self._integer_division(op, False, True)

    def _op_arith_extsi(self, op):
        shape, src = _parse_type(str(op.get_operand(0).get_type()))
        _, dst = _parse_type(str(op.get_result(0).get_type()))
        if src == 'i1':
            self._extend_bool(op, signed=True)
            return
        if isinstance(shape, tuple):
            bits = int(src[1:])
            self._tile_binary(op, lambda xs, elem: self.b.vbin('ashr',
                self.b.vbin('shl', xs[0], self.b.vmovi(32-bits), dtype='i32'),
                self.b.vmovi(32-bits), dtype='i32'))
            return
        value = self._value(op.get_operand(0))
        if shape is None and dst == 'i64':
            if value.kind == VECTOR:
                value = self.b.vextract(value, 0)
            bits = int(src[1:])
            value = self.b.sbini('ashr', self.b.sbini('shl', value, 64-bits), 64-bits)
        elif dst == 'i64':
            raise Unsupported('a vector of 64-bit integers')
        self._v[op.get_result(0).id()] = value

    def _op_arith_extui(self, op):
        if _parse_type(str(op.get_operand(0).get_type()))[1] == 'i1':
            self._extend_bool(op, signed=False)
            return
        self._op_arith_trunci(op)

    def _extend_bool(self, op, signed):
        shape, _ = _parse_type(str(op.get_result(0).get_type()))
        true = -1 if signed else 1
        def extend(pred):
            return self.b.vselect(pred, self.b.vmovi(true), self.b.vmovi(0))
        if isinstance(shape, tuple):
            self._tile_binary(op, lambda xs, elem: extend(xs[0]))
        else:
            value = extend(self._value(op.get_operand(0)))
            if shape is None:
                value = self.b.vextract(value, 0)
                if signed:
                    value = self.b.sbini('ashr', self.b.sbini('shl', value, 32), 32)
            self._v[op.get_result(0).id()] = value

    def _op_arith_trunci(self, op):
        src = op.get_operand(0)
        shape, stype = _parse_type(str(src.get_type()))
        _, dtype = _parse_type(str(op.get_result(0).get_type()))
        if self._is_2d(op):
            bits = min(int(stype[1:]), int(dtype[1:]))
            self._tile_binary(op, lambda xs, elem: self.b.vbin(
                'and', xs[0], self.b.vmovi((1 << bits) - 1), dtype='i32'))
            return
        value = self._value(src)
        bits = min(int(stype[1:]), int(dtype[1:]))
        mask = (1 << bits) - 1
        if value.kind == SCALAR:
            value = self.b.sbin('and', value, self.b.const(mask))
        else:
            value = self.b.vbin('and', value, self.b.vmovi(mask))
        self._v[op.get_result(0).id()] = value

    def _op_tt_reshape(self, op):
        from .packed import shape, value
        import math
        src, dst = op.get_operand(0), op.get_result(0)
        dims, elem = shape(dst)
        tile = self._tiles.get(src.id())
        if tile is not None and tile.vector is not None and len(dims) == 1:
            # One value per row, taken from a register: back to that register.
            self._v[dst.id()] = tile.vector
            return
        if tile is not None and tuple(d for d in dims if d != 1) == tuple(
                d for d in (tile.rows, tile.cols) if d != 1):
            self._tiles[dst.id()] = tile
            return
        if math.prod(dims) > self.target.vlen:
            raise Unsupported(f'a reshape to {dims} wider than one vector')
        self._v[dst.id()] = value(self, src)
        self._packed.add(dst.id())

    def _op_tt_join(self, op):
        shape, elem = _parse_type(str(op.get_operand(0).get_type()))
        if not isinstance(shape, int) or shape * 2 > self.target.vlen:
            raise Unsupported('a join wider than one vector')
        a, b = [self._value(op.get_operand(i)) for i in range(2)]
        out = self.b.vmovi(0, dtype=elem)
        for i in range(shape):
            self.b.vinsert(out, 2*i, self.b.vextract(a, i))
            self.b.vinsert(out, 2*i+1, self.b.vextract(b, i))
        self._v[op.get_result(0).id()] = out
        self._packed.add(op.get_result(0).id())

    def _op_tt_bitcast(self, op):
        src, dst = op.get_operand(0), op.get_result(0)
        _, elem = _parse_type(str(dst.get_type()))
        if _pointee(elem):
            if src.id() in self._ptr_base:
                name, _ = self._ptr_base[src.id()]
                self._ptr_base[dst.id()] = (name, _pointee(elem))
                self._ptr_chain[dst.id()] = list(self._ptr_chain.get(src.id(), []))
            elif src.id() in self._ptr2d:
                name, _, off = self._ptr2d[src.id()]
                self._ptr2d[dst.id()] = (name, _pointee(elem), off)
            return
        shape, selem = _parse_type(str(src.get_type()))
        if isinstance(shape, tuple):
            # A tile reinterpreted (Inductor's select_one sums a float row
            # as integer bits). Same width, same registers: only the meaning
            # changes, so the rows are read as they are.
            if self._ELEM_BYTES.get(selem) != self._ELEM_BYTES.get(elem):
                raise Unsupported(f'a {selem} -> {elem} tile bitcast changes the element width')
            get = self._row_getter(src, shape[0], selem)
            self._tiles[dst.id()] = Tile('lazy', get, shape[0], shape[1], elem)
            return
        self._v[dst.id()] = self._value(src)

    def _op_arith_andi(self, op):
        self._binary(op, 'and')

    def _op_arith_ori(self, op):
        self._binary(op, 'or')

    def _op_arith_shrsi(self, op):
        self._binary(op, 'ashr')

    def _op_arith_shrui(self, op):
        self._binary(op, 'lshr')

    def _op_arith_shli(self, op):
        self._binary(op, 'shl')

    def _op_arith_maxsi(self, op):
        self._binary(op, 'max')

    def _op_arith_minsi(self, op):
        self._binary(op, 'min')

    def _op_arith_xori(self, op):
        self._binary(op, 'xor')

    def _op_arith_addf(self, op):
        fused = self._fused_add.pop(op.get_result(0).id(), None)
        if fused is not None:
            # `acc + tl.dot(a, b)`: the matrix unit already accumulated into
            # acc (_fuse_dot_add).
            self._tiles[op.get_result(0).id()] = fused
            return
        self._binary(op, 'add')

    def _op_arith_subf(self, op):
        self._binary(op, 'sub')

    def _op_arith_mulf(self, op):
        self._binary(op, 'mul')

    # MLIR has two maxima and they are not the same function. ISA sec 8.3
    # has both: `.prop` propagates a NaN operand, `.ieee` ignores it.
    # `tl.maximum` lowers to `arith.maximumf`, and `tl.max`/softmax to
    # `arith.maxnumf` through the reduction -- so getting these the wrong
    # way round shows up as a NaN that should have been eaten, or a
    # number where a NaN was owed.
    def _op_arith_maximumf(self, op):
        self._binary(op, 'max', fmm='prop')

    def _op_arith_minimumf(self, op):
        self._binary(op, 'min', fmm='prop')

    def _op_arith_maxnumf(self, op):
        self._binary(op, 'max', fmm='ieee')

    def _op_arith_minnumf(self, op):
        self._binary(op, 'min', fmm='ieee')

    def _op_arith_negf(self, op):
        self._unary_fp(op, 'neg')

    def _op_math_absf(self, op):
        self._unary_fp(op, 'abs')

    def _unary_fp(self, op, kind):
        if self._is_2d(op):
            self._tile_binary(op, lambda xs, e: self.b.vun(
                kind, xs[0], dtype=e))
            return
        _, elem, _bcast = self._float_shape(op)
        self.target.require('vector_fp32', f"emit a {elem} {kind}")
        self._v[op.get_result(0).id()] = self.b.vun(
            kind, self._vec(op.get_operand(0), elem), dtype=elem)

    # ---- two-dimensional blocks -------------------------------------------
    #
    # tiles.py explains why these do not lower one operation at a time:
    # `tt.expand_dims`, `tt.broadcast` and the `arith.muli` between them
    # have no meaning on this machine individually. What they add up to
    # does -- an affine index over (row, col) -- and that is what a
    # TensorMap describes. So they are tracked, not lowered, and the
    # `tt.load` at the end of the chain becomes a descriptor and a DMA.

    def _affine_of(self, value):
        """The affine index this TTIR value denotes, or None."""
        vid = value.id()
        if vid in self._affine:
            return self._affine[vid]
        k = self._scalar_const(vid)
        if k is not None:
            return Affine2D(const=k)
        pending = self._pending_const.get(vid)
        if pending is not None and pending[0] == 'vector':
            # A dense splat of one integer, which is a constant offset in
            # every lane. The bit pattern IS the value for an integer.
            _, iv, elem = pending
            if not elem.startswith('f'):
                return Affine2D(const=int(iv))
        return None

    def _op_tt_expand_dims(self, op):
        """`x[:, None]` or `x[None, :]`: which axis an iota runs along.

        This is the only place the row/column distinction enters. A
        `tt.make_range` is just 0..n; `expand_dims` is what says whether
        it indexes down the tile or across it.
        """
        src = op.get_operand(0)
        axis = op.get_int_attr('axis')
        tile = self._tiles.get(src.id())
        if tile is not None and tile.kind == 'col':
            # Already one value per row. `peak[:, None]` says exactly
            # that, so it is a rename.
            self._tiles[op.get_result(0).id()] = tile
            return
        kind, key = self._offsets.get(src.id(), (None, None))
        if self.large_tiles and kind not in ('arange', 'contiguous'):
            sep = self._sep_expand(src, op.get_int_attr('axis'))
            if sep is not None:
                self._sep[op.get_result(0).id()] = sep
                return
        if self.index_opt and kind == 'contiguous':
            # `u + arange` along the new axis: an index, not data. Taking it
            # apart lane by lane (below) turned a matmul template's rows into
            # sixteen extracts and its loads into gathers.
            dyn = [self._key_scalar(key)]
            self._affine[op.get_result(0).id()] = (
                Affine2D(row_stride=1, dynamic=dyn) if axis == 1
                else Affine2D(col_stride=1, dynamic=dyn))
            return
        if kind != 'arange' and src.id() in self._v:
            # A 1-D value of DATA, not an index. `peak[:, None]` makes
            # one value per row out of it and `q[None, :]` makes one row
            # repeated; the first takes the value's lanes apart with
            # `v.extract`, and the second does not have to.
            if axis == 0:
                shape, elem = _parse_type(
                    str(op.get_result(0).get_type()))
                v = self._value(src)
                self._tiles[op.get_result(0).id()] = Tile(
                    'lazy', lambda r: v, shape[0], shape[1], elem)
                return
            # `x[:, None]`: lane r of one register becomes the whole
            # of row r, which is `v.extract` (ISA 0x08) sixteen times
            # and then a broadcast of each.
            _, selem = _parse_type(str(src.get_type()))
            shape, _ = _parse_type(str(op.get_result(0).get_type()))
            col = self._vector_to_col(self._value(src), selem, shape[0])
            if self._equal_a_stage_enabled() and src.id() in self._uniform_vectors:
                col.equal_rows = True
            self._tiles[op.get_result(0).id()] = col
            return
        if kind != 'arange':
            inner = self._affine_of(src)
            if inner is None:
                raise Unsupported(
                    'tt.expand_dims of something that is not a range',
                    because='the importer recognises a 2-D index as an '
                            'affine function of the row and the column, '
                            'and only a range establishes which one an '
                            'axis is',
                    source='doc/isa/TNCA-ISA-v0.1.md sec 9D.3')
            self._affine[op.get_result(0).id()] = inner
            return
        # axis=1 makes the range vary down the rows; axis=0, across.
        self._affine[op.get_result(0).id()] = (
            Affine2D(row_stride=1) if axis == 1 else Affine2D(col_stride=1))

    def _op_tt_broadcast(self, op):
        """Stretching a 16x1 or 1x16 to 16x16 changes no index."""
        src = op.get_operand(0)
        rid = op.get_result(0).id()
        sshape, selem = _parse_type(str(src.get_type()))
        dshape, _ = _parse_type(str(op.get_result(0).get_type()))
        if sshape == 1 and isinstance(dshape, int):
            # tensor<1> -> tensor<N>: one element in every lane. Inductor
            # writes this for a per-row value in a reduction without an x
            # dimension (the row's offset, its mask, its reduced value).
            kind, key = self._offsets.get(src.id(), (None, None))
            if kind == 'uniform':
                self._offsets[rid] = ('uniform', key)
                self._v[rid] = self._value(src)
                return
            sc = self._uniform_scalar(src)
            if sc is not None:
                self._uscalar[rid] = sc
                self._offsets[rid] = ('uniform', rid)
                self._v[rid] = self.b.splat(sc, dtype=selem)
                return
            v = self._value(src)
            if getattr(v, 'kind', None) == PRED:
                lane = self.b.vextract(self.b.vselect(v, self.b.vmovi(1), self.b.vmovi(0)), 0)
                self._v[rid] = self.b.vcmp('ne', self.b.splat(lane), self.b.vmovi(0))
            else:
                self._v[rid] = self.b.splat(self.b.vextract(v, 0, dtype=selem), dtype=selem)
            return
        if self.large_tiles and src.id() in self._sep:
            self._sep[rid] = self._sep[src.id()]
            return
        tile = self._tiles.get(src.id())
        if tile is not None:
            shape, elem = _parse_type(str(op.get_result(0).get_type()))
            replicated = self._rows_replicated(src)
            if tile.kind == 'col':
                # One value per row, stretched across the row.
                get = self._tile_row_getter(tile, elem)
                self._tiles[rid] = Tile('lazy', get, shape[0], shape[1],
                                        elem, replicated=replicated, equal_rows=tile.equal_rows and self._equal_a_stage_enabled())
                return
            if tile.cols == 1 and shape[1] > 1 and not replicated:
                # A loaded [R, 1] has data only in lane zero of each
                # physical row. Changing its declared width would leave
                # zeroes in every other lane, unlike a semantic broadcast.
                # So does anything not proven replicated (Tile.replicated).
                self._column_broadcasts['lane0'] += 1
                get = self._tile_row_getter(tile, elem)
                def row(r):
                    value = get(0 if tile.rows == 1 else r)
                    if elem == 'i1':
                        value = self.b.vselect(value, self.b.vmovi(1), self.b.vmovi(0))
                        lane = self.b.vextract(value, 0)
                        return self.b.vcmp('ne', self.b.splat(lane), self.b.vmovi(0))
                    return self.b.splat(self.b.vextract(value, 0, dtype=elem), dtype=elem)
                self._tiles[rid] = Tile('lazy', row, shape[0], shape[1], elem,
                                        replicated=True, equal_rows=tile.equal_rows and self._equal_a_stage_enabled())
                return
            if tile.cols == 1 and shape[1] > 1:
                # Every lane already holds the row's value: the rows are the
                # broadcast, renamed as they are.
                self._column_broadcasts['replicated'] += 1
            if tile.rows == shape[0]:
                self._tiles[rid] = Tile(tile.kind, tile.handle, shape[0],
                                        shape[1], tile.dtype, replicated=replicated,
                                        equal_rows=tile.equal_rows and self._equal_a_stage_enabled(),
                                        row_vector=tile.row_vector if tile.cols == 1 else None)
                return
            if tile.rows == 1:
                # `q[None, :]` stretched down the tile: every row is the
                # same vector, so one register is named sixteen times
                # rather than copied sixteen times.
                get = self._tile_row_getter(tile)
                self._tiles[rid] = Tile('lazy', lambda r: get(0), shape[0],
                                        shape[1], tile.dtype, replicated=replicated,
                                        equal_rows=self._equal_a_stage_enabled())
                return
            raise Unsupported(
                f"a broadcast from {tile.rows} rows to {shape[0]}",
                because='only a single row stretches down a tile without '
                        'moving data')
        aff = self._affine_of(src)
        if aff is not None:
            self._affine[rid] = aff
            return
        if src.id() in self._ptr2d:
            self._ptr2d[rid] = self._ptr2d[src.id()]
            return
        raise Unsupported(
            'tt.broadcast of a value that is neither an index nor a pointer',
            because='a broadcast of DATA would have to replicate a vector '
                    'register across a tile, which is a real data movement '
                    'and not the index bookkeeping this recognises')

    # ---- separable 2-D indices (extended lowering) -------------------------
    def _sep_of(self, value):
        """The Sep2D a 2-D integer value denotes, or None."""
        sep = self._sep.get(value.id())
        if sep is not None:
            return sep
        aff = self._affine_of(value)
        return Sep2D.from_affine(aff) if aff is not None else None

    def _sep_expand(self, src, axis):
        """`v[:, None]` / `v[None, :]` of a 1-D integer value that is data
        (a remainder, a gathered index): its lanes become the rows or the
        columns of a separable index."""
        _shape, elem = _parse_type(str(src.get_type()))
        if not elem.startswith('i') or elem in ('i1', 'i64'):
            return None
        sc = self._uniform_scalar(src)
        if sc is not None:
            return Sep2D([('one', None, 1, (sc,))])
        try:
            v = self._value(src)
        except Unsupported:
            return None
        if getattr(v, 'kind', None) != VECTOR:
            return None
        return Sep2D([('rowvec' if axis == 1 else 'colvec', v, 1, ())])

    def _sep_factor(self, q):
        """A scalar-only Sep2D as (int, runtime factors)."""
        if len(q.terms) == 1:
            _kind, _v, k, scalars = q.terms[0]
            return k, scalars
        total = _SepEmitter(self).scalar(q, 0)
        return (total, ()) if isinstance(total, int) else (1, (total,))

    def _try_sep(self, op, kind):
        shape, _elem = _parse_type(str(op.get_result(0).get_type()))
        if not isinstance(shape, tuple) or kind not in ('add', 'sub', 'mul'):
            return False
        x, y = op.get_operand(0), op.get_operand(1)
        involved = x.id() in self._sep or y.id() in self._sep
        if not involved and kind != 'mul':
            return False
        a, b = self._sep_of(x), self._sep_of(y)
        if a is None or b is None:
            return False
        rid = op.get_result(0).id()
        if kind == 'add':
            self._sep[rid] = a.plus(b)
            return True
        if kind == 'sub':
            self._sep[rid] = a.plus(b.scaled(-1))
            return True
        for p, q in ((a, b), (b, a)):
            if q.scalar_only() and q.terms:
                if not involved and not any(t[3] for t in q.terms):
                    return False        # an affine index times a constant: Affine2D's
                k, scalars = self._sep_factor(q)
                self._sep[rid] = p.scaled(k, scalars)
                return True
        return False

    def _try_sep_addptr(self, rid, base, offs):
        add = self._sep.get(offs.id())
        prev = self._ptr2d.get(base.id())
        if add is None and not (prev is not None and isinstance(prev[2], Sep2D)):
            return False
        if prev is None:
            spec = self._ptr_base.get(base.id())
            if spec is None:
                return False
            name, elem = spec
            acc = Sep2D()
        else:
            name, elem, acc = prev
            if isinstance(acc, Affine2D):
                acc = Sep2D.from_affine(acc)
            elif not isinstance(acc, Sep2D):
                return False
        if add is None:
            add = self._sep_of(offs)
            if add is None:
                return False
        self._ptr2d[rid] = (name, elem, acc.plus(add))
        return True

    def _sep_address(self, em, base, sep, r, esize):
        off = em.scalar(sep, r, scale=esize)
        if isinstance(off, int):
            return base if off == 0 else self.b.sbini('add', base, off)
        return self.b.sbin('add', base, off)

    def _sep_address_imm(self, em, base, sep, r, esize):
        """(register, immediate byte offset) of row r: the part of the address that is a compile-time constant (the
        column chunk's offset, the row's `r * stride` when that is a number) goes into the load / store's `[Sa, #imm]`
        instead of an `s.addi` per vector, so the chunks of one row share the register (R42 fp8b;
        TNCA_SEP_IMM=0 restores the separate add)."""
        if os.environ.get('TNCA_SEP_IMM', '1') == '0':
            return self._sep_address(em, base, sep, r, esize), 0
        total, const = em.scalar(sep, r, scale=esize, split=True)
        if not 0 <= const <= 32767:
            at = base if total is None else self.b.sbin('add', base, total)
            return (at if not const else self.b.sbini('add', at, const)), 0
        return (base if total is None else self.b.sbin('add', base, total)), const

    def _sep_load(self, op, name, elem, sep, shape):
        """A 2-D load through a separable index: per row, one scalar address,
        then a predicated vector load (contiguous lanes) or a gather."""
        rows, cols = shape
        esize = self._ELEM_BYTES[elem]
        em = _SepEmitter(self)
        base = self._arg_value(name)
        lanes = em.lanes(sep)
        if lanes is not None:
            self.target.require('gather_scatter', 'emit v.ld.gather')
        get_mask = (self._row_getter(op.get_operand(1), rows, 'i1')
                    if op.get_num_operands() > 1 else (lambda r: None))
        other = self._const.get(op.get_operand(2).id(), 0) if op.get_num_operands() > 2 else 0
        size = _load_suffix(_SIZE_SUFFIX[esize], elem)

        loads = getattr(self, '_sep_loads', None)
        if loads is None:
            loads = self._sep_loads = {}
        loads[op.get_result(0).id()] = (name, elem, sep)

        def row(r):
            if lanes is None:
                at, imm = self._sep_address_imm(em, base, sep, r, esize)
                mask = self._shape_mask(cols, get_mask(r))
                return self.b.load(at, mask=mask, other=other, dtype=elem, size=size, offset=imm)
            at = self._sep_address(em, base, sep, r, esize)
            mask = self._shape_mask(cols, get_mask(r))
            return self.b.gather(at, lanes, mask=mask, other=other, dtype=elem, size=size)
        if (self._equal_rows_enabled()
                and not any(t[0] in ('row', 'rowvec') for t in sep.row_terms())
                and (op.get_num_operands() < 2 or self._equal_rows(op.get_operand(1)))):
            # Addresses and masks are identical, so one immutable TTIR load
            # result represents every row.  No model or kernel name is used.
            one = row(0)
            return self._equal_row_tile(one, rows, cols, elem)
        if self._deferrable(op):
            return Tile('lazy', row, rows, cols, elem)
        return self._materialise(row, rows, cols, elem)

    def _sep_store(self, op, name, elem, sep, shape, tile):
        rows, cols = shape
        esize = self._ELEM_BYTES[elem]
        em = _SepEmitter(self)
        base = self._arg_value(name)
        lanes = em.lanes(sep)
        if lanes is not None:
            self.target.require('gather_scatter', 'emit v.st.scatter')
        get = self._tile_row_getter(tile)
        get_mask = (self._row_getter(op.get_operand(2), rows, 'i1')
                    if op.get_num_operands() > 2 else (lambda r: None))
        for r in range(rows):
            v = get(r)
            if elem != tile.store:
                v = self.b.vcvt(tile.store, elem, v)
            if lanes is None:
                at, imm = self._sep_address_imm(em, base, sep, r, esize)
                mask = self._shape_mask(cols, get_mask(r))
                self.b.store(at, v, mask=mask, size=_SIZE_SUFFIX[esize], offset=imm)
            else:
                at = self._sep_address(em, base, sep, r, esize)
                mask = self._shape_mask(cols, get_mask(r))
                self.b.scatter(at, lanes, v, mask=mask, size=_SIZE_SUFFIX[esize])

    # ---- the swapped FP8 dot (extended lowering) ---------------------------
    def _ttir_def(self, value):
        return self._value_def.get(value.id())

    def _row_index(self, v):
        """(c, [scalar TTIR values]) with v[r] = r + c + sum(scalars) down the
        rows of a [R, 1]/[R, C] or 1-D index, or None."""
        d = self._ttir_def(v)
        if d is None:
            return None
        name = d.get_name()
        if name == 'tt.make_range':
            return (d.get_int_attr('start') or 0, [])
        if name == 'tt.broadcast' or (name == 'tt.expand_dims' and d.get_int_attr('axis') == 1):
            return self._row_index(d.get_operand(0))
        if name == 'arith.addi':
            for x, y in ((d.get_operand(0), d.get_operand(1)), (d.get_operand(1), d.get_operand(0))):
                ri, u = self._row_index(x), self._uniform_index(y)
                if ri is not None and u is not None:
                    return (ri[0] + u[0], ri[1] + u[1])
        return None

    def _uniform_index(self, v):
        """(c, [scalar TTIR values]) for an integer tensor equal everywhere."""
        k = self._scalar_const(v.id())
        if k is not None:
            return (k, [])
        pending = self._pending_const.get(v.id())
        if pending is not None and pending[0] in ('tile', 'vector') and str(pending[2]).startswith('i'):
            return (int(pending[1]), [])
        d = self._ttir_def(v)
        if d is None:
            return None
        name = d.get_name()
        if name == 'tt.splat':
            src = d.get_operand(0)
            k = self._scalar_const(src.id())
            return (k, []) if k is not None else (0, [src])
        if name in ('tt.broadcast', 'tt.expand_dims'):
            return self._uniform_index(d.get_operand(0))
        if name == 'arith.addi':
            x, y = (self._uniform_index(d.get_operand(i)) for i in (0, 1))
            if x is not None and y is not None:
                return (x[0] + y[0], x[1] + y[1])
        return None

    def _row_limit(self, load):
        """For a load masked by `row < bound` (any broadcast of it), the
        scalar L with row r valid iff r < L; 'all' when unmasked; None when
        the mask is anything else or `other` is not zero."""
        if load.get_num_operands() < 2:
            return 'all'
        if load.get_num_operands() > 2:
            other = load.get_operand(2)
            val = self._const.get(other.id())
            if val is None:
                oid = other.id()
                pend = (self._pending_const.get(oid) or
                        self._pending_const.get(('register-chunk', oid, 0)) or
                        self._pending_const.get(('register-row-chunk', oid, 0, 0)))
                val = pend[1] if pend is not None else self._constant_value(self._ttir_def(other))
            try:
                if float(val) != 0.0:
                    self._swap_no(('limit', 11)); return None
            except (TypeError, ValueError):
                self._swap_no(('limit', 12, repr(val), other.id() in self._pending_const)); return None
        m = load.get_operand(1)
        d = self._ttir_def(m)
        while d is not None and d.get_name() == 'tt.broadcast':
            m = d.get_operand(0)
            d = self._ttir_def(m)
        if d is None or d.get_name() != 'arith.cmpi':
            self._swap_no(('limit', 2)); return None
        pred = d.get_int_attr('predicate')
        if pred not in (2, 3):                    # slt, sle
            self._swap_no(('limit', 3)); return None
        ri, bound = self._row_index(d.get_operand(0)), self._uniform_index(d.get_operand(1))
        if ri is None or bound is None:
            self._swap_no(('limit', 4)); return None
        limit = self._const_scalar(bound[0] - ri[0] + (1 if pred == 3 else 0))
        for x in bound[1]:
            limit = self.b.sbin('add', limit, self._value(x))
        for x in ri[1]:
            limit = self.b.sbin('sub', limit, self._value(x))
        return limit

    def _swapped_dot(self, op):
        """`tl.dot(a, b)` with FP8 operands, b a K-contiguous tile in memory
        (a weight W[n, k] read as b[k, n]) and a computed: as C^T = B^T A^T.

        A column-major FP8 B has no transposed transfer (the engine's
        transposed write is 16-bit only), so as an MMA B operand it is one
        gather and one byte store per K row. As the A operand of the
        transposed product, each of its sixteen rows is one contiguous
        64-byte vector load -- a fragment row is one register. A, computed
        in the vector unit anyway, is scattered into the B-operand layout.
        Every product is exact and each column of C^T accumulates in
        ascending K, so C^T is C transposed bit for bit (sec 9C.1); it is
        written back transposed into scratch rows. Returns False to leave
        the dot to the ordinary lowering.
        """
        a_val, b_val, c_val = (op.get_operand(i) for i in range(3))
        (m, k), ae = _parse_type(str(a_val.get_type()))
        (k2, n), be = _parse_type(str(b_val.get_type()))
        vlen = self.target.vlen
        if (ae != be or ae not in _FP8_FORMATS or m != vlen or k != k2 or k <= vlen
                or n % vlen):
            return self._swap_no(1)
        cz = self._pending_const.get(c_val.id()) or \
            self._pending_const.get(('register-chunk', c_val.id(), 0))
        if cz is None or float(cz[1]) != 0.0:
            return self._swap_no('c')
        # K32 steps: an A^T and a B^T fragment of eight registers each, so the
        # two windows leave 48 vector registers to everything else.
        steps = [int(x[1:]) for x in self.target.mma['k_steps']
                 if k % int(x[1:]) == 0 and int(x[1:]) <= 32]
        if not steps:
            return self._swap_no(2)
        step = max(steps)
        load = self._ttir_def(b_val)
        if load is None or load.get_name() != 'tt.load' or \
                len(self._value_users.get(b_val.id(), [])) != 1:
            return self._swap_no(3)
        nchunks, kchunks = n // vlen, k // vlen
        loads = getattr(self, '_sep_loads', {})

        def b_sep(rc, j):
            vid = ('register-row-chunk', b_val.id(), rc, j) if n > vlen else \
                ('register-row-chunk', b_val.id(), rc, 0)
            return loads.get(vid)
        seps = {(rc, j): b_sep(rc, j) for rc in range(kchunks) for j in range(nchunks)}
        if any(v is None for v in seps.values()):
            return self._swap_no(4)
        for (_rc, _j), (_name, _elem, sep) in seps.items():
            if any(t[0] == 'rowvec' or (t[0] == 'row' and (t[2] != 1 or t[3])) for t in sep.row_terms()):
                return self._swap_no(5)
            if not any(t[0] == 'row' for t in sep.row_terms()):
                return self._swap_no(6)
        a_parts = [self._tiles.get(('register-chunk', a_val.id(), c)) for c in range(kchunks)]
        if any(p is None for p in a_parts):
            return self._swap_no(7)
        limit = self._row_limit(load)
        if limit is None:
            return self._swap_no(8)
        if (self.target.has('tensor_transpose_8bit')
                and self._x8_dot(op, seps, a_parts, limit, ae, m, k, n, step)):
            return True
        b = self.b
        em = _SepEmitter(self)
        name = seps[(0, 0)][0]
        base = self._arg_value(name)
        self.b.comment(f"tl.dot {m}x{k} by {k}x{n} FP8 as (B^T A^T)^T: B^T rows are "
                       "contiguous loads, A is scattered into the MMA B operand")
        lane_vecs = [em.lanes(seps[(0, j)][2]) for j in range(nchunks)]
        lane16 = b.vbin('mul', b.arange(), b.splat(b.const(16), dtype='i32'), dtype='i32')
        # A B^T fragment row is `step` bytes: W words, R rows a register.
        words = step // 4
        per_reg = vlen // words
        lane4 = b.vbin('shl', b.vbin('and', b.arange(), b.vmovi(words - 1), dtype='i32'),
                       b.vmovi(2), dtype='i32')
        sub_rows = [None] if per_reg == 1 else [
            b.vcmp('eq', b.vbin('lshr', b.arange(), b.vmovi(words.bit_length() - 1), dtype='i32'),
                   b.vmovi(q)) for q in range(per_reg)]
        accs = []
        for j in range(nchunks):
            acc = b.accumulator(name=f"acc{len(self.kernel.accumulators)}")
            b.acc_zero(acc)
            accs.append(acc)
        col_addr = {}
        for s0 in range(0, k, step):
            # A^T for this K step: element (k, m) at k*16 + m.
            at_addr = self._spill_region(step * vlen)
            for c in range(step // vlen):
                part = a_parts[s0 // vlen + c]
                get = self._tile_row_getter(part)
                for r in range(vlen):
                    v = get(r)
                    if part.store != ae:
                        v = b.vcvt(part.store, ae, v)
                    b.scatter(b.sbini('add', at_addr, c * vlen * vlen + r), lane16, v, size='b')
            b.fence()
            at_win = self._window_for(step, vlen, ae)
            for i in range(at_win.length):
                b.window_put(at_win, i, b.load(at_addr if i == 0 else b.sbini('add', at_addr, i * 64),
                                               dtype='i32', size='w'))
            at_tile = Tile('window', at_win, step, vlen, ae)
            # Rows s0 .. s0+step of the block that the mask keeps: whole words
            # load, a partial last word is masked to its bytes.
            if limit == 'all':
                wmask = keep = None
            else:
                valid = b.sbini('add', limit, -s0)
                d = b.vbin('sub', b.splat(valid, dtype='i32'), lane4, dtype='i32')
                wmask = b.vcmp('gt', d, b.vmovi(0))
                t = b.vbin('min', b.vbin('max', d, b.vmovi(0), dtype='i32'), b.vmovi(4), dtype='i32')
                part_bits = b.vbin('sub', b.vbin('shl', b.vmovi(1),
                                                 b.vbin('shl', t, b.vmovi(3), dtype='i32'), dtype='i32'),
                                   b.vmovi(1), dtype='i32')
                keep = b.vselect(b.vcmp('ge', t, b.vmovi(4)), b.vmovi(-1), part_bits)
            for j in range(nchunks):
                _name, _elem, sep = seps[(s0 // vlen, j)]
                row0 = em.scalar(Sep2D(sep.row_terms()), 0, scale=1)
                start = base if row0 == 0 else (b.sbini('add', base, row0) if isinstance(row0, int)
                                               else b.sbin('add', base, row0))
                bt_win = self._window_for(vlen, step, ae)
                lv = lane_vecs[j]
                for i in range(bt_win.length):
                    v = None
                    for q in range(per_reg):
                        row = i * per_reg + q
                        at = b.sbin('add', start, b.vextract(lv, row)) if lv is not None else \
                            (start if row == 0 else b.sbini('add', start, row))
                        if q:
                            # lane l of this register reads word l - q*W of the row
                            at = b.sbini('add', at, -4 * words * q)
                        mask = sub_rows[q]
                        if wmask is not None:
                            mask = wmask if mask is None else b.pbin('and', mask, wmask)
                        part = b.load(at, mask=mask, other=0, dtype='i32', size='w')
                        v = part if v is None else b.vbin('or', v, part, dtype='i32')
                    if keep is not None:
                        v = b.vbin('and', v, keep, dtype='i32')
                    b.window_put(bt_win, i, v)
                self._mma_into(accs[j], Tile('window', bt_win, vlen, step, ae), at_tile)
        for j, acc in enumerate(accs):
            off = self._take_scratch(vlen * vlen * 4)
            addr = b.sbini('add', self._scratch_base(), off)
            for i in range(vlen):
                b.scatter(addr if i == 0 else b.sbini('add', addr, 4 * i), lane16,
                          b.acc_read(acc, b.const(i)), size='w')
            b.fence()
            rid = ('register-chunk', op.get_result(0).id(), j) if n > vlen else op.get_result(0).id()
            self._tiles[rid] = Tile('spilled', off, vlen, vlen, 'f32')
        self._swapped_dots = getattr(self, '_swapped_dots', 0) + 1
        return True

    def _x8_dot(self, op, seps, a_parts, limit, ae, m, k, n, step):
        """The same FP8 dot as `_swapped_dot` -- a computed A, a K-contiguous
        B (W[n, k] read as b[k, n]) -- on an engine with the 1-byte
        transposed write (R41 X8, `tensor_transpose_8bit`), as C = A B.

        W's rows are a plain tile U[n, k] (row stride S, contiguous); the
        engine writes it transposed, which is the MMA B fragment, one
        `t.ld.async.b.t` per K step and column chunk. A goes into the A
        window row by row (contiguous byte stores, no scatter), and C comes
        out of the accumulators row by row. Every product is exact and each
        column accumulates in ascending K, exactly as in the swapped form,
        so the result is bit for bit the same.

        A chunk is one transfer only when its 16 column indices are c..c+15:
        the index is data (`offs_bn % N` wraps in the last block), so that is
        checked at run time, once per call and per chunk; a chunk that wraps
        gathers its K rows into scratch instead (a guarded loop) and moves
        that tile plainly. Masked K rows read as zero either way (extent /
        masked gather). Returns False -- before emitting anything the
        swapped form would not -- when the index is not of that form.
        """
        b, vlen = self.b, self.target.vlen
        if step % vlen or k % step:
            return False
        nchunks = n // vlen
        em = _SepEmitter(self)
        # W[n, k] with n a column index vector times one row stride S.
        lane = seps[(0, 0)][2].lane_terms()
        if len(lane) != 1 or lane[0][0] != 'colvec':
            return self._swap_no('x8 lanes')
        cols = []
        for j in range(nchunks):
            t = seps[(0, j)][2].lane_terms()
            if (len(t) != 1 or t[0][0] != 'colvec'
                    or em._fold(t[0][2], t[0][3]) != em._fold(lane[0][2], lane[0][3])):
                return self._swap_no('x8 lanes')
            cols.append(t[0][1])
        name = seps[(0, 0)][0]
        base = self._arg_value(name)
        stride = em._factor(lane[0][2], lane[0][3])         # W's row stride, bytes
        # Everything a branch arm uses is computed here, before any branch:
        # the importer's index caches must not hand an arm a value the other
        # arm defined.
        # Row 0 of chunk (rc, j) must be row 0 of chunk (0, 0) plus rc*vlen,
        # symbolically (the swapped form assumes the same of its rows).
        def terms(sep):
            out = {}
            for kind, v, c, sc in sep.row_terms():
                c, sc = em._fold(c, sc)                      # known scalars are numbers
                key = (kind, id(v), tuple(sorted(id(x) for x in sc)))
                out[key] = out.get(key, 0) + c
            return out
        t00 = terms(seps[(0, 0)][2])
        for rc in sorted({s0 // vlen for s0 in range(0, k, step)}):
            for j in range(nchunks):
                t = terms(seps[(rc, j)][2])
                diff = {key: t.get(key, 0) - t00.get(key, 0) for key in set(t) | set(t00)}
                one = ('one', id(None), ())
                if any(c for key, c in diff.items() if key != one) or diff.get(one, 0) != rc * vlen:
                    return self._swap_no(f'x8 rows {rc},{j}: {diff}')
        import os as _os
        # Chunks whose column vectors the lowering made as `splat(r) + arange` with r a scalar known here
        # (_contiguous_rem_dynamic: u and N multiples of 16, checked once in the prologue) are contiguous by
        # construction: the per-call check and the gather arm below are not emitted.
        infos = [self._contig_info.get(id(v)) for v in cols]
        static_affine = (self.index_opt and _os.environ.get('TNCA_X8_STATIC_AFFINE', '1') != '0'
                         and all(i is not None and i[0] in self._contig_rows for i in infos)
                         and len({i[0] for i in infos}) == 1)
        if static_affine:
            lane_vecs = None
        else:
            lane_vecs = [em.lanes(seps[(0, j)][2]) for j in range(nchunks)]
            if any(lv is None for lv in lane_vecs):
                return False
        self.b.comment(f"tl.dot {m}x{k} by {k}x{n} FP8, B as W's rows written transposed "
                       "by the engine (ISA sec 9E, tensor_transpose_8bit)")
        r00 = em.scalar(Sep2D(seps[(0, 0)][2].row_terms()), 0, scale=1)

        def at(off):
            return base if off == 0 else (b.sbini('add', base, off) if isinstance(off, int)
                                          else b.sbin('add', base, off))
        scratch = self._scratch_base()
        lane_spill = None
        if (not static_affine and self.target.has('matrix_dp')
                and _os.environ.get('TNCA_X8_SPILL_LANES', '1') != '0'):
            # Fallback gather indices are only used in the slow arm. Keep
            # them in scratch while descriptor transfers and MMA overlap.
            lane_spill = []
            for lane_vec in lane_vecs:
                off = self._take_scratch(vlen * 4)
                b.store(b.sbini('add', scratch, off), lane_vec, size='w')
                lane_spill.append(off)
            b.fence()
        # Run-time check, once per call: chunk j's lanes are column indices
        # c_j + lane (W rows c_j .. c_j+15, so one transfer at row c_j) --
        # false where `offs_bn % N` wraps inside the chunk. Lane j of `oks`
        # says so, lane j of `rows` is c_j.
        if static_affine:
            # `rows` was filled in the prologue, lane = chunk position of the tensor (never changes in the loop).
            rows, row_lane = self._contig_rows[infos[0][0]], [i[1] for i in infos]
            # A negative remaining K reads nothing (every row masked): an extent of 0 does the same.
            extent = k if limit == 'all' else b.sbin('max', limit, b.const(0))
        else:
            oks, rows = b.vmovi(0), b.vmovi(0)
            ramp = b.arange()
            ok_lim = None if limit == 'all' else b.scmp('ge', limit, b.const(0))
            for j, v in enumerate(cols):
                c0 = b.vextract(v, 0)
                d = b.vbin('sub', v, b.vbin('add', b.splat(c0, dtype='i32'), ramp, dtype='i32'), dtype='i32')
                ok = b.sbin('and', b.scmp('eq', b.reduce('or', d, dtype='i32'), b.const(0)),
                            b.scmp('ge', c0, b.const(0)))
                if ok_lim is not None:
                    ok = b.sbin('and', ok, ok_lim)
                b.vinsert(oks, j, ok)
                b.vinsert(rows, j, c0)
            row_lane = list(range(nchunks))
            extent = k if limit == 'all' else limit
        desc = self._build_descriptor(
            base=at(r00), elem=ae, extents=[self._OPEN_EXTENT, extent],
            byte_strides=[stride, 1], block_shape=[vlen, step],
            what="W's rows for a transposed FP8 B", check=isinstance(stride, int))
        lookahead = 0 if _os.environ.get('TNCA_X8_PIPELINE', '1') == '0' else 1
        # Two outstanding fallback transfers must not read the same scratch
        # tile while the next gather overwrites it. A slot is reused only
        # after its preceding transfer has been waited on.
        fill_count = 2 if lane_spill is not None and lookahead else 1
        fill_offs = [self._take_scratch(step * vlen) for _ in range(fill_count)] if not static_affine else []
        fill_descs = [self._build_descriptor(
            base=b.sbini('add', scratch, off), elem=ae, extents=[step, vlen], byte_strides=[vlen, 1],
            block_shape=[step, vlen], what='the gathered fallback B tile') for off in fill_offs]
        accs = []
        for j in range(nchunks):
            acc = b.accumulator(name=f"acc{len(self.kernel.accumulators)}")
            b.acc_zero(acc)
            accs.append(acc)
        def issue(s0, j, slot):
            """Everything that makes B(s0, j) arrive, up to and including the
            commands, and none of the wait: the fallback gather arm when the
            chunk's rows are not affine, then both predicated transfers on one
            barrier. Returns the window and the token to wait on."""
            b_win = self._window_for(step, vlen, ae)
            if static_affine:
                bar = b.barrier(name=f"fill{len(self.kernel.barriers)}")
                tok = b.barrier_arm(bar, arrivals=0, ops=1)
                b.dma_load(b_win, desc.value, [b.vextract(rows, row_lane[j]), b.const(s0)], tok,
                           dtype=ae, transpose=True)
                return b_win, tok
            # Fallback, skipped when the rows are affine: B[kk, :] is one
            # byte gather of W's column kk into scratch, then a plain
            # tile transfer. Both transfers are issued, each predicated
            # (a predicated-off command completes, ISA sec 9A.3).
            ok = b.vextract(oks, j)
            done = self._control_label('x8dot_done')
            b.branch_nz(ok, done)
            kk = self._copy_value(b.const(0))
            fallback_lanes = (b.load(b.sbini('add', scratch, lane_spill[j]), dtype='i32', size='w')
                              if lane_spill is not None else lane_vecs[j])
            # The arm's scalars are formed inside it, so none is live
            # across the whole dot.
            row = at(r00) if s0 == 0 else b.sbini('add', at(r00), s0)
            fill = b.sbini('add', scratch, fill_offs[slot])
            with b.loop(kk, step, self._control_label('x8dot_row')):
                src = b.sbin('add', row, kk)
                mask = None
                if limit != 'all':
                    left = b.sbin('sub', b.sbini('add', limit, -s0), kk)
                    mask = b.vcmp('gt', b.splat(left, dtype='i32'), b.vmovi(0))
                g = b.gather(src, fallback_lanes, mask=mask, other=0, dtype='i32', size='b')
                b.store(b.sbin('add', fill, b.sbini('shl', kk, (vlen - 1).bit_length())), g, size='b')
                b.fence()
            b.label(done)
            bar = b.barrier(name=f"fill{len(self.kernel.barriers)}")
            tok = b.barrier_arm(bar, arrivals=0, ops=2)
            fast_p = b.vcmp('ne', b.splat(ok, dtype='i32'), b.vmovi(0))
            slow_p = b.vcmp('eq', b.splat(ok, dtype='i32'), b.vmovi(0))
            b.dma_load(b_win, fill_descs[slot].value, [b.const(0), b.const(0)], tok, dtype=ae, mask=slow_p)
            b.dma_load(b_win, desc.value, [b.vextract(rows, row_lane[j]), b.const(s0)], tok,
                       dtype=ae, transpose=True, mask=fast_p)
            return b_win, tok

        # Software pipeline over the (K step, column chunk) sequence: the
        # transfers of item i+1 are issued before item i is waited on and
        # multiplied, so the engine moves the next B while the matrix unit
        # works on this one. Items are independent (own window, own barrier);
        # the accumulation order into each accumulator is unchanged, so the
        # result is bit for bit that of the serial order.
        items = [(s0, j) for s0 in range(0, k, step) for j in range(nchunks)]
        pending = {}
        a_tile = None
        all_a_rows_equal = True
        # MMA overlap (R42 fp8): every command used to be awaited the moment it was issued, so the matrix unit's
        # latency (about 1.4 x its 128 busy cycles for a 16x16x32 FP8 command) was a stall with nothing in it, 32
        # times per 128-wide K block. With the overlap the wait of command i is placed after the issue of command
        # i+1 (the window of i-1 is then free for the next transfer) and the staging of the NEXT K step's A rows, which
        # does not depend on any matrix result, is emitted between the commands. Same commands, same operands, same
        # accumulation order per accumulator: bit for bit the serial result. TNCA_X8_MMA_OVERLAP=0 = the serial form.
        overlap = lookahead and _os.environ.get('TNCA_X8_MMA_OVERLAP', '1') != '0'

        def stage_a(s0):
            """A for K step s0, row-major (element (m, k) at m*step + k), as (emitters, finish): one emitter per
            (column chunk, row) writes a row's bytes to scratch, `finish` fences, hands the scratch to an A window and
            returns its Tile. The serial path runs them back to back, the overlap path spreads the emitters of the
            next step over the commands of this one."""
            nonlocal all_a_rows_equal
            rc = s0 // vlen
            a_addr = self._spill_region(step * vlen)
            repeated_rows = (self._equal_a_stage_enabled()
                             and step <= 64 and 64 % step == 0
                             and all(a_parts[rc + c].equal_rows for c in range(step // vlen)))
            all_a_rows_equal = all_a_rows_equal and repeated_rows
            if repeated_rows:
                b.comment('X8 A staging: proven equal rows share a packed register')
            staged_rows = 64 // step if repeated_rows else vlen
            emitters = []
            getters = [self._tile_row_getter(a_parts[rc + c]) for c in range(step // vlen)]
            # One emitter per ROW, its column chunks together: the per-row values the chunks share (the row's
            # address, its scale and reciprocal splatted) are formed once for the row (`_row_splats`); chunk by chunk
            # they were 16 rows apart and every chunk redid them.
            for r in range(staged_rows):
                def emit(r=r):
                    with self._row_splats():
                        for c in range(step // vlen):
                            part = a_parts[rc + c]
                            v = getters[c](0 if repeated_rows else r)
                            if part.store != ae:
                                v = b.vcvt(part.store, ae, v)
                            b.store(b.sbini('add', a_addr, r * step + c * vlen), v, size='b')
                emitters.append(emit)

            def finish():
                b.fence()
                a_win = self._window_for(vlen, step, ae)
                if repeated_rows:
                    packed = b.load(a_addr, dtype='i32', size='w')
                    for i in range(a_win.length):
                        b.window_put(a_win, i, packed)
                else:
                    for i in range(a_win.length):
                        b.window_put(a_win, i, b.load(a_addr if i == 0 else b.sbini('add', a_addr, i * 64),
                                                      dtype='i32', size='w'))
                return Tile('window', a_win, vlen, step, ae)
            return emitters, finish

        if overlap:
            outstanding = []                 # tokens of MMA commands issued and not yet awaited

            def drain():
                while outstanding:
                    b.barrier_wait(outstanding.pop(0))
            # How many B transfers are in flight ahead of the command being issued (R42 fp8b): one transfer used to be
            # started only after the previous command's wait, so a command waited for its transfer's whole latency
            # (issue-to-issue 175 cycles against 128 busy cycles of the matrix unit); `prefetch` of them are now.
            # The window of each stays live until its command is awaited, so every step of depth costs eight vector
            # registers; only for chunks without a fallback arm (that arm's scratch slots are two).
            depth = max(1, int(_os.environ.get('TNCA_X8_PREFETCH', '1'))) if static_affine else 1
            # The transfer engine takes one command at a time and an issue waits for it. With `early` the second
            # transfer is started while the first K step is still being staged (the engine used to idle through the
            # staging: the first command waited for the second one's whole latency).
            early = static_affine and depth == 1 and _os.environ.get('TNCA_X8_EARLY_ISSUE', '0') != '0'
            for i in range(min(depth, len(items))):
                pending[i] = issue(*items[i], i % fill_count)
            emitters, finish = stage_a(items[0][0])
            for e_i, emit in enumerate(emitters):
                emit()
                if early and e_i == 2 and 1 not in pending and len(items) > 1:
                    pending[1] = issue(*items[1], 1 % fill_count)
            a_tile = finish()
            ahead = None                     # (emitters, finish) of the next K step, being staged
            for idx, (s0, j) in enumerate(items):
                if j == 0 and idx:
                    drain()                  # the previous step's commands read the A window
                    a_tile = ahead[1]()
                    ahead = None
                if j == 0 and s0 + step < k:
                    ahead = stage_a(s0 + step)
                    todo = list(ahead[0])
                b_win, tok = pending.pop(idx)
                b.barrier_wait(tok)
                outstanding.append(self._mma_issue(accs[j], a_tile, Tile('window', b_win, step, vlen, ae)))
                if len(outstanding) > 1:
                    b.barrier_wait(outstanding.pop(0))   # the window of command idx-1 is free
                if idx + depth < len(items) and idx + depth not in pending:
                    pending[idx + depth] = issue(*items[idx + depth], (idx + depth) % fill_count)
                if ahead is not None:
                    take = len(todo) if j == nchunks - 1 else -(-len(ahead[0]) // nchunks)
                    for emit in todo[:take]:
                        emit()
                    del todo[:take]
            drain()
            items = []                       # the serial loop below has nothing left to do
        for idx, (s0, j) in enumerate(items):
            rc = s0 // vlen
            if idx not in pending:
                pending[idx] = issue(*items[idx], idx % fill_count)
            if lookahead and idx + 1 < len(items):
                pending[idx + 1] = issue(*items[idx + 1], (idx + 1) % fill_count)
            if j == 0:
                emitters, finish = stage_a(s0)
                for emit in emitters:
                    emit()
                a_tile = finish()
            b_win, tok = pending.pop(idx)
            b.barrier_wait(tok)
            self._mma_into(accs[j], a_tile, Tile('window', b_win, step, vlen, ae))
        same_output_rows = all_a_rows_equal and _os.environ.get('TNCA_X8_EQUAL_OUTPUT', '0') == '1'
        for j, acc in enumerate(accs):
            if not same_output_rows and _os.environ.get('TNCA_DOT_ACC_LAZY', '1') != '0':
                # The result stays where the matrix unit wrote it: every MMA above has been waited on, the
                # accumulator is private to this dot, and a consumer reads a row with `a.vread` when it wants it,
                # as after any other tl.dot (_op_tt_dot) -- not stored to scratch and loaded back (a store,
                # a fence and a load a row, on the one load/store unit).
                rid = ('register-chunk', op.get_result(0).id(), j) if n > vlen else op.get_result(0).id()
                self._tiles[rid] = Tile('accumulator', acc, vlen, vlen, 'f32')
                continue
            off = self._take_scratch((1 if same_output_rows else vlen) * vlen * 4)
            addr = b.sbini('add', scratch, off)
            for i in range(1 if same_output_rows else vlen):
                b.store(addr if i == 0 else b.sbini('add', addr, 4 * vlen * i),
                        b.acc_read(acc, b.const(i)), size='w')
            b.fence()
            rid = ('register-chunk', op.get_result(0).id(), j) if n > vlen else op.get_result(0).id()
            if same_output_rows:
                self._tiles[rid] = Tile('lazy', lambda r, off=off: b.load(
                    b.sbini('add', scratch, off), dtype='f32', size='w'),
                    vlen, vlen, 'f32', equal_rows=True)
            else:
                self._tiles[rid] = Tile('spilled', off, vlen, vlen, 'f32')
        self._swapped_dots = getattr(self, '_swapped_dots', 0) + 1
        self._x8_dots = getattr(self, '_x8_dots', 0) + 1
        return True

    def _swap_no(self, why):
        import os
        if os.environ.get('TNCA_DEBUG_SWAP'):
            print('swapped dot refused at', why)
        return False

    def _sep_carry(self, offset, share):
        """A carried 2-D pointer's offset at loop entry: the initial index and
        one shared scalar for what the loop has added since (zero)."""
        sep = Sep2D.from_affine(offset) if isinstance(offset, Affine2D) else offset
        shared = getattr(self, '_sep_shared', None)
        if shared is None:
            shared = self._sep_shared = {}
        delta = shared.get(share)
        if delta is None:
            delta = shared[share] = self._copy_value(self.b.const(0))
        return sep.plus(Sep2D([('one', None, 1, (delta,))])), delta

    def _sep_advance(self, yielded, delta, carried_sep):
        """The carried scalar after one iteration: what the yielded pointer
        adds to the carried one, which must be lane- and row-uniform."""
        ysep = Sep2D.from_affine(yielded) if isinstance(yielded, Affine2D) else yielded
        if not isinstance(ysep, Sep2D):
            raise Unsupported('a carried 2-D pointer whose advance is not an index')
        def key(t):
            return (t[0], id(t[1]), t[2], tuple(id(x) for x in t[3]))
        remaining = {}
        for t in carried_sep.terms:
            remaining[key(t)] = remaining.get(key(t), 0) + 1
        added = []
        for t in ysep.terms:
            k = key(t)
            if remaining.get(k):
                remaining[k] -= 1
            else:
                added.append(t)
        if any(remaining.values()) or any(t[0] != 'one' for t in added):
            raise Unsupported('a carried 2-D pointer advanced by a per-row or per-lane amount',
                              remedy='advance it by a scalar')
        step = _SepEmitter(self).scalar(Sep2D(added), 0)
        if isinstance(step, int):
            return delta if step == 0 else self.b.sbini('add', delta, step)
        return self.b.sbin('add', delta, step)

    def _uniform_pointer_advance(self, block, body, i):
        """True when carry `i` of a loop, a 2-D pointer, is yielded as the
        carried pointer plus an element count that is the same in every row
        and lane and is already known before the loop (a constant tile or a
        scalar): `ptr = ptr + K`. Decided from the loop's text before any of
        it is lowered, so a loop that advances a pointer any other way keeps
        the index-tile carry."""
        arg = block.get_argument(i + 1).id()
        yielded = [x for x in body if x.get_name() == 'scf.yield']
        if len(yielded) != 1:
            return False
        want = yielded[0].get_operand(i).id()
        for inner in body:
            if inner.get_name() != 'tt.addptr' or inner.get_result(0).id() != want:
                continue
            if inner.get_operand(0).id() != arg:
                return False
            step = self._affine_of(inner.get_operand(1))
            return (isinstance(step, Affine2D) and step.row_stride == 0
                    and step.col_stride == 0 and isinstance(step.const, int))
        return False

    def _affine_advance(self, yielded, delta, carried):
        """The carried scalar after one iteration: the yielded index minus
        the carried one, which _uniform_pointer_advance found to be a scalar."""
        if (not isinstance(yielded, Affine2D) or yielded.row_stride != carried.row_stride
                or yielded.col_stride != carried.col_stride
                or not isinstance(yielded.const, int) or not isinstance(carried.const, int)
                or len(yielded.dynamic) < len(carried.dynamic)
                or any(a[0] is not b[0] or a[1] != b[1]
                       for a, b in zip(yielded.dynamic, carried.dynamic))):
            raise Unsupported('a carried 2-D pointer advanced by a per-row or per-lane amount',
                              remedy='advance it by a scalar')
        out = delta
        step = yielded.const - carried.const
        if step:
            out = self.b.sbini('add', out, step)
        for v, k in yielded.dynamic[len(carried.dynamic):]:
            out = self.b.sbin('add', out, v if k == 1 else self.b.sbini('mul', v, k))
        return out

    def _try_affine(self, op, kind):
        """Track an integer operation on a 2-D index. True if handled."""
        shape, elem = _parse_type(str(op.get_result(0).get_type()))
        if not isinstance(shape, tuple) and op.get_result(0).id() \
                not in self._affine:
            # 1-D and scalars keep their existing lowering; only a 2-D
            # result, or an operand already being tracked, comes here.
            if not any(self._affine_of(op.get_operand(i)) is not None
                       and isinstance(
                           _parse_type(str(op.get_operand(i).get_type()))[0],
                           tuple)
                       for i in range(op.get_num_operands())):
                return False
        if self.large_tiles and self._try_sep(op, kind):
            return True
        a = self._affine_of(op.get_operand(0))
        b = self._affine_of(op.get_operand(1))
        if a is None or b is None:
            return False
        rid = op.get_result(0).id()
        if kind == 'add':
            self._affine[rid] = a.plus(b)
            return True
        if kind == 'sub':
            self._affine[rid] = a.plus(b.scaled(-1))
            return True
        if kind == 'mul':
            # One side must be a constant: an index that multiplies two
            # varying terms is not affine, and no descriptor describes it.
            for x, y in ((a, b), (b, a)):
                if (y.row_stride, y.col_stride, y.dynamic) == (0, 0, []):
                    self._affine[rid] = x.scaled(y.const)
                    return True
            return False
        raise Unsupported(f"a 2-D index built with {op.get_name()!r}")

    def _try_addptr_2d(self, rid, base, offs):
        """Accumulate a 2-D pointer's index. True if this was one.

        A 2-D pointer arrives as `splat(p)` broadcast to the tile shape,
        with each `tt.addptr` contributing one affine term. Nothing is
        emitted: what the chain adds up to becomes a descriptor when the
        load at the end of it asks.
        """
        if self.large_tiles and self._try_sep_addptr(rid, base, offs):
            return True
        aff = self._affine_of(offs)
        offset_tile = self._tiles.get(offs.id())
        if aff is None and offset_tile is None:
            return False
        prev = self._ptr2d.get(base.id())
        if prev is None:
            spec = self._ptr_base.get(base.id())
            if spec is None:
                return False
            shape, _ = _parse_type(str(base.get_type()))
            result_shape, _ = _parse_type(str(offs.get_type()))
            if not isinstance(result_shape, tuple) and not isinstance(shape, tuple):
                return False
            name, elem = spec
            prev = (name, elem, Affine2D())
        name, elem, acc = prev
        if aff is not None and isinstance(acc, Affine2D):
            combined = acc.plus(aff)
        else:
            shape, _ = _parse_type(str(offs.get_type()))
            if not isinstance(shape, tuple):
                shape = (offset_tile.rows, offset_tile.cols)
            left, right = self._offset_row(acc), self._offset_row(aff or offset_tile)
            combined = self._materialise(
                lambda r: self.b.vbin('add', left(r), right(r), dtype='i32'),
                shape[0], shape[1], 'i32')
        self._ptr2d[rid] = (name, elem, combined)
        return True

    def _add_dynamic(self, base, aff, esize):
        """Fold the index's runtime terms into a byte address.

        Each carries its own coefficient in elements, so the scale and
        the conversion to bytes are one multiply: `s * K` in a split-k
        matmul becomes `s * (K * sizeof)`.
        """
        for v, coeff in aff.dynamic:
            step = coeff * esize
            term = v if step == 1 else self.b.sbini(
                'mul', v, step, comment=f"a runtime tile origin, x{step}")
            base = self.b.sbin('add', base, term,
                               comment='the tile origin')
        return base

    def _contiguous_rows(self, op, aff, shape, mask_at):
        """A MASKED 2-D access whose rows are contiguous VLEN-element runs
        (index_opt). Inductor's GEMM epilogue is one: the output tile is
        stored, and the bias read, under `(idx_m < M) & (idx_n < N)`. A mask
        is per element, and per element is what a predicated vector access
        already is -- so row r is one `v.ld`/`v.st` under row r of the mask,
        four memory beats for sixteen f16 elements, where the gathered and
        scattered form took one beat per element."""
        return (self.index_opt and op.get_num_operands() > mask_at
                and isinstance(aff, Affine2D) and aff.col_stride == 1
                and aff.row_stride >= 0 and shape[1] == self.target.vlen)

    def _row_base(self, name, aff, esize):
        base = self._arg_value(name)
        if aff.const:
            base = self.b.sbini('add', base, aff.const * esize, comment="the tile's origin")
        return self._add_dynamic(base, aff, esize)

    def _def_op(self, value):
        """The TTIR operation that defines `value`, or None."""
        defs = self.__dict__.get('_def_ops')
        if defs is None:
            defs = self._def_ops = {}
            for o in self._all_ops:
                for i in range(o.get_num_results()):
                    defs[o.get_result(i).id()] = o
        return defs.get(value.id())

    def _tile_full_flag(self, mask):
        """A scalar that is non-zero exactly when every element of the 2-D
        mask `mask` is true, built from what is known of its terms -- or
        None when the mask is not of that known form.

        Inductor masks a tile by `(row index < M) & (column index < N)`,
        each index an affine function of the program id and a range: the
        tile is whole when its last index is below the bound, one scalar
        comparison per index.
        """
        o = self._def_op(mask)
        if o is None:
            return None
        name = o.get_name()
        if name == 'arith.constant':
            lit = (getattr(self, '_printed_consts', None) or {}).get(mask.id())
            return self.b.const(1) if lit is not None and re.fullmatch(r'dense<true>', lit.strip()) else None
        if name in ('tt.broadcast', 'tt.expand_dims', 'tt.reshape'):
            return self._tile_full_flag(o.get_operand(0))
        if name == 'arith.andi':
            a, b = self._tile_full_flag(o.get_operand(0)), self._tile_full_flag(o.get_operand(1))
            return None if a is None or b is None else self.b.sbin('and', a, b)
        if name == 'arith.cmpi' and _CMP_I.get(o.get_int_attr('predicate')) == 'lt':
            shape, elem = _parse_type(str(o.get_operand(0).get_type()))
            lhs, rhs = self._affine_of(o.get_operand(0)), self._affine_of(o.get_operand(1))
            if (not isinstance(shape, tuple) or elem not in ('i32', 'i16', 'i8') or lhs is None
                    or rhs is None or (rhs.row_stride, rhs.col_stride) != (0, 0)):
                return None
            diff = lhs.plus(rhs.scaled(-1))
            span = (max(0, diff.row_stride) * (shape[0] - 1) + max(0, diff.col_stride) * (shape[1] - 1))
            last = self._add_dynamic(self.b.const(diff.const + span), diff, 1)
            return self.b.scmp('lt', last, self.b.const(0))
        return None

    @staticmethod
    def _fits_offset(byte_offset):
        """A byte offset an access instruction takes as its `#imm16`."""
        return -(1 << 15) <= byte_offset < (1 << 15)

    def _tile_full_flag_cached(self, mask):
        """_tile_full_flag, made once for a mask value: the tile's loads and
        stores under one mask share the scalar (and what built it)."""
        cache = self.__dict__.setdefault('_full_flags', {})
        if mask.id() not in cache:
            cache[mask.id()] = self._tile_full_flag(mask)
        return cache[mask.id()]

    def _transpose_registers(self, vs):
        """The transpose of a square block held as `len(vs)` vectors of that
        many lanes, in place: lane j of vector i becomes lane i of vector j.

        log2(n) stages of the butterfly. In the stage of distance d the two
        vectors i and i + d (d not set in i) exchange the lanes that differ in
        bit d: A keeps its lanes with the bit clear and takes B's lanes
        `j ^ d` where it is set, B keeps its set lanes and takes A's
        `j ^ d` where it is clear. One `v.shuffle.xor` of the select
        `Y = (bit ? A : B)` serves both.
        """
        n = len(vs)
        iota = self.b.arange()
        d = 1
        while d < n:
            high = self.b.vcmp('ne', self.b.vbin('and', iota, self.b.splat(self._const_scalar(d)),
                                                 dtype='i32'), self.b.vmovi(0))
            amount = self._const_scalar(d)
            for i in range(n):
                if i & d:
                    continue
                a, b = vs[i], vs[i + d]
                y = self.b.vselect(high, a, b)
                sw = self.b.vshuffle('xor', y, amount, dtype=a.dtype)
                vs[i] = self.b.vselect(high, sw, a)
                vs[i + d] = self.b.vselect(high, b, sw)
            d *= 2
        return vs

    def _transposed_rows_load(self, op, name, elem, aff, shape):
        """A VLEN x VLEN tile that is the transpose of contiguous runs, as
        VLEN contiguous vector loads and a register transpose -- or None.

        `tile[r, c] = base + r + c * S` (Inductor's read of `x.t()`): column c
        of the tile is one contiguous run of the source, so the tile is the
        VLEN runs, loaded whole (one `v.ld` each, a line request) and
        transposed in registers. The gather this replaces is VLEN loads of
        VLEN lanes, each lane one memory beat.

        A masked access needs the tile whole (_tile_full_flag): the runs are
        read unmasked, so a tile that is cut by the bounds takes the gather
        under a runtime branch, as before.
        """
        rows, cols = shape
        vlen = self.target.vlen
        if (not self.index_opt or not isinstance(aff, Affine2D) or rows != vlen or cols != vlen
                or aff.row_stride != 1 or aff.col_stride <= 1 or op.get_num_operands() > 2
                or self._ELEM_BYTES.get(elem) not in (2, 4)):
            return None
        users = self._value_users.get(op.get_result(0).id(), [])
        if any(u.get_name() == 'tt.dot' for u, _k in users):
            return None          # an MMA operand has its own forms (windows, the repack)
        mask = op.get_operand(1) if op.get_num_operands() > 1 else None
        flag = None
        if mask is not None:
            flag = self._tile_full_flag_cached(mask)
            if flag is None:
                return None
        esize = self._ELEM_BYTES[elem]
        size = _load_suffix(_SIZE_SUFFIX[esize], elem)
        base = self._row_base(name, aff, esize)
        self.b.comment(f"a {rows}x{cols} tile read down its columns: {vlen} contiguous "
                       "loads and a register transpose")
        step = aff.col_stride * esize

        def run(c):
            if c == 0 or self._fits_offset(c * step):
                return self.b.load(base, dtype=elem, size=size, offset=c * step)
            return self.b.load(self.b.sbini('add', base, c * step), dtype=elem, size=size)
        if flag is None:
            return Tile('rows', self._transpose_registers([run(c) for c in range(vlen)]),
                        rows, cols, elem)
        get_mask = self._row_getter(mask, rows, 'i1')
        get_mask(0)      # what rows share (a column predicate, a bound) is made before the branch
        self.kernel.coalesce_assigns = True      # the transpose is computed into `outs` itself
        # Neither arm defines `outs` first: the cut tile's arm comes first in the text, so its
        # assigns take the registers (codegen._op_assign) and the whole tile's arm, the one that
        # runs, computes into them (_coalescable).
        outs = [self.b._value(VECTOR, elem, hint='xp') for _ in range(rows)]
        whole, end = self._control_label('xpose_whole'), self._control_label('xpose_end')
        self.b.branch_nz(flag, whole)
        with self._branch_arm():
            get_index = self._offset_row(aff)
            gbase = self._arg_value(name)
            for r in range(rows):
                v = self.b.gather(gbase, get_index(r), mask=self._shape_mask(cols, get_mask(r)),
                                  other=0, dtype=elem, size=size)
                self.b._emit('assign', [], [outs[r], v])
        self.b.branch_nz(self.b.const(1), end)
        self.b.label(whole)
        with self._branch_arm():
            for r, v in enumerate(self._transpose_registers([run(c) for c in range(vlen)])):
                self.b._emit('assign', [], [outs[r], v])
        self.b.label(end)
        return Tile('rows', outs, rows, cols, elem)

    @contextlib.contextmanager
    def _branch_arm(self):
        """Emit code that runs on one side of a branch only: whatever it
        caches (constants, shared index parts, a scratch pointer) is dropped
        on the way out, because code after the join cannot rely on a value
        that only one side defined."""
        caches = ('_scalar_cache', '_fconst_cache', '_byte_offsets', '_aff_cache', '_rem_cache', '_contig_rows')
        saved = {name: dict(getattr(self, name)) for name in caches}
        saved_single = (self._scratch, self._lane0_mask)
        pending_values = {k for k in self._pending_const if k in self._v}
        try:
            yield
        finally:
            for name, cache in saved.items():
                setattr(self, name, dict(cache))
            self._scratch, self._lane0_mask = saved_single
            for key in self._pending_const.keys() - pending_values:
                self._v.pop(key, None)

    def _masked_rows_load(self, op, name, elem, aff, shape):
        rows, cols = shape
        esize = self._ELEM_BYTES[elem]
        base = self._row_base(name, aff, esize)
        get_mask = self._row_getter(op.get_operand(1), rows, 'i1')
        other = self._const.get(op.get_operand(2).id(), 0) if op.get_num_operands() > 2 else 0
        size = _load_suffix(_SIZE_SUFFIX[esize], elem)
        stride = aff.row_stride * esize
        self.b.comment(f"a masked {rows}x{cols} tile with contiguous rows: one "
                       "predicated load a row")

        def row(r):
            at = base if r == 0 or not stride else self.b.sbini('add', base, r * stride,
                                                                comment=f"row {r}")
            return self.b.load(at, mask=self._shape_mask(cols, get_mask(r)), other=other,
                               dtype=elem, size=size)
        if self._deferrable(op):
            return Tile('lazy', row, rows, cols, elem)
        return self._materialise(row, rows, cols, elem)

    def _masked_rows_store(self, op, name, elem, aff, shape, tile):
        rows, cols = shape
        esize = self._ELEM_BYTES[elem]
        base = self._row_base(name, aff, esize)
        get, get_mask = self._tile_row_getter(tile), self._row_getter(op.get_operand(2), rows, 'i1')
        stride = aff.row_stride * esize
        flag = self._tile_full_flag_cached(op.get_operand(2))
        if flag is not None:
            # A tile the bounds do not cut stores its rows whole: one v.st a row
            # where the mask costs four more instructions a row (a splat, a
            # compare, an and and an address). The mask stays for the tile that is cut.
            vals = []
            for r in range(rows):
                v = get(r)
                vals.append(self.b.vcvt(tile.store, elem, v) if elem != tile.store else v)
            get_mask(0)
            cut, end = self._control_label('store_cut'), self._control_label('store_end')
            self.b.branch_nz(self.b.scmp('eq', flag, self.b.const(0)), cut)
            self.b.comment(f"a whole {rows}x{cols} tile: one unmasked store a row")
            with self._branch_arm():
                for r in range(rows):
                    if r == 0 or not stride or self._fits_offset(r * stride):
                        self.b.store(base, vals[r], mask=self._shape_mask(cols, None),
                                     size=_SIZE_SUFFIX[esize], offset=r * stride)
                        continue
                    self.b.store(self.b.sbini('add', base, r * stride, comment=f"row {r}"), vals[r],
                                 mask=self._shape_mask(cols, None), size=_SIZE_SUFFIX[esize])
            self.b.branch_nz(self.b.const(1), end)
            self.b.label(cut)
            with self._branch_arm():
                for r in range(rows):
                    at = base if r == 0 or not stride else self.b.sbini('add', base, r * stride,
                                                                        comment=f"row {r}")
                    self.b.store(at, vals[r], mask=self._shape_mask(cols, get_mask(r)),
                                 size=_SIZE_SUFFIX[esize])
            self.b.label(end)
            return
        self.b.comment(f"a masked {rows}x{cols} tile with contiguous rows: one "
                       "predicated store a row")
        for r in range(rows):
            v = get(r)
            if elem != tile.store:
                v = self.b.vcvt(tile.store, elem, v)
            at = base if r == 0 or not stride else self.b.sbini('add', base, r * stride,
                                                                comment=f"row {r}")
            self.b.store(at, v, mask=self._shape_mask(cols, get_mask(r)),
                         size=_SIZE_SUFFIX[esize])

    def _load_tile_rows(self, name, elem, aff, shape):
        """A tile whose element type has no usable fragment, row by row.

        ISA sec 9.1 gives lane i of a vector load the address
        `base + i*sz` and sign-extends a narrow integer per `mod[3]`, so
        one `v.ld.b` puts a whole row of sixteen INT8s in sixteen lanes
        already widened. That is the form arithmetic wants, and it never
        passes through the packed layout that has no unpack.
        """
        rows, cols = shape
        if aff.col_stride != 1:
            raise Unsupported(
                f"a tile whose columns are {aff.col_stride} elements apart",
                because='a row is one vector load, which is contiguous')
        if cols != self.target.vlen:
            raise Unsupported(
                f"a {elem} tile {cols} elements wide on a VLEN="
                f"{self.target.vlen} machine")
        esize = self._ELEM_BYTES[elem]
        base = self._arg_value(name)
        if aff.const:
            base = self.b.sbini('add', base, aff.const * esize,
                                comment="the tile's origin")
        base = self._add_dynamic(base, aff, esize)
        self.b.comment(f"a {rows}x{cols} {elem} tile, one row per vector "
                       f"load: {elem} has no fragment this can unpack")
        size = _load_suffix(_SIZE_SUFFIX[esize], elem)
        stride = aff.row_stride * esize

        def row(r):
            at = base if r == 0 else self.b.sbini('add', base, r * stride,
                                                  comment=f"row {r}")
            return self.b.load(at, dtype=elem, size=size)

        # Through the same placement rule as a computed tile, so a
        # 32-bit one lands in an accumulator rather than holding sixteen
        # vector registers from the load to the last use of it. A mask
        # tile loaded eagerly ran the allocator out before the attention
        # it was masking got a register.
        return self._materialise(row, rows, cols, elem)

    def _tile_descriptor(self, name, elem, aff, block, what):
        """A TensorMap for the tile this pointer arithmetic describes.

        The constant part of the index folds into the descriptor's base
        rather than becoming a coordinate, so the transfer runs at
        coordinate [0, 0] and the extents describe exactly the tile. A
        coordinate would have had to be divided by the row stride to be
        recovered, and a division that is only correct when the offset
        happens to be a multiple of it is not one to build on.
        """
        if aff.col_stride != 1:
            raise Unsupported(
                f"a tile whose columns are {aff.col_stride} elements apart",
                because='ISA sec 9E.2 refuses a descriptor whose innermost '
                        'stride is not one element: the transfer engine '
                        'copies runs, it does not gather per element',
                remedy='index the last axis contiguously',
                source='doc/isa/TNCA-ISA-v0.1.md sec 9E.2')
        if aff.row_stride <= 0:
            raise Unsupported(
                f"a tile with a row stride of {aff.row_stride}",
                because='a TensorMap addresses rows forward from its base')

        esize = self._ELEM_BYTES[elem]
        base = self._arg_value(name)
        if aff.const:
            base = self.b.sbini(
                'add', base, aff.const * esize,
                comment=f"the tile's origin, folded into the descriptor "
                        f"base ({aff.const} elements)")
        base = self._add_dynamic(base, aff, esize)
        return self._build_descriptor(
            base=base, elem=elem, extents=list(block),
            byte_strides=[aff.row_stride * esize, esize],
            block_shape=list(block), what=what)

    # Extents of a TensorMap built once over a pointer (no shape is known):
    # wide enough that no coordinate the kernel forms is out of bounds, as
    # an unmasked pointer load never is.
    _OPEN_EXTENT = (1 << 31) - 1

    def _constant_origin(self, pid, name, elem):
        """(argument, byte offset) when every link of pointer `pid`'s chain is
        a compile-time element count -- `p + k`, Inductor's slice of an
        argument -- else None."""
        total = 0
        for value in self._ptr_chain.get(pid, []):
            known = self._scalar_const(value.id())
            if known is None or self._offsets.get(value.id()) is not None:
                return None
            total += known
        if name not in self._entry_args:
            return None
        return name, total * _DTYPE_BYTES[elem]

    def _hoisted_tile_descriptor(self, name, elem, aff, block, what, broadcast=False):
        """A TensorMap built ONCE, at the kernel's entry, and the coordinates
        of this tile in it -- or None (index_opt).

        _tile_descriptor folds the whole index into the descriptor's base,
        so a tile whose origin moves (a matmul's K step) rebuilt its
        256-byte map -- 32 stores and a snapshot -- for every transfer. Here
        the constant part stays in the base, and each runtime term of the
        index becomes a coordinate: one whose coefficient is a multiple of
        the row stride moves rows, one with coefficient 1 moves columns.
        Exact, with no division of an offset that might not be a multiple.
        A term that is neither keeps the old way.
        """
        if aff.col_stride != 1 or aff.row_stride < 0 or aff.row_stride == 1 or not aff.dynamic:
            return None
        if aff.row_stride == 0 and not broadcast:
            return None
        origin = (name, 0)
        if name not in getattr(self, '_entry_args', ()):
            # A base formed after the prologue: rebuilt there from its
            # argument when it is one plus a constant, else not hoisted (the
            # caller builds the map where the base is defined).
            origin = getattr(self, '_origin_const', {}).get(name)
            if origin is None:
                return None
        elif not any(self._arg_value(name) is result
                     for op in self.b.region.ops[:self._prologue_pos]
                     for result in op.results):
            # A sliced or loop-carried pointer is computed in the body. Its
            # map must stay after that definition, rather than reading an
            # undefined base at kernel entry (r41-fp8-ops B4).
            return None
        rows, cols = [], []
        for v, c in aff.dynamic:
            if aff.row_stride and c % aff.row_stride == 0:
                rows.append((v, c // aff.row_stride))
            elif c == 1:
                cols.append((v, 1))
            else:
                return None
        key = (origin, elem, aff.row_stride, aff.const, tuple(block))
        desc = self._hoisted.get(key)
        if desc is None:
            ops = self.b.region.ops
            mark = len(ops)
            caches = ('_scalar_cache', '_fconst_cache', '_byte_offsets', '_aff_cache', '_rem_cache', '_contig_rows')
            saved = {c: getattr(self, c) for c in caches}
            saved_scratch = self._scratch
            for c in caches:
                setattr(self, c, {})
            self._scratch = None
            esize = self._ELEM_BYTES[elem]
            base = self._arg_value(origin[0])
            if origin[1]:
                base = self.b.sbini('add', base, origin[1],
                                    comment=f"the pointer's constant offset ({origin[1]} bytes)")
            if aff.const:
                base = self.b.sbini('add', base, aff.const * esize,
                                    comment=f"the constant part of the index ({aff.const} elements)")
            desc = self._build_descriptor(
                base=base, elem=elem, extents=[self._OPEN_EXTENT] * 2,
                byte_strides=[aff.row_stride * esize, esize],
                block_shape=list(block), what=what + ' (built once, at entry)')
            for c in caches:
                setattr(self, c, saved[c])
            self._scratch = saved_scratch
            built = ops[mark:]
            del ops[mark:]
            ops[self._prologue_pos:self._prologue_pos] = built
            self._prologue_pos += len(built)
            self._hoisted[key] = desc

        def coord(terms):
            total = None
            for v, k in terms:
                t = v if k == 1 else self.b.sbini('mul', v, k)
                total = t if total is None else self.b.sbin('add', total, t)
            return total if total is not None else self.b.const(0)
        return desc, [coord(rows), coord(cols)]

    # ---- descriptors ------------------------------------------------------

    _ELEM_BYTES = {'f16': 2, 'bf16': 2, 'f32': 4, 'i8': 1, 'i32': 4,
                   'f8E4M3FN': 1, 'f8E5M2': 1}

    # Which element types a tile can be TRANSFERRED as. The list is ISA
    # sec 9D.3's dtype codes narrowed to the ones this backend can then
    # read back: `i8` has a code but a packed i8 fragment cannot be
    # taken apart (sec 8.4 reserves v.unpack), and a 32-bit integer has
    # no code at all. Both load a row at a time instead, which needs no
    # descriptor and no unpacking -- one `v.ld` puts sixteen elements in
    # sixteen lanes whatever their width, sign-extended per sec 9.1.
    _TRANSFERABLE = ('f16', 'bf16', 'f32')

    def _scratch_base(self):
        """Where this kernel builds its TensorMaps.

        `td.load Dd, [Sa]` snapshots a 256-byte object FROM MEMORY (ISA
        sec 9D.1); there is no instruction that builds a descriptor out
        of registers. A kernel whose base pointer arrives as an argument
        therefore has to write its own map somewhere before it can load
        it.

        That somewhere is one slot past the declared arguments. The
        frozen offsets in spec/r2_abi_v1.json are `8 * index` in
        signature order, so appending leaves every declared argument
        exactly where it was; the compiler reports `scratch_bytes` in
        the manifest and the launch path supplies the buffer.
        """
        if self._scratch is None:
            if not self.dynamic_args:
                if self.scratch_addr is None:
                    raise Unsupported(
                        'a descriptor in a kernel compiled for literal '
                        'arguments and given no scratch address',
                        because='the TensorMap has to be written to memory, '
                                'and in this mode no argument slot says '
                                'where',
                        remedy='pass scratch_addr, or compile with dynamic '
                               'arguments')
                self._scratch = self.b.const(self.scratch_addr)
                self.b.region.ops[-1].attrs['region'] = 'scratch'
                if self.scratch_stride:
                    self._scratch = self.b.sbin(
                        'add', self._scratch,
                        self.b.sbin('mul', self.b.program_id(0),
                                    self.b.const(self.scratch_stride)),
                        comment='this program\'s own scratch')
                return self._scratch
            self._scratch = self.b.sload(
                self.b.special('arg_base'), offset=8 * self.argument_slots,
                size='d',
                comment='descriptor scratch: one slot past the declared '
                        'arguments (ABI v1 offsets are unchanged)')
            # The scratch buffer is the launch's own: no tensor argument points into it (tnca_cc.schedule reads this).
            self.b.region.ops[-1].attrs['region'] = 'scratch'
        return self._scratch

    def _spill_region(self, nbytes):
        """Reserve scratch for a repack, and return its address.

        Repacking through memory is what the architecture leaves for
        this one case: there is no scratchpad (sec 5.2) and the ISA
        reserves `v.pack.f16` and `v.unpack.f16` (sec 8.4), so a
        sixteen-bit fragment cannot be assembled in registers. Taking a
        vector apart by LANE needs no memory -- `v.extract` and
        `v.insert` do that -- and the lowerings that need it use them.

        Rounded to a whole TensorMap so the descriptors that follow
        stay 8-byte aligned, which ISA sec 9E.2 requires of a base.
        """
        return self.b.sbini('add', self._scratch_base(),
                            self._take_scratch(nbytes),
                            comment=f"{nbytes} bytes of repack scratch")

    def _take_scratch(self, nbytes):
        """Hand out `nbytes` of scratch, once. Returns the offset.

        One cursor for descriptors and repacks alike. They used to have
        a counter each, both measured from the same base, so a
        TensorMap built after a repack landed on top of it -- and the
        repack is where a tile is while it changes shape.

        Rounded to eight so the next thing out stays aligned; ISA sec
        9E.2 wants a descriptor's base on an 8-byte boundary, and a
        repacked tile IS a descriptor's base.
        """
        at = self.scratch_used
        self.scratch_used += (nbytes + 7) & ~7
        return at

    def _rows_to_window(self, rows, dtype, out_dtype, cols, nrows=None):
        """Sixteen vector registers into one transfer-engine fragment.

        A per-lane store of `cols * sizeof` bytes writes one row
        contiguously, and sixteen of those in a row ARE the fragment
        that ISA sec 9C.2 describes -- a flat row-major byte array.
        So the repack is a store, a descriptor over what was stored,
        and one transfer back.

        The conversion happens on the way out, per lane, which is how
        this reaches a packed FP16 fragment without `v.pack.f16`.
        """
        esize = self._ELEM_BYTES[out_dtype]
        nrows = nrows or (self.target.vlen if callable(rows)
                          else len(rows))
        addr = self._spill_region(nrows * cols * esize)
        self.b.comment(f"repack {nrows}x{cols} {out_dtype} through memory: "
                       f"there is no v.pack (ISA sec 8.4)")
        row_bytes = cols * esize
        for r in range(nrows):
            v = rows(r) if callable(rows) else rows[r]
            if out_dtype != dtype:
                v = self.b.vcvt(dtype, out_dtype, v,
                                comment=f"row {r}: {dtype} -> {out_dtype}")
            at = addr if r == 0 else self.b.sbini('add', addr, r * row_bytes,
                                                  comment=f"row {r}")
            self.b.store(at, v, size=_SIZE_SUFFIX[esize])
        if out_dtype in _FP8_FORMATS:
            # TensorMap has no FP8 dtype code. Read the packed bytes as
            # words into a register window; the MMA supplies their format.
            # This avoids inventing a descriptor dtype or changing values.
            window = self._window_for(nrows, cols, out_dtype)
            self.b.fence()
            for i in range(window.length):
                at = addr if i == 0 else self.b.sbini(
                    'add', addr, i * self.target.vlen * 4)
                self.b.window_put(window, i, self.b.load(at, dtype='i32', size='w'))
            return Tile('window', window, nrows, cols, out_dtype)
        desc = self._build_descriptor(
            base=addr, elem=out_dtype, extents=[nrows, cols],
            byte_strides=[row_bytes, esize], block_shape=[nrows, cols],
            what='a repacked tile')
        zero = self.b.const(0)
        return self._dma_in(desc, [zero, zero], [nrows, cols],
                            out_dtype, 'a repacked tile')

    def _vector_to_col(self, v, elem, rows=None):
        """One vector register into one value per row.

        `v.extract Sd, Va, #lane` (ISA 0x08) reads a single lane into a
        scalar register, zero-extended -- which for a float is its bit
        pattern, and a scalar register holds a float as its bit pattern
        anyway. Sixteen of those.
        """
        if elem == 'i1':
            v = self.b.vselect(v, self.b.vmovi(1), self.b.vmovi(0))
        return self._lanes_as_col(v, elem, rows)

    def _lanes_as_col(self, v, elem, rows=None):
        """`_vector_to_col` of a register that already holds the lanes: for
        an i1, 0 or 1 in each."""
        def row(r):
            memo = getattr(self, '_row_splat_memo', None)
            if memo is not None and elem != 'i1':
                # Inside a row-major emission (`_row_splats`) the chunks of one row ask for the same splat of the
                # same lane: one splat, held for the few operations the row takes, instead of one per chunk.
                key = (id(v), r, elem)
                hit = memo.get(key)
                if hit is None:
                    hit = memo[key] = self.b.splat(self.b.vextract(v, r), dtype=elem)
                return hit
            result = self.b.splat(self.b.vextract(v, r), dtype=elem)
            return (self.b.vcmp('ne', result, self.b.vmovi(0))
                    if elem == 'i1' else result)
        # Every row is a splat of one lane.
        return Tile('lazy', row, rows or self.target.vlen, 1, elem, vector=v,
                    replicated=True, row_vector=v if elem != 'i1' else None)

    def _row_splats(self):
        """Scope in which the per-row splats `_lanes_as_col` and `_row_vector_tile` build are formed once per
        (vector, row) and reused: the column chunks of a row, emitted together, share them. Straight-line code only:
        the memo is dropped on leaving the scope, never carried across a label or a branch."""
        import contextlib

        @contextlib.contextmanager
        def scope():
            prior = getattr(self, '_row_splat_memo', None)
            self._row_splat_memo = {}
            try:
                yield
            finally:
                self._row_splat_memo = prior
        return scope()

    def _row_vector_tile(self, vec, rows, elem):
        """A [rows, 1] tile whose row r is lane r of `vec` (a splat of it wherever a row is wanted)."""
        def row(r):
            memo = getattr(self, '_row_splat_memo', None)
            if memo is not None:
                key = (id(vec), r, elem)
                hit = memo.get(key)
                if hit is None:
                    hit = memo[key] = self.b.splat(self.b.vextract(vec, r), dtype=elem)
                return hit
            return self.b.splat(self.b.vextract(vec, r), dtype=elem)
        return Tile('lazy', row, rows, 1, elem, vector=vec, replicated=True, row_vector=vec)

    def _col_mask_binary(self, op, kind):
        """`m0 & m1` of two per-row masks, in the register that holds them.

        A [R, 1] mask made from a vector is one lane a row (`_vector_to_col`:
        0 or 1). Combining two of them row by row turned every row of every
        term into an extract, a splat and a compare before the predicate AND
        -- a convolution's five halo conditions were twenty instructions a
        row. The lanes combine with one lane-local instruction for the whole
        column, and a row is then read out of the result once.
        """
        if kind not in ('and', 'or', 'xor'):
            return False
        shape, elem = _parse_type(str(op.get_result(0).get_type()))
        if elem != 'i1' or not isinstance(shape, tuple) or len(shape) != 2 or shape[1] != 1:
            return False
        tiles = [self._tiles.get(op.get_operand(i).id()) for i in range(2)]
        if any(t is None or t.vector is None or t.dtype != 'i1'
               or (t.rows, t.cols) != (shape[0], 1) for t in tiles):
            return False
        v = self.b.vbin(kind, tiles[0].vector, tiles[1].vector, dtype='i32')
        self._tiles[op.get_result(0).id()] = self._lanes_as_col(v, 'i1', shape[0])
        return True

    def _col_to_vector(self, tile, elem):
        """One value per row, gathered into one vector register.

        `v.insert Vd, Sa, #lane` (ISA 0x09) writes one lane and leaves
        the others, so the register is built up in place from a zeroed
        start -- which also means the sixteen inserts are one value's
        lifetime and not sixteen, and the allocator has to be told so.
        """
        if tile.vector is not None:
            return tile.vector
        out = self.b.vmovi(0, dtype=elem)
        self.b.comment('one value per row into one vector (ISA 0x09)')
        for r, x in enumerate(tile.handle):
            if x.kind == VECTOR:
                # A broadcast reduction result: every lane is the value,
                # so lane 0 is it.
                x = self.b.vextract(x, 0, dtype=elem)
            self.b.vinsert(out, r, x)
        return out

    def _build_descriptor(self, *, base, elem, extents, byte_strides,
                          block_shape, what, pad=0, check=True):
        """Write a TensorMap into scratch and snapshot it.

        Every word is written, including the zero ones. The scratch
        buffer's previous contents are not this kernel's to assume, and
        a descriptor half-inherited from the last launch is a wrong
        address rather than a fault. An extent or stride that is a
        run-time value is stored from its register.

        `check` applies the engine's geometry rules (ISA sec 9E.2) here,
        for a map that only ever feeds the engine. A `tl.make_tensor_
        descriptor` map is also read through the LSU, so its geometry is
        decided per operation instead (descriptors.dma_ok).
        """
        if check:
            try:
                check_geometry(byte_strides=byte_strides,
                               block_shape=block_shape,
                               elem_bytes=self._ELEM_BYTES[elem])
            except TileError as e:
                raise Unsupported(str(e), source='doc/isa/TNCA-ISA-v0.1.md '
                                                 'sec 9E.2')

        slot = self.scratch_maps
        self.scratch_maps += 1
        addr = self.b.sbini('add', self._scratch_base(),
                            self._take_scratch(TENSORMAP_BYTES),
                            comment=f"TensorMap {slot}: {what}")

        literal = lambda x: x if isinstance(x, int) else 0
        words = tensormap_words(base=0, extents=[literal(e) for e in extents],
                                byte_strides=[literal(s) for s in byte_strides],
                                block_shape=block_shape, dtype=elem, pad=pad)
        runtime = {1 + i: e for i, e in enumerate(extents) if not isinstance(e, int)}
        runtime.update({6 + i: s for i, s in enumerate(byte_strides)
                        if not isinstance(s, int)})
        zero = self.b.const(0)
        for i, word in enumerate(words):
            if i == 0:
                # The base address is a register, not a literal: it came
                # from an argument slot.
                self.b.sstore(addr, base, offset=0, size='d')
                continue
            if i in runtime:
                self.b.sstore(addr, runtime[i], offset=i * 8, size='d')
                continue
            if word == 0 and self.sparse_maps:
                continue                     # scratch arrives zero-filled
            self.b.sstore(addr, zero if word == 0 else self.b.const(word),
                          offset=i * 8, size='d')
        return _Descriptor(self.b.descriptor(addr, name=f"d{slot}"),
                           base=base, byte_strides=byte_strides,
                           block=list(block_shape), elem=elem, address=addr, extents=extents,
                           pad=pad)

    def _op_tt_make_tensor_descriptor(self, op):
        """`tl.make_tensor_descriptor`, any rank 1-5 (descriptors.py)."""
        from . import descriptors
        descriptors.make(self, op)

    # Operations that may write memory a deferred load would read.
    _WRITES = ('tt.store', 'tt.descriptor_store', 'tt.atomic', 'tt.descriptor_scatter',
               'tt.descriptor_reduce', 'tt.call', 'scf.', 'cf.')

    def _plan_transposes(self, ops):
        """Which descriptor loads become one transposed transfer.

        ISA sec 9E mod[5] writes the tile transposed while it is in flight.
        On a target with `tensor_transpose`, a 16-bit descriptor load whose
        only user is `tt.trans` is not emitted where it stands; the trans
        emits the transposed transfer instead of loading the tile and then
        gathering its columns (what _op_tt_trans does otherwise).

        Moving a load later is only a no-op if nothing in between can write
        what it reads, so the trans must be in the SAME block with no store,
        atomic, call or nested control flow between the two. Anything else
        keeps the ordinary lowering.
        """
        if not self.target.has('tensor_transpose'):
            return
        users, where = {}, {}
        for i, op in enumerate(ops):
            where[id(op)] = i
            for k in range(op.get_num_operands()):
                users.setdefault(op.get_operand(k).id(), []).append(op)
        for i, op in enumerate(ops):
            if op.get_name() != 'tt.descriptor_load':
                continue
            us = users.get(op.get_result(0).id(), [])
            if not us or any(u.get_name() != 'tt.trans' for u in us):
                continue
            # A 16-bit tile in a window is an MMA operand and nothing else:
            # only a transpose `tl.dot` reads (as A or B) may arrive as one.
            # Inductor's attention reshapes (`split_transpose_view`) transpose
            # a descriptor tile and then do arithmetic on it.
            if any(d.get_name() != 'tt.dot' or k > 1
                   for u in us for d, k in self._value_users.get(u.get_result(0).id(), [])
                   ) or any(not self._value_users.get(u.get_result(0).id()) for u in us):
                continue
            block = op.get_block().id()
            ok = True
            for u in us:
                j = where.get(id(u))
                if j is None or j < i or u.get_block().id() != block:
                    ok = False
                    break
                if any(ops[k].get_name().startswith(self._WRITES) for k in range(i + 1, j)):
                    ok = False
                    break
            if ok:
                self._xpose_loads.add(op.get_result(0).id())

    @staticmethod
    def _users(ops):
        """TTIR value id -> [(user op, operand index)]."""
        users = {}
        for op in ops:
            for k in range(op.get_num_operands()):
                users.setdefault(op.get_operand(k).id(), []).append((op, k))
        return users

    _TRANS_RE = re.compile(r'\btt\.trans\b[^{\n]*\{[^}\n]*\border\s*=\s*array<i32:\s*([0-9,\s]+)>')

    def _read_trans_orders(self, module, func_name, ops):
        """result value id of a tt.trans -> its `order` permutation.

        The Python binding does not expose a DenseI32ArrayAttr, so the
        permutation is read from the printed function, in program order --
        the same way the CFG successors are. Each one is checked against the
        operand and result shapes where it is used, so a mismatch is a
        diagnostic rather than a wrong permutation.
        """
        trans = [op for op in ops if op.get_name() == 'tt.trans']
        if not trans:
            return {}
        printed = str(module)
        match = re.search(r'(?m)^  tt.func[^\n]*@' + re.escape(func_name) + r'\(', printed)
        body = printed[match.start():] if match else printed
        body = re.split(r'(?m)^  }', body, maxsplit=1)[0]
        orders = [[int(x) for x in m.group(1).split(',')]
                  for m in self._TRANS_RE.finditer(body)]
        if len(orders) != len(trans):
            raise Unsupported('cannot read the order of every tt.trans',
                              because=f'{len(trans)} operations, {len(orders)} printed orders')
        return {op.get_result(0).id(): order for op, order in zip(trans, orders)}

    def _trans_order(self, op):
        from .packed import shape
        order = self._trans_orders.get(op.get_result(0).id())
        src, _ = shape(op.get_operand(0))
        dst, _ = shape(op.get_result(0))
        if order is None:
            order = list(reversed(range(len(src))))
        if sorted(order) != list(range(len(src))) or \
                [src[i] for i in order] != list(dst):
            raise Unsupported(f'a tt.trans order {order} that does not take {src} to {dst}')
        return order

    def _xpose_geometry_ok(self, d):
        """The engine's transposed-write rule (rtl/core/tnca_tensor.v S_TSETUP):
        a 2-D tile of 16-bit elements with 4, 8 or 16 source rows -- or, on a
        target with `tensor_transpose_8bit` (R41 X8), of FP8 elements whose
        source row is whole 8-byte units."""
        if len(d.block) != 2 or d.block[0] not in (4, 8, 16):
            return False
        if d.elem in _FP8_FORMATS:
            return self.target.has('tensor_transpose_8bit') and d.block[1] % 8 == 0
        return d.elem in ('f16', 'bf16')

    def _op_tt_descriptor_load(self, op):
        d = self._descs[op.get_operand(0).id()]
        coords = [self._value(op.get_operand(1 + i))
                  for i in range(op.get_num_operands() - 1)]
        if (op.get_result(0).id() in self._xpose_loads and d.value is not None
                and not d.host and self._xpose_geometry_ok(d)):
            self._deferred[op.get_result(0).id()] = (d, coords)
            return
        from . import descriptors
        descriptors.load(self, op)

    def _scaled_address(self, base, index, stride):
        index = self.b.const(index) if isinstance(index, int) else index
        offset = (self.b.sbini('mul', index, stride) if isinstance(stride, int)
                  else self.b.sbin('mul', index, stride))
        return self.b.sbin('add', base, offset)

    def _descriptor_origin(self, d, coords):
        base = d.base
        for coord, stride in zip(coords, d.byte_strides):
            base = self._scaled_address(base, coord, stride)
        return base

    def _op_tt_descriptor_store(self, op):
        from . import descriptors
        descriptors.store(self, op)

    def _op_tt_descriptor_reduce(self, op):
        """`desc.atomic_add/min/max/and/or/xor`: one atomic per element."""
        from . import descriptors
        descriptors.reduce(self, op)

    def _op_tt_descriptor_gather(self, op):
        from . import descriptors
        descriptors.gather(self, op)

    def _op_tt_descriptor_scatter(self, op):
        from . import descriptors
        descriptors.scatter(self, op)

    # ---- tiles in and out -------------------------------------------------

    def _window_for(self, rows, cols, elem):
        """A window big enough for one fragment of this shape.

        ISA sec 9C.2: a fragment is a flat row-major byte array, so the
        register count follows from the element width alone -- a 16x16
        FP16 fragment is eight registers and the same fragment in FP8 is
        four. There is no separate packing rule to get wrong.
        """
        from .footprints import fragment_registers
        bits = self._ELEM_BYTES[elem] * 8
        return self.b.window(fragment_registers(rows, cols, bits))

    def _dma_in(self, desc, coords, block, elem, what):
        """One asynchronous tile load, and the wait for it.

        Armed for exactly one operation. ISA sec 9E.1 step 8 signals a
        completion once per command however many transactions it expands
        into, which is what makes a static count checkable -- and the
        count being checkable is the only reason to arm it rather than
        poll.
        """
        window = self._window_for(block[-2], block[-1], elem)
        bar = self.b.barrier(name=f"fill{len(self.kernel.barriers)}")
        tok = self.b.barrier_arm(bar, arrivals=0, ops=1)
        self.b.comment(f"{what}: one tile into a window (ISA sec 9E)")
        self.b.dma_load(window, desc.value if hasattr(desc, 'value')
                        else desc, coords, tok, dtype=elem)
        self.b.barrier_wait(tok)
        return Tile('window', window, block[-2], block[-1], elem,
                    desc=(desc, coords))

    def _dma_out(self, desc, coords, tile, elem, what):
        if tile.kind != 'window':
            raise Unsupported(
                f"{what} from a tile that is not in a transfer window")
        bar = self.b.barrier(name=f"drain{len(self.kernel.barriers)}")
        tok = self.b.barrier_arm(bar, arrivals=0, ops=1)
        self.b.comment(f"{what}: one tile out of a window (ISA sec 9E)")
        self.b.dma_store(tile.handle, desc, coords, tok, dtype=elem)
        self.b.barrier_wait(tok)

    def _drain_tile(self, tile, base, row_stride_bytes, dst_elem, get_mask=None):
        """A 16x16 accumulator out to memory, a row at a time.

        ISA sec 9B exists for this. The accumulator is binary32 whatever
        the MMA's inputs were (sec 9C), and it is reachable from the
        vector unit -- so a row is `a.vread`, a convert if the
        destination is narrower, and a vector store. sec 5.4 is explicit
        that this round trip not having to go through memory is what
        makes a scratchpad-free design worth having.

        Converting on the way out is also what avoids the one thing this
        ISA cannot do: `arith.truncf` on a whole tile would need
        `v.pack.f16` to rebuild a packed fragment, and sec 8.4 reserves
        it. Per row, into a per-lane 16-bit store, there is nothing to
        pack.
        """
        esize = self._ELEM_BYTES[dst_elem]
        size = _SIZE_SUFFIX[esize]
        self.b.comment(f"tile epilogue: {tile.rows} rows through the vector "
                       f"unit, as {dst_elem} (ISA sec 9B)")
        get = self._tile_row_getter(tile)
        for r in range(tile.rows):
            v = get(r)
            if dst_elem != tile.store:
                v = self.b.vcvt(tile.store, dst_elem, v,
                                comment=f"row {r}: {tile.store} -> "
                                        f"{dst_elem} (ISA sec 8.4)")
            addr = base if r == 0 else self._scaled_address(base, r, row_stride_bytes)
            self.b.store(addr, v, size=size, mask=get_mask(r) if get_mask else None)

    def _tile_of(self, value):
        t = self._tiles.get(value.id())
        if t is None:
            # Compose pointer-loaded chunks without rereading their source.
            # The original TTIR value is an immutable snapshot even when
            # subsequent stores alias its address.
            shape, elem = _parse_type(str(value.get_type()))
            if isinstance(shape, tuple) and len(shape) == 2:
                rows, cols = shape
                vid = value.id()
                original, column = (vid[1], vid[2]) if isinstance(vid, tuple) \
                    and vid[0] == 'register-chunk' else (vid, 0)
                if rows > self.target.vlen:
                    parts = [self._tiles.get(('register-row-chunk', original, r, column))
                             for r in range(rows // self.target.vlen)]
                    if parts and all(p is not None for p in parts):
                        t = Tile('row-chunks', tuple(parts), rows, cols, elem)
                elif cols > self.target.vlen:
                    parts = [self._tiles.get(('register-chunk', original, c))
                             for c in range(cols // self.target.vlen)]
                    if parts and all(p is not None for p in parts):
                        t = Tile('column-chunks', tuple(parts), rows, cols, elem)
                if t is not None:
                    self._tiles[vid] = t
        if t is None:
            raise Unsupported(
                f"a 2-D value that is not a tile (type {value.get_type()})",
                because='a 16x16 block lives in a transfer-engine window or '
                        'an accumulator; a value that reached here in '
                        'neither was produced by an operation with no 2-D '
                        'lowering')
        return t

    def _relabel(self, op, tile, sdims, nonunit):
        """A tt.trans that keeps the non-unit dimensions in order: the same
        numbers in the same order, under another shape.

        It is a rename, unless it carries the one non-unit dimension between
        the rows and the columns of the tile -- `[N, 1] -> [1, N]`, which
        Inductor writes for every per-channel weight it reads through a
        rank-1 descriptor. One value per row and one row of lanes are the
        same numbers held differently, and renaming one as the other read
        row 0 for all of them.
        """
        from .packed import shape as _shape
        rid = op.get_result(0).id()
        rdims, _ = _shape(op.get_result(0))
        if len(nonunit) == 1:
            n = sdims[nonunit[0]]
            to_row = rdims[-1] == n
            elem = tile.dtype
            if (tile.rows, tile.cols) == (n, 1) and to_row:
                v = tile.vector
                if v is None:
                    rows = tile.handle if isinstance(tile.handle, (list, tuple)) else \
                        [tile.handle(r) for r in range(n)]
                    v = self._col_to_vector(Tile('col', list(rows), n, 1, elem), elem)
                self._v[rid] = v
                self._packed.add(rid)
                self._tiles[rid] = Tile('rows', (v,), 1, n, elem)
                return
            if (tile.rows, tile.cols) == (1, n) and not to_row:
                v = self._row_getter(op.get_operand(0), 1, elem)(0)
                self._tiles[rid] = self._vector_to_col(v, elem, n)
                return
        self._tiles[rid] = tile

    def _op_tt_trans(self, op):
        """`tl.trans`, by reading the source down its columns.

        ISA sec 9E's `mod[5]` asks the transfer engine to write a tile
        transposed, which would make this free. The reference
        implementation does not decode it: `tnca_core.v` passes
        `x_mod[2:0]` to the engine and nothing else, so an emitted
        `t.ld.async.w.t` transfers the tile UNTRANSPOSED and the kernel
        gets a wrong answer rather than a fault. A compiler must not
        emit an instruction whose behaviour the machine does not
        implement, so this does not -- see doc/r37_isa_gaps.md.

        What it does instead is read the columns. Row r of the
        transpose is column r of the source, which is sixteen elements
        `row_stride` apart -- and ISA sec 9.1's `v.ld.gather` addresses
        lane i at `Sa + Vb[i]*sz`, one instruction per output row.

        For a 32-bit tile the gathered rows are values and arithmetic
        can use them. For a narrow one they are raw bit patterns sitting
        in wide lanes -- `v.ld.gather.h` puts two bytes in a 32-bit lane
        -- so those are packed straight back into a fragment, which
        moves the bits without ever interpreting them, and the result is
        usable as an MMA operand and as nothing else.
        """
        src = op.get_operand(0)
        order = self._trans_order(op)
        if src.id() in self._deferred:
            d, coords = self._deferred.pop(src.id())
            rows, cols = d.block
            window = self._window_for(cols, rows, d.elem)
            bar = self.b.barrier(name=f"fill{len(self.kernel.barriers)}")
            tok = self.b.barrier_arm(bar, arrivals=0, ops=1)
            self.b.comment('tl.trans of a descriptor tile: one transposed '
                           'transfer (ISA sec 9E mod[5])')
            self.b.dma_load(window, d.value if hasattr(d, 'value') else d, coords,
                            tok, dtype=d.elem, transpose=True)
            self.b.barrier_wait(tok)
            # Window element (c, r) = source (r, c), flat row-major: the
            # layout the gathered path below builds with _rows_to_window.
            self._tiles[op.get_result(0).id()] = Tile('window', window, cols, rows, d.elem)
            return
        tile = self._tile_of(src)
        # An N-D value is a tile of its non-unit dimensions. A permutation
        # that keeps their order only relabels it; one that swaps the two of
        # them is the 2-D transpose below; anything else is not a tile
        # operation this machine has.
        from .packed import shape as _shape
        sdims, _ = _shape(src)
        nonunit = [i for i, n in enumerate(sdims) if n != 1]
        moved = [i for i in order if sdims[i] != 1]
        if moved == nonunit:
            self._relabel(op, tile, sdims, nonunit)
            return
        if len(nonunit) != 2 or moved != nonunit[::-1] or \
                (tile.rows, tile.cols) != (sdims[nonunit[0]], sdims[nonunit[1]]):
            raise Unsupported(f'a tt.trans {order} of a {list(sdims)} tile',
                              because='a tile is two dimensions; only swapping them '
                                      'is a transpose')
        if tile.desc is None:
            elem = tile.store
            esize = self._ELEM_BYTES[elem]
            addr = self._spill_region(tile.rows * tile.cols * esize)
            self._drain_tile(tile, addr, tile.cols * esize, elem)
            self.b.fence()
            desc = _Descriptor(None, base=addr, byte_strides=[tile.cols*esize, esize],
                               block=[tile.rows, tile.cols], elem=elem)
            tile.desc = (desc, [self.b.const(0), self.b.const(0)])
        desc, coords = tile.desc
        if not hasattr(desc, 'base'):
            raise Unsupported('tl.trans of a tile with no known base')

        elem = tile.dtype
        esize = self._ELEM_BYTES[elem]
        stride = desc.byte_strides[-2]
        row_elems = (self.b.const(stride // esize) if isinstance(stride, int)
                     else self.b.sbini('lshr', stride, esize.bit_length() - 1))
        base = self._descriptor_origin(desc, coords)
        self.b.comment(f"tl.trans: {tile.cols} columns, gathered "
                       f"{row_elems} elements apart (ISA sec 9.1)")
        self.target.require('gather_scatter', 'emit v.ld.gather for tl.trans')

        index = self.b.vbin('mul', self.b.arange(),
                            self.b.splat(row_elems),
                            dtype='i32',
                            comment='one element per source row')
        size = _SIZE_SUFFIX[esize]
        rows = []
        for r in range(tile.cols):
            at = base if r == 0 else self.b.sbini(
                'add', base, r * esize, comment=f"column {r}")
            rows.append(self.b.gather(at, index, dtype=elem,
                                      size=_load_suffix(size, elem)))

        rid = op.get_result(0).id()
        if esize == 4 or elem.startswith('i'):
            self._tiles[rid] = Tile('rows', tuple(rows), tile.cols,
                                    tile.rows, elem)
            return
        # Narrow: the lanes hold bits, not numbers. Straight into a
        # fragment, where they are bits again.
        self._tiles[rid] = self._rows_to_window(
            lambda r: rows[r], elem, elem, tile.rows, nrows=tile.cols)

    def _fuse_dot_add(self, op, a, b):
        """`x + tl.dot(a, b, 0)` as one accumulate into x's accumulator.

        Inductor's matmul template writes `acc += tl.dot(a, b)` as a dot into
        zero and an add: on this machine a fresh accumulator, a zeroing, and
        then sixteen rows of read-read-add-write to fold it into the carried
        one -- around a single matrix command. ISA sec 9C accumulates in
        place, so when x is an accumulator nothing else reads, the command
        goes into x and the add is a rename. Returns the tile, or None.
        """
        if not self._is_zero_tensor(op.get_operand(2)):
            return None
        value_users = getattr(op, 'value_users', None)
        users = (value_users(self, op.get_result(0)) if value_users else
                 self._value_users.get(op.get_result(0).id(), []))
        if len(users) != 1 or users[0][0].get_name() != 'arith.addf':
            return None
        add, k = users[0]
        other = add.get_operand(1 - k)
        x = self._tiles.get(other.id())
        if x is None or x.kind != 'accumulator' or (x.rows, x.cols) != (a.rows, b.cols) \
                or x.store != 'f32':
            return None
        other_users = (value_users(self, other) if value_users else
                       self._value_users.get(other.id(), []))
        if len(other_users) != 1:
            return None
        bar = self.b.barrier(name=f"mma{len(self.kernel.barriers)}")
        tok = self.b.barrier_arm(bar, arrivals=0, ops=1)
        self.b.comment('acc + tl.dot(a, b): accumulated in place (ISA sec 9C)')
        self.b.mma_async(x.handle, a.handle, b.handle, tok, k=self._mma_k(a),
                         dtype=_FP8_FORMATS.get(a.dtype, a.dtype))
        self.b.barrier_wait(tok)
        tile = Tile('accumulator', x.handle, a.rows, b.cols, 'f32')
        self._fused_add[add.get_result(0).id()] = tile
        self._tiles[op.get_result(0).id()] = tile
        return tile

    def _op_tt_dot(self, op):
        """`tl.dot`, onto ISA sec 9C.

        The accumulator is binary32 whatever the inputs are, and sec
        9C.1 fixes the order and the rounding, so there is nothing to
        choose here: the two fragments are already in windows, in the
        layout the transfer engine wrote and the MMA reads, and the
        command is the whole lowering.
        """
        a = self._tile_of(op.get_operand(0))
        b = self._tile_of(op.get_operand(1))
        f32_native = a.dtype == b.dtype == 'f32' and self._dot_f32_native(a, b)
        if a.dtype == b.dtype == 'f32' and not f32_native:
            self._dot_f32(op, a, b)
            return
        if a.dtype != b.dtype and a.dtype in _FP8_FORMATS and b.dtype in _FP8_FORMATS:
            # E4M3 x E5M2. ISA sec 9C's mod[3:2] names one input format for
            # both operands. FP16 holds every value of both encodings
            # exactly, and sec 9C.1 forms every product exactly and rounds
            # once per K step whatever the input format, so an FP16 MMA of
            # the converted operands is the same sum in the same order --
            # for one 16-deep K block; a deeper dot of two encodings is not
            # a native matrix operation (register_blocks._native_matrix).
            k = _parse_type(str(getattr(op, 'op', op).get_operand(0).get_type()))[0][-1]
            if k != a.cols or a.cols > self.target.vlen:
                raise Unsupported(
                    f'an E4M3 x E5M2 tl.dot with K={k}',
                    because="ISA sec 9C's mod[3:2] names one input format for both operands, "
                            'and the exact FP16 substitute is built for one K block of '
                            f'{self.target.vlen}',
                    remedy='one FP8 encoding for both operands, or a 16-deep K block '
                           '(TNCA_GEMM_TILE with K16)')
            self.b.comment('E4M3 x E5M2: both operands as FP16 fragments, exactly '
                           '(ISA sec 9C.1)')
            a, b = (self._rows_to_window(self._tile_row_getter(t), t.store, 'f16', t.cols,
                                         nrows=t.rows) for t in (a, b))
        # ISA sec 9C reads A and B from vector registers in the fragment
        # layout. A value computed in the vector unit is not in it, and
        # sec 8.4 reserves the pack that would put it there -- so it
        # goes out to memory and comes back through the engine, which
        # is the repack path a scratchpad-free design leaves.
        fragments = iter(self._mma_fragments(a, b))
        a, b = next(fragments)
        if a.dtype != b.dtype:
            raise Unsupported(
                f"a tl.dot of {a.dtype} with {b.dtype}: ISA sec 9C's "
                f"mod[3:2] names ONE input format for both operands")
        if a.dtype not in ('f16', 'bf16') and a.dtype not in _FP8_FORMATS and not f32_native:
            raise Unsupported(
                f"a tl.dot with {a.dtype} inputs",
                because="ISA sec 9C's mod[3:2] names FP16, BF16 and the two "
                        "FP8 encodings, and reserves the rest -- there is "
                        "no binary32 matrix unit to lower this onto",
                remedy='cast the operands to tl.float16, which is exact for '
                       'an integer input and a choice for a float one',
                source='doc/isa/TNCA-ISA-v0.1.md sec 9C')

        # A binary32 dot is not folded into `acc + tl.dot`: the vector path
        # this replaces rounded the block's sum from zero and then added it,
        # and m.mma.f32.async (ISA sec 9C.5) reproduces that bit for bit only
        # into a zeroed accumulator.
        fused = self._fuse_dot_add(op, a, b) if self.index_opt and not f32_native else None
        if fused is not None:
            for left, right in fragments:
                self._mma_into(fused.handle, left, right)
            return
        acc = self.b.accumulator(name=f"acc{len(self.kernel.accumulators)}")
        # `tt.dot`'s third operand is the value accumulated into. Triton
        # passes an explicit zero tensor for a plain product, and an
        # accumulator carried across a loop otherwise; only the first is
        # expressible while a tile has no way to enter an accumulator.
        cin = op.get_operand(2)
        if self._is_zero_tensor(cin):
            self.b.acc_zero(acc)
        else:
            _, ctype = _parse_type(str(cin.get_type()))
            get_c = self._row_getter(cin, a.rows, ctype)
            for r in range(a.rows):
                row = get_c(r)
                if ctype.startswith('i'):
                    row = self.b.vcvt('s32', 'f32', row)
                self.b.acc_write(acc, self.b.const(r), row)

        self._mma_into(acc, a, b)
        for left, right in fragments:
            self._mma_into(acc, left, right)

        folded = self._f32_dot_into(op, a, b) if f32_native and self.index_opt else None
        if folded is not None:
            # `x + tl.dot(a, b, 0)` with x a carried accumulator, as in
            # _dot_f32: the block's sum, formed from zero by the matrix
            # command, is added to x's rows in place -- the same dot and the
            # same add, without the sum's own tile and its copy into x.
            add, k, x = folded
            for r in range(a.rows):
                at = self.b.const(r)
                dot = self.b.acc_read(acc, at)
                held = self.b.acc_read(x.handle, at)
                pair = (held, dot) if k == 1 else (dot, held)
                self.b.acc_write(x.handle, at, self.b.vbin('add', *pair, dtype='f32'))
            tile = Tile('accumulator', x.handle, a.rows, b.cols, 'f32')
            self._fused_add[add.get_result(0).id()] = tile
            self._tiles[op.get_result(0).id()] = tile
            return

        _, rtype = _parse_type(str(op.get_result(0).get_type()))
        tile = Tile('accumulator', acc, a.rows, b.cols, 'f32')
        if rtype.startswith('i'):
            # The accumulator is binary32 (sec 9C) and the products were
            # integers, so every value in it IS an integer -- but the IR
            # calls the result i32, and an arith.sitofp on it would
            # otherwise reinterpret a float as one.
            get = self._tile_row_getter(tile)
            tile = self._materialise(
                lambda r: self.b.vcvt('f32', 's32', get(r)),
                a.rows, b.cols, rtype)
        self._tiles[op.get_result(0).id()] = tile

    def _mma_k(self, a):
        k = f'k{max(16, a.cols)}'
        if k not in self.target.mma['k_steps']:
            raise Unsupported(f'MMA K={a.cols} is not implemented by this target')
        return k

    def _mma_issue(self, acc, a, b):
        """One matrix command, issued and not awaited: the caller waits on the returned token before anything reads
        the accumulator or rewrites an operand window."""
        bar = self.b.barrier(name=f"mma{len(self.kernel.barriers)}")
        tok = self.b.barrier_arm(bar, arrivals=0, ops=1)
        self.b.mma_async(acc, a.handle, b.handle, tok, k=self._mma_k(a),
                         dtype=_FP8_FORMATS.get(a.dtype, a.dtype))
        return tok

    def _mma_into(self, acc, a, b):
        self.b.barrier_wait(self._mma_issue(acc, a, b))

    def _mma_fragments(self, a, b):
        """Retile immutable chunks when full operands leave no private VRF.

        K advances in order into the same accumulator, preserving sec 9C's
        binary32 product/sum order. No input is reloaded from its source.
        """
        from .footprints import fragment_registers
        logical = a.cols
        step = logical
        if self.large_tiles and f'k{logical}' not in self.target.mma['k_steps']:
            # K deeper than one command: the widest step that divides it, in
            # ascending K into the same accumulator (register_blocks).
            step = max(int(k[1:]) for k in self.target.mma['k_steps']
                       if logical % int(k[1:]) == 0)
        if (getattr(self, '_window_reuse', False) and
                a.dtype == b.dtype and a.dtype in ('f16', 'bf16') and
                2 * fragment_registers(16, logical, 16) >= self.target.vregs_per_rctx):
            candidates = [int(k[1:]) for k in self.target.mma['k_steps']
                          if int(k[1:]) < logical and logical % int(k[1:]) == 0
                          and 2 * fragment_registers(16, int(k[1:]), 16)
                          < self.target.vregs_per_rctx]
            if not candidates:
                raise Unsupported('no MMA fragment leaves private vector registers')
            step = max(candidates)
        if step == logical:
            yield (self._as_fragment(a, 'the left operand of tl.dot'),
                   self._as_fragment(b, 'the right operand of tl.dot'))
            return
        if a.kind != 'column-chunks' or b.kind != 'row-chunks' or any(
                p.kind == 'window' for p in a.handle + b.handle):
            raise Unsupported('MMA resource retile requires immutable row/column chunks',
                              remedy='snapshot packed input windows before retile')
        plans = getattr(self, '_mma_retiles', set())
        plans.add((logical, step))
        self._mma_retiles = plans
        cache = getattr(self, '_register_mma_fragment_cache', None)
        for start in range(0, logical, step):
            pair = []
            for side, parent in enumerate((a, b)):
                key = ('mma-k-slice', id(parent), side, start, step)
                if cache is not None and key in cache:
                    self._mma_fragment_reuses = getattr(self, '_mma_fragment_reuses', 0) + 1
                    pair.append(cache[key])
                    continue
                parts = parent.handle[start // self.target.vlen:(start + step) // self.target.vlen]
                tile = Tile(parent.kind, parts, parent.rows if side == 0 else step,
                            step if side == 0 else parent.cols, parent.dtype,
                            store=parent.store)
                fragment = self._as_fragment_uncached(tile, 'resource-retiled tl.dot')
                if cache is not None:
                    cache[key] = fragment
                pair.append(fragment)
            yield tuple(pair)

    def _dot_f32_native(self, a, b):
        """Whether this binary32 dot is one m.mma.f32.async (ISA sec 9C.5).

        The command is a whole 16x16x16 step over binary32 fragments, one row
        a register, and exists where the target has CAPABILITY0.MATRIX_F32.
        Its sum is the vector FMA chain of `_dot_f32` bit for bit, so the
        choice is the capability and the shape, and nothing about the values.
        """
        v = self.target.vlen
        return (self.target.has('matrix_f32')
                and a.rows == a.cols == b.rows == b.cols == v
                and a.store == b.store == 'f32'
                and a.kind in self._F32_FRAGMENT_KINDS and b.kind in self._F32_FRAGMENT_KINDS)

    _F32_FRAGMENT_KINDS = ('window', 'rows', 'lazy', 'accumulator', 'spilled')

    def _f32_fragment(self, tile):
        """A binary32 tile as the fragment m.mma.f32.async reads.

        ISA sec 9C.5: sixteen consecutive registers, one row each. A tile the
        transfer engine loaded is that already. Any other is sixteen vector
        registers that are each a row, so the repack is a move into the
        window -- no trip through memory, because there is nothing to pack.
        """
        if tile.kind == 'window':
            return tile
        get = self._tile_row_getter(tile)
        window = self._window_for(tile.rows, tile.cols, 'f32')
        self.b.comment(f"a {tile.rows}x{tile.cols} f32 tile as a matrix fragment: "
                       f"one row a register (ISA sec 9C.5)")
        for r in range(tile.rows):
            self.b.window_put(window, r, get(r))
        return Tile('window', window, tile.rows, tile.cols, 'f32')

    # Rows of a binary32 dot advanced together (_dot_f32): enough that a
    # row's next FMA issues after its previous one has left the FP unit
    # (three instructions a row and K step), few enough that the rows in
    # flight and their broadcast lanes stay a handful of registers.
    _F32_DOT_ROWS = 4

    def _dot_f32(self, op, a, b):
        """Full binary32 dot through vector FMAs, with no FP16 narrowing.

        Where the target has no binary32 matrix command (`_dot_f32_native`).
        Broadcast each element of an A
        row and FMA the corresponding B row into a vector, then keep that
        result in an accumulator row. This also accepts a nonzero C tile.
        """
        if a.cols != b.rows or a.cols > self.target.vlen:
            raise Unsupported(
                f"an f32 dot of {a.rows}x{a.cols} and {b.rows}x{b.cols}",
                because='the vector dot path needs matching K dimensions '
                        'and one vector per input row')
        get_a = self._tile_row_getter(a)
        get_b = self._tile_row_getter(b)
        cin = op.get_operand(2)
        if self._is_zero_tensor(cin):
            zero = self._fconst(0.0)
            get_c = lambda r: zero
        else:
            get_c = self._row_getter(cin, a.rows, 'f32')

        # Each row's K FMAs are a dependent chain. A row at a time, every
        # FMA waited for the one before it (the core issues in order and a
        # reader of a register being written waits at issue). Rows are
        # independent, so _F32_DOT_ROWS of them advance together, one K
        # step at a time: the same FMAs on the same operands in the same
        # order within each row -- the result bits do not change -- with
        # the other rows' work between two links of a chain.
        group = self._F32_DOT_ROWS
        done = {}

        def rows_from(first):
            rs = range(first, min(first + group, a.rows))
            avs = [get_a(r) for r in rs]
            accs = [get_c(r) for r in rs]
            for k in range(a.cols):
                bk = get_b(k)
                # A[r][k] in every lane: one v.permute through an index
                # vector of k's, shared by the rows of the group (it was an
                # extract to a scalar register and a splat back, a row).
                index = self.b.vmovi(k)
                lanes = [self.b.vshuffle('permute', av, index, dtype='f32') for av in avs]
                accs = [self.b.vfma(lane, bk, acc, dtype='f32')
                        for lane, acc in zip(lanes, accs)]
            return rs, accs

        folded = self._f32_dot_into(op, a, b) if self.index_opt else None
        if folded is not None:
            # `x + tl.dot(a, b, 0)` with x a carried accumulator (a GEMM
            # template's `acc += tl.dot(a, b)`): each row of the dot is
            # added to x's row and written back where it came from. The
            # same dot and the same add -- the dot used to go to an
            # accumulator of its own first, sixteen rows written and read
            # back, and the sum was then copied into x by the yield.
            add, k, x = folded
            for first in range(0, a.rows, group):
                rs, accs = rows_from(first)
                for r, dot in zip(rs, accs):
                    at = self.b.const(r)
                    held = self.b.acc_read(x.handle, at)
                    pair = (held, dot) if k == 1 else (dot, held)
                    self.b.acc_write(x.handle, at, self.b.vbin('add', *pair, dtype='f32'))
            tile = Tile('accumulator', x.handle, a.rows, b.cols, 'f32')
            self._fused_add[add.get_result(0).id()] = tile
            self._tiles[op.get_result(0).id()] = tile
            return

        def row(r):
            if r not in done:
                done.update(zip(*rows_from(r - r % group)))
            return done.pop(r)

        self._tiles[op.get_result(0).id()] = self._materialise(
            row, a.rows, b.cols, 'f32')

    def _f32_dot_into(self, op, a, b):
        """(the add, the dot's operand index in it, x) when this binary32
        dot into zero is read only by `x + dot` with x an accumulator tile
        nothing else reads; else None. The conditions of _fuse_dot_add."""
        if not self._is_zero_tensor(op.get_operand(2)):
            return None
        value_users = getattr(op, 'value_users', None)
        users = (value_users(self, op.get_result(0)) if value_users else
                 self._value_users.get(op.get_result(0).id(), []))
        if len(users) != 1 or users[0][0].get_name() != 'arith.addf':
            return None
        add, k = users[0]
        other = add.get_operand(1 - k)
        x = self._tiles.get(other.id())
        if x is None or x.kind != 'accumulator' or (x.rows, x.cols) != (a.rows, b.cols) \
                or x.store != 'f32':
            return None
        other_users = (value_users(self, other) if value_users else
                       self._value_users.get(other.id(), []))
        if len(other_users) != 1:
            return None
        return add, k, x

    def _as_fragment(self, tile, what):
        cache = getattr(self, '_register_mma_fragment_cache', None)
        if cache is None:
            return self._as_fragment_uncached(tile, what)
        key = id(tile)
        if key not in cache:
            cache[key] = self._as_fragment_uncached(tile, what)
        else:
            self._mma_fragment_reuses = getattr(self, '_mma_fragment_reuses', 0) + 1
        return cache[key]

    def _as_fragment_uncached(self, tile, what):
        """This tile in the layout `m.mma.async` reads."""
        if tile.kind in ('row-chunks', 'column-chunks') and tile.handle and \
                any(p.kind == 'deferred' for p in tile.handle):
            merged = (self._merge_deferred(tile)
                      if all(p.kind == 'deferred' for p in tile.handle) else None)
            if merged is not None:
                self._kmerge_loads = getattr(self, '_kmerge_loads', 0) + 1
                return merged
            for p in tile.handle:
                self._materialize_deferred(p)
        if (tile.dtype == 'f32' and tile.store == 'f32' and self.target.has('matrix_f32')
                and tile.kind in self._F32_FRAGMENT_KINDS):
            return self._f32_fragment(tile)
        if tile.kind == 'row-chunks':
            getters = [self._tile_row_getter(p) for p in tile.handle]
            return self._rows_to_window(
                lambda r: getters[r // self.target.vlen](r % self.target.vlen),
                tile.handle[0].store, tile.dtype, tile.cols, nrows=tile.rows)
        if tile.kind == 'column-chunks':
            # Pack each row's K chunks into one row-major fragment. Narrow
            # stores preserve lane bits; computed f32 rows convert explicitly.
            esize = self._ELEM_BYTES[tile.dtype]
            addr = self._spill_region(tile.rows * tile.cols * esize)
            for column, part in enumerate(tile.handle):
                get = self._tile_row_getter(part)
                for r in range(tile.rows):
                    v = get(r)
                    if part.store != tile.dtype:
                        v = self.b.vcvt(part.store, tile.dtype, v)
                    offset = (r * tile.cols + column * self.target.vlen) * esize
                    at = addr if offset == 0 else self.b.sbini('add', addr, offset)
                    self.b.store(at, v, size=_SIZE_SUFFIX[esize])
            self.b.fence()
            desc = self._build_descriptor(base=addr, elem=tile.dtype,
                extents=[tile.rows, tile.cols], byte_strides=[tile.cols * esize, esize],
                block_shape=[tile.rows, tile.cols], what='K-wide matrix repack')
            zero = self.b.const(0)
            return self._dma_in(desc, [zero, zero], [tile.rows, tile.cols], tile.dtype,
                                'K-wide matrix repack')
        if tile.dtype in ('i8', 'i32'):
            return self._integer_fragment(tile)
        if tile.kind == 'window':
            return tile
        if tile.dtype in _FP8_FORMATS:
            return self._rows_to_window(self._tile_row_getter(tile),
                                        tile.dtype, tile.dtype, tile.cols,
                                        nrows=tile.rows)
        if tile.dtype in ('i8', 'i32'):
            return self._integer_fragment(tile)
        if tile.dtype not in ('f16', 'bf16'):
            raise Unsupported(
                f"{what}: a computed {tile.dtype} tile",
                because="ISA sec 9C's mod[3:2] names FP16, BF16 and the two "
                        "FP8 encodings as input formats, and nothing else",
                remedy='convert it, which tl.dot on a narrower type does '
                       'anyway')
        return self._rows_to_window(self._tile_row_getter(tile), tile.store,
                                    tile.dtype, tile.cols, nrows=tile.rows)

    # The largest K for which an INT8 product accumulated in binary32 is
    # exact. |a*b| <= 128*128 = 2**14, and every partial sum has to stay
    # at or below 2**24, where binary32 still represents every integer.
    INT8_EXACT_K = (1 << 24) // (1 << 14)

    def _integer_fragment(self, tile):
        """An integer tile as an FP16 MMA operand, exactly.

        ISA sec 9C's `mod[3:2]` has FP16, BF16 and the two FP8
        encodings; there is no integer mode. Converting is not an
        approximation of one:

          * every INT8 is an integer of magnitude at most 128, and FP16
            represents every integer up to 2048 exactly, so the operands
            convert without loss;
          * sec 9C.1 forms the product at full width and rounds once per
            accumulation step, so each product -- at most 2**14 -- is
            exact in binary32;
          * every partial sum is an integer of magnitude at most
            K * 2**14, and binary32 represents every integer up to
            2**24, so no step rounds either.

        Which makes the result the exact integer dot product for K up to
        INT8_EXACT_K. Above that a partial sum could round, so it is
        refused rather than quietly approximated.
        """
        if tile.cols > self.INT8_EXACT_K:
            raise Unsupported(
                f"an integer tl.dot with K={tile.cols}",
                because=f"ISA sec 9C has no integer MMA, and the exact FP "
                        f"substitute holds only while every partial sum "
                        f"stays below 2**24 -- K up to "
                        f"{self.INT8_EXACT_K}",
                source='doc/isa/TNCA-ISA-v0.1.md sec 9C.1')
        get = self._tile_row_getter(tile)
        self.b.comment(f"an {tile.dtype} MMA operand as f16: exact for "
                       f"K <= {self.INT8_EXACT_K} (ISA sec 9C.1)")
        rows = [self.b.vcvt('s32', 'f32', get(r),
                            comment=f"row {r}: integer -> f32, exact")
                for r in range(tile.rows)]
        return self._rows_to_window(lambda r: rows[r], 'f32', 'f16',
                                    tile.cols, nrows=tile.rows)

    def _is_zero_tensor(self, value):
        pending = self._pending_const.get(value.id())
        if pending is None:
            return False
        return int(pending[1]) == 0

    # ---- a tile in the vector unit ----------------------------------------
    #
    # A third place a 2-D value can be, besides a transfer-engine window
    # and an accumulator: sixteen vector registers, one per row. That is
    # where elementwise arithmetic on a tile happens, because a vector
    # register is one row of one and there is nothing else it could be.
    #
    # Moving between the three is asymmetric, and the asymmetry is the
    # ISA's rather than this compiler's:
    #
    #   accumulator -> rows   `a.vread`, one instruction a row (sec 9B)
    #   rows -> accumulator   `a.vwrite`, likewise
    #   window -> rows        NOT POSSIBLE for a narrow type. Unpacking
    #                         a 16x16 FP16 fragment needs v.unpack.f16,
    #                         which sec 8.4 reserves.
    #   rows -> window        through memory: a per-lane 16-bit store
    #                         writes 32 contiguous bytes a row, and
    #                         sixteen of those ARE the fragment (9C.2).

    def _row_getter(self, value, rows, elem):
        """A function from row index to that row, in a vector register.

        Rows are pulled one at a time rather than all sixteen at once.
        That is not a micro-optimisation: there are 64 vector registers
        and 16 predicate ones, a fragment window costs eight, and a
        FlashAttention step has three tiles live. Materialising every
        row of every tile ran the allocator out.
        """
        tile = self._tiles.get(value.id())
        if tile is not None:
            return self._tile_row_getter(tile, elem)
        sep = self._sep.get(value.id())
        if sep is not None:
            em = _SepEmitter(self)
            return lambda r: em.row_value(sep, r)
        aff = self._affine_of(value)
        if aff is not None:
            return lambda r: self._affine_row(aff, r)
        shape, selem = _parse_type(str(value.get_type()))
        if not isinstance(shape, tuple):
            v = self._vec(value, elem)
            return lambda r: v
        pending = self._pending_const.get(value.id())
        if pending is not None and pending[0] == 'tile':
            # A dense constant over the tile: the same value in every
            # lane of every row, so one register serves all sixteen.
            v = self.b.vmovi(int(pending[1]), dtype=pending[2])
            if elem == 'i1':
                v = self.b.vcmp('ne', v, self.b.vmovi(0))
            return lambda r: v
        # A one-row block (1, n) that an operation produced as a register
        # rather than as a tile -- a row loaded through a descriptor, or a
        # packed value: its only row is that register. Inductor's descriptor
        # reductions (`sdpa_decode`) reach here with one.
        held = self._v.get(value.id())
        if (len(shape) == 2 and shape[0] == 1 and held is not None
                and getattr(held, 'kind', None) == VECTOR):
            if elem == 'i1':
                held = self.b.vcmp('ne', held, self.b.vmovi(0))
            return lambda r: held
        raise Unsupported(
            f"a 2-D operand of type {value.get_type()} that is not a tile")

    def _rows_replicated(self, value):
        """Whether every row `_row_getter(value)` yields holds one value in
        all of its lanes (Tile.replicated). Follows the getter's own cases;
        anything not proven is False."""
        tile = self._tiles.get(value.id())
        if tile is not None:
            if tile.kind == 'col':
                # The getter splats a scalar handle and hands a vector one
                # over as it is; only the first is proven here.
                return all(getattr(h, 'kind', None) == SCALAR for h in tile.handle)
            return tile.replicated
        aff = self._affine_of(value)
        if aff is not None:
            # `_affine_row`: lane i is col_stride * i plus the row's base.
            return aff.col_stride == 0
        shape, _ = _parse_type(str(value.get_type()))
        if not isinstance(shape, tuple):
            return False
        pending = self._pending_const.get(value.id())
        # A dense constant: one `v.movi` serves every row.
        return pending is not None and pending[0] == 'tile'

    def _equal_a_stage_enabled(self):
        import os
        return self.target.has('matrix_dp') and os.environ.get('TNCA_X8_EQUAL_A_STAGE', '1') != '0'

    def _uniform_lanes(self, value):
        """Prove a data vector has the same value in all active lanes."""
        key = value.id()
        if key in self._uniform_vectors:
            return True
        tile = self._tiles.get(key)
        if tile is not None and tile.kind == 'col' and tile.equal_rows:
            return True
        if self._pending_const.get(key, (None,))[0] in ('scalar', 'vector'):
            return True
        original = getattr(value, 'value', value)
        defining = self._ttir_def(original)
        return defining is not None and defining.get_name() == 'tt.splat'

    def _equal_rows(self, value):
        """Conservative proof that all rows of this tile contain equal lanes."""
        shape, _ = _parse_type(str(value.get_type()))
        tile = self._tiles.get(value.id())
        if tile is not None and (tile.rows == 1 or tile.equal_rows):
            return True
        if not isinstance(shape, tuple) or shape[0] == 1:
            return tile is None or tile.rows == 1
        if self._pending_const.get(value.id(), (None,))[0] == 'tile':
            return True
        original = getattr(value, 'value', value)
        defining = self._ttir_def(original)
        if defining is not None and defining.get_name() == 'tt.broadcast':
            s, _ = _parse_type(str(defining.get_operand(0).get_type()))
            return isinstance(s, tuple) and s[0] == 1
        return False

    def _equal_rows_enabled(self):
        import os
        return (self.target.has('matrix_dp') and
                os.environ.get('TNCA_EQUAL_ROWS', '1') != '0')

    def _equal_row_tile(self, value, rows, cols, elem):
        """Hold one equal row in scratch to avoid a long-lived vector."""
        if value.kind == PRED:
            return Tile('lazy', lambda r: value, rows, cols, elem, equal_rows=True)
        off = self._take_scratch(self.target.vlen * 4)
        at = self.b.sbini('add', self._scratch_base(), off)
        self.b.store(at, value, size='w')
        self.b.fence()
        return Tile('lazy', lambda r: self.b.load(self.b.sbini('add', self._scratch_base(), off),
                                                  dtype=elem, size='w'),
                    rows, cols, elem, equal_rows=True)

    def _shape_mask(self, width, mask=None):
        if width >= self.target.vlen:
            return mask
        active = self.b.vcmp('lt', self.b.arange(), self.b.splat(self.b.const(width)))
        return active if mask is None else self.b.pbin('and', active, mask)

    def _affine_row(self, aff, r):
        if self.index_opt:
            return self._affine_row_opt(aff, r)
        base = self.b.const(aff.const + aff.row_stride * r)
        base = self._add_dynamic(base, aff, 1)
        lanes = self.b.vbin('mul', self.b.arange(),
                           self.b.splat(self.b.const(aff.col_stride)), dtype='i32')
        return self.b.vbin('add', lanes, self.b.splat(base), dtype='i32')

    def _affine_row_opt(self, aff, r):
        """Row r of an affine index, built from parts computed once
        (index_opt): the runtime terms summed once per index, the lane ramp
        once per stride; a row that does not vary across lanes is one
        splat. Unoptimised, every row rebuilt all of it -- a 16x16 store's
        mask and address were five hundred instructions."""
        dyn_key = ('dyn', id(aff))
        dyn = self._aff_cache.get(dyn_key)
        if dyn is None and aff.dynamic:
            dyn = self._add_dynamic(self.b.const(0), aff, 1)
            self._aff_cache[dyn_key] = dyn
        if aff.row_stride == 0:
            # The same in every row: built once.
            whole = self._aff_cache.get(('row', id(aff)))
            if whole is not None:
                return whole
        k = aff.const + aff.row_stride * r
        if dyn is None:
            base = self._const_scalar(k)
        else:
            base = dyn if k == 0 else self.b.sbini('add', dyn, k)
        if aff.col_stride == 0:
            row = self.b.splat(base, dtype='i32')
            if aff.row_stride == 0:
                self._aff_cache[('row', id(aff))] = row
            return row
        lane_key = ('lanes', aff.col_stride)
        lanes = self._aff_cache.get(lane_key)
        if lanes is None:
            lanes = self.b.arange() if aff.col_stride == 1 else self.b.vbin(
                'mul', self.b.arange(), self.b.splat(self.b.const(aff.col_stride)), dtype='i32')
            self._aff_cache[lane_key] = lanes
        if k == 0 and dyn is None:
            row = lanes
        else:
            row = self.b.vbin('add', lanes, self.b.splat(base), dtype='i32')
        if aff.row_stride == 0:
            self._aff_cache[('row', id(aff))] = row
        return row

    def _offset_row(self, offset):
        if isinstance(offset, Affine2D):
            return lambda r: self._affine_row(offset, r)
        get = self._tile_row_getter(offset)
        # A pointer broadcast keeps its accumulated offset tile. A 1xN
        # offset therefore repeats row zero when a later addptr makes MxN.
        return (lambda r: get(0)) if offset.rows == 1 else get

    def _lane0(self):
        """A mask with lane 0 active and nothing else."""
        if self._lane0_mask is None:
            self._lane0_mask = self.b.vcmp(
                'lt', self.b.arange(), self.b.splat(self.b.const(1)))
        return self._lane0_mask

    def _broadcast_scalar(self, v, dtype):
        return v if v.kind in (VECTOR, PRED) else self.b.splat(v, dtype=dtype)

    def _tile_row_getter(self, tile, elem=None):
        if tile.kind == 'spilled':
            def row(r):
                at = self.b.sbini('add', self._scratch_base(),
                                  tile.handle + r * self.target.vlen * 4)
                return self.b.load(at, dtype=tile.store, size='w')
            return row
        if tile.kind == 'rows':
            return lambda r: tile.handle[r]
        if tile.kind == 'lazy':
            return tile.handle
        if tile.kind == 'col':
            # One value per row, the same across the row.
            return lambda r: self._broadcast_scalar(
                tile.handle[r], elem or tile.dtype)
        if tile.kind == 'accumulator':
            return lambda r: self.b.acc_read(tile.handle, self.b.const(r))
        if (tile.kind == 'window' and getattr(self, '_packed_window_unpack', False)
                and tile.store in ('f16', 'bf16') and tile.cols == self.target.vlen):
            def unpack(r):
                # The fragment packs two 16-bit elements in each 32-bit lane,
                # and two VLEN-wide rows in each window register. Read that
                # snapshot through existing v.get/v.put, never external memory.
                packed = self.b.window_reg(tile.handle, r // 2, dtype='i32')
                out = self.b.splat(self.b.const(0), dtype=tile.store)
                mask = self.b.const(0xffff)
                for pair in range(self.target.vlen // 2):
                    word = self.b.vextract(packed, (r % 2) * (self.target.vlen // 2) + pair)
                    low = self.b.sbin('and', word, mask)
                    high = self.b.sbin('and', self.b.sbini('lshr', word, 16), mask)
                    self.b.vinsert(out, 2 * pair, low)
                    self.b.vinsert(out, 2 * pair + 1, high)
                self._packed_unpack_rows = getattr(self, '_packed_unpack_rows', 0) + 1
                return out
            return unpack
        if tile.kind == 'window' and tile.desc is not None and self._ELEM_BYTES[tile.store] < 4:
            desc, coords = tile.desc
            base = self._descriptor_origin(desc, coords)
            def row(r):
                at = self._scaled_address(base, r, desc.byte_strides[-2])
                return self.b.load(at, dtype=tile.store,
                                  size=_load_suffix(_SIZE_SUFFIX[self._ELEM_BYTES[tile.store]], tile.store))
            return row
        if tile.kind == 'window' and self._ELEM_BYTES[tile.dtype] == 4 \
                and tile.cols == self.target.vlen:
            # A 32-bit fragment is one row per register (sec 9C.2: the
            # fragment is a flat row-major byte array, and sixteen words
            # is exactly a vector register). No unpacking, so the
            # window's registers ARE the rows, named not copied.
            return lambda r: self.b.window_reg(tile.handle, r,
                                               dtype=tile.dtype)
        raise Unsupported(
            f"elementwise arithmetic on a {tile.dtype} tile that is in a "
            f"transfer window",
            because='reading one element per lane out of a packed fragment '
                    'needs v.unpack.f16, which ISA sec 8.4 reserves',
            remedy='do the arithmetic on a tl.dot result, which is in an '
                   'accumulator')

    def _rows_of(self, tile):
        """Every row of a tile at once. Prefer `_tile_row_getter`."""
        get = self._tile_row_getter(tile)
        return tuple(get(r) for r in range(tile.rows))

    def _materialise(self, rows_fn, rows, cols, elem, remat=False):
        """Where a computed tile goes once it exists.

        `remat`: the caller has shown that evaluating the rule again at every use is correct and cheap (a widened load,
        _remat_ok); the tile then stays a rule instead of going to scratch, when scratch is where it would go.

        An accumulator, when the element is 32 bits wide. A0..A15 are
        16x16 of binary32 (ISA sec 9B) -- which is a tile, exactly, and
        is the storage this machine provides for one. Writing each row
        back as it is computed keeps one vector register live instead of
        sixteen, and `a.vread` brings a row back when something wants it.

        A mask cannot go there: a predicate is not a vector register. So
        an i1 tile stays a rule for computing a row, re-applied by
        whoever reads one. A comparison is a single instruction, so
        recomputing it costs less than holding sixteen of the sixteen
        predicate registers.
        """
        if elem == 'i1':
            return Tile('lazy', rows_fn, rows, cols, elem)
        if self._ELEM_BYTES.get(elem) != 4 or elem == 'i32' or len(self.kernel.accumulators) >= 8:
            if remat:
                self._rematerialised = getattr(self, '_rematerialised', 0) + 1
                return Tile('lazy', rows_fn, rows, cols, elem)
            offset = self._take_scratch(rows * self.target.vlen * 4)
            addr = self.b.sbini('add', self._scratch_base(), offset)
            for r in range(rows):
                at = addr if r == 0 else self.b.sbini('add', addr, r * self.target.vlen * 4)
                self.b.store(at, rows_fn(r), size='w')
            self.b.fence()
            return Tile('spilled', offset, rows, cols, elem)
        acc = self.b.accumulator(name=f"acc{len(self.kernel.accumulators)}")
        self.b.comment(f"a computed {rows}x{cols} tile, into an accumulator "
                       f"(ISA sec 9B)")
        for r in range(rows):
            self.b.acc_write(acc, self.b.const(r), rows_fn(r))
        return Tile('accumulator', acc, rows, cols, elem)

    def _row_vector_form(self, value, elem):
        """`value` (a [R, 1] float tile) as one register, lane r holding row r; None when it is not one."""
        tile = self._tiles.get(value.id())
        if tile is not None:
            return tile.row_vector if (tile.cols == 1 and tile.dtype == elem) else None
        pending = self._pending_const.get(value.id())
        if pending is not None and pending[0] == 'tile' and str(pending[2]) == elem:
            return self.b.vmovi(int(pending[1]), dtype=pending[2])     # the same bits in every lane, as _row_getter
        return None

    def _tile_binary(self, op, build, extra=None):
        """An elementwise operation over a tile, a row at a time.

        `extra`, when given, is a function of the row whose result is passed to `build` after the operands' rows.
        """
        shape, elem = _parse_type(str(op.get_result(0).get_type()))
        # An N-D tile is prod(shape[:-1]) rows of shape[-1].
        rows, cols = math.prod(shape[:-1]), shape[-1]
        if (extra is None and cols == 1 and rows <= self.target.vlen and elem == 'f32' and self.index_opt
                and os.environ.get('TNCA_ROW_VECTORS', '1') != '0'
                and not (self._equal_rows_enabled()
                         and all(self._equal_rows(op.get_operand(i)) for i in range(op.get_num_operands())))):
            # An operation on [R, 1] tiles that are one value per row: lane-wise, so once on the register that
            # holds the rows, not R times on a splat of each (`max(a_s[:, None], eps)`, `1 / l[:, None]`).
            forms = [self._row_vector_form(op.get_operand(i), elem) for i in range(op.get_num_operands())]
            if all(f is not None for f in forms) and any(
                    getattr(self._tiles.get(op.get_operand(i).id()), 'row_vector', None) is not None
                    for i in range(op.get_num_operands())):
                vec = build(forms, elem)
                self._tiles[op.get_result(0).id()] = self._row_vector_tile(vec, rows, elem)
                return
        getters = [self._row_getter(op.get_operand(i), rows, elem)
                   for i in range(op.get_num_operands())]
        if extra is not None:
            getters = getters + [extra]
        if (self._equal_rows_enabled()
                and all(self._equal_rows(op.get_operand(i)) for i in range(op.get_num_operands()))):
            value = build([g(0) for g in getters], elem)
            self._tiles[op.get_result(0).id()] = self._equal_row_tile(value, rows, cols, elem)
            return
        # Every `build` is lane-wise, so replicated operand rows give a
        # replicated result row.
        replicated = all(self._rows_replicated(op.get_operand(i))
                         for i in range(op.get_num_operands()))
        if self._deferrable(op):
            self._tiles[op.get_result(0).id()] = Tile(
                'lazy', lambda r: build([g(r) for g in getters], elem), rows, cols, elem,
                replicated=replicated)
            return
        tile = self._materialise(
            lambda r: build([g(r) for g in getters], elem),
            rows, cols, elem)
        tile.replicated = replicated
        self._tiles[op.get_result(0).id()] = tile

    # Operations a deferred tile may not be computed across: they write
    # memory or an accumulator in place (`acc + tl.dot` accumulates into the
    # tile it reads), or leave the block.
    _NOT_ACROSS = ('tt.store', 'tt.descriptor_store', 'tt.atomic_rmw', 'tt.atomic_cas',
                   'tt.dot', 'tt.dot_scaled', 'tt.call', 'tt.return', 'tt.assert',
                   'tt.print', 'tt.descriptor_scatter')

    def _deferrable(self, op):
        """index_opt: may this tile be a rule for its rows, computed where its
        one user reads them, rather than written to an accumulator or to
        scratch and read back (_materialise)?

        Yes when the user is in the same block and nothing between the two
        writes memory or an accumulator or leaves the block -- so a row
        computed late is the row computed now. Inductor's GEMM epilogue is
        the case: the bias loaded, widened, added to the accumulator,
        narrowed and stored is five tile operations, and materialising each
        made 112 accumulator and memory accesses a tile where reading the
        accumulator, loading the bias row and storing take 48."""
        if not self.index_opt:
            return False
        # A register chunk or row-chunk uses virtual SSA identities. The
        # original TTIR operation's use/effect order decides deferral even
        # for ordinary N32 tiles, not only the extended large-tile path.
        # Looking up virtual ids found no users and materialised every
        # narrow operand chunk through scratch before its MMA repack.
        while hasattr(op, 'op'):
            op = op.op
        users = self._value_users.get(op.get_result(0).id(), [])
        if len(users) != 1:
            return False
        user = users[0][0]
        i, j = self._op_pos.get(id(op)), self._op_pos.get(id(user))
        if i is None or j is None or j <= i or user.get_block().id() != op.get_block().id():
            return False
        for o in self._all_ops[i + 1:j]:
            name = o.get_name()
            if name in self._NOT_ACROSS or name.startswith(('scf.', 'cf.')):
                return False
        return True

    # Operations a value may not be re-evaluated across: a store (or anything that writes memory or calls out) may
    # change what a load would read, and a region leaves the straight line.
    _REMAT_BARRIER = ('tt.store', 'tt.descriptor_store', 'tt.atomic_rmw', 'tt.atomic_cas', 'tt.call', 'tt.return',
                      'tt.assert', 'tt.print', 'tt.descriptor_scatter', 'tt.descriptor_reduce')

    def _remat_ok(self, op, src):
        """May this conversion of a loaded tile be evaluated again at each of its (few) uses?

        Yes when the converted operand is a plain `tt.load` and the conversion has two or three users, all in the
        same block after it, with no store, atomic, call or region between it and the last of them: a load issued
        later then reads the bytes the first one read. The tile would otherwise go to scratch (a store of every
        row and a load a use); two loads of the same rows from the tensor cost less than that, and need no scratch.
        """
        if not self.index_opt or os.environ.get('TNCA_REMAT_LOADS', '1') == '0':
            return False
        orig = op
        while hasattr(orig, 'op'):
            orig = orig.op
        value = getattr(src, 'value', src)
        while hasattr(value, 'value'):
            value = value.value
        d = self._value_def.get(value.id())
        if d is None or d.get_name() != 'tt.load':
            return False
        users = self._value_users.get(orig.get_result(0).id(), [])
        if not 2 <= len(users) <= 3:
            return False
        i = self._op_pos.get(id(orig))
        if i is None:
            return False
        last = i
        for user, _k in users:
            j = self._op_pos.get(id(user))
            if j is None or j <= i or user.get_block().id() != orig.get_block().id():
                return False
            last = max(last, j)
        for o in self._all_ops[i + 1:last]:
            name = o.get_name()
            if name in self._REMAT_BARRIER or name.startswith(('scf.', 'cf.')):
                return False
        return True

    def _is_2d(self, op):
        return isinstance(
            _parse_type(str(op.get_result(0).get_type()))[0], tuple)

    def _op_tt_reduce_2d(self, op, kind, elem):
        """A reduction over a tile.

        Along the last axis it is ISA sec 8.7 applied to each row, which
        leaves one value per row.

        Along the first axis it is NOT a sec 8.7 reduction at all: it
        combines lane n of every row, and sixteen rows in sixteen
        registers combine with fifteen ordinary lane-local operations
        into one register. The answer is a vector, not a column, and it
        needs no cross-lane instruction.
        """
        tile = self._tile_of(op.get_operand(0))
        axis = op.get_int_attr('axis')
        shapes = getattr(self, '_reduction_tiles', set())
        shapes.add((tile.rows, tile.cols, axis))
        self._reduction_tiles = shapes
        get = self._tile_row_getter(tile, elem)
        rid = op.get_result(0).id()

        if axis == 0:
            if kind in ('max_prop', 'min_prop'):
                # lane-local down the tile: sec 8.3's `.prop` form is exactly
                # the NaN-propagating combinator, one element pair at a time
                acc = get(0)
                for r in range(1, tile.rows):
                    acc = self.b.vbin(kind[:3], acc, get(r), dtype=elem, fmm='prop')
                self._v[rid] = acc
                return
            acc = get(0)
            for r in range(1, tile.rows):
                acc = self.b.vbin(kind, acc, get(r), dtype=elem,
                                  comment=f"down the tile: row {r}"
                                  if r == 1 else None)
            self._v[rid] = acc
            return

        self._tiles[rid] = Tile(
            'col',
            tuple(self._reduce_vec(kind, get(r), dtype=elem, mask=self._shape_mask(tile.cols),
                                   broadcast=elem.startswith('f'))
                  for r in range(tile.rows)),
            tile.rows, 1, elem)

    # ---- where a float lives ----------------------------------------------
    #
    # There is no scalar floating-point unit. ISA sec 7 has `s.add` and
    # `s.max.s` and no `s.fadd`, no scalar divide and no scalar SFU, so a
    # TTIR value of type `f32` -- what `tl.sum` returns, and what every
    # mean and every norm then divides by -- cannot be held in a scalar
    # register and operated on there.
    #
    # It is held in a vector register, broadcast to every lane. Sec 8.7's
    # `mod[0] = 1` reduction form produces exactly that, so the broadcast
    # costs nothing at the point the value is created, and `tt.splat` of
    # such a value is then a rename rather than an instruction.

    def _is_float_scalar(self, ttir_value):
        _, elem = _parse_type(str(ttir_value.get_type()))
        return elem.startswith('f') and elem != 'f'

    def _float_shape(self, op):
        """The shape a float operation should be lowered at.

        A tensor result keeps its own shape. A scalar float result is
        still lowered in the vector unit, because that is the only unit
        that has floating point -- so it reports VLEN, and the result is
        recorded as a broadcast value.
        """
        shape, elem = _parse_type(str(op.get_result(0).get_type()))
        if shape is not None:
            self._check_block(shape)
            return shape, elem, False
        if not elem.startswith('f') and not self._force_vector:
            return None, elem, False
        return self.target.vlen, elem, True

    def _vec(self, ttir_value, elem):
        """This value in a vector register, whatever it is held in now.

        A float scalar is already broadcast, so it comes back unchanged.
        An integer scalar -- a loop bound, an `n` about to be converted
        to a float -- is in a scalar register and gets a splat.
        """
        v = self._value(ttir_value)
        if v.kind in (VECTOR, PRED):
            return v
        return self.b.splat(v, dtype=elem)

    # ---- transcendentals --------------------------------------------------
    # `math.*` in, a mathlib.py function out. Every one of these is built
    # on ISA sec 8.8, whose operations are approximate by contract;
    # mathlib.ACCURACY states what each lowering promises and why.
    _MATH = {
        'math.exp': 'exp', 'math.exp2': 'exp2',
        'math.log': 'log', 'math.log2': 'log2',
        'math.sqrt': 'sqrt', 'math.rsqrt': 'rsqrt',
        'math.absf': 'absf',
        'math.sin': 'sin', 'math.cos': 'cos',
    }
    # Functions with no TTIR operation of their own, which TNCA's libdevice
    # (python/tnca/triton_backend/libdevice.py) reaches through
    # `tt.extern_elementwise` under these symbols. Each is a mathlib
    # function built without the SFU.
    _EXTERN = {'tnca_log1pf': 'log1p', 'tnca_erff': 'erf'}
    _NO_SFU = ('log1p', 'sin', 'cos', 'erf')

    def _fconst(self, value, elem='f32'):
        """A whole-vector float constant, emitted once per value.

        Keyed on the bit pattern rather than the Python float so that
        +0.0 and -0.0 do not share a register: they are different
        numbers and `struct` keeps them apart even where `==` does not.
        """
        bits = struct.unpack('<I', struct.pack('<f', value))[0]
        key = (bits, elem)
        v = self._fconst_cache.get(key)
        if v is None:
            v = self.b.vmovi(bits, dtype=elem)
            self._fconst_cache[key] = v
        return v

    def _math(self, op, fname):
        if fname not in self._NO_SFU:
            self.target.require('sfu', f"emit {fname}")
        fn = getattr(mathlib, fname)
        if fname in ('sin', 'cos'):
            fn = self._sincos_of(fname)
        if self._is_2d(op):
            self._tile_binary(op, lambda xs, e: fn(
                self.b, lambda c: self._fconst(c, e), xs[0], dtype=e))
            return
        _, elem, _bcast = self._float_shape(op)
        self._v[op.get_result(0).id()] = fn(
            self.b, lambda c: self._fconst(c, elem),
            self._vec(op.get_operand(0), elem), dtype=elem)

    def _op_math_exp(self, op):
        self._math(op, 'exp')

    def _op_math_exp2(self, op):
        self._math(op, 'exp2')

    def _op_math_log(self, op):
        self._math(op, 'log')

    def _op_math_log2(self, op):
        self._math(op, 'log2')

    def _op_math_sqrt(self, op):
        self._math(op, 'sqrt')

    def _op_math_rsqrt(self, op):
        self._math(op, 'rsqrt')

    def _sincos_of(self, fname):
        """mathlib.sincos, once per input value: math.sin and math.cos of
        the same value share the reduction and both polynomials. The pair
        lives in `_fconst_cache` under its own key, so it is dropped at
        every region boundary exactly as cached constants are."""
        which = 0 if fname == 'sin' else 1

        def fn(b, k, x, dtype='f32'):
            key = ('sincos', id(x), dtype)
            pair = self._fconst_cache.get(key)
            if pair is None or pair[2] is not x:
                s, c = mathlib.sincos(b, k, x, dtype=dtype)
                pair = (s, c, x)
                self._fconst_cache[key] = pair
            return pair[which]
        return fn

    def _op_math_sin(self, op):
        self._math(op, 'sin')

    def _op_math_cos(self, op):
        self._math(op, 'cos')

    def _op_tt_extern_elementwise(self, op):
        """A libdevice function with no TTIR operation (TNCA libdevice).

        Only the symbols TNCA's own libdevice emits are known; any other
        extern call -- a CUDA `__nv_*` symbol, say -- is refused by name.
        """
        symbol = op.get_str_attr('symbol')
        fname = self._EXTERN.get(symbol)
        if fname is None or op.get_num_operands() != 1:
            raise Unsupported(f'no TNCA lowering for extern function {symbol!r}',
                              because='only TNCA libdevice symbols have a lowering',
                              remedy='use a function TNCA libdevice provides',
                              source='python/tnca/triton_backend/libdevice.py')
        self._math(op, fname)

    def _constant_reciprocal(self, op):
        """RN32(1/c) when the divisor of this f32 division is a compile-time constant c whose
        refined reciprocal (mathlib.rcp) is provably that number (mathlib.exact_reciprocal), else None.

        Under the default lowering (the faithful quotient a * rcp(c)) the result is bit-identical to
        the run-time sequence. Under IEEE division (`ieee_div`, large tiles) the correction step
        stays and only the reciprocal is the constant.
        """
        did = op.get_operand(1).id()
        pending = self._pending_const.get(did)
        if pending is None or pending[0] not in ('vector', 'tile') or pending[2] != 'f32':
            return None
        if os.environ.get('TNCA_CONST_RCP', '1') == '0':
            return None
        c = self._const.get(did)
        if isinstance(c, bool) or not isinstance(c, (int, float)):
            return None
        if isinstance(c, int):
            # A float constant is held as the bits the hardware will hold (_literal_value).
            c = struct.unpack('<f', struct.pack('<I', c & 0xFFFFFFFF))[0]
        return mathlib.exact_reciprocal(c)

    def _op_arith_divf(self, op):
        """IEEE division, which the ISA does not have (sec 8.2).

        A reciprocal and a multiply, with the reciprocal refined so the
        answer matches the division the IR asked for rather than being
        the four-ulp approximation the SFU returns.
        """
        self.target.require('sfu', 'emit a float division')
        # IEEE division (mathlib.div_ieee) in the extended lowering and where
        # the `ieee_div` option asks for it; the default keeps the faithful
        # quotient the frozen kernels were compiled with.
        div = mathlib.div_ieee if (self.large_tiles or self.ieee_div) else mathlib.div
        rconst = self._constant_reciprocal(op)
        if rconst is not None:
            # A compile-time divisor (`tl.sum(x) / 64`, a layer norm's mean and variance): the refined
            # reciprocal is a number, so the SFU, the Newton step and the NaN test (about fifty cycles of
            # dependent latency and nine instructions per division) are not run. The same bits.
            ieee = bool(self.large_tiles or self.ieee_div)
            if self._is_2d(op):
                _shape2, elem2 = _parse_type(str(op.get_result(0).get_type()))
                self._tile_binary(op, lambda xs, e: mathlib.div_with_rcp(
                    self.b, xs[0], xs[1], self._fconst(rconst, e), ieee=ieee, dtype=e))
                return
            _, elem, _bcast = self._float_shape(op)
            den = self._vec(op.get_operand(1), elem) if ieee else None
            self._v[op.get_result(0).id()] = mathlib.div_with_rcp(
                self.b, self._vec(op.get_operand(0), elem), den, self._fconst(rconst, elem), ieee=ieee, dtype=elem)
            if (self._equal_a_stage_enabled()
                    and all(self._uniform_lanes(op.get_operand(i))
                            for i in range(op.get_num_operands()))):
                self._uniform_vectors.add(op.get_result(0).id())
            return
        if self._is_2d(op):
            shape2, elem2 = _parse_type(str(op.get_result(0).get_type()))
            divisor = self._tiles.get(op.get_operand(1).id())
            if (self.index_opt and elem2 == 'f32' and shape2[-1] > 1 and divisor is not None
                    and divisor.row_vector is not None and not divisor.equal_rows
                    and os.environ.get('TNCA_ROW_VECTORS', '1') != '0'):
                # The divisor is one number per row (`x / l[:, None]`): its refined reciprocal is a function of that
                # number alone, so it is formed once for all the rows, on the register that holds them, and each
                # chunk of a row takes its lane. The same operations as `div`/`div_ieee`, in the same order on the
                # same values: the same bits, without a reciprocal for every row of every chunk.
                key = ('rcp-rows', id(divisor.row_vector))
                rvec = self._fconst_cache.get(key)
                if rvec is None:
                    rvec = self._fconst_cache[key] = mathlib.rcp(
                        self.b, lambda c: self._fconst(c, elem2), divisor.row_vector, dtype=elem2)
                ieee = bool(self.large_tiles or self.ieee_div)
                def rcp_row(r):
                    memo = getattr(self, '_row_splat_memo', None)       # `_row_splats`: one splat per (vector, row)
                    if memo is None:
                        return self.b.splat(self.b.vextract(rvec, r), dtype=elem2)
                    hit = memo.get((id(rvec), r, elem2))
                    if hit is None:
                        hit = memo[(id(rvec), r, elem2)] = self.b.splat(self.b.vextract(rvec, r), dtype=elem2)
                    return hit
                self._tile_binary(
                    op, lambda xs, e: mathlib.div_with_rcp(self.b, xs[0], xs[1], xs[2], ieee=ieee, dtype=e),
                    extra=rcp_row)
                return
            self._tile_binary(op, lambda xs, e: div(
                self.b, lambda c: self._fconst(c, e), xs[0], xs[1],
                dtype=e))
            return
        _, elem, _bcast = self._float_shape(op)
        self._v[op.get_result(0).id()] = div(
            self.b, lambda c: self._fconst(c, elem),
            self._vec(op.get_operand(0), elem),
            self._vec(op.get_operand(1), elem), dtype=elem)
        if (self._equal_a_stage_enabled()
                and all(self._uniform_lanes(op.get_operand(i))
                        for i in range(op.get_num_operands()))):
            self._uniform_vectors.add(op.get_result(0).id())

    def _op_tt_precise_divf(self, op):
        """Explicit correctly rounded Triton division, independent of defaults."""
        self.target.require('sfu', 'emit a precise float division')
        def div(b, k, a, y, dtype):
            # Keep the reciprocal and residual in the normal range when
            # scaling both operands by an exact power of two is safe.
            ay = b.vun('abs', y, dtype=dtype)
            aa = b.vun('abs', a, dtype=dtype)
            huge = b.vcmp('gt', ay, k(2.0**126))
            tiny = b.pbin('or', b.vcmp('lt', aa, k(2.0**-100)),
                          b.vcmp('lt', ay, k(2.0**-60)))
            fits = b.pbin('and', b.vcmp('lt', aa, k(2.0**63)),
                          b.vcmp('lt', ay, k(2.0**63)))
            up = b.pbin('and', tiny, fits)
            scale = b.vselect(huge, k(2.0**-64),
                              b.vselect(up, k(2.0**64), k(1.0)))
            result = mathlib.div_ieee(b, k, b.vbin('mul', a, scale, dtype=dtype),
                                      b.vbin('mul', y, scale, dtype=dtype), dtype=dtype)
            # The residual correction can change +0 to -0. For a zero
            # quotient and an ordered nonzero denominator, IEEE fixes the
            # result's sign to the XOR of the operand sign bits.
            zero_quotient = b.vcmp('eq', result, k(0.0))
            nonzero_den = b.vcmp('ne', y, k(0.0))
            ordered_den = b.vcmp('o', y, y)
            fix = b.pbin('and', zero_quotient, b.pbin('and', nonzero_den, ordered_den))
            sign = b.vbin('and', b.vbin('xor', a, y, dtype='i32'),
                          b.vmovi(-2147483648), dtype='i32')
            result = b.vselect(fix, sign, result)
            # The CPU bitwise reference propagates a signalling NaN before
            # a quiet NaN, preferring the numerator when both have the same
            # class; quiet the selected payload without changing its sign.
            anan = b.vcmp('uo', a, a)
            ynan = b.vcmp('uo', y, y)
            quiet_bit = b.vmovi(0x400000)
            azero = b.vcmp('eq', b.vbin('and', a, quiet_bit, dtype='i32'), b.vmovi(0))
            yzero = b.vcmp('eq', b.vbin('and', y, quiet_bit, dtype='i32'), b.vmovi(0))
            asnan = b.pbin('and', anan, azero)
            ysnan = b.pbin('and', ynan, yzero)
            quiet_a = b.vbin('or', a, quiet_bit, dtype='i32')
            quiet_y = b.vbin('or', y, quiet_bit, dtype='i32')
            ordinary = b.vselect(anan, quiet_a, b.vselect(ynan, quiet_y, result))
            return b.vselect(asnan, quiet_a, b.vselect(ysnan, quiet_y, ordinary))
        if self._is_2d(op):
            self._tile_binary(op, lambda xs, e: div(
                self.b, lambda c: self._fconst(c, e), xs[0], xs[1], dtype=e))
            return
        _, elem, _bcast = self._float_shape(op)
        self._v[op.get_result(0).id()] = div(
            self.b, lambda c: self._fconst(c, elem),
            self._vec(op.get_operand(0), elem),
            self._vec(op.get_operand(1), elem), dtype=elem)
        if (self._equal_a_stage_enabled()
                and all(self._uniform_lanes(op.get_operand(i))
                        for i in range(op.get_num_operands()))):
            self._uniform_vectors.add(op.get_result(0).id())

    # ---- conversions ------------------------------------------------------
    def _convert(self, op, src, dst):
        # A mask converted to a number is 0 or 1 -- -1 for a signed
        # conversion of i1 -- in each lane first: a predicate register has
        # no lanes for v.cvt to read (`(x != y).to(tl.float32)`).
        _, operand = _parse_type(str(op.get_operand(0).get_type()))
        true = -1 if src.startswith('s') else 1

        def lanes(v):
            if operand != 'i1':
                return v
            if v.kind == SCALAR:
                v = self.b.splat(v)
            if v.kind == VECTOR:
                v = self.b.vcmp('ne', v, self.b.vmovi(0))
            return self.b.vselect(v, self.b.vmovi(true), self.b.vmovi(0))
        if self._is_2d(op):
            self._tile_binary(op, lambda xs, e: self.b.vcvt(src, dst, lanes(xs[0])))
            return
        _, elem, _bcast = self._float_shape(op)
        v = self._value(op.get_operand(0)) if operand == 'i1' else self._vec(op.get_operand(0), src)
        self._v[op.get_result(0).id()] = self.b.vcvt(src, dst, lanes(v))

    def _op_arith_truncf(self, op):
        self._float_convert(op)

    def _op_arith_extf(self, op):
        self._float_convert(op)

    def _op_tt_fp_to_fp(self, op):
        rounding = op.get_str_attr('rounding')
        if rounding not in (None, '', 'rtne'):
            raise Unsupported(f'float conversion rounding {rounding}')
        self._float_convert(op)

    def _float_convert(self, op):
        """Convert each row now, preserving every requested rounding step.

        Narrow values occupy the low bits of wide lanes in spill storage;
        widening must convert those bits before floating-point arithmetic.
        A conversion with an FP8 end also gets PyTorch's NaN encoding
        (_fp8_nan_rule): every other value is the instruction's own.
        """
        src, res = op.get_operand(0), op.get_result(0)
        tile = self._tiles.get(src.id())
        _, rtype = _parse_type(str(res.get_type()))
        _, stype = _parse_type(str(src.get_type()))
        rule = self._fp8_nan_rule(op, src, stype, rtype)
        if tile is not None:
            if rtype == tile.store:
                self._tiles[res.id()] = tile
                return
            get = self._tile_row_getter(tile)
            convert = lambda r, get=get: self.b.vcvt(tile.store, rtype, get(r))
            if rule is not None:
                root_get = (None if rule[1] is src else
                            self._row_getter(rule[1], tile.rows, rule[2]))

                def convert(r, get=get, root_get=root_get):
                    x = get(r)
                    if (rule[0] == 'narrow' and rule[2] == 'f32'
                            and root_get is None and tile.store == 'f32'):
                        return self.b.vcvt(tile.store, rtype, x,
                                           preserve_fp8_nan_sign=True)
                    y = self.b.vcvt(tile.store, rtype, x)
                    return self._fp8_nan_fix(rule, y, tile.store, x,
                                             x if root_get is None else root_get(r), rtype)
            if (self._equal_rows_enabled() and tile.equal_rows
                    and (rule is None or rule[1] is src or self._equal_rows(rule[1]))):
                value = convert(0)
                self._tiles[res.id()] = self._equal_row_tile(value, tile.rows, tile.cols, rtype)
                return
            users = self._value_users.get(res.id(), [])
            if (self.index_opt and tile.kind == 'accumulator' and len(users) == 1
                    and users[0][0].get_name() == 'tt.store') or self._deferrable(op):
                # A matmul's epilogue (`acc.to(f16)` then a store): each row is
                # converted on its way out, where materialising the tile first
                # put sixteen rows through scratch and read them back.
                self._tiles[res.id()] = Tile(
                    'lazy', convert,
                    tile.rows, tile.cols, rtype, replicated=self._rows_replicated(src))
                return
            else:
                converted = self._materialise(convert, tile.rows, tile.cols, rtype,
                                              remat=tile.kind == 'lazy' and self._remat_ok(op, src))
                converted.replicated = self._rows_replicated(src)
                self._tiles[res.id()] = converted
            return
        _, elem, _bcast = self._float_shape(op)
        x = self._vec(src, stype)
        if (rule is not None and rule[0] == 'narrow' and rule[2] == 'f32'
                and rule[1] is src and stype == 'f32'):
            self._v[res.id()] = self.b.vcvt(stype, rtype, x,
                                             preserve_fp8_nan_sign=True)
            return
        y = self.b.vcvt(stype, rtype, x)
        if rule is not None:
            root = x if rule[1] is src else self._vec(rule[1], rule[2])
            y = self._fp8_nan_fix(rule, y, stype, x, root, rtype)
        self._v[res.id()] = y

    # ---- FP8 conversions: PyTorch's NaN encodings -------------------------
    #
    # ISA sec 8.4 converts every NUMBER the way PyTorch's CPU conversion
    # does (c10 Float8_e4m3fn / Float8_e5m2 / Half / BFloat16, torch 2.14):
    # round to nearest even, subnormals kept, E4M3 overflow and infinity
    # saturating to +-448, E5M2 overflow to +-inf. It differs only in NaN.
    # The instruction writes one positive NaN in every format (E4M3/E5M2
    # S.1111111 with S = 0, binary32 0x7FC00000, FP16/BF16 0x7FFF); PyTorch
    # keeps the sign when it narrows to FP8, keeps sign and payload when it
    # widens FP8 to binary32 or FP16, and writes 0x7FC0 for a BF16 NaN. A
    # tensor cast is a copy of bits, so those NaNs are results like any
    # other, and the importer rewrites them here -- for conversions with an
    # FP8 end only. A conversion between the wide formats keeps the
    # instruction's NaN, as every arithmetic result does (an arithmetic
    # NaN is canonical, ISA sec 8.2): rewriting those would change every
    # FP16/BF16 kernel for a NaN payload.
    #
    # Inductor widens a 16-bit load to binary32 before it converts to FP8,
    # and converts FP8 to binary32 before it stores BF16 or FP16. A
    # widening is exact for every number, so the pair IS the one
    # conversion PyTorch performs; the rule looks through it to the value
    # it widened (`root`), whose bits still hold the NaN the instruction
    # dropped.
    _NAN_CANONICAL_USERS = ('arith.addf', 'arith.subf', 'arith.mulf', 'arith.divf',
                            'math.fma', 'arith.cmpf', 'arith.maximumf', 'arith.minimumf',
                            'arith.maxnumf', 'arith.minnumf')

    def _defining_op(self, value):
        """The operation that defines `value`, in `value`'s register chunk."""
        original = getattr(value, 'value', value)
        op = self._value_def.get(original.id()) if hasattr(self, '_value_def') else None
        if op is None or original is value:
            return op
        from .register_blocks import view_like
        return view_like(op, value)

    def _fp8_nan_rule(self, op, src, stype, rtype):
        """(kind, root, root type) for a conversion with an FP8 end, or None.

        `narrow`: to FP8, NaN signed as `root` is. `widen`: from the FP8
        `root` to binary32, FP16 or BF16, NaN encoded from it as PyTorch
        does. A widening whose every user is arithmetic that makes its own
        canonical NaN (ISA sec 8.2), or a conversion that looks through it,
        needs no rule: nothing can read the NaN it wrote.
        """
        if stype == rtype:
            return None
        floats = ('f32', 'f16', 'bf16') + tuple(_FP8_FORMATS)
        if stype not in floats or rtype not in floats:
            return None
        root, root_type = src, stype
        defining = self._defining_op(src)
        if (stype == 'f32' and defining is not None and
                defining.get_name() in ('arith.extf', 'tt.fp_to_fp')):
            inner = defining.get_operand(0)
            _, itype = _parse_type(str(inner.get_type()))
            if itype in ('f16', 'bf16') or itype in _FP8_FORMATS:
                root, root_type = inner, itype
        if rtype in _FP8_FORMATS:
            return ('narrow', root, root_type)
        if root_type not in _FP8_FORMATS:
            return None
        if rtype == 'f32':
            result = op.get_result(0)
            users = self._value_users.get(getattr(result, 'value', result).id(), [])
            through = all(u.get_name() in self._NAN_CANONICAL_USERS or (
                u.get_name() in ('arith.truncf', 'tt.fp_to_fp') and
                _parse_type(str(u.get_result(0).get_type()))[1] in floats)
                for u, _k in users)
            if users and through:
                return None
        return ('widen', root, root_type)

    def _iconst(self, value):
        """A whole-vector integer constant, emitted once per value."""
        key = (value, 'int')
        v = self._fconst_cache.get(key)
        if v is None:
            v = self.b.vmovi(value, dtype='i32')
            self._fconst_cache[key] = v
        return v

    def _fp8_nan_fix(self, rule, y, stype, x, root, rtype):
        """`y`, the instruction's conversion of `x` (a `stype` value), with
        PyTorch's encoding in its NaN lanes; `root` is the value the rule
        looked through to (or `x`)."""
        kind, _root_value, root_type = rule
        b, k = self.b, self._iconst
        if kind == 'narrow':
            # Every non-NaN result already carries the sign of its source,
            # and a NaN is S.1111111 in both FP8 formats, so ORing in the
            # source's sign is exact everywhere and needs no comparison.
            width = {'f32': 32, 'f16': 16, 'bf16': 16}.get(root_type, 8)
            sign = root if width == 8 else b.vbin('lshr', root, k(width - 8), dtype='i32')
            sign = b.vbin('and', sign, k(0x80), dtype='i32')
            return b.vbin('or', y, sign, dtype=rtype,
                          comment=f'{root_type} -> {rtype}: a NaN keeps its sign')
        # Widening an FP8 NaN. The comparison needs a binary32 view of the
        # value: the conversion's own operand or result when it is one.
        if rtype == 'f32':
            wide = y
        elif stype == 'f32' and getattr(x, 'dtype', None) == 'f32':
            wide = x
        else:
            wide = b.vcvt(root_type, 'f32', root)
        ordered = b.vcmp('o', wide, wide)
        e4m3 = root_type == 'f8E4M3FN'
        if rtype == 'f32':
            # sign | 0x7FC00000 | mantissa << (23 - M): the payload moved
            # to the top of the fraction, as a quiet NaN.
            top = b.vbin('shl', root, k(24), dtype='i32')
            if e4m3:
                nan = b.vbin('or', top, k(0x7FF00000), dtype='i32')
            else:
                nan = b.vbin('or', b.vbin('ashr', top, k(3), dtype='i32'),
                             k(0x7FC00000), dtype='i32')
        elif rtype == 'f16':
            nan = b.vbin('or', b.vbin('shl', root, k(8), dtype='i32'),
                         k(0x7F80 if e4m3 else 0x7E00), dtype='i32')
        else:
            nan = k(0x7FC0)
        return b.vselect(ordered, y, nan)

    def _op_arith_sitofp(self, op):
        self._convert(op, 's32', 'f32')

    def _op_arith_uitofp(self, op):
        self._convert(op, 'u32', 'f32')

    def _op_arith_fptosi(self, op):
        self._convert(op, 'f32', 's32')

    def _op_arith_fptoui(self, op):
        self._convert(op, 'f32', 'u32')

    def _op_arith_select(self, op):
        """`arith.select(cond, on_true, on_false)`.

        ISA 0x19 is `Vd[i] = mask[i] ? Va[i] : Vb[i]` and writes every
        lane, so the operand order carries across unchanged and no
        separate merge is needed.
        """
        cond, a, b = (op.get_operand(0), op.get_operand(1),
                      op.get_operand(2))
        shape, elem = _parse_type(str(op.get_result(0).get_type()))
        if _pointee(elem):
            left, right = self._address(a), self._address(b)
            if shape is None:
                av, bv = left[0], right[0]
                out = self._copy_value(av)
                pred = self.b.vextract(self.b.vselect(self._value(cond),
                    self.b.vmovi(1), self.b.vmovi(0)), 0)
                end = self._control_label('ptrselect')
                self.b.branch_nz(pred, end)
                self.b._emit('assign', [], [out, bv])
                self.b.label(end)
                name = f'pointer{self._control_seq}'
                self._args[-len(self._args)-1] = (name, out)
                self._ptr_base[op.get_result(0).id()] = (name, _pointee(elem))
                self._v[op.get_result(0).id()] = out
                return
            raise Unsupported('a per-lane select between pointers')
        if self._is_2d(op):
            # A select of masks combines predicates. v.select moves vector
            # registers, and handed two predicate registers as its data it
            # read the vector registers that share their numbers --
            # Inductor's `acc = tl.where(m, acc | x, acc)` in every `any`.
            def sel(xs, e):
                if e != 'i1':
                    return self.b.vselect(xs[0], xs[1], xs[2])
                m, x, y = (self._as_pred(v) for v in xs)
                return self.b.pbin('or', self.b.pbin('and', m, x),
                                   self.b.pbin('and', self.b.pun('not', m), y))
            self._tile_binary(op, sel)
            return
        shape, elem, _bcast = self._float_shape(op)
        if elem == 'i1':
            mask, av, bv = (self._as_pred(self._value(x)) for x in (cond, a, b))
            self._v[op.get_result(0).id()] = self.b.pbin('or',
                self.b.pbin('and', mask, av),
                self.b.pbin('and', self.b.pun('not', mask), bv))
            return
        if shape is None:
            av, bv = self._value(a), self._value(b)
            if av.kind == VECTOR:
                av = self.b.vextract(av, 0)
            if bv.kind == VECTOR:
                bv = self.b.vextract(bv, 0)
            value = self._copy_value(av)
            mask = self._value(cond)
            choose_a = self.b.vextract(self.b.vselect(
                mask, self.b.vmovi(1), self.b.vmovi(0)), 0)
            end = self._control_label('select')
            self.b.branch_nz(choose_a, end)
            self.b._emit('assign', [], [value, bv])
            self.b.label(end)
            self._v[op.get_result(0).id()] = value
            return
        self._v[op.get_result(0).id()] = self.b.vselect(
            self._value(cond), self._vec(a, elem), self._vec(b, elem))

    def _binary(self, op, kind, fmm=None):
        a, b = op.get_operand(0), op.get_operand(1)
        rid = op.get_result(0).id()
        if self._is_2d(op):
            if self._col_mask_binary(op, kind):
                return
            self._tile_binary(op, lambda xs, e: (self.b.pbin(kind, self._as_pred(xs[0]),
                                                             self._as_pred(xs[1]))
                if e == 'i1' else self.b.vbin(
                    kind, xs[0], xs[1], dtype=e, fmm=fmm)))
            return
        _, relem = _parse_type(str(op.get_result(0).get_type()))
        if relem == 'i1':
            # A mask combined with a mask. `tl.where(m & (v == b), ...)`
            # is two comparisons and an AND, and a comparison leaves its
            # result in a predicate register, not a vector one (ISA sec
            # 0x18). Sending it through v.and would have splatted a
            # predicate register number as though it were a scalar's.
            if kind not in ('and', 'or', 'xor'):
                raise Unsupported(f"{kind!r} on two masks")
            if kind == 'xor':
                # `m ^ true` is the complement (Inductor's `~xmask`): one p.not, where the
                # constant would be a vector, a compare to make a predicate and a p.xor.
                for x, y in ((a, b), (b, a)):
                    if self._const.get(y.id()) not in (None, 0, False) and y.id() in self._pending_const:
                        self._v[rid] = self.b.pun('not', self._as_pred(self._value(x)))
                        return
            self._v[rid] = self.b.pbin(kind, self._as_pred(self._value(a)),
                                       self._as_pred(self._value(b)))
            return
        shape, elem, _bcast = self._float_shape(op)
        if shape is None:
            self._v[rid] = self.b.sbin(kind, self._value(a), self._value(b))
            if self.index_opt and kind == 'mul':
                for x, y in ((a, b), (b, a)):
                    k = self._scalar_const(y.id())
                    if k is not None and k > 0:
                        self._multiple[rid] = k * self._multiple.get(x.id(), 1)
                        if x.id() in self._nonneg:
                            self._nonneg.add(rid)
        else:
            if self.index_opt and not elem.startswith('f') and kind in _UNIFORM_SBIN:
                sa, sb = self._uniform_scalar(a), self._uniform_scalar(b)
                if sa is not None and sb is not None:
                    # Every lane the same: computed once, as a scalar, and
                    # tracked so an address built from it stays contiguous.
                    sc = self.b.sbin(kind, sa, sb)
                    self._uscalar[rid] = sc
                    self._offsets[rid] = ('uniform', rid)
                    self._v[rid] = self.b.splat(sc, dtype=elem)
                    return
            if elem.startswith('f'):
                self.target.require('vector_fp32', f"emit a {elem} {kind}")
            self._v[rid] = self.b.vbin(kind, self._vec(a, elem),
                                       self._vec(b, elem),
                                       dtype=elem, fmm=fmm)
            # Track `pid*BLOCK + arange` so a contiguous access is recognised.
            self._note_affine(rid, a, b, kind)

    def _note_affine(self, rid, a, b, kind):
        if kind != 'add':
            return
        ka = self._offsets.get(a.id(), (None, None))[0]
        kb = self._offsets.get(b.id(), (None, None))[0]
        if {ka, kb} == {'uniform', 'arange'}:
            uni = a if ka == 'uniform' else b
            self._offsets[rid] = ('contiguous', self._offsets[uni.id()][1])
        elif self.index_opt and {ka, kb} == {'uniform', 'contiguous'}:
            # (uniform + arange) + uniform: still the lane index plus one
            # lane-invariant amount, the sum of the two.
            con, uni = (a, b) if ka == 'contiguous' else (b, a)
            con_key, uni_key = self._offsets[con.id()][1], self._offsets[uni.id()][1]
            self._multiple[rid] = math.gcd(self._multiple.get(con_key, 1),
                                           self._multiple.get(uni_key, 1))
            if con_key in self._nonneg and uni_key in self._nonneg:
                self._nonneg.add(rid)
            start = self._uscalar.get(con_key)
            if isinstance(start, int):
                # Extended lowering: a register chunk's start stays a number
                # beside the shared uniform part (_address folds it).
                self._uscalar[rid] = ('plus', self._offsets[uni.id()][1], start)
                self._offsets[rid] = ('contiguous', rid)
                return
            total = self.b.sbin('add', self._key_scalar(self._offsets[con.id()][1]),
                                self._key_scalar(self._offsets[uni.id()][1]))
            self._uscalar[rid] = total
            self._offsets[rid] = ('contiguous', rid)

    def _op_arith_cmpi(self, op):
        self._compare(op, _CMP_I, 'i')

    def _op_arith_cmpf(self, op):
        self._compare(op, _CMP_F, 'f')

    def _compare(self, op, table, which):
        a, b = op.get_operand(0), op.get_operand(1)
        pred = op.get_int_attr('predicate')
        cc = table.get(pred)
        if cc is None:
            raise Unsupported(f"comparison predicate {pred} on {which}")
        shape, elem = _parse_type(str(a.get_type()))
        if isinstance(shape, tuple):
            rows, cols = shape
            xs = self._row_getter(a, rows, elem)
            ys = self._row_getter(b, rows, elem)
            if self.index_opt:
                # Rows whose operands are the same registers compare once (a
                # column bound is the same in every row of a store's mask).
                memo = {}

                def row(r):
                    x, y = xs(r), ys(r)
                    key = (id(x), id(y))
                    if key not in memo:
                        memo[key] = self.b.vcmp(cc, x, y)
                    return memo[key]
                tile = self._materialise(row, rows, cols, 'i1')
            else:
                tile = self._materialise(
                    lambda r: self.b.vcmp(cc, xs(r), ys(r)), rows, cols, 'i1')
            tile.replicated = self._rows_replicated(a) and self._rows_replicated(b)
            self._tiles[op.get_result(0).id()] = tile
            return
        if elem == 'i1' and not self._force_vector:
            # Comparing two masks. `(x == y)` on i1 is equality, which
            # is the negation of exclusive-or; the vector comparison
            # unit does not take predicate registers.
            if cc not in ('eq', 'ne'):
                raise Unsupported(f"a {cc!r} comparison of two masks")
            x = self.b.pbin('xor', self._as_pred(self._value(a)),
                            self._as_pred(self._value(b)))
            self._v[op.get_result(0).id()] = (
                x if cc == 'ne' else self.b.pun('not', x))
            return
        if shape is None and cc == 'ge' and self._scalar_const(b.id()) == 0:
            self._ge0[op.get_result(0).id()] = a.id()
        self._v[op.get_result(0).id()] = self.b.vcmp(
            cc, self._vec(a, elem), self._vec(b, elem))

    # ---- memory -----------------------------------------------------------
    def _address(self, ptr_value):
        """A scalar byte address for a recognised uniform-base access.

        Returns (address, size suffix, element type, kind, index) where
        kind is 'contiguous' or 'indexed'.

        This walks the WHOLE chain of `tt.addptr`s back to the argument
        and adds up what each one contributed. It used to look at the
        last link only and take the argument as the base, which meant
        `p + row * N + offs` silently loaded from `p + offs`: row 0 gave
        the right answer and every other row gave row 0's data, with no
        error anywhere. Any kernel indexing a second dimension hits that,
        which is most of them.
        """
        pid = ptr_value.id()
        if pid not in self._ptr_base:
            raise Unsupported(
                'a pointer this importer did not track back to an '
                'argument',
                because='sec 12 recognises a uniform base plus a bounded '
                        'offset; a pointer built some other way would '
                        'need per-lane addressing',
                source='compiler_overview.md sec 12')
        name, elem = self._ptr_base[pid]
        esize = _DTYPE_BYTES.get(elem)
        if esize is None:
            raise Unsupported(f"element type {elem!r}")

        # Every offset added to this pointer, oldest first.
        chain = list(self._ptr_chain.get(pid, []))

        # Each link of the chain is sorted into one of three piles: a
        # compile-time element count, a scalar (lane-invariant) term, and
        # a lane-varying term. What the access turns out to be follows
        # from which piles are non-empty, rather than from the order the
        # links happened to arrive in.
        scalar_terms, lane_terms, const_elems = [], [], 0
        pure_arange = 0
        for value in chain:
            off = value.id()
            okind, ouni = self._offsets.get(off, (None, None))
            known = self._scalar_const(off)
            if known is None and self.large_tiles:
                # A dense integer splat is one offset for every lane.
                pend = self._pending_const.get(off)
                if pend is not None and pend[0] == 'vector' and str(pend[2]).startswith('i') \
                        and pend[2] != 'i1':
                    known = int(pend[1])
            if known is not None and okind is None:
                # A constant number of elements. `p + k * N + offs` with a
                # constexpr k arrives here once Triton has folded `k * N`,
                # and folding it into the address beats materialising a
                # register to add zero.
                const_elems += known
            elif okind == 'arange':
                pure_arange += 1
                lane_terms.append(value)
            elif okind == 'contiguous':
                # `uniform + arange`, already summed into one vector. The
                # uniform part is lane-invariant, so hoist it into the
                # scalar address and let the arange be the lane term.
                pure_arange += 1
                lane_terms.append(value)
                held = self._uscalar.get(ouni)
                if isinstance(held, int):
                    # A register chunk's compile-time start (extended
                    # lowering) folds into the address.
                    const_elems += held
                elif isinstance(held, tuple):
                    const_elems += held[2]
                    scalar_terms.append(self._key_scalar(held[1]))
                else:
                    scalar_terms.append(self._key_scalar(ouni))
            elif okind == 'uniform':
                scalar_terms.append(self._key_scalar(ouni))
            elif off in self._v and getattr(self._v[off], 'kind',
                                            None) == 'scalar':
                scalar_terms.append(self._v[off])
            else:
                # A general per-lane offset, in elements: ISA sec 9.1
                # scales a gather index by the access size, so it needs no
                # conversion to bytes the way a scalar term does.
                lane_terms.append(value)

        # A gather's address is `Sa + Vb[i]*sz`, so a scalar offset and a
        # per-lane offset on the same pointer are not in conflict: the
        # first belongs in `Sa` and the second in `Vb`. Refusing the
        # combination cost `x[row*N + col + dx]` -- which is every
        # stencil and every convolution -- for no reason.
        indexed = len(lane_terms) > pure_arange or len(lane_terms) > 1

        addr = self._arg_value(name)
        if const_elems:
            addr = self.b.sbini(
                'add', addr, const_elems * esize,
                comment=f"&{name}[{const_elems}] (a constant offset, "
                        f"x{esize})")
        if scalar_terms:
            total = scalar_terms[0]
            for extra in scalar_terms[1:]:
                total = self.b.sbin('add', total, extra,
                                    comment='the offsets add up')
            shift = {1: 0, 2: 1, 4: 2, 8: 3}[esize]
            # Every pointer in a kernel tends to share the same block
            # offset, so this is computed once rather than once per
            # access. Not a general CSE -- sec 11.1 says not to build one
            # here -- just not emitting the same shift three times.
            key = (id(total), shift)
            byte = self._byte_offsets.get(key)
            if byte is None:
                byte = self.b.sbini(
                    'shl', total, shift,
                    comment=f"element offset -> bytes (x{esize})")
                self._byte_offsets[key] = byte
            addr = self.b.sbin('add', addr, byte, comment=f"&{name}[...]")

        if indexed:
            # More than one lane-varying term, or one that is not the
            # plain lane index: sum them and gather. `contiguous` here
            # would give lane i the element at i, which is only the same
            # answer when the sum IS the lane index.
            index = self._value(lane_terms[0])
            for extra in lane_terms[1:]:
                index = self.b.vbin('add', index, self._value(extra),
                                    dtype=index.dtype,
                                    comment='per-lane offsets add up, in '
                                            'elements (ISA sec 9.1)')
            return addr, _SIZE_SUFFIX[esize], elem, 'indexed', index

        if not lane_terms:
            # Nothing varies per lane, so every lane wants the SAME
            # element. A contiguous vector load would give lane i the
            # element at i and be wrong by fifteen lanes out of sixteen.
            return addr, _SIZE_SUFFIX[esize], elem, 'broadcast', None

        return addr, _SIZE_SUFFIX[esize], elem, 'contiguous', None

    def _transposed_tile_load(self, op, name, elem, aff, shape):
        """A tile whose ROWS are contiguous, as one transposed transfer -- or
        None (R39-12).

        Inductor's GEMM template reads `B[k, n]` of a linear layer from the
        weight `W[n, k]`: element (r, c) of the tile is `base + r + c*S`.
        Read as rows, that is sixteen gathers, and then a 16-bit fragment
        cannot be assembled in registers (ISA sec 8.4), so it went through
        memory: 32 stores, a fence, 16 loads, a TensorMap and a transfer,
        every K step. Read as the transpose it is a plain tile: `U[c, r] =
        base + c*S + r`, row stride S, contiguous -- and ISA sec 9E mod[5]
        writes U into the window transposed, which is the tile. The engine's
        rule (tnca_tensor.v S_TSETUP) is 16-bit elements and 4, 8 or 16
        source rows; a mask, another width or no `tensor_transpose` keeps
        the gathered path -- and so does a tile anything but `tl.dot` reads:
        a 16-bit tile in a window is an MMA operand and nothing else.
        """
        project = getattr(op, 'value_users', None)
        users = (project(self, op.get_result(0)) if project else
                 self._value_users.get(op.get_result(0).id(), []))
        if not users or any(u.get_name() != 'tt.dot' or k > 1 for u, k in users):
            return None
        # R41 X8: an FP8 tile too, on a target whose engine transposes 1-byte
        # elements (`tensor_transpose_8bit`; absent on older images, which
        # keep the gather). Its K rows may be any whole number of vlen.
        byte = elem in _FP8_FORMATS and self.target.has('tensor_transpose_8bit')
        if byte and any(_parse_type(str(u.get_operand(0).get_type()))[1] !=
                        _parse_type(str(u.get_operand(1).get_type()))[1] for u, _ in users):
            # A mixed-format FP8 dot converts its operands in registers first
            # (one MMA input format per command, ISA sec 9C), which a window
            # tile cannot be; it keeps the row-per-vector form.
            return None
        if (not self.target.has('tensor_transpose') or op.get_num_operands() > 1
                or not isinstance(aff, Affine2D)
                or (elem not in ('f16', 'bf16') and not byte)
                or aff.row_stride != 1 or aff.col_stride <= 1
                or (shape[0] % self.target.vlen or shape[0] > 256 if byte
                    else shape[0] != self.target.vlen)
                or shape[1] not in (4, 8, 16)):
            return None
        deferred = self._defer_matrix_load(op, name, elem, aff, shape, True)
        if deferred is not None:
            return deferred
        return self._emit_transposed_tile_load(name, elem, aff, shape)

    def _emit_plain_tile_load(self, name, elem, aff, shape2d, what):
        """One plain 2-D tile, as one transfer into its own window."""
        hoisted = self._hoisted_tile_descriptor(name, elem, aff, shape2d, what) \
            if self.index_opt else None
        if hoisted is not None:
            desc, coords = hoisted
            return self._dma_in(desc, coords, list(shape2d), elem, what)
        desc = self._tile_descriptor(name, elem, aff, shape2d, what)
        zero = self.b.const(0)
        return self._dma_in(desc, [zero, zero], list(shape2d), elem, what)

    def _emit_transposed_tile_load(self, name, elem, aff, shape):
        """The tile `shape` (K rows, N columns) of a K-contiguous operand, as one
        transposed transfer: the source box is N rows of K elements."""
        u = Affine2D(row_stride=aff.col_stride, col_stride=1, const=aff.const,
                     dynamic=aff.dynamic)
        block = [shape[1], shape[0]]
        what = 'a tile contiguous down its columns'
        hoisted = (self._hoisted_tile_descriptor(name, elem, u, block, what)
                   if self.index_opt else None)
        if hoisted is not None:
            desc, coords = hoisted
        else:
            desc = self._tile_descriptor(name, elem, u, block, what)
            zero = self.b.const(0)
            coords = [zero, zero]
        window = self._window_for(shape[0], shape[1], elem)
        bar = self.b.barrier(name=f"fill{len(self.kernel.barriers)}")
        tok = self.b.barrier_arm(bar, arrivals=0, ops=1)
        self.b.comment(f"{what}: its transpose is a plain tile, written "
                       "transposed by the engine (ISA sec 9E mod[5])")
        self.b.dma_load(window, desc.value if hasattr(desc, 'value') else desc,
                        coords, tok, dtype=elem, transpose=True)
        self.b.barrier_wait(tok)
        return Tile('window', window, shape[0], shape[1], elem)

    # ---- K-wide matrix fragments from ONE transfer (R42 xfer) ---------------------
    #
    # A K32 `tl.dot` operand reaches the importer as register chunks of VLEN (the
    # chunking of register_blocks): A as two 16x16 column chunks, B as two 16x16
    # row chunks. Lowered one chunk at a time that is two transfers a K step per
    # operand and, because a K32 fragment is not two K16 fragments side by side
    # (ISA sec 9C.2: a flat row-major array), a repack through scratch memory
    # (_as_fragment_uncached). Here a chunk of such an operand is not transferred
    # when it is loaded: it is held as a deferred load, and the dot that consumes
    # the chunks takes them as the one K-wide box they are -- A 16x32, B 32x16, or
    # for a K-contiguous weight the transposed 16x32 source box -- in ONE
    # transfer into one fragment window. A 16x32 FP16 row is 64 bytes: a whole
    # line, which the line-wide transfer engine (TENSOR_LINE) moves as line
    # requests where the 16x16 half-line rows take its word walk
    # (rtl/core/tnca_tensor.v le_elig).
    #
    # Same elements, same fragment bytes, same MMA order: the K32 command
    # accumulates groups 0..15 exactly as two K16 commands do (ISA sec 9C.4).

    def _defer_matrix_load(self, op, name, elem, aff, shape, xpose):
        if not getattr(self, '_k_merge', False) or not getattr(op, '_register_chunk', False):
            return None
        if elem not in ('f16', 'bf16') or op.get_num_operands() > 1:
            return None
        project = getattr(op, 'value_users', None)
        users = (project(self, op.get_result(0)) if project else
                 self._value_users.get(op.get_result(0).id(), []))
        side = None
        for u, k in users:
            raw = getattr(u, 'op', u)
            if raw.get_name() != 'tt.dot' or k not in (0, 1) or (side is not None and side != k):
                return None
            side = k
            (a, ae), (b, be) = (_parse_type(str(raw.get_operand(i).get_type())) for i in (0, 1))
            if (ae != be or ae != elem or not isinstance(a, tuple) or not isinstance(b, tuple)
                    or a[0] != self.target.vlen or a[1] not in self._KMERGE_K
                    or a[1] != b[0] or f'k{a[1]}' not in self.target.mma['k_steps']
                    or b[1] % self.target.vlen):
                return None
        if side is None:
            return None
        if xpose and side != 1:
            return None           # a transposed tile is a B operand
        if isinstance(aff.const, bool) or not isinstance(aff.const, int):
            return None
        return Tile('deferred', _DeferredLoad(name, elem, aff, tuple(shape), bool(xpose),
                                              getattr(op, 'row', 0), getattr(op, 'chunk', 0)),
                    shape[0], shape[1], elem)

    _KMERGE_K = (32,)

    def _folded(self, aff):
        """(element offset, the runtime terms) of an index: a term whose scalar is a
        compile-time constant (a chunk's own offset is one) joins the constant."""
        const, rest = aff.const, []
        for v, k in aff.dynamic:
            known = next((c for c, val in self._scalar_cache.items()
                          if val is v and isinstance(c, int) and not isinstance(c, bool)), None)
            if known is None:
                rest.append((id(v), k))
            else:
                const += known * k
        return const, sorted(rest)

    def _merge_deferred(self, tile):
        """The one transfer a K-wide operand's chunks make, or None when they are
        not consecutive pieces of one box."""
        infos = [p.handle for p in tile.handle]
        first = infos[0]
        a0 = first.aff
        vlen = self.target.vlen
        const0, rest0 = self._folded(a0)
        for i, d in enumerate(infos):
            if (d.name != first.name or d.elem != first.elem or d.xpose != first.xpose
                    or d.shape != first.shape or (d.aff.row_stride, d.aff.col_stride) !=
                    (a0.row_stride, a0.col_stride)):
                return None
            const, rest = self._folded(d.aff)
            if tile.kind == 'column-chunks':        # A: chunk i is columns [16 i, 16 i + 16)
                step = vlen * a0.col_stride
            else:                                   # B: chunk i is rows [16 i, 16 i + 16)
                step = vlen * a0.row_stride
            if rest != rest0 or const != const0 + i * step:
                return None
        if tile.kind == 'column-chunks':
            if first.xpose or a0.col_stride != 1:
                return None
            block = (first.shape[0], first.shape[1] * len(infos))
        else:
            block = (first.shape[0] * len(infos), first.shape[1])
        if first.xpose:
            return self._emit_transposed_tile_load(first.name, first.elem, a0, block)
        return self._emit_plain_tile_load(first.name, first.elem, a0, block,
                                          'a K-wide tl.dot operand, one transfer')

    def _materialize_deferred(self, tile):
        """Emit a deferred chunk's own transfer; the tile becomes the window."""
        if tile.kind != 'deferred':
            return tile
        d = tile.handle
        if d.xpose:
            real = self._emit_transposed_tile_load(d.name, d.elem, d.aff, d.shape)
        else:
            real = self._emit_plain_tile_load(d.name, d.elem, d.aff, d.shape, 'a 2-D tt.load')
        tile.kind, tile.handle, tile.desc = real.kind, real.handle, real.desc
        return tile

    def _scalar_const(self, vid):
        """The value of `vid` if it is a scalar constant, else None.

        Constants are materialised lazily, so one that is still pending
        is not in `_v` yet and the chain walk would otherwise take it for
        a per-lane offset it cannot handle.
        """
        pending = self._pending_const.get(vid)
        if pending is not None and pending[0] == 'scalar':
            return int(pending[1])
        return None

    def _fp8_mma_operand(self, op, elem):
        """An FP8 tile load whose only readers are `tl.dot`s of one encoding.

        Such a tile is an MMA operand and nothing else, so it takes the
        transfer engine like an FP16 one -- the engine moves bits, and ISA
        sec 9D.3 gives both FP8 encodings a TensorMap code -- where an FP8
        tile anything else reads keeps the row-per-vector-load form that
        arithmetic wants (_load_tile_rows). The engine's transposed write
        is 16-bit only (tnca_tensor.v S_TSETUP), so a column-major FP8 tile
        is still gathered.
        """
        if elem not in _FP8_FORMATS:
            return False
        users = self._value_users.get(op.get_result(0).id(), [])
        return bool(users) and all(
            u.get_name() == 'tt.dot' and k in (0, 1) and
            _parse_type(str(u.get_operand(0).get_type()))[1] ==
            _parse_type(str(u.get_operand(1).get_type()))[1] == elem
            for u, k in users)

    def _broadcast_row_fragment(self, op, name, elem, aff, block):
        """One row broadcast down a tile, as ONE transfer -- or None.

        A tile whose row index does not move (Inductor's GEMM template with
        M = 1: a decode step's projections, a matrix-vector product) is a
        TensorMap whose outer byte stride is zero: ISA sec 9D.3 addresses
        an element at `base + sum i_d * byte_stride_d`, strides are signed
        and sec 9E.2 refuses only an innermost stride that is not one
        element, so every row of the box reads the same run and the window
        holds the fragment sec 9C.2 describes. The map is built once at the
        kernel's entry and the K position is its column coordinate.

        Only for a tile every reader of which is a `tl.dot` operand of a
        16-bit matrix format: such a tile is a fragment and nothing else.
        Before this it was one vector load, sixteen stores of it to scratch,
        a TensorMap over the scratch, a fence, a snapshot and the transfer
        back (_rows_to_window) -- for every K step (R42 gemm, measured on
        op.gemv: evidence/r42/gemm/ANALYSIS.md). A tile that arithmetic
        reads keeps the one vector load, which is all it needs.
        """
        if not self.index_opt or elem not in ('f16', 'bf16') or op.get_num_operands() > 1:
            return None
        if aff.col_stride != 1 or (block[1] * self._ELEM_BYTES[elem]) % 8:
            return None
        value_users = getattr(op, 'value_users', None)
        users = (value_users(self, op.get_result(0)) if value_users else
                 self._value_users.get(op.get_result(0).id(), []))
        if not users or not all(u.get_name() == 'tt.dot' and k in (0, 1) for u, k in users):
            return None
        what = 'one row broadcast down a tile (outer stride 0)'
        hoisted = self._hoisted_tile_descriptor(name, elem, aff, block, what, broadcast=True)
        if hoisted is None:
            return None
        desc, coords = hoisted
        return self._dma_in(desc, coords, list(block), elem, what)

    def _arg_value(self, name):
        for _, (n, v) in self._args.items():
            if n == name:
                return v
        raise Diagnostic(f"no kernel argument {name!r}")

    def _op_tt_load(self, op):
        ptr = op.get_operand(0)
        shape2d, elem2d = _parse_type(str(op.get_result(0).get_type()))
        if isinstance(shape2d, tuple):
            spec = self._ptr2d.get(ptr.id())
            if spec is None:
                raise Unsupported(
                    'a 2-D load through a pointer this does not recognise',
                    because='tiles.py: a 16x16 block cannot be assembled '
                            'from vector loads, so the access has to be '
                            'describable as a TensorMap',
                    source='doc/isa/TNCA-ISA-v0.1.md sec 9E.2')
            name, elem, aff = spec
            if isinstance(aff, Sep2D):
                self._tiles[op.get_result(0).id()] = self._sep_load(op, name, elem, aff, shape2d)
                return
            xt = self._transposed_tile_load(op, name, elem, aff, shape2d)
            if xt is not None:
                self._tiles[op.get_result(0).id()] = xt
                return
            if self._contiguous_rows(op, aff, shape2d, 1):
                self._tiles[op.get_result(0).id()] = self._masked_rows_load(
                    op, name, elem, aff, shape2d)
                return
            swapped = self._transposed_rows_load(op, name, elem, aff, shape2d)
            if swapped is not None:
                self._tiles[op.get_result(0).id()] = swapped
                return
            if (op.get_num_operands() > 1 or not isinstance(aff, Affine2D)
                    or aff.col_stride != 1 or shape2d[1] != self.target.vlen):
                base = self._arg_value(name)
                get_index = self._offset_row(aff)
                get_mask = (self._row_getter(op.get_operand(1), shape2d[0], 'i1')
                            if op.get_num_operands() > 1 else lambda r: None)
                other = (self._const.get(op.get_operand(2).id(), 0)
                         if op.get_num_operands() > 2 else 0)
                size = _load_suffix(_SIZE_SUFFIX[self._ELEM_BYTES[elem]], elem)

                def row(r):
                    v = self.b.gather(base, get_index(r),
                                      mask=self._shape_mask(shape2d[1], get_mask(r)),
                                      other=other, dtype=elem, size=size)
                    if shape2d == (1, 1):
                        # One element: it lands in lane 0 only, but a
                        # `[1, 1]` that tt.broadcast stretches along the row
                        # is used by naming its register, so every lane must
                        # hold it. Inductor's one-row reductions load a flag
                        # or an id this way once per program; without the
                        # splat `tl.where(flag, x, 0)` kept one element of
                        # sixteen. (`[R, 1]` loads with R > 1 are left as
                        # they were: R3.7 consumes them correctly as they
                        # are, and changing them changed its artifacts.)
                        v = self.b.splat(self.b.vextract(v, 0, dtype=elem), dtype=elem)
                    return v
                if self._fp8_mma_operand(op, elem) and self._deferrable(op):
                    # Gathered straight into the MMA repack (_rows_to_window):
                    # materialising an 8-bit tile first stores and reloads
                    # every row through scratch on the way to the same pack.
                    self._tiles[op.get_result(0).id()] = Tile(
                        'lazy', row, shape2d[0], shape2d[1], elem)
                    return
                self._tiles[op.get_result(0).id()] = self._materialise(
                    row, shape2d[0], shape2d[1], elem)
                return
            if elem not in self._TRANSFERABLE and not self._fp8_mma_operand(op, elem):
                self._tiles[op.get_result(0).id()] = self._load_tile_rows(
                    name, elem, aff, shape2d)
                return
            if aff.row_stride == 0:
                # Every row is the same row: Inductor's GEMM template with
                # M = 1 (a decode step's projections) drops the row index,
                # so `A` is one row of K broadcast down the tile. A
                # TensorMap cannot step rows by zero; one vector load can
                # be every row. A tl.dot reaches it through the same
                # repack as any computed tile (_as_fragment).
                fragment = self._broadcast_row_fragment(op, name, elem, aff, shape2d)
                if fragment is not None:
                    self._tiles[op.get_result(0).id()] = fragment
                    return
                esize = self._ELEM_BYTES[elem]
                at = self._arg_value(name)
                if aff.const:
                    at = self.b.sbini('add', at, aff.const * esize,
                                      comment="the row's origin")
                at = self._add_dynamic(at, aff, esize)
                row = self.b.load(at, dtype=elem,
                                  size=_load_suffix(_SIZE_SUFFIX[esize], elem))
                self._tiles[op.get_result(0).id()] = Tile(
                    'lazy', lambda r, row=row: row, shape2d[0], shape2d[1], elem)
                return
            deferred = self._defer_matrix_load(op, name, elem, aff, shape2d, False)
            if deferred is not None:
                self._tiles[op.get_result(0).id()] = deferred
                return
            self._tiles[op.get_result(0).id()] = self._emit_plain_tile_load(
                name, elem, aff, shape2d, 'a 2-D tt.load')
            return
        mask = self._value(op.get_operand(1)) if op.get_num_operands() > 1 \
            else None
        other = 0
        if op.get_num_operands() > 2:
            other = self._const.get(op.get_operand(2).id(), 0)
        addr, size, elem, kind, index = self._address(ptr)
        rid = op.get_result(0).id()
        shape, _rt = _parse_type(str(op.get_result(0).get_type()))
        if shape is None:
            # A load through a pointer that is not a tensor of pointers:
            # ONE element, into a scalar register. `A[m, k]` in a GEMM is
            # this, and it is usually on its way to a tt.splat. Emitting a
            # whole vector load here would read 16 elements and then
            # broadcast a vector register as though it were a scalar one.
            if mask is not None:
                # Gather the same address in active lanes only. This also
                # suppresses an invalid target pointer when target_ok is false.
                value = self.b.gather(addr, self.b.vmovi(0), mask=mask,
                                      other=other, dtype=elem,
                                      size=_load_suffix(size, elem))
                self._v[rid] = self.b.vextract(value, 0, dtype=elem)
                return
            self._v[rid] = self.b.sload(
                addr, size=_load_suffix(size, elem), dtype=elem,
                comment='one element, not a vector')
            return
        mask = self._shape_mask(shape, mask)
        if kind == 'broadcast':
            # One element into every lane: a scalar load and a splat.
            if mask is not None and self.index_opt and op.get_num_operands() <= 2:
                # Masked, and no `other`: a masked-off lane is undefined, so every lane may
                # hold the element, loaded once when some lane is active (_uniform_sload) --
                # where the gather below reads one address sixteen times.
                ptr_name = self._ptr_base[ptr.id()][0]
                self._v[rid] = self.b.splat(
                    self._uniform_sload(addr, size, elem, mask, other=None,
                                        safe=self._arg_value(ptr_name)), dtype=elem)
                return
            if mask is not None:
                self._v[rid] = self.b.gather(addr, self.b.vmovi(0), mask=mask,
                    other=other, dtype=elem, size=_load_suffix(size, elem))
                return
            self._v[rid] = self.b.splat(
                self.b.sload(addr, size=_load_suffix(size, elem), dtype=elem,
                             comment='one element, broadcast to every lane'),
                dtype=elem)
        elif kind == 'contiguous':
            self._v[rid] = self.b.load(addr, mask=mask, other=other,
                                       dtype=elem,
                                       size=_load_suffix(size, elem))
        else:
            self.target.require('gather_scatter', 'emit v.ld.gather')
            self._v[rid] = self.b.gather(addr, index, mask=mask, other=other,
                                         dtype=elem,
                                         size=_load_suffix(size, elem))

    def _op_tt_store(self, op):
        ptr, value = op.get_operand(0), op.get_operand(1)
        shape2d, _ = _parse_type(str(value.get_type()))
        if isinstance(shape2d, tuple):
            spec = self._ptr2d.get(ptr.id())
            if spec is None:
                raise Unsupported(
                    'a 2-D store through a pointer this does not recognise',
                    source='doc/isa/TNCA-ISA-v0.1.md sec 9E.2')
            name, elem, aff = spec
            tile = self._tile_of(value)
            if isinstance(aff, Sep2D):
                self._sep_store(op, name, elem, aff, shape2d, tile)
                return
            if self._contiguous_rows(op, aff, shape2d, 2):
                self._masked_rows_store(op, name, elem, aff, shape2d, tile)
                return
            if (op.get_num_operands() > 2 or not isinstance(aff, Affine2D)
                    or aff.col_stride != 1 or shape2d[1] != self.target.vlen):
                base = self._arg_value(name)
                get_index, get = self._offset_row(aff), self._tile_row_getter(tile)
                get_mask = (self._row_getter(op.get_operand(2), shape2d[0], 'i1')
                            if op.get_num_operands() > 2 else lambda r: None)
                for r in range(shape2d[0]):
                    v = get(r)
                    if elem != tile.store:
                        v = self.b.vcvt(tile.store, elem, v)
                    self.b.scatter(base, get_index(r), v,
                        mask=self._shape_mask(shape2d[1], get_mask(r)),
                        size=_SIZE_SUFFIX[self._ELEM_BYTES[elem]])
                return
            if tile.kind != 'window' or (
                    self._ELEM_BYTES[tile.dtype] == 4
                    and tile.cols == self.target.vlen):
                if aff.col_stride != 1:
                    raise Unsupported(
                        f"a 2-D store whose columns are {aff.col_stride} "
                        f"elements apart: a row leaves the accumulator as "
                        f"one contiguous vector store")
                esize = self._ELEM_BYTES[elem]
                base = self._arg_value(name)
                if aff.const:
                    base = self.b.sbini('add', base, aff.const * esize,
                                        comment="the tile's origin")
                base = self._add_dynamic(base, aff, esize)
                self._drain_tile(tile, base, aff.row_stride * esize,
                                        elem)
                return
            desc = self._tile_descriptor(name, elem, aff, shape2d,
                                         'a 2-D tt.store')
            zero = self.b.const(0)
            self._dma_out(desc.value, [zero, zero], tile, elem,
                          'a 2-D tt.store')
            return
        mask = self._value(op.get_operand(2)) if op.get_num_operands() > 2 \
            else None
        addr, size, elem, kind, index = self._address(ptr)
        shape, _vt = _parse_type(str(value.get_type()))
        if shape is None:
            if mask is not None:
                raise Unsupported('a masked scalar store')
            v = self._value(value)
            if v.kind == VECTOR:
                # A float scalar lives broadcast in a vector register,
                # because there is no scalar floating point -- so the
                # ONE element it stands for is written by a vector store
                # masked to lane 0. `narrow_lane0_store` turns that back
                # into an `s.st` once it has proved the mask selects
                # exactly lane zero.
                self.b.store(addr, v, size=size, mask=self._lane0(),
                             comment='one element: lane 0 of a broadcast')
                return
            self.b.sstore(addr, v, size=size)
            return
        mask = self._shape_mask(shape, mask)
        if kind == 'broadcast' and shape == 1:
            self.b.store(addr, self._value(value), mask=mask, size=size)
            return
        if kind == 'broadcast':
            raise Unsupported(
                'a vector store through a pointer that does not vary by '
                'lane',
                because='every lane would write the same address, and '
                        'which lane won is not something the ISA decides',
                remedy='store one element, or give the pointer a per-lane '
                       'offset')
        if kind == 'contiguous':
            self.b.store(addr, self._value(value), mask=mask, size=size)
        else:
            self.target.require('gather_scatter', 'emit v.st.scatter')
            self.b.scatter(addr, index, self._value(value), mask=mask,
                           size=size)

    # ---- helpers ----------------------------------------------------------
    def _as_pred(self, v):
        """A mask as a predicate register. A dense i1 constant arrives as a
        vector (`true` is `v.movi -1`), a scalar comparison as a scalar 0 or
        1, and the predicate unit reads only predicate registers."""
        kind = getattr(v, 'kind', None)
        if kind == VECTOR:
            return self.b.vcmp('ne', v, self.b.vmovi(0))
        if kind == SCALAR:
            return self.b.vcmp('ne', self.b.splat(v), self.b.vmovi(0))
        return v

    def _key_scalar(self, key):
        """The scalar an `_offsets` 'uniform' or 'contiguous' entry names."""
        s = self._uscalar.get(key)
        if isinstance(s, int):
            return self._const_scalar(s)     # a register chunk's start, made on use
        if isinstance(s, tuple):
            _plus, uni, k = s
            return self.b.sbini('add', self._key_scalar(uni), k)
        if s is not None:
            return s
        k = self._scalar_const(key)
        if k is not None and key not in self._v:
            return self._const_scalar(k)
        return self._v[key]

    def _const_scalar(self, k):
        v = self._scalar_cache.get(k)
        if v is None:
            v = self.b.const(k)
            self._scalar_cache[k] = v
        return v

    def _uniform_scalar(self, x):
        """The scalar every lane of 1-D integer value `x` holds, or None.

        A splat of a scalar is uniform, so is a dense integer constant, and
        so is integer arithmetic on uniform values (`64 * xindex` with
        `xindex` the program id splatted: Inductor's reductions without an
        x dimension address their row that way).
        """
        kind, key = self._offsets.get(x.id(), (None, None))
        if kind == 'uniform':
            return self._key_scalar(key)
        pending = self._pending_const.get(x.id())
        if pending is not None and pending[0] in ('scalar', 'vector') and \
                str(pending[2]).startswith('i') and pending[2] != 'i1':
            return self._const_scalar(int(pending[1]))
        return None

    def _scalar_ptr_value(self, vid):
        """`p + k` for a scalar pointer `p` and a scalar offset `k` in
        elements, as a byte address; None if either is not a scalar."""
        base, offs = self._scalar_ptrs[vid]
        esize = _DTYPE_BYTES.get(self._ptr_base[vid][1])
        try:
            bv = self._value(base)
        except Unsupported:
            return None
        if getattr(bv, 'kind', None) != SCALAR or not esize:
            return None
        k = self._scalar_const(offs.id())
        if k is not None:
            return bv if k == 0 else self.b.sbini('add', bv, k * esize)
        ov = self._v.get(offs.id())
        if getattr(ov, 'kind', None) != SCALAR:
            return None
        scaled = ov if esize == 1 else self.b.sbini('shl', ov, esize.bit_length() - 1)
        return self.b.sbin('add', bv, scaled)

    def _value(self, ttir_value):
        vid = ttir_value.id()
        predicate = getattr(self, "_register_predicates", {}).get(vid)
        if predicate is not None:
            self._dispatch(predicate)
            return self._v.pop(vid)
        v = self._v.get(vid)
        if v is not None:
            return v
        pending = self._pending_const.get(vid)
        if pending is not None:
            kind, iv, elem = pending
            if kind == 'tile':
                raise Unsupported(
                    f"a 2-D constant used as a value (type "
                    f"{ttir_value.get_type()})",
                    because='a 2-D block lives in a window or an '
                            'accumulator, and a constant is in neither '
                            'until something puts it there')
            if kind == 'scalar':
                # One register per distinct value: BLOCK appears once per use
                # in TTIR, and three `.li`s of 16 is three registers held for
                # nothing.
                v = self._scalar_cache.get(iv)
                if v is None:
                    v = self.b.const(iv)
                    self._scalar_cache[iv] = v
            else:
                v = self.b.vmovi(iv, dtype=elem)
            self._v[vid] = v
            return v
        if vid in self._scalar_ptrs:
            v = self._scalar_ptr_value(vid)
            if v is not None:
                self._v[vid] = v
                return v
        tile = self._tiles.get(vid)
        if tile is not None and tile.vector is not None:
            self._v[vid] = tile.vector
            return tile.vector
        if tile is not None and tile.kind == 'col':
            _, elem = _parse_type(str(ttir_value.get_type()))
            v = self._col_to_vector(tile, elem)
            self._v[vid] = v
            return v
        raise Unsupported(
            f"a value produced by an operation that was not lowered "
            f"(type {ttir_value.get_type()})")
