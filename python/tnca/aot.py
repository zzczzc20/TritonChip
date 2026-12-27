"""
The AOT compile driver -- doc/phase2_tasks_and_acceptance.md R2-03.

    source + signature + constexpr + profile + options -> artifact

One product entry point, for both inputs. `source_kind` says which adapter
produced an artifact and travels in the manifest, because the two are not the
same claim: the contract is explicit that a capability reached through the
TNCA IR input may not be written up as "Triton GEMM works" (DEP-03).

Three properties this file is responsible for.

**No literal reaches the code.** Every compile here binds parameters through
the argument block, so one artifact runs with different addresses, scalars and
data. The literals a caller passes are still required -- the compiler needs to
know each argument's SHAPE -- and are used for nothing else.

**A failure leaves nothing.** The artifact is written through
`artifact.write`, which builds the whole container in memory and then does one
`os.replace`. A compile that fails at any point before that has written no
file, and an artifact already at the path is untouched (CMP-04).

**The cache key is about the compile, not about the run.** Source, constexprs,
options, profile and the toolchain lock are in it; buffer addresses, argument
values, the grid, job IDs and seeds are not, because changing them must NOT
produce a second artifact (CACHE-01).
"""
import hashlib
import inspect as _inspect
import json
import os
import re
import time

from . import _data, abi, artifact, dump as _dump, manifest as M
from .adapters import r1 as adapter
from .errors import (ArgumentError, CompileError, ProfileMismatch,
                     SignatureError, TncaError, UnsupportedError)

FORMAT_VERSION = list(M.FORMAT_VERSION)
ABI_VERSION = list(abi.ABI_VERSION)

# Options this driver understands. An unknown option is refused rather than
# ignored: a caller who misspells `opt_level` and gets silence has asked for
# something and been told nothing, and the artifact they get back is not the
# one they asked for (CMP-02).
KNOWN_OPTIONS = {
    'gemm_pipeline': 'int, 0 or 1; software pipelining of a transfer/MMA loop on two window sets and two '
                     'barriers (tnca_cc/gemm_pipeline.py; default 1, TNCA_GEMM_PIPELINE=0 is the ablation)',
    'gemm_kmerge': 'int, 0 or 1; the chunks of a K32 tl.dot operand are ONE transfer (A 16x32, B 32x16, or the '
                   'transposed 16x32 source box of a K-contiguous weight) into one fragment window instead of '
                   'one transfer a 16-lane chunk plus a repack through scratch (frontend._defer_matrix_load; '
                   'default 1, TNCA_GEMM_KMERGE=0 is the ablation)',
    'single_role_pipeline': 'int, 0 or 1; opt-in two-slot single-role transfer/MMA overlap with guarded drain',
    'rctx_role_pairs': 'int, 0..2; cap paired programs for fixed-context comparisons (0 uses the target maximum)',
    'bank_alloc': 'int, 0 or 1; use the target bank-aware vector allocator',
    'packed_window_unpack': 'int, 0 or 1; software lane unpack of packed FP16/BF16 DMA windows',
    'tiled_pointwise': 'int, 0..3; 1-D element-wise programs as a loop over register tiles, '
                       '1 with tensor-engine transfers where legal, 2 with vector loads/stores only '
                       '(tnca_cc/pointwise_tiles.py; default 2 since R42, TNCA_TILED_POINTWISE)',
    'window_reuse': 'int, 0 or 1; reuse disjoint awaited single-role window lifetimes',
    'ieee_div': 'int, 0 or 1; arith.divf correctly rounded (the extended lowering always is)',
    'no_ll': 'bool; at opt_level 2, switch the layout algebra off and use a legal plan instead. The ablation of phase 3.5 section 4.3, not a fallback: O2 without it never silently stops using LinearLayout',
    'opt_level': 'int, 0..2. 0 is the frozen baseline and emits what this driver has always emitted. 1 runs the pinned upstream canonicalizer and CSE over the kernel and lowers a constant to its narrowest correct form. 2 adds the layout and allocation work (phase 3.5 section 4.3)',
    'debug': 'bool; adds a compile report, never changes the code',
    'dump_dir': 'str; where to write the per-stage IR dumps',
    'check_protocol': 'bool; the channel model, which is not a safety check',
    'index_opt': 'int, 0 or 1. 1 tracks lane-uniform 1-D integer values through arithmetic so '
                     'an address built from one stays a contiguous access (R39-02)',
    'schedule': 'int, 0 or 1. 1 list-schedules every basic block against the measured '
                'machine model of the target (R39-01, tnca_cc.schedule); a schedule the '
                'allocator cannot fit is compiled in program order and the provenance says so',
    'sparse_tensormaps': 'int, 0 or 1. 1 stores only the non-zero words of a TensorMap the '
                         'kernel builds in scratch, which the launch path hands over zero-filled '
                         '(7 stores of 32 for rank 2)',
    'physical_chunks': 'int, 0 or 1. Bounded global-PID chunks for the physical dispatcher; requires chunk-capable runtime/RTL',
    'rctx_spmd': 'int, 0 or 1. 1 runs a grid row on every Role Context of the target in one '
                 'launch, context r looping over programs r, r + R, ... (R39-05 Mode B, '
                 'tnca_cc.rctx_spmd), when the kernel shares nothing between programs but '
                 'memory; the manifest says so, and a refusal is recorded in the provenance',
    'rctx_roles': 'int, 0, 1 or 2. 1 compiles a loop that fills windows an MMA reads as two '
                  'roles of one program on a Role Context pair -- a producer issuing the '
                  'transfers and a consumer running the MMAs and the epilogue, over a '
                  'ring of windows (R39-12 Mode A, tnca_cc.partition.specialize_loop) '
                  '-- 2 forces the legal split; on a target with rctx_pair, the pairs run a grid row as rctx_spmd '
                  'does, where tnca_cc.partition.ring_estimate expects a gain; 2 skips the '
                  'estimate (tests of the mechanism); a refusal is recorded in the provenance',
    'rctx_stages': 'int, 1, 2 or 3. Number of buffers in the producer/consumer ring; '
                   'default 2. Resource and lifetime checks still apply (R40-07)',
    'pto_pipeline': "str: 'off' | 'auto' | 'force' (env TNCA_PTO_PIPELINE, default 'auto'). "
                    "'auto' routes TTIR through PTO-IR -> tnca_pto.passes -> pto_to_tnca whenever a registered "
                    "PTO-IR Tile-ISA pass rewrites the kernel (or should_route_ttir returns True); 'force' "
                    "always routes through PTO-IR; 'off' disables TTIR->PTO routing",
    'alias': 'list of [param, param] pairs that MAY point at the same '
             'memory. An elementwise kernel that reads and writes the same '
             'index can run in place; one that does not is a different '
             'kernel, and the compiler cannot tell which from the '
             'signature, so it is declared here or refused at launch '
             '(ABI-05)',
}

SOURCE_KINDS = ('triton', 'tnca-ir', 'pto-ir')

# Options that change the artifact, and options that only change what is
# written beside it. A dump directory in the cache key would mean turning
# a dump on hands you a different kernel than the one you were debugging,
# which defeats the purpose of looking; Triton keeps TRITON_KERNEL_DUMP
# out of its key for the same reason.
DIAGNOSTIC_OPTIONS = frozenset({'debug', 'dump_dir'})


def semantic_options(options):
    """The options that belong in the cache key."""
    return {k: v for k, v in (options or {}).items()
            if k not in DIAGNOSTIC_OPTIONS}

# Triton's signature spelling -> the ABI type. Triton writes `fp32` in a
# signature and `f32` in MLIR; both mean one binary32.
_TRITON_SPELLING = {'fp32': 'f32', 'fp64': 'f64', 'u1': 'bool'}

# Both of these live in tnca_cc.triton_options, because there is a
# second caller -- the test bridge -- and when each had its own copy,
# fixing one left `tl.dot` refused by the other.
from tnca_cc.triton_options import (CODEGEN_FNS as _CODEGEN_FNS,
                                    frontend_options as _frontend_options)


def _sha(data):
    if isinstance(data, str):
        data = data.encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def _lock_hash():
    """The toolchain lock, which is part of the cache key.

    'unknown' rather than an exception when it is absent: a runtime-only
    install has no lock to read and does not compile, and refusing over a
    missing file would break `inspect`.
    """
    try:
        with open(_data.path('spec', 'r1_toolchain.lock.json'), 'rb') as fh:
            return _sha(fh.read())
    except OSError:
        return 'unknown'



# --------------------------------------------------------------------------
# What the kernel actually uses, read off the code that was emitted.
#
# R2-12 OBS-01: "没有测量/模型支持的成本标为 unknown，不能填0冒充零开销."
# The manifest used to report the PROFILE's register count as the kernel's,
# and 0 for outstanding commands and scratch. Zero is a measurement; these
# were not measured. What can be counted from the assembly is counted, and
# what cannot is UNKNOWN by name.
# --------------------------------------------------------------------------

UNKNOWN = 'unknown'

INSTRUCTION_BYTES = 8      # ISA sec 3: every instruction is 64 bits

# reg class -> the operand spelling it appears under
_REG_RE = {
    'vector': re.compile(r'\bv(\d+)\b'),
    'scalar': re.compile(r'\bs(\d+)\b'),
    'accumulator': re.compile(r'\ba(\d+)\b'),
    'barrier': re.compile(r'\bb(\d+)\b'),
    'descriptor': re.compile(r'\bd(\d+)\b'),
    'window': re.compile(r'\bw(\d+)\b'),
}

# Instructions that put a memory command in flight. Counting the mnemonics
# gives the number ISSUED, which is an upper bound on the number OUTSTANDING
# and is reported as exactly that -- not as the peak, which needs a schedule.
_ASYNC = re.compile(r'^\s*(t\.(?:ld|st)\.async[\w.]*|g\.(?:ld|st)[\w.]*'
                    r'|td\.load[\w.]*)\b')


def _strip_asm(asm_text):
    """Assembly with comments, labels and directives removed."""
    out = []
    for line in asm_text.splitlines():
        line = line.split('//')[0].split('#')[0] if '//' in line else line
        line = line.split('//')[0]
        body = line.strip()
        if not body or body.endswith(':') or body.startswith('.org'):
            continue
        out.append(body)
    return out


def measure_resources(asm_text, target, code=b'', *, include_windows=False):
    """Counted from the emitted instructions, or UNKNOWN.

    Returned alongside the profile's limits so a reader can see the headroom
    without having to look the profile up, and so OBS-01 can cross-check the
    two against each other.
    """
    body = _strip_asm(asm_text)
    used = {}
    for kind, rx in _REG_RE.items():
        # `#32` immediates and `0x` literals are not registers; the operand
        # regexes are anchored on a word boundary and the immediates all
        # carry a `#`, so they do not collide.
        seen = set()
        for line in body:
            for m in rx.finditer(line):
                seen.add(int(m.group(1)))
        used[kind] = sorted(seen)

    if include_windows:
        # w.def encodes a vector range as immediates, so ordinary vN
        # operand scans miss DMA/MMA's implicit register accesses. Use
        # the union: reused and explicitly aliased ranges count once.
        vectors = set(used['vector'])
        for line in asm_text.splitlines():
            match = re.fullmatch(r'\s*w\.def\s+w\d+,\s*#(\d+),\s*#(\d+)\s*',
                                 line.split('//')[0])
            if match:
                start, count = map(int, match.groups())
                vectors.update(range(start, start + count))
        used['vector'] = sorted(vectors)

    issued = sum(1 for line in body if _ASYNC.match(line))
    # Two different counts, and they are not the same number: `.li` expands
    # to as many as four words (movz + 3x movk, tools/asm sec 22), so the
    # assembly understates the code. Reporting the line count as "the
    # instructions" made a 27-instruction kernel out of a 30-instruction
    # one. Both are given, each saying which it is.
    machine = len(code) // INSTRUCTION_BYTES if code else UNKNOWN
    return {
        'measured_from': 'emitted assembly and machine code',
        'assembly_instructions': len(body),
        'machine_instructions': machine,
        'code_bytes': len(code) if code else UNKNOWN,
        'vector_regs_used': len(used['vector']),
        'scalar_regs_used': len(used['scalar']),
        'accumulators_used': len(used['accumulator']),
        'barriers_used': len(used['barrier']),
        'descriptors_used': len(used['descriptor']),
        'windows_used': len(used['window']),
        'async_commands_issued': issued,
        # Issued is not outstanding: the peak in flight depends on where the
        # waits fall, which needs a schedule this stage does not have.
        'commands_outstanding_peak': UNKNOWN,
        # No kernel in this stage spills, but "no spill slots were emitted"
        # is a statement about the emitter, not a measurement of the kernel.
        'scratch_bytes': UNKNOWN,
        'dma_expansion': UNKNOWN,
        'limits': {
            'vector_regs': target.vregs_per_rctx,
            'accumulators': target.num_accumulators,
            'barriers': target.num_barriers,
            'descriptors': target.num_descriptors,
        },
    }

def _alias_pairs(options, params):
    """The declared aliases, checked against the signature.

    A pair naming a parameter that does not exist, or one that is not a
    pointer, is a mistake worth refusing: it would sit in the manifest
    looking like permission for something and granting nothing.
    """
    raw = (options or {}).get('alias') or []
    ptrs = {n for n, t in params if t == 'device_ptr64'}
    pairs = []
    for pair in raw:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise CompileError(
                f"alias entry {pair!r} is not a pair of parameter names",
                remedy="write alias=[['x_ptr', 'o_ptr']]")
        a, b = pair
        for name in (a, b):
            if name not in ptrs:
                raise CompileError(
                    f"alias names {name!r}, which is not a pointer "
                    f"parameter of this kernel",
                    detail={'pointers': sorted(ptrs)},
                    remedy='only two buffers can alias, so both names must '
                           'be device pointers')
        if a == b:
            raise CompileError(
                f"alias pairs {a!r} with itself",
                remedy='a parameter always aliases itself; the declaration '
                       'is about two different parameters')
        pairs.append(sorted([a, b]))
    return sorted(pairs)


def _pipeline_stages_default():
    """Resolve the frozen stage control without silently ignoring legacy input."""
    frozen = os.environ.get('TNCA_PIPELINE')
    legacy = os.environ.get('TNCA_RCTX_STAGES')
    if frozen is not None and legacy is not None and int(frozen) != int(legacy):
        raise ValueError('TNCA_PIPELINE conflicts with TNCA_RCTX_STAGES')
    value = int(frozen if frozen is not None else (legacy if legacy is not None else '2'))
    if value not in (1, 2, 3):
        raise ValueError('pipeline stages must be 1, 2 or 3')
    return value


def check_options(options):
    options = dict(options or {})
    unknown = sorted(set(options) - set(KNOWN_OPTIONS))
    if unknown:
        raise CompileError(
            f"unknown compile option(s): {', '.join(unknown)}",
            detail={'known': sorted(KNOWN_OPTIONS)},
            remedy='an option this driver does not understand is refused '
                   'rather than ignored, so a misspelling cannot silently '
                   'produce a different artifact')
    # Resolve allocation/lowering switches before either cache lookup or
    # compilation. Default off stays absent for the frozen B39 contract.
    for name, env in (('rctx_role_pairs', 'TNCA_RCTX_ROLE_PAIRS'),
                      ('single_role_pipeline', 'TNCA_SINGLE_ROLE_PIPELINE'),
                      ('physical_chunks', 'TNCA_PHYSICAL_CHUNKS'),
                      ('packed_window_unpack', 'TNCA_PACKED_WINDOW_UNPACK'),
                      ('tiled_pointwise', 'TNCA_TILED_POINTWISE'),
                      ('window_reuse', 'TNCA_WINDOW_REUSE'),
                      ('bank_alloc', 'TNCA_BANK_ALLOC'),
                      ('index_opt', 'TNCA_INDEX_OPT'),
                      ('sparse_tensormaps', 'TNCA_SPARSE_TENSORMAPS'),
                      ('schedule', 'TNCA_SCHEDULE'),
                      ('rctx_spmd', 'TNCA_RCTX_SPMD'),
                      ('rctx_roles', 'TNCA_RCTX_ROLES')):
        value = options.get(name)
        if value is None:
            value = (_physical_chunks_default() if name == 'physical_chunks'
                     else int(os.environ.get(env, '2' if name == 'tiled_pointwise' else '0')))
            options.pop(name, None)
            if value:
                options[name] = value
        allowed = (0, 1, 2, 3) if name == 'tiled_pointwise' else (0, 1, 2) if name in ('rctx_roles', 'rctx_role_pairs') else (0, 1)
        if value not in allowed:
            raise ValueError(f'{name} must be one of {allowed}')
    # Default ON (R42): only the ablation value is carried in the options.
    pipe = options.get('gemm_pipeline')
    if pipe is None:
        pipe = int(os.environ.get('TNCA_GEMM_PIPELINE', '1'))
    options.pop('gemm_pipeline', None)
    if pipe not in (0, 1):
        raise ValueError('gemm_pipeline must be 0 or 1')
    if not pipe:
        options['gemm_pipeline'] = 0
    kmerge = options.get('gemm_kmerge')
    if kmerge is None:
        kmerge = int(os.environ.get('TNCA_GEMM_KMERGE', '1'))
    options.pop('gemm_kmerge', None)
    if kmerge not in (0, 1):
        raise ValueError('gemm_kmerge must be 0 or 1')
    if not kmerge:
        options['gemm_kmerge'] = 0
    pto_p = options.get('pto_pipeline')
    if pto_p is None:
        pto_p = os.environ.get('TNCA_PTO_PIPELINE', 'auto')
    if pto_p in (0, '0', False):
        pto_p = 'off'
    elif pto_p in (1, '1', True):
        pto_p = 'force'
    options.pop('pto_pipeline', None)
    if pto_p not in ('off', 'auto', 'force'):
        raise ValueError("pto_pipeline must be 'off', 'auto', or 'force'")
    if pto_p != 'auto':
        options['pto_pipeline'] = pto_p
    if options.get('rctx_role_pairs') and not options.get('rctx_roles'):
        raise ValueError('rctx_role_pairs requires rctx_roles')
    if options.get('single_role_pipeline') and options.get('rctx_roles'):
        raise ValueError('single_role_pipeline and rctx_roles are mutually exclusive')
    stages = options.get('rctx_stages')
    if stages is None:
        stages = _pipeline_stages_default()
        options.pop('rctx_stages', None)
        if stages != 2:
            options['rctx_stages'] = stages
    if type(stages) is not int or stages not in (1, 2, 3):
        raise ValueError('rctx_stages must be 1, 2 or 3')
    return options


def _physical_chunks_default():
    if 'TNCA_PHYSICAL_CHUNKS' in os.environ:
        return int(os.environ['TNCA_PHYSICAL_CHUNKS'])
    from .backend import physical_grid
    return int(physical_grid(os.environ.get('TNCA_BACKEND', 'sim-file')))


def _constexpr_metadata(values):
    """Stable JSON values without changing the objects passed to Triton."""
    def encode(value):
        if isinstance(value, dict):
            return {k: encode(v) for k, v in sorted(value.items())}
        if isinstance(value, (tuple, list)):
            return [encode(v) for v in value]
        if type(value).__module__ == 'triton.language.core' and type(value).__name__ == 'dtype':
            return {'triton_dtype': str(value)}
        return value
    return encode(values or {})


def cache_key(*, source_kind, source_hash, kernel_name, signature,
              constexprs, profile, config_hash, options):
    """Content address of a compile.

    What is deliberately ABSENT: buffer addresses, argument values, the grid,
    job IDs, seeds. Changing any of those must reuse the artifact, which is
    the whole point of loading parameters from the argument block.
    """
    body = json.dumps({
        'source_kind': source_kind,
        'source': source_hash,
        'kernel': kernel_name,
        'signature': list(signature),
        'constexprs': _constexpr_metadata(constexprs),
        'profile': profile,
        'config_hash': config_hash,
        'options': dict(sorted(options.items())),
        'toolchain': _lock_hash(),
        'format': FORMAT_VERSION,
        'abi': ABI_VERSION,
    }, sort_keys=True, separators=(',', ':'))
    return _sha(body)


class CompileResult:
    def __init__(self, path, manifest, report, key, from_cache=False,
                 asm=None, dumped=None):
        self.path = path
        self.manifest = manifest
        self.report = report
        self.cache_key = key
        self.from_cache = from_cache
        # `asm` is Triton's name for this: stage -> text, in memory,
        # whether or not anything was written to disk. A cached result has
        # an empty one, because nothing was compiled to produce it.
        self.asm = asm if asm is not None else {}
        # stage -> path, for the files that were written. Empty when no
        # dump was asked for.
        self.dumped = dumped or {}

    def __repr__(self):
        return (f"<CompileResult {self.manifest['identity']['kernel_name']!r} "
                f"{'cached' if self.from_cache else 'compiled'} "
                f"{os.path.basename(self.path)}>")


def _signature_types(signature, param_names):
    """(name, abi_type) in the frozen declaration order.

    `signature` is Triton's: '*fp32' for a pointer, 'i32', 'f32', 'constexpr'.
    A constexpr is not an argument -- it was baked in at compile time -- so it
    is not in the block, and an ABI that included it would put every later
    parameter at the wrong offset.
    """
    out = []
    for name in param_names:
        declared = signature.get(name)
        if declared is None:
            raise SignatureError(
                f"parameter {name!r} is not in the signature",
                detail={'signature': sorted(signature)})
        if declared == 'constexpr':
            continue
        if declared.startswith(('*', 'tensordesc<')):
            kind = 'device_ptr64'
        elif declared in ('i32', 'u32', 'i64', 'u64', 'f32'):
            kind = declared
        # Triton spells a 32-bit float `fp32` in a signature and `f32` in
        # MLIR. Accepting only one of them refused a kernel the frontend was
        # perfectly happy with, and the error named the type rather than the
        # spelling, which is the least useful way to say it.
        elif declared in _TRITON_SPELLING:
            kind = _TRITON_SPELLING[declared]
        else:
            raise SignatureError(
                f"parameter {name!r} is declared {declared!r}",
                detail={'carried': ', '.join(sorted(abi.TYPES))},
                remedy='pass it through a buffer element')
        abi.check_type(name, kind)
        out.append((name, kind))
    return out


def _placeholders(params):
    """Shape-only values for the compile.

    The compiler needs to know that `x_ptr` is a pointer and `n` an i32; in
    dynamic mode it needs nothing else, and these never reach the code. They
    are distinct and recognisable so that a literal leaking into an artifact
    is visible rather than plausible.
    """
    values = {}
    for i, (name, kind) in enumerate(params):
        if kind == 'device_ptr64':
            values[name] = 0xDEAD0000 + 0x1000 * i
        elif kind == 'f32':
            values[name] = 0.0
        else:
            values[name] = 0
    return values


def compile_aot(source, *, kernel_name=None, signature=None, constexprs=None,
                profile='core-sim', options=None, output=None,
                source_kind='triton', param_names=None, cache=None):
    """Compile one kernel into one artifact.

    `source` is a @triton.jit function (source_kind 'triton') or a callable
    taking a Builder (source_kind 'tnca-ir').

    `cache` is a `tnca.cache.Cache`. A hit returns the stored artifact
    without invoking the compiler at all -- the point being that the compiler
    is not invoked, not that it is invoked quickly.
    """
    started = time.time()
    if source_kind not in SOURCE_KINDS:
        raise CompileError(
            f"unknown source kind {source_kind!r}",
            detail={'known': ', '.join(SOURCE_KINDS)})
    options = check_options(options)
    constexprs = dict(constexprs or {})

    prov = adapter.Provenance()
    target, pinfo = adapter.target_for(profile, prov)

    # The key is computable before compiling, because everything in it is an
    # input. A cache that can only be consulted after the work is done is a
    # log of what it cost.
    # Asking for a dump implies a compile. A cache hit is a request not to
    # run the compiler; a dump is a request to see it run, and serving a
    # hit would write no files -- so the first run of a session would dump
    # and every later one would silently not.
    dump_to = _dump.requested(options)
    if cache is not None and (dump_to or _dump.always_compile()):
        cache = None

    if cache is not None:
        early = _key_for(source, source_kind, kernel_name, signature,
                         constexprs, profile, pinfo, options, param_names)
        hit = cache.get(early)
        if hit:
            man, _payload_at = artifact.read_header(hit)
            return CompileResult(hit, man, dict(cached=True), early,
                                 from_cache=True)

    if source_kind == 'triton':
        result = _compile_triton(source, kernel_name, signature, constexprs,
                                 target, prov, options, param_names)
    elif source_kind == 'pto-ir':
        result = _compile_pto_ir(source, kernel_name, signature, constexprs,
                                 target, prov, options)
    else:
        result = _compile_tnca_ir(source, kernel_name, signature, constexprs,
                                  target, prov, options)
    (kernel_name, params, asm_text, code, symbols, report,
     stages) = result

    # The same function that was used for the lookup. Computing it a second
    # way is how a cache stores under one key and looks up under another.
    key = _key_for(source, source_kind, kernel_name, signature, constexprs,
                   profile, pinfo, options, param_names)

    if output is None:
        output = f"{kernel_name}-{key[:12]}{artifact.SUFFIX}"
    manifest_sk = 'tnca-ir' if source_kind == 'pto-ir' else source_kind
    sealed, measured = _seal(output, kernel_name, params, asm_text, code, report,
                             target, pinfo, constexprs, options, prov, manifest_sk)
    report['compile_seconds'] = round(time.time() - started, 3)
    report['cache_key'] = key
    if cache is not None:
        cache.put(key, output)

    written = {}
    if dump_to:
        written = stages.write(dump_to, metadata={
            'kernel_name': kernel_name,
            'source_kind': source_kind,
            'profile': pinfo['name'],
            'cache_key': key,
            'artifact': os.path.abspath(output),
            'constexprs': _constexpr_metadata(constexprs),
            'options': dict(sorted((options or {}).items())),
            'toolchain_lock_hash': _lock_hash(),
            'resources': measured,
        })
    return CompileResult(output, sealed, report, key,
                         asm=dict(stages.stages), dumped=written)


def execution_plan(prov, asm_text, code, report, target, *, code_limit=None):
    """Measure the assembled code once and finalize the execution resource
    plan (the sidecar `execution_resources`). Returns (measured, plan).

    Bookkeeping only: the plan describes the code; it never changes it.
    Admission and tuning decisions read their numbers from the plan.
    """
    measured = measure_resources(asm_text, target, code=code,
                                 include_windows='window_lifetime' in prov.entries)
    # The emitter cannot see this one: it is a requirement the frontend
    # recorded, not a count of something in the assembly.
    if 'scratch_bytes' in report:
        measured['scratch_bytes'] = report['scratch_bytes']
    plan = prov.entries.get('execution_resources')
    if plan is not None:
        from tnca_cc.execution_resources import finalize
        finalize(plan, measured=measured, entries=prov.entries, code_limit=code_limit)
    return measured, plan


def plan_of(manifest):
    """The execution resource plan sealed in an artifact manifest, or None."""
    plan = ((manifest or {}).get('optional_metadata', {}).get('provenance', {})
            .get('execution_resources'))
    return plan if isinstance(plan, dict) and 'resources' in plan else None


def _seal(output, kernel_name, params, asm_text, code, report, target, pinfo,
          constexprs, options, prov, source_kind, *, measured=None):
    """Manifest and container for compiled code: shared by every entry point."""
    if measured is None:
        measured, _plan = execution_plan(prov, asm_text, code, report, target)
    report['resources'] = measured
    man = _manifest(kernel_name, params, target, pinfo, constexprs, options,
                    prov, source_kind, report, measured=measured)
    return artifact.write(output, man, {'text': code}), measured


def _pto_tree_hash():
    """Hash of `tnca_pto/*.py` + `spec/pto_isa_extensions.json` so PTO edits invalidate compile caches."""
    try:
        import tnca_pto
        from pathlib import Path as _Path
        pdir = _Path(tnca_pto.__file__).resolve().parent
        h = hashlib.sha256()
        for f in sorted(pdir.glob('*.py')):
            h.update(f.name.encode())
            h.update(f.read_bytes())
        ext = pdir.parents[2] / 'spec' / 'pto_isa_extensions.json'
        if ext.exists():
            h.update(b'pto_isa_extensions.json')
            h.update(ext.read_bytes())
        return h.hexdigest()[:16]
    except Exception:
        return 'no-pto'


def _source_text(source):
    """The text a compile is keyed on. One definition, used twice."""
    if hasattr(source, 'dump_pto') and callable(source.dump_pto):
        return source.dump_pto()
    try:
        return _inspect.getsource(source.fn if hasattr(source, 'fn')
                                  else source)
    except Exception:
        return getattr(source, '__name__', repr(source))


def _declared_params(source, source_kind, signature, param_names):
    """The frozen (name, abi_type) list, computed WITHOUT compiling.

    Shared by the early cache lookup and the compile itself, because the two
    must produce the same key -- and when they did not, every lookup missed
    and every compile stored an entry nobody would ever find. The symptom
    was five misses and five stores where there should have been one of
    each; the cause was one side spelling a parameter `*fp32` and the other
    `device_ptr64`.
    """
    if source_kind == 'pto-ir' and signature is None and hasattr(source, 'params'):
        from tnca_pto.pto_to_tnca import pto_kernel_signature
        signature = pto_kernel_signature(source)
    if param_names is None:
        if source_kind == 'triton':
            const = set(getattr(source, 'constexprs', ()) or ())
            names = getattr(source, 'arg_names', None) or []
            param_names = [n for i, n in enumerate(names) if i not in const]
        else:
            param_names = list((signature or {}).keys())
    return _signature_types(signature or {}, param_names)


def _key_for(source, source_kind, kernel_name, signature, constexprs,
             profile, pinfo, options, param_names):
    """The cache key, from the inputs alone.

    From the SOURCE TEXT rather than from anything the compiler produced, so
    a hit costs a hash and not a compile. That is the whole claim of
    CACHE-04: a runtime-only environment launching the same kernel
    repeatedly invokes the compiler zero times, and "it was fast" is a
    different statement from "it did not happen".
    """
    params = _declared_params(source, source_kind, signature, param_names)
    name = kernel_name or getattr(source, 'name', None) or getattr(source, '__name__', 'kernel')
    return cache_key(source_kind=source_kind,
                     source_hash=_sha(_source_text(source) + '|pto:' + _pto_tree_hash()),
                     kernel_name=name,
                     signature=[f"{n}:{t}:{(signature or {}).get(n, t)}" for n, t in params],
                     constexprs=constexprs, profile=profile,
                     config_hash=pinfo['config_hash'],
                     options=semantic_options(options))


def _compile_triton(fn, kernel_name, signature, constexprs, target, prov,
                    options, param_names):
    """The real Triton frontend. Not a stored TTIR (CMP-01 says so)."""
    try:
        import triton                                     # noqa: F401
        from triton._C.libtriton import ir                # noqa: F401
        from triton.backends.compiler import GPUTarget
        from triton.compiler.compiler import ASTSource
    except ImportError as e:
        raise CompileError(
            "Triton is not installed in this environment",
            detail={'import_error': str(e)},
            remedy='install the package with its compile extra')

    kernel_name = kernel_name or getattr(fn, '__name__', None)
    if not kernel_name:
        raise CompileError('no kernel name, and the source has no __name__')
    if signature is None:
        raise SignatureError('a Triton compile needs a signature')

    if param_names is None:
        const = set(getattr(fn, 'constexprs', ()) or ())
        names = getattr(fn, 'arg_names', None)
        if names is None:
            raise SignatureError(
                'the source is not a @triton.jit function; pass param_names')
        param_names = [n for i, n in enumerate(names) if i not in const]

    params = _signature_types(signature, param_names)
    prov.record('tensor_descriptors', {n: signature[n] for n in param_names
                                       if signature[n].startswith('tensordesc<')})

    src = ASTSource(fn, signature=signature, constexprs=constexprs)
    ctx = ir.context()
    ir.load_dialects(ctx)
    try:
        module = src.make_ir(GPUTarget('tnca', 0, 32),
                             _frontend_options('tnca'), _CODEGEN_FNS, {},
                             ctx)
    except Exception as e:
        raise CompileError(f"the Triton frontend refused this kernel: {e}",
                           where=f"@triton.jit {kernel_name}")

    try:
        source_text = _inspect.getsource(fn.fn if hasattr(fn, 'fn') else fn)
    except Exception:
        source_text = kernel_name
    prov.record('source_sha256', _sha(source_text))
    prov.record('source_kind', 'triton')
    prov.record('triton_version', __import__('triton').__version__)

    # dynamic_args is the adapter's default, and the reason this driver
    # exists: one artifact, any arguments. The placeholders below tell the
    # compiler each parameter's SHAPE and reach the code nowhere.
    opt_level = int((options or {}).get('opt_level', 0) or 0)
    stages = _dump.Dump(kernel_name)
    # Captured here rather than re-derived later: this is the module the
    # compile actually consumed, and anything reconstructed afterwards
    # would be a second opinion about it.
    stages.record('ttir', str(module))
    return _lower_ttir(module, ctx, kernel_name, params, target, prov, options,
                       stages, opt_level)


def _lower_ttir(module, ctx, kernel_name, params, target, prov, options, stages,
                opt_level):
    """TTIR to TNCA machine code: the ONE lowering every entry point uses.

    `compile_aot` reaches it from a @triton.jit function through the
    frontend above; the Triton backend plugin (tnca.triton_backend) reaches
    it from the TTIR Triton's own JIT built. Two lowerings would be two
    compilers whose answers could drift apart, so there is one, and both
    entry points must produce the same code for the same TTIR.
    """

    # Legalisation first, at every level: Triton's library functions
    # (`tl.exp`, `tl.sum`, `tl.max`, ...) are @triton.jit functions and
    # arrive as `tt.call` until they are inlined. No backend can lower a
    # call, so this is not an optimisation and is not gated on one --
    # an opt_level may change how good the code is, never whether it
    # compiles.
    from tnca_cc.upstream import PureValueOptimizer as _PVO, PassError as _PE
    try:
        _PVO.legalize_module(module, ctx, name=kernel_name)
    except _PE as e:
        raise CompileError(
            f"the upstream inliner could not run: {e}", where=kernel_name,
            remedy='Triton library calls cannot be lowered until they '
                   'are inlined') from e
    stages.record('ttir_inlined', str(module))

    # Phase 3.5 section 4.1: above O0 the pinned upstream canonicalizer
    # and CSE run over this module, in place, and the importer below
    # consumes the result. Optimising a copy and importing the original
    # would be the failure R35-UP-03 exists to catch.
    if opt_level >= 1:
        from tnca_cc.upstream import PureValueOptimizer, PassError
        try:
            opt = PureValueOptimizer()
            after, diff = opt.optimize_module(module, ctx, name=kernel_name)
        except PassError as e:
            raise CompileError(
                f"opt_level {opt_level} asks for the upstream optimiser "
                f"and it could not run: {e}",
                where=kernel_name,
                remedy='O1 and above do not fall back to no optimisation: '
                       'a stage that reuses upstream cannot answer a '
                       'missing upstream by quietly not reusing it') from e
        prov.record('opt_pipeline', ','.join(opt.pipeline()))
        prov.record('opt_pipeline_version', opt.PIPELINE_VERSION)
        prov.record('opt_ops_before', diff['ops_before'])
        prov.record('opt_ops_after', diff['ops_after'])
        stages.record('ttir_opt', after)

    # Co-Evolving PTO-ISA Pipeline Hook (`TNCA_PTO_PIPELINE` = 'auto' | 'force' | 'off')
    pto_mode = (options or {}).get('pto_pipeline')
    if pto_mode is None:
        raw_env = os.environ.get('TNCA_PTO_PIPELINE', 'auto')
        pto_mode = 'off' if raw_env in ('0', 'off', 'false') else ('force' if raw_env in ('1', 'force', 'true') else 'auto')
    if pto_mode != 'off':
        pto_res = _try_pto_from_ttir(module, kernel_name, params, target, prov, options, stages, opt_level, force=(pto_mode == 'force'))
        if pto_res is not None:
            return pto_res

    index_opt = (options or {}).get('index_opt')
    if index_opt is None:
        index_opt = int(os.environ.get('TNCA_INDEX_OPT', '0'))
    sparse = (options or {}).get('sparse_tensormaps')
    if sparse is None:
        sparse = int(os.environ.get('TNCA_SPARSE_TENSORMAPS', '0'))
    window_reuse = (options or {}).get('window_reuse')
    if window_reuse is None:
        window_reuse = int(os.environ.get('TNCA_WINDOW_REUSE', '0'))
    if window_reuse not in (0, 1):
        raise ValueError('window_reuse must be 0 or 1')
    packed_unpack = (options or {}).get('packed_window_unpack')
    if packed_unpack is None:
        packed_unpack = int(os.environ.get('TNCA_PACKED_WINDOW_UNPACK', '0'))
    if packed_unpack not in (0, 1):
        raise ValueError('packed_window_unpack must be 0 or 1')
    tiled = (options or {}).get('tiled_pointwise')
    if tiled is None:
        tiled = int(os.environ.get('TNCA_TILED_POINTWISE', '2'))
    if tiled not in (0, 1, 2, 3):
        raise ValueError('tiled_pointwise must be 0, 1, 2 or 3')
    # The extended lowering (large tiles): a kernel the default lowering
    # refuses, or whose code the code store cannot hold, is imported once
    # more with the importer's `large_tiles` set -- separable indices, wide
    # K steps, a loop over row chunks. A kernel that compiles by default
    # never reaches it, so its code is exactly what it was.
    saved_prov, saved_stages = dict(prov.entries), dict(stages.stages)
    first = None
    for large_tiles in (False, True):
        if large_tiles:
            prov.entries.clear()
            prov.entries.update(saved_prov)
            stages.stages.clear()
            stages.stages.update(saved_stages)
            prov.record('extended_lowering', first)
        try:
            def _plain(loop_opt=False):
                return _lower_imported(
                    module, kernel_name, params, target, prov, options, stages, opt_level,
                    index_opt=index_opt, sparse=sparse, window_reuse=window_reuse,
                    packed_unpack=packed_unpack, large_tiles=large_tiles, tiled=tiled,
                    # the retry also keeps one tiled lane group (register pressure)
                    tiled_groups_cap=1 if large_tiles else 0, loop_opt=loop_opt)

            def _once():
                # R42 loop optimisation (tnca_cc/loop_opt.py), default on.
                # A hoisted value holds a register across its loop and the
                # allocator has no spill: the optimised kernel is kept only if
                # it compiles without any resource fallback (a refused Role
                # Context loop, a serial transfer order); otherwise the kernel
                # is lowered as it always was.
                if opt_level < 1 or not _loop_opt_wanted():
                    return _plain()
                keep_prov, keep_stages = dict(prov.entries), dict(stages.stages)
                try:
                    result = _plain(loop_opt=True)
                    why = next((k for k in prov.entries
                                if k.endswith('_fallback') and k not in keep_prov), None)
                except CompileError as le:
                    result, why = None, str(le).splitlines()[0][:160]
                if result is not None and (why is None or 'opt_loops' not in prov.entries):
                    return result
                prov.entries.clear()
                prov.entries.update(keep_prov)
                stages.stages.clear()
                stages.stages.update(keep_stages)
                prov.record('opt_loops_refused', why)
                return _plain()
            try:
                result = _once()
            except CompileError as pe:
                # The software-pipelined weight transfers hold a second B window
                # live; a kernel whose vector registers cannot take it is lowered
                # again with the serial order (same results, no overlap).
                if (os.environ.get('TNCA_X8_PIPELINE', '1') == '0'
                        or 'out of vector registers' not in str(pe)):
                    raise
                os.environ['TNCA_X8_PIPELINE'] = '0'
                try:
                    prov.record('x8_pipeline_fallback', 'out of vector registers')
                    result = _once()
                finally:
                    os.environ.pop('TNCA_X8_PIPELINE', None)
        except (UnsupportedError, CompileError) as e:
            if large_tiles:
                if first and first not in str(e):
                    e.args = (f'{e.args[0] if e.args else e} (the default lowering: {first})',) \
                        + tuple(e.args[1:])
                raise
            first = str(e).splitlines()[0][:300]
            continue
        code_bytes = result[5]['code_bytes']
        if large_tiles or code_bytes <= _CODE_STORE_BYTES:
            return result
        first = f'{code_bytes} code bytes exceed the {_CODE_STORE_BYTES}-byte code store'
    raise AssertionError('unreachable')


def _loop_opt_wanted():
    value = int(os.environ.get('TNCA_LOOP_OPT', '1'))
    if value not in (0, 1):
        raise ValueError('TNCA_LOOP_OPT must be 0 or 1')
    return bool(value)


def _ieee_div(options):
    value = (options or {}).get('ieee_div')
    if value is None:
        value = int(os.environ.get('TNCA_IEEE_DIV', '0'))
    if value not in (0, 1):
        raise ValueError('ieee_div must be 0 or 1')
    return value


# The device's code store (tnca.inductor.CODE_STORE_BYTES, without importing
# torch here): a kernel larger than this cannot be loaded.
_CODE_STORE_BYTES = 0x20000


def _lower_imported(module, kernel_name, params, target, prov, options, stages, opt_level, *,
                    index_opt, sparse, window_reuse, packed_unpack, large_tiles, tiled=0,
                    tiled_groups_cap=0, loop_opt=False):
    kernel, _builder, imp = adapter.import_ttir(
        module, kernel_name, _placeholders(params),
        param_names=[n for n, _t in params], target=target, prov=prov,
        dynamic_args=True, index_opt=bool(index_opt), sparse_maps=bool(sparse),
        window_reuse=bool(window_reuse), packed_window_unpack=bool(packed_unpack),
        large_tiles=large_tiles, ieee_div=bool(_ieee_div(options)), tiled_pointwise=tiled,
        tiled_groups_cap=tiled_groups_cap, k_merge=bool((options or {}).get('gemm_kmerge', 1)))
    if getattr(imp, 'tiled_pointwise_plan', None) is not None:
        prov.record('tiled_pointwise', imp.tiled_pointwise_plan)
    if imp.large_tiles or imp.ieee_div:
        prov.record('division', 'ieee')
    if getattr(imp, '_packed_unpack_rows', 0):
        prov.record('packed_window_unpack_rows', imp._packed_unpack_rows)
    if getattr(imp, '_mma_retiles', None):
        prov.record('mma_retiles', sorted(imp._mma_retiles))
    if getattr(imp, '_kmerge_loads', 0):
        prov.record('gemm_kmerge_transfers', imp._kmerge_loads)
    reduction_tiles = sorted(getattr(imp, '_reduction_tiles', ()))
    if reduction_tiles and int(os.environ.get('TNCA_REDUCTION_ROWS', '1')) > 1:
        prov.record('reduction_tiles', reduction_tiles)
    block_widths = sorted(getattr(imp, '_register_block_widths', ()))
    if block_widths:
        from tnca_cc.vector_spill import spill as spill_vectors
        spill_plan = spill_vectors(imp)
        prov.record('vector_spill', spill_plan)
        prov.record('register_blocks', {'vlen': target.vlen, 'widths': block_widths,
                                       'reductions': sorted(getattr(imp, '_register_reductions', ())),
                                       'gemm_tiles': sorted(getattr(imp, '_logical_gemm_tiles', ())),
                                       'mma_fragment_reuses': getattr(imp, '_mma_fragment_reuses', 0),
                                       'predicate_rematerializations': len(getattr(imp, '_register_predicates', {})),
                                       'external_spill_bytes': spill_plan.get('scratch_bytes', 0)})
    if sparse:
        prov.record('sparse_tensormaps', True)
    if index_opt:
        prov.record('index_opt', True)
    stages.record('tnir', str(kernel))

    # Scratch the KERNEL asks for, which is not the same thing as spill
    # slots the emitter did not need. A kernel that builds a TensorMap
    # has to write it to memory before `td.load` can snapshot it (ISA
    # sec 9D.1), and a tile that changes shape passes through memory
    # because nothing packs or unpacks one. The buffer arrives in the
    # slot after the declared arguments, so a launch that does not
    # supply it hands the kernel a pointer to whatever was there.
    scratch_bytes = int(getattr(imp, 'scratch_used', 0))
    if scratch_bytes:
        prov.record('scratch_bytes', scratch_bytes)
        prov.record('scratch_argument_slot', len(params))

    # The TNCA IR passes run on this path too. Upstream canonicalisation
    # already worked on the TTIR above, but it does not strength-reduce a
    # multiply -- measured, on exactly this module -- and the importer
    # introduces scalar values of its own that never existed upstream.
    # Phase 3.5 section 4.3: O2 adds the layout work. `no_ll` is the
    # ablation -- the same pipeline with the layout algebra switched off
    # and a legal plan used instead, which for a view means materialising
    # it. No computation is removed either way.
    # A layout view has to be lowered at EVERY level, because a program
    # that contains one cannot be compiled otherwise. What changes with
    # the level is whether anything reasons about it: below O2, and at
    # O2 with the ablation on, each view is materialised from the bases
    # it declares. At O2 the chain is composed with upstream
    # LinearLayout first, and a composition that comes out the identity
    # costs nothing.
    from tnca_cc.layout import apply_plans
    _use_ll = opt_level >= 2 and not (options or {}).get('no_ll')
    lay = apply_plans(kernel, use_upstream=_use_ll)
    if lay['renamed'] or lay['materialised'] or lay['refused']:
        prov.record('opt_views_renamed', lay['renamed'])
        prov.record('opt_views_materialised', lay['materialised'])
        prov.record('opt_layout_upstream', _use_ll)
    if opt_level >= 1:
        from tnca_cc.optimization import (pure_scalar_cse, strength_reduce,
                                           drop_dead_pure,
                                           fold_broadcast_compare,
                                           drop_dead_load_other,
                                           narrow_lane0_store)
        fb = fold_broadcast_compare(kernel)
        dlo = drop_dead_load_other(kernel)
        n0 = narrow_lane0_store(kernel)
        prov.record('opt_lane0_stores', n0['sites'])
        prov.record('opt_immediate_compares', fb['sites'])
        prov.record('opt_unobserved_load_other', dlo['sites'])
        sr = strength_reduce(kernel)
        cse = pure_scalar_cse(kernel)
        # Labels, branches and register assignments in one flat list hide no use (a role with
        # a nested region still stays out): a definition nothing names is dead whatever the
        # control flow around it -- the unused halves of a 64-bit value beside a trap check,
        # the unread operand of a guarded load.
        dead = drop_dead_pure(kernel, flat_control=True)
        if loop_opt:
            # R42: the loops of a looped kernel (every Inductor reduction),
            # which the passes above leave alone (tnca_cc/loop_opt.py).
            from tnca_cc.loop_opt import optimize as optimize_loops
            lo = optimize_loops(kernel, target.vlen)
            if any(lo.values()):
                prov.record('opt_loops', lo)
                kernel.coalesce_assigns = True     # codegen: compute into the assigned register
        if dict(target.capabilities).get('matrix_dp'):
            # R41 run-2 issue-stream work, gated by the capability until the audit decides
            # whether it becomes the default: dominator-scoped value numbering.
            from tnca_cc.optimization import dominating_value_numbering
            import os as _os
            vn = dominating_value_numbering(kernel, scalar_window=int(_os.environ.get('TNCA_VN_SWIN', 64)),
                                            vector_window=int(_os.environ.get('TNCA_VN_VWIN', 8)),
                                            expensive_window=int(_os.environ.get('TNCA_VN_XWIN', 64)))
            prov.record('opt_value_numbering_merged', vn['merged'])
        prov.record('opt_strength_reduced', sr['sites'])
        prov.record('opt_pure_scalar_merged', cse['merged'])
        prov.record('opt_dead_pure_removed', dead['removed'])
        if sr['sites'] or cse['merged'] or dead['removed'] or (loop_opt and any(lo.values())):
            stages.record('tnir_opt', str(kernel))

    # R39-05: carrying values across the program loop raises scalar
    # pressure, and the allocator has no spill -- so a kernel that does not
    # fit is tried again computing nothing once, then without the loop.
    import copy as _copy
    plain = (_copy.deepcopy(kernel)
             if _rctx_spmd_wanted(options) or _rctx_roles_wanted(options) or (options or {}).get('single_role_pipeline') else None)
    # R39-12: a GEMM loop as a producer and a consumer on a Role Context pair
    # (Mode A), with the pairs running a grid row (Mode B) -- or, where that
    # does not apply or does not fit, Mode B alone.
    roles_per_program = 1
    programs_per_launch = _rctx_roles(kernel, target, prov, options, stages,
                                      scratch_bytes, 8 * len(params))
    if programs_per_launch:
        roles_per_program = 2
        try:
            asm_text, cg = _emit(kernel, target, prov, opt_level, options, stages)
        except CompileError as e:
            if e.detail.get('kind') != 'ResourceError':
                raise
            prov.record('rctx_roles_fallback', str(e)[:160])
            kernel = _copy.deepcopy(plain)
            roles_per_program = 1
            for key in ('rctx_roles', 'rctx_roles_pairs', 'rctx_roles_ring'):
                prov.entries.pop(key, None)
            stages.stages.pop('tnir_roles', None)
            programs_per_launch = None
    single_role_applied = False
    pipeline_key = 'single_role_pipeline'
    emit_options = options
    if not programs_per_launch and (options or {}).get('single_role_pipeline'):
        from tnca_cc.single_role_pipeline import pipeline_loop, NotPipelined
        trial = _copy.deepcopy(kernel)
        try:
            info = pipeline_loop(trial)
            # The odd-trip drain uses explicit forward branches; fixed windows
            # keep slots distinct without relying on straight-line coloring.
            emit_options = dict(options or {}, window_reuse=0)
            _emit(_copy.deepcopy(trial), target, adapter.Provenance(), opt_level,
                  emit_options, _dump.Dump(kernel_name + '_single_role_preflight'))
        except NotPipelined as error:
            prov.record('single_role_pipeline_refused', str(error))
            emit_options = options
        except CompileError as error:
            if error.detail.get('kind') != 'ResourceError':
                raise
            prov.record('single_role_pipeline_refused', str(error)[:200])
            emit_options = options
        else:
            kernel = trial
            single_role_applied = True
            prov.record('single_role_pipeline', info)
            stages.record('tnir_single_role_pipeline', str(kernel))
    if (not programs_per_launch and not single_role_applied
            and not (options or {}).get('single_role_pipeline')
            and (options or {}).get('gemm_pipeline', 1)):
        # R42: the transfer/MMA loop as a two-stage software pipeline
        # (tnca_cc.gemm_pipeline), the default. Applied to a copy and emitted
        # once on the fixed window layout before it replaces the kernel: a
        # loop it refuses, or one whose doubled windows do not fit, keeps the
        # serial form.
        from tnca_cc.gemm_pipeline import pipeline_loop as _gemm_pipeline, NotPipelined as _NotPiped
        if plain is None:
            plain = _copy.deepcopy(kernel)
        trial = _copy.deepcopy(kernel)
        try:
            info = _gemm_pipeline(trial)
            emit_options = dict(options or {}, window_reuse=0)
            _emit(_copy.deepcopy(trial), target, adapter.Provenance(), opt_level,
                  emit_options, _dump.Dump(kernel_name + '_gemm_pipeline_preflight'))
        except _NotPiped as error:
            prov.record('gemm_pipeline_refused', str(error))
            emit_options = options
        except CompileError as error:
            if error.detail.get('kind') != 'ResourceError':
                raise
            prov.record('gemm_pipeline_refused', str(error)[:200])
            emit_options = options
        else:
            kernel = trial
            single_role_applied = True
            pipeline_key = 'gemm_pipeline'
            prov.record('gemm_pipeline', info)
            stages.record('tnir_gemm_pipeline', str(kernel))
    if not programs_per_launch:
        programs_per_launch = _rctx_spmd(kernel, target, prov, options, stages,
                                         scratch_bytes, 8 * len(params))
    for retry in ('novec', 'none', 'off', 'fail'):
        if roles_per_program == 2:
            break
        try:
            asm_text, cg = _emit(kernel, target, prov, opt_level, emit_options, stages)
            break
        except CompileError as e:
            if single_role_applied and e.detail.get('kind') == 'ResourceError':
                prov.record(pipeline_key + '_fallback', str(e)[:200])
                prov.entries.pop(pipeline_key, None)
                stages.stages.pop('tnir_' + pipeline_key, None)
                kernel = _copy.deepcopy(plain)
                single_role_applied = False
                emit_options = options
                programs_per_launch = _rctx_spmd(kernel, target, prov, options, stages,
                                                 scratch_bytes, 8 * len(params))
                continue
            if retry == 'fail' or programs_per_launch == 1 or e.detail.get('kind') != 'ResourceError':
                raise
            prov.record('rctx_spmd_fallback', f'{retry}: {str(e)[:160]}')
            kernel = _copy.deepcopy(plain)
            for key in ('rctx_spmd', 'rctx_slice', 'rctx_spmd_hoisted'):
                prov.entries.pop(key, None)
            stages.stages.pop('tnir_spmd', None)
            if retry == 'novec':
                # R42 fp8: the first attempt hoists pure vector values out of the program loop too; when that does not
                # fit the registers, once more with only the scalar hoisting this had before.
                programs_per_launch = _rctx_spmd(kernel, target, prov, options, stages,
                                                 scratch_bytes, 8 * len(params), vectors=False)
            else:
                programs_per_launch = (_rctx_spmd(kernel, target, prov, options, stages,
                                                  scratch_bytes, 8 * len(params), hoist=False)
                                       if retry == 'none' else 1)
    stages.record('asm', asm_text)

    code, symbols = adapter.assemble(asm_text, prov=prov)
    stages.record('hex', _dump.hex_image(code))

    report = dict(stages=['ttir', 'tnca-ir', 'assembly', 'machine'],
                  assembly_lines=len(asm_text.splitlines()),
                  code_bytes=len(code),
                  scratch_bytes=scratch_bytes,
                  programs_per_launch=programs_per_launch,
                  roles_per_program=roles_per_program)
    if (options or {}).get("physical_chunks", 0):
        report["physical_chunks"]=True
    return kernel_name, params, asm_text, code, symbols, report, stages


def _rctx_roles_wanted(options):
    want = (options or {}).get('rctx_roles')
    if want is None:
        want = int(os.environ.get('TNCA_RCTX_ROLES', '0'))
    return bool(want)


def _rctx_roles(kernel, target, prov, options, stages, scratch_bytes, scratch_slot):
    """R39-12 Mode A: how many programs one launch runs, each as a producer
    and a consumer on a Role Context pair -- or None, the kernel untouched.

    tnca_cc.partition.specialize_loop does the specialising; here the pairs
    get their programs first (rctx_spmd with `pair`: pair k runs programs k,
    k + P, ...), so the ring's epoch counters, set before that loop, carry
    from one program to the next as the barriers' epochs do."""
    if not _rctx_roles_wanted(options):
        return None
    caps = target.capabilities if isinstance(target.capabilities, dict) \
        else dict(target.capabilities)
    if not caps.get('rctx_pair'):
        prov.record('rctx_roles_refused', 'the target cannot pair Role Contexts')
        return None
    import copy
    from tnca_cc import partition, rctx_spmd
    try:
        partition.find_ring_loop(kernel.roles[0].region.ops)
    except partition.NotSpecialised as e:
        prov.record('rctx_roles_refused', str(e))
        return None
    maximum_pairs = max(1, int(getattr(target, 'num_rctx', 1) or 1) // 2)
    requested_pairs = (options or {}).get('rctx_role_pairs', 0)
    if requested_pairs > maximum_pairs:
        raise ValueError('requested paired programs exceed target role contexts')
    pairs = requested_pairs or maximum_pairs
    while True:
        trial = copy.deepcopy(kernel)
        sizes = rctx_spmd.slices(target, pairs) if pairs > 1 else None
        why = rctx_spmd.ineligible(trial, scratch_bytes, sizes) if pairs > 1 else None
        info = None
        if why is None:
            try:
                rctx_spmd.apply(trial, pairs, scratch_slot, scratch_bytes, pair=True,
                                physical_chunk=bool((options or {}).get("physical_chunks", 0)))
                force = int((options or {}).get('rctx_roles')
                            or os.environ.get('TNCA_RCTX_ROLES', '0') or 0) >= 2
                ring_stages = (options or {}).get('rctx_stages', 2)
                info = partition.specialize_loop(trial, target, stages=ring_stages, force=force)
            except (partition.NotSpecialised, ValueError) as e:
                why = str(e)
        if info is not None and sizes is not None:
            used = {'accumulators': len(trial.accumulators), 'barriers': len(trial.barriers),
                    'descriptors': len(trial.descriptors), 'windows': len(trial.windows)}
            over = [k for k, n in used.items() if n > sizes[k]]
            if over:
                why = f'the ring needs more {over[0]} than a slice of {pairs} has'
        if why is None:
            break
        if pairs == 1:
            prov.record('rctx_roles_refused', why)
            return None
        pairs //= 2
    kernel.__dict__.update(trial.__dict__)
    prov.record('rctx_roles', 2)
    prov.record('rctx_roles_pairs', pairs)
    prov.record('rctx_roles_ring', info)
    stages.record('tnir_roles', str(kernel))
    return pairs


def _rctx_spmd_wanted(options):
    want = (options or {}).get('rctx_spmd')
    if want is None:
        want = int(os.environ.get('TNCA_RCTX_SPMD', '0'))
    return bool(want)


def _rctx_spmd(kernel, target, prov, options, stages, scratch_bytes, scratch_slot,
               hoist=True, vectors=None):
    """R39-05: how many programs one launch runs -- one per Role Context when
    `rctx_spmd` asks for it and the kernel allows it, else one."""
    if not _rctx_spmd_wanted(options):
        return 1
    from tnca_cc import rctx_spmd
    # As many contexts as the target has, halved while the kernel's
    # accumulators, barriers, descriptors or windows do not fit a slice --
    # the hardware slices by the count the launch asks for (RSLICE) -- and at
    # most TNCA_RCTX_SPMD_SHARED (default 2) for a kernel that holds any of
    # them: measured on ArchBench (v4, tiny), two such programs at a time beat
    # four -- GEMMs share one matrix unit and one transfer engine, and the
    # attention reductions that read through TensorMaps each build their own
    # maps and share the memory path -- while kernels holding nothing gain
    # from all four (R39-05).
    contexts = int(getattr(target, 'num_rctx', 1) or 1)
    shared_cap = int(os.environ.get('TNCA_RCTX_SPMD_SHARED', '2'))
    holds = bool(kernel.accumulators or kernel.descriptors or kernel.windows
                 or kernel.barriers or scratch_bytes)
    why = 'the target has one role context'
    while contexts > 1:
        sizes = rctx_spmd.slices(target, contexts)
        why = rctx_spmd.ineligible(kernel, scratch_bytes, sizes)
        if why is None and holds and contexts > shared_cap:
            why = f'a kernel holding per-core resources runs on at most {shared_cap} contexts'
        if why is None:
            break
        contexts //= 2
    if why is not None:
        prov.record('rctx_spmd_refused', why)
        return 1
    try:
        hoisted = rctx_spmd.apply(kernel, contexts, scratch_slot, scratch_bytes, hoist=hoist,
                                    physical_chunk=bool((options or {}).get("physical_chunks", 0)),
                                    hoist_vectors=vectors)
    except ValueError as e:            # nothing was changed
        prov.record('rctx_spmd_refused', str(e))
        return 1
    prov.record('rctx_spmd', contexts)
    if sizes is not None and (scratch_bytes or kernel.accumulators or kernel.barriers
                              or kernel.descriptors or kernel.windows):
        prov.record('rctx_slice', True)
    prov.record('rctx_spmd_hoisted', hoisted)
    stages.record('tnir_spmd', str(kernel))
    return contexts


def _emit(kernel, target, prov, opt_level, options, stages):
    """`_emit_once`, and once more with window lifetime reuse when the fixed
    layout cannot hold the kernel's windows or accumulators.

    The fixed layout gives every window its own vector registers for the
    whole kernel. A kernel whose windows fit that way is compiled exactly
    as before; one whose windows do not -- a dot over a K-deep or N-wide
    tile issues a fragment per K step and column -- is colored by awaited
    lifetime (tnca_cc.window_lifetime), which is what the capacity allows,
    instead of being refused. The provenance records the retry.
    """
    options = options or {}
    from tnca_cc import rctx_spmd as _rs
    # R41 G4: only for targets whose images have the line-wide transfer
    # engine (target.snapshot_fence); every other target compiles as before.
    published = _rs.publish_scratch_maps(kernel) if getattr(target, 'snapshot_fence', False) else 0
    if published:
        prov.record('published_maps', published)
    reuse = options.get('window_reuse')
    if reuse is None:
        reuse = int(os.environ.get('TNCA_WINDOW_REUSE', '0'))
    if reuse:
        return _emit_once(kernel, target, prov, opt_level, options, stages)
    import copy
    original = copy.deepcopy(kernel)
    try:
        return _emit_once(kernel, target, prov, opt_level, options, stages)
    except CompileError as e:
        text = str(e)
        if e.detail.get('kind') != 'ResourceError' or not (
                'windows need more than' in text or 'accumulators' in text):
            raise
        prov.record('window_reuse_fallback', text[:200])
    return _emit_once(original, target, prov, opt_level, dict(options, window_reuse=1), stages)


def _emit_once(kernel, target, prov, opt_level, options, stages):
    """adapter.emit, after the R39-01 scheduler when `schedule` asks for it.

    The allocator has no spill, so a schedule that needs more registers than
    the role has is compiled in program order instead, and the provenance
    records that it was. Any other failure of a scheduled kernel is the
    scheduler's and is reported, not hidden behind program order.
    """
    options = options or {}
    if os.environ.get('TNCA_FOLD_ADDR', '1') != '0':
        # R42 fp8sw: a constant added to an address is the access's displacement (tnca_cc.optimization).
        from tnca_cc.optimization import fold_address_offsets
        fo = fold_address_offsets(kernel)
        if fo['folded']:
            prov.record('opt_address_offsets', [fo['folded'], fo['removed']])
    check = bool(options.get('check_protocol', False))
    bank_alloc = options.get('bank_alloc')
    if bank_alloc is None:
        bank_alloc = int(os.environ.get('TNCA_BANK_ALLOC', '0'))
    if bank_alloc not in (0, 1):
        raise ValueError('bank_alloc must be 0 or 1')
    window_reuse = options.get('window_reuse')
    if window_reuse is None:
        window_reuse = int(os.environ.get('TNCA_WINDOW_REUSE', '0'))
    if window_reuse not in (0, 1):
        raise ValueError('window_reuse must be 0 or 1')
    # Unset, the environment decides (TNCA_SCHEDULE, default off), so a
    # whole suite -- `make r37`, the torch tests -- can run scheduled.
    schedule = options.get('schedule')
    if schedule is None:
        schedule = int(os.environ.get('TNCA_SCHEDULE', '0'))
    if not schedule:
        return adapter.emit(kernel, target, prov=prov, opt_level=opt_level,
                            check_protocol=check, bank_alloc=bank_alloc, window_reuse=window_reuse)
    import copy
    from tnca_cc.schedule import schedule_kernel
    original = copy.deepcopy(kernel)
    # First with the default slack over program order's register peaks and
    # the default window, then with no slack and a narrow window, then
    # program order: the allocator has no spill.
    # R42 fp8: a rung between the two: a kernel the default slack does not fit used to fall straight to none at all and
    # a 16-operation window (the FP8 matmul's estimate: 13.9k cycles at the default, 18.7k at none), and one that fits
    # with half the slack and a middle window now keeps most of the default's schedule.
    # R42 fp8: the first rung (`adaptive`) gives each block the vector slack its register budget allows (up to 8 over
    # program order's peak), the second is the previous default (4, window 48).
    attempts = [('adaptive', None), (None, None), ({'vector': 2, 'scalar': 2, 'pred': 0}, 32), ({'vector': 0, 'scalar': 0, 'pred': 0}, 16)]
    if os.environ.get('TNCA_SCHED_ADAPT', '1') == '0':
        attempts = attempts[1:]
    for i, (slack, window) in enumerate(attempts):
        trial = kernel if i == 0 else copy.deepcopy(original)
        adaptive = slack == 'adaptive'
        rep = schedule_kernel(trial, target, slack=None if adaptive else slack, window=window, adaptive=adaptive)
        if i == 0:
            prov.record('schedule_model', rep['model'])
            prov.record('schedule_dropped_argument_loads', rep['dropped_argument_loads'])
        prov.record('schedule_moved', rep['moved'])
        prov.record('schedule_estimate', [rep['estimate_before'], rep['estimate_after']])
        prov.record('schedule_slack', 'adaptive' if adaptive else 'default' if slack is None else ('none' if not slack['vector'] else 'half'))
        stages.record('tnir_sched', str(trial))
        try:
            return adapter.emit(trial, target, prov=prov, opt_level=opt_level,
                                check_protocol=check, bank_alloc=bank_alloc, window_reuse=window_reuse)
        except CompileError as e:
            if e.detail.get('kind') != 'ResourceError':
                raise
            last = e
            prov.record(f'schedule_attempt_{i}_failed', str(e)[:600].replace('\n', ' '))
    prov.record('schedule_fallback', f'program order: {str(last)[:200]}')
    return adapter.emit(original, target, prov=prov, opt_level=opt_level,
                        check_protocol=check, bank_alloc=bank_alloc, window_reuse=window_reuse)


def _compile_tnca_ir(build, kernel_name, signature, constexprs, target, prov,
                     options):
    """The second input: a TNCA IR program, labelled as one."""
    kernel_name = kernel_name or getattr(build, '__name__', 'kernel')
    params = _signature_types(signature or {}, list((signature or {}).keys()))
    try:
        source_text = _inspect.getsource(build)
    except Exception:
        source_text = kernel_name
    prov.record('source_sha256', _sha(source_text))
    prov.record('source_kind', 'tnca-ir')

    opt_level = int((options or {}).get('opt_level', 0) or 0)
    kernel, builder = adapter.new_kernel(kernel_name)
    try:
        build(builder, target)
    except TncaError:
        raise
    except Exception as e:
        raise CompileError(f"the TNCA IR program raised {type(e).__name__}: "
                           f"{e}", where=kernel_name)
    # No .ttir for this source kind: a TNCA IR program never had one, and
    # an empty file would suggest it did.
    stages = _dump.Dump(kernel_name)
    stages.record('tnir', str(kernel))

    # Phase 3.5 section 4.1: "TNCA IR 输入也必须能到达 LL 与适用的纯值优化".
    # A TNCA IR source never had a TTIR, so the canonicalisation the
    # Triton path gets never reaches it. Above O0 its pure scalar values
    # go across the bridge and upstream says which of them coincide.
    # Phase 3.5 section 4.3: O2 adds the layout work. `no_ll` is the
    # ablation -- the same pipeline with the layout algebra switched off
    # and a legal plan used instead, which for a view means materialising
    # it. No computation is removed either way.
    # A layout view has to be lowered at EVERY level, because a program
    # that contains one cannot be compiled otherwise. What changes with
    # the level is whether anything reasons about it: below O2, and at
    # O2 with the ablation on, each view is materialised from the bases
    # it declares. At O2 the chain is composed with upstream
    # LinearLayout first, and a composition that comes out the identity
    # costs nothing.
    from tnca_cc.layout import apply_plans
    _use_ll = opt_level >= 2 and not (options or {}).get('no_ll')
    lay = apply_plans(kernel, use_upstream=_use_ll)
    if lay['renamed'] or lay['materialised'] or lay['refused']:
        prov.record('opt_views_renamed', lay['renamed'])
        prov.record('opt_views_materialised', lay['materialised'])
        prov.record('opt_layout_upstream', _use_ll)
    if opt_level >= 1:
        from tnca_cc.optimization import (pure_scalar_cse, strength_reduce,
                                           drop_dead_pure,
                                           fold_broadcast_compare,
                                           drop_dead_load_other,
                                           narrow_lane0_store)
        fb = fold_broadcast_compare(kernel)
        dlo = drop_dead_load_other(kernel)
        n0 = narrow_lane0_store(kernel)
        prov.record('opt_lane0_stores', n0['sites'])
        prov.record('opt_immediate_compares', fb['sites'])
        prov.record('opt_unobserved_load_other', dlo['sites'])
        sr = strength_reduce(kernel)
        info = pure_scalar_cse(kernel)
        dead = drop_dead_pure(kernel)
        if dict(target.capabilities).get('matrix_dp'):
            # R41 run-2 issue-stream work, gated by the capability until the audit decides
            # whether it becomes the default: dominator-scoped value numbering.
            from tnca_cc.optimization import dominating_value_numbering
            import os as _os
            vn = dominating_value_numbering(kernel, scalar_window=int(_os.environ.get('TNCA_VN_SWIN', 64)),
                                            vector_window=int(_os.environ.get('TNCA_VN_VWIN', 8)),
                                            expensive_window=int(_os.environ.get('TNCA_VN_XWIN', 64)))
            prov.record('opt_value_numbering_merged', vn['merged'])
        prov.record('opt_strength_reduced', sr['sites'])
        prov.record('opt_pure_scalar_merged', info['merged'])
        prov.record('opt_dead_pure_removed', dead['removed'])
        for r in info['roles']:
            if r.get('applied'):
                prov.record('opt_pipeline', ','.join(r['pipeline']))
                prov.record('opt_bridge_protocol', r['protocol'])
        if info['merged'] or sr['sites'] or dead['removed']:
            stages.record('tnir_opt', str(kernel))

    asm_text, cg = _emit(kernel, target, prov, opt_level, options, stages)
    stages.record('asm', asm_text)

    code, symbols = adapter.assemble(asm_text, prov=prov)
    stages.record('hex', _dump.hex_image(code))

    report = dict(stages=['tnca-ir', 'assembly', 'machine'],
                  assembly_lines=len(asm_text.splitlines()),
                  code_bytes=len(code))
    return kernel_name, params, asm_text, code, symbols, report, stages


def _compile_pto_ir(pto_source, kernel_name, signature, constexprs, target, prov, options):
    """Third input: a Structured PTOKernel (or builder returning one), routed through `tnca_pto.passes`."""
    from tnca_pto.passes import run_pto_passes
    from tnca_pto.pto_to_tnca import lower_pto_to_tnca

    pto_k = pto_source() if callable(pto_source) and not hasattr(pto_source, 'dump_pto') else pto_source
    kernel_name = kernel_name or getattr(pto_k, 'name', 'pto_kernel')
    pto_before = pto_k.dump_pto()
    pto_after_k, pass_rep = run_pto_passes(pto_k)
    build_fn, auto_sig = lower_pto_to_tnca(pto_after_k, run_passes=False)
    sig = signature or auto_sig
    res = _compile_tnca_ir(build_fn, kernel_name, sig, constexprs, target, prov, options)
    kname, params, asm_text, code, symbols, report, stages = res
    prov.record('source_sha256', _sha(pto_before))
    prov.record('source_kind', 'tnca-ir')
    prov.record('pto_source_kind', 'pto-ir')
    prov.record('pto_passes', pass_rep)
    stages.record('pto', pto_after_k.dump_pto())
    report['stages'] = ['pto-ir', 'tnca-ir', 'assembly', 'machine']
    return kname, params, asm_text, code, symbols, report, stages


def _try_pto_from_ttir(module, kernel_name, params, target, prov, options, stages, opt_level, *, force=False):
    """Attempt `TTIR -> PTO-IR -> tnca_pto.passes -> pto_to_tnca -> TNCA-IR -> .tnca`."""
    saved_prov = dict(prov.entries)
    saved_stages = dict(stages.stages)
    try:
        from tnca_pto.ttir_to_pto import lower_ttir_to_pto
        from tnca_pto.passes import run_pto_passes, should_route_ttir
        from tnca_pto.pto_to_tnca import lower_pto_to_tnca

        pnames = [n for n, _t in params]
        mod_text = str(module)
        pto_raw = lower_ttir_to_pto(module, kernel_name, pnames)
        pto_opt, pass_rep = run_pto_passes(pto_raw)
        if not force and not should_route_ttir(mod_text, kernel_name, pto_opt, pass_rep):
            return None
        build_fn, _ = lower_pto_to_tnca(pto_opt, run_passes=False)
        kernel, builder = adapter.new_kernel(kernel_name)
        build_fn(builder, target)
        stages.record('pto', pto_opt.dump_pto())
        stages.record('tnir', str(kernel))
        prov.record('pto_pipeline', 'forced' if force else 'auto-pass-matched')
        prov.record('pto_passes', pass_rep)

        from tnca_cc.layout import apply_plans
        _use_ll = opt_level >= 2 and not (options or {}).get('no_ll')
        apply_plans(kernel, use_upstream=_use_ll)
        if opt_level >= 1:
            from tnca_cc.optimization import (pure_scalar_cse, strength_reduce, drop_dead_pure,
                                               fold_broadcast_compare, drop_dead_load_other, narrow_lane0_store)
            fold_broadcast_compare(kernel)
            drop_dead_load_other(kernel)
            narrow_lane0_store(kernel)
            strength_reduce(kernel)
            pure_scalar_cse(kernel)
            drop_dead_pure(kernel)
            if dict(target.capabilities).get('matrix_dp'):
                from tnca_cc.optimization import dominating_value_numbering
                dominating_value_numbering(kernel)
        programs_per_launch = _rctx_spmd(kernel, target, prov, options, stages, 0, 8 * len(params))
        asm_text, _cg = _emit(kernel, target, prov, opt_level, options, stages)
        stages.record('asm', asm_text)
        code, symbols = adapter.assemble(asm_text, prov=prov)
        stages.record('hex', _dump.hex_image(code))
        if len(code) > _CODE_STORE_BYTES and not force:
            raise CompileError(f'{len(code)} code bytes exceed code store')
        report = dict(stages=['ttir', 'pto-ir', 'tnca-ir', 'assembly', 'machine'],
                      assembly_lines=len(asm_text.splitlines()),
                      code_bytes=len(code),
                      scratch_bytes=0,
                      programs_per_launch=programs_per_launch,
                      roles_per_program=1)
        if (options or {}).get("physical_chunks", 0):
            report["physical_chunks"] = True
        return kernel_name, params, asm_text, code, symbols, report, stages
    except Exception as exc:
        prov.entries.clear()
        prov.entries.update(saved_prov)
        stages.stages.clear()
        stages.stages.update(saved_stages)
        if force:
            raise CompileError(f"forced PTO pipeline failed on {kernel_name}: {exc}", where=kernel_name) from exc
        prov.record('pto_pipeline_fallback', str(exc).splitlines()[0][:200])
        return None


def _manifest(kernel_name, params, target, pinfo, constexprs, options, prov,
              source_kind, report, measured=None):
    measured = measured or {}
    caps = target.capabilities if isinstance(target.capabilities, dict) \
        else dict(target.capabilities)
    needed = sorted(c for c, v in caps.items() if v)
    programs = int((report or {}).get('programs_per_launch', 1))
    per_program = int((report or {}).get('roles_per_program', 1))
    roles = [f'role{i}' for i in range(programs * per_program)]
    return {
        'identity': {
            'format_version': FORMAT_VERSION,
            'abi_version': ABI_VERSION,
            'isa_version': target.isa_version,
            'kernel_name': kernel_name,
            'source_kind': source_kind,
            'compiler_hash': prov.entries.get('assembly_sha256', ''),
            'source_hash': prov.entries.get('source_sha256', ''),
            'toolchain_lock_hash': _lock_hash(),
            'constexprs': _constexpr_metadata(constexprs),
            # Semantic options only. A dump directory is a fact about one
            # debugging session, not about the kernel: recording it put a
            # local home directory inside a distributable artifact and
            # made two artifacts with the same cache key differ.
            'options': dict(sorted(semantic_options(options).items())),
        },
        'target': {
            'profile': pinfo['name'],
            'config_hash': pinfo['config_hash'],
            'implementation_fingerprint': pinfo['config_hash'],
            'capabilities': needed,
        },
        'code': {'segments': [], 'entry_points': {r: 0 for r in roles},
                 'constant_segments': []},
        'parameters': {
            'signature': abi.describe(params),
            'buffer_extents': {n: 'unknown' for n, t in params
                               if t == 'device_ptr64'},
            'alias_allowed': _alias_pairs(options, params),
        },
        'execution': {
            # R39-05: program x of a grid row runs on Role Context
            # x mod len(roles), all of them from the same entry point.
            # R39-12: or on the pair 2x, 2x + 1, a producer and a consumer.
            'role_mask': (1 << len(roles)) - 1,
            'program_to_role': {str(i): roles[i * per_program:(i + 1) * per_program]
                                for i in range(programs)},
            'grid_dims_supported': ([True, True, True] if (report or {}).get('physical_chunks')
                                    else [True, False, False]),
            'dynamic_constraints': ({'program_partition': 'physical-x-chunk-v1'}
                                    if (report or {}).get('physical_chunks') else {}),
        },
        'resources': {
            'rf_private_per_role': {
                r: measured.get('vector_regs_used', UNKNOWN) for r in roles},
            'shared_windows': [],
            'accumulators': measured.get('accumulators_used', UNKNOWN),
            'barriers': measured.get('barriers_used', UNKNOWN),
            'descriptors': measured.get('descriptors_used', UNKNOWN),
            'commands_outstanding': measured.get(
                'commands_outstanding_peak', UNKNOWN),
            'scratch_bytes': measured.get('scratch_bytes', UNKNOWN),
        },
        'semantics': {
            'completion_scope': 'device',
            'error_contract': 'outputs invalid on failure; no rollback',
            'cross_program_dependency': False,
            'ownership_check_version': prov.entries.get(
                'ownership_check', 'unconditional'),
            'ownership_check_result': 'clean',
        },
        'optional_metadata': {
            'provenance': prov.as_dict(),
            'report': report,
        },
    }


def inspect_artifact(path):
    """Everything an artifact says about itself, without a simulator.

    Header only: no payload, no device, no compiler. `tnca-aot inspect` is
    this function, and a caller with a runtime-only install can use it.
    """
    man, payload_at = artifact.read_header(path)
    table = artifact.segment_table(man)
    return dict(
        path=os.path.abspath(path),
        bytes=os.path.getsize(path),
        manifest=man,
        segments=[{k: s[k] for k in ('name', 'offset', 'length', 'sha256')}
                  for s in table],
        payload_offset=payload_at,
    )
