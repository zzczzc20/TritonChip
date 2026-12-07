"""Row-major B operand for transposed-weight GEMMs (R42 nt): a layout decision in the mm/addmm lowering.

`F.linear(x, W)` is `x @ W.t()`: Inductor hands the GEMM template a B operand whose K index is the contiguous one
(stride_bk = 1, stride_bn = K). The template then reads every K step of B as a 16-row box of K-contiguous source
rows and asks the transfer engine to write it transposed (ISA sec 9E `mod[5]`, `t.ld.async.h.t`). Two properties of
the hardware make that form the slow one (doc/r42_plan.md, evidence/r42/nt/):

  * the transposed write is the one transfer that never takes the line path (`tnca_tensor.v`:
    `le_elig`/`le_half` both require `!t_xpose`); it runs the word walk, one command at a time, with a drain per
    column block, while every plain 16x16 tile of the same GEMM moves as line requests since the half-line rows
    (TENSOR_LINE_HALF, in the link-2 image);
  * a K-contiguous weight tile is 32 rows `K * elem` bytes apart. When that stride is a multiple of the NUCA
    slice's set span (SETS x 64 B = 2 KiB on the board image) every row of every tile, of every program, selects
    the SAME set (the set index is `(addr >> 6) & (SETS - 1)`), and each K step uses half of a 64-byte line and
    the other half in the next one. The lines of the six concurrent programs thrash one set of 3 x 8 ways.

On the board (round-4 records, 3 cores, same grid and tile order, kernels identical but for the `.t`):
`mm` (B row-major) 54.8 MAC/cycle at M = N = K = 2048, `addmm_t` 23.4 at M = 512, K = 2048, N = 8192, and 45.2
at K = 320 (stride 640 B, no aliasing) where it equals `mm`.

This pass gives such a GEMM the row-major B it would have had if the weight had been stored `[K, N]`: one streaming
transpose of the weight (a clone kernel, `op.transpose` on the board moves 11 bytes per cycle) in front of the
unchanged `mm`/`addmm` template. Every element keeps its value and its place in the K order, so the result is
bit-identical to the transposed-load kernel's. It is a cost decision, not a rewrite of what the program computes:
the copy costs about `2 * elem` bytes per weight element at that rate, the template saves per MAC the difference
of the two rates, so it pays when the weight is reused by enough rows of A (`M`) and the row stride aliases.
The gate below is that estimate with the target's cache geometry; nothing in it names an operator or a shape.

TNCA_GEMM_PREPACK=0 keeps Inductor's own choice (the ablation); the default is on (tnca/inductor.py, for the
device types this backend generates code for).
"""
import math
import os

_MARK = '_tnca_prepack'

# NUCA slice geometry of the board image (R41 run-3 and link-2: SETS 32, 64-byte lines, WAYS 8, three slices
# selected by a byte-XOR hash of the line address, rtl/noc/tnca_core_ni.v).
LINE_BYTES = 64
SETS = 32
# A stride is "aliasing" when the rows of one tile cover at most this many sets (stride a multiple of
# SETS / ALIAS_MAX_SETS lines).
ALIAS_MAX_SETS = 2
# The transposed copy costs c cycles per weight element (the 16x16 register-transpose kernel: 0.64 in the SystemC/TLM
# model of the link-2 image, about 0.4 from the board's op.transpose rate of 11 bytes per cycle); the template at an
# aliasing stride loses d cycles per MAC against the row-major form (3 cores: 1/23.4 - 1/54.8 = 0.0245 on the board's
# round-4 records, 1/64.2 - 1/94.3 = 0.0050 in that model at M = 512). The copy pays when M * d > c, that is for M of
# 26 (board) to 128 (model) rows of A; MIN_M takes twice the model's break-even, and MIN_WEIGHT keeps the launch of
# the copy kernel out of small weights.
MIN_M = 256
MIN_WEIGHT = 1 << 20          # weight elements (N * K)


def distinct_sets(stride_bytes):
    """How many cache sets the rows of a tile `stride_bytes` apart fall on (at most SETS)."""
    if stride_bytes % LINE_BYTES:
        return SETS                    # rows start inside different lines: no systematic aliasing
    lines = stride_bytes // LINE_BYTES
    return SETS // math.gcd(SETS, lines)


def worth_prepacking(m, n, k, elem_bytes, k_contiguous):
    """The decision for one GEMM: B stored [N, K] (K contiguous), A [M, K]."""
    return (k_contiguous and m >= MIN_M and n * k >= MIN_WEIGHT
            and distinct_sets(k * elem_bytes) <= ALIAS_MAX_SETS)


def install(device_of, device_types):
    """Wrap the aten.mm and aten.addmm lowerings: a transposed-weight GEMM on a TNCA device whose
    weight reuse and row stride pass `worth_prepacking` gets a row-major B first."""
    import torch
    import torch._inductor.lowering as L
    from torch._inductor import ir
    from torch._inductor.virtualized import V
    from torch._inductor.select_algorithm import realize_inputs
    aten = torch.ops.aten

    def plan(mat1, mat2):
        """The realized B to hand on, or None to leave the call alone."""
        if os.environ.get('TNCA_PREPACK_DEBUG'):
            import sys
            print('prepack: considering', device_of(mat1), mat1.get_size(), mat2.get_size(), file=sys.stderr)
        dev = device_of(mat1)
        if dev is None or dev.type not in device_types:
            return None
        if mat1.get_dtype() not in (torch.float16, torch.bfloat16) or mat2.get_dtype() != mat1.get_dtype():
            return None
        size1, size2 = mat1.get_size(), mat2.get_size()
        if len(size1) != 2 or len(size2) != 2:
            return None
        try:
            sizevars = V.graph.sizevars
            hint = getattr(sizevars, 'optimization_hint', None) or sizevars.size_hint
            m, k = (int(hint(s)) for s in size1)
            k2, n = (int(hint(s)) for s in size2)
            b2 = realize_inputs(mat2)
            stride = [int(hint(s)) for s in b2.get_stride()]
        except Exception as error:                           # noqa: BLE001  symbolic sizes: leave it alone
            if os.environ.get('TNCA_PREPACK_DEBUG'):
                import sys
                print('prepack: no plan:', repr(error), file=sys.stderr)
            return None
        if os.environ.get('TNCA_PREPACK_DEBUG'):
            import sys
            print('prepack: m n k', m, n, k, 'stride', stride, 'dtype', mat1.get_dtype(), file=sys.stderr)
        if k != k2 or stride[0] != 1 or stride[1] != k:        # B is [K, N] viewed over a [N, K] buffer
            return None
        if not worth_prepacking(m, n, k, mat1.get_dtype().itemsize, True):
            return None
        return b2

    def rowmajor(b2):
        copy = ir.ExternKernel.require_contiguous(b2)
        # The copy is the point: left to the scheduler it is fused into the template as a PROLOGUE (Inductor's
        # prologue fusion), which makes the template read the weight with the transposed indexing again.
        V.graph.no_fuse_buffer_names.add(copy.get_name())
        return copy if isinstance(copy, ir.TensorBox) else ir.TensorBox.create(copy)

    def with_prepack(up, kind):
        if up is None or getattr(up, _MARK, False):
            return up

        if kind == 'mm':
            def lowered(mat1, mat2, out_dtype=None, *, layout=None):
                b2 = plan(mat1, mat2) if out_dtype is None and layout is None else None
                if b2 is not None:
                    mat2 = rowmajor(b2)
                return up(mat1, mat2, out_dtype=out_dtype, layout=layout)
        else:
            def lowered(inp, mat1, mat2, *, alpha=1, beta=1, layout=None):
                b2 = plan(mat1, mat2) if layout is None else None
                if b2 is not None:
                    mat2 = rowmajor(b2)
                return up(inp, mat1, mat2, alpha=alpha, beta=beta, layout=layout)
        setattr(lowered, _MARK, True)
        lowered._tnca = True
        return lowered

    for op, kind in ((aten.mm, 'mm'), (aten.mm.default, 'mm'), (aten.addmm, 'addmm'), (aten.addmm.default, 'addmm')):
        up = L.lowerings.get(op)
        wrapped = with_prepack(up, kind)
        if wrapped is not up:
            L.lowerings[op] = wrapped
