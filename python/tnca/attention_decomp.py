"""Mixed-precision decomposition of scaled_dot_product_attention for fp16 / bf16 tensors (R42 sdpa).

Upstream's decomposition of `_scaled_dot_product_flash_attention_for_cpu` (the math formulation) converts q, k and v
to binary32 first, so Inductor generates BOTH matrix products of attention as binary32 GEMMs: on the board the
binary32 `mm` template runs at 11.4 MAC/cycle and the fp16 one at 54-55 (round-4 records, 3 cores,
doc/r42_plan.md 2026-12-07), and attention prefill's two bmm kernels run at 10.3 MAC/cycle (large point), i.e. at
the binary32 rate, and carry 47-69 % of the cycles of the prefill points.

This decomposition keeps q, k and v in their own dtype for the two matrix products, as every fp16 attention
implementation does (PyTorch's CUDA flash and memory-efficient kernels and its fp16 math path): the GEMM
template multiplies fp16 operands and accumulates in binary32 (`m.mma.dp`), the scale, the mask, the softmax
(max, exp, sum, divide) stay in binary32, the probabilities are rounded to the operand dtype for the second product,
whose binary32 accumulator is rounded once to the output dtype -- the rounding the upstream form applies to its
result as well. Nothing else in the formulation changes: the same mask semantics (`is_causal` is the top-left
aligned lower triangle, a boolean mask masks with -inf, a float mask is added), fully masked rows of an explicit mask
give 0 (the upstream `_safe_softmax`), the same output layout contract
(`permute(2, 0, 1, 3).contiguous().permute(1, 2, 0, 3)`).

Structure beyond the dtype (each with an ablation knob, default on; the evidence is in evidence/r42/sdpa/PROGRESS.md):

  * TNCA_SDPA_CAUSAL_CHUNK (128; 0 = off): a causal prefill is cut into blocks of query rows, and block [i0, i1) is
    multiplied only with the keys [0, i1): the score blocks above the diagonal are not computed. A masked score is
    exp(-inf) = 0 and adds nothing to a sum or a product, and the K order of every kept term is unchanged, so the
    result is bit-identical to the single-block form (tools/r42/sdpa/numeric_check.py). The causal mask is built from
    int32 index tensors: with torch.arange's int64 the compare of two sign-extended i32 values is scalarised lane by
    lane (about 13 instructions per score in a 512-column softmax kernel; the importer's `_narrow_compare` handles
    only a compare with a constant).
  * TNCA_SDPA_FOLD (1; 0 = off): grouped-query attention without an explicit mask keeps K and V as they are and
    folds the G query heads that share a K/V head into the rows of the products ([b * kv_heads, G * l, e]), where
    the upstream form first copies K and V G times (`repeat_interleave`).
  * TNCA_SDPA_LATE_NORM (1; 0 = off): the softmax divides after the second product (flash-attention's form): the
    probabilities handed to it are exp(s - max) and the row sum divides its result; the softmax kernel is two passes
    instead of three, and the division and the copy to the token-major layout are the PV template's epilogue.
  * TNCA_SDPA_KEY_TAIL (1; 0 = off): a GEMM template whose K (PV) or N (QK^T) is not a multiple of its 16-wide step
    masks every load of its K loop (element-wise loads instead of descriptor transfers), and a decode cache has p + 1
    keys; the keys past the last whole 16 go through a multiply and a sum (see `scores_of`, `product`).
  * TNCA_SDPA_PAD_ROWS (1; 0 = off): a product with fewer than 16 query rows (decode: l = 1, or the G rows of a
    grouped head) is `tnca::skinny_bmm`, whose lowering takes the matrix engine's 16-row GEMM template (rows padded
    with zeros, result sliced) when the other operand is a buffer (a KV cache given as an input) and keeps Inductor's
    multiply-and-reduce when it is a fusible producer (a model's concatenated / expanded K and V), where the template
    would first copy the whole cache (`_register_skinny_bmm`).
  * Without a mask between the scale and the softmax, Inductor's scaled-softmax rewrite (joint_graph
    `mul_softmax_pattern`) adds a second maximum and a finiteness test to the softmax kernel; the scale is applied to
    q (binary32, rounded once to the operand dtype) in that case.

binary32 inputs keep upstream's decomposition. TNCA_SDPA_MIXED=0 keeps it for fp16 / bf16 as well (the ablation).
"""
import math
import os

_MARK = '_tnca_sdpa_mixed'
FRAGMENT_ROWS = 16


def mixed_precision_wanted():
    return os.environ.get('TNCA_SDPA_MIXED', '1') != '0'


def _flag(name, default='1'):
    return os.environ.get(name, default) != '0'


def causal_chunk(length, kv_length, causal_only):
    """Query rows per block of the causal decomposition, or 0 for one block (see TNCA_SDPA_CAUSAL_CHUNK)."""
    chunk = int(os.environ.get('TNCA_SDPA_CAUSAL_CHUNK', '128'))
    if not causal_only or chunk <= 0 or length < 2 * chunk or kv_length < length:
        return 0
    return chunk


_library = [None]


def _register_skinny_bmm():
    """`tnca::skinny_bmm(a [n, m, k], a_padded [n, 16, k], b [n, k, c])` = torch.bmm(a, b) for fewer than 16 rows, decided at lowering time (idempotent).

    A product with 1..15 rows is a decode attention's: Inductor's default for it is a multiply and a reduction (one program
    per output element) that reads `b` through the fusion of its producers; the matrix engine takes it as a 16-row
    GEMM template (rows padded with zeros, the result sliced), which needs `b` as a buffer and is 2.1x faster
    on a decode cache that is one (op.attention_decode/small, stand-in). When `b` is still an unrealised pointwise
    producer (the K / V of a model: a concatenation with the new keys, a grouped-query expansion), making it a
    buffer is a copy of the whole cache -- the stand-in's TLM puts llama_decode/medium 13 % slower with it -- so that
    case keeps Inductor's own form and the producers stay fused."""
    if _library[0] is not None:
        return
    import torch
    import torch._inductor.lowering as L
    from torch._inductor import ir
    from torch._inductor.select_algorithm import realize_inputs
    aten = torch.ops.aten
    lib = torch.library.Library('tnca', 'FRAGMENT')
    lib.define('skinny_bmm(Tensor a, Tensor? a_padded, Tensor b) -> Tensor')
    lib.impl('skinny_bmm', lambda a, a_padded, b: torch.bmm(
        a_padded if a_padded is not None else torch.cat([a, a.new_zeros(a.shape[0], FRAGMENT_ROWS - a.shape[1], a.shape[2])], 1),
        b)[:, :a.shape[1]], 'CompositeExplicitAutograd')

    @torch.library.register_fake('tnca::skinny_bmm')
    def _fake(a, a_padded, b):
        return a.new_empty((a.shape[0], a.shape[1], b.shape[2]))

    def producer(x):
        while True:
            if isinstance(x, (ir.TensorBox, ir.BaseView)):
                x = x.data
            elif isinstance(x, ir.StorageBox):
                return x.data
            else:
                return x

    @L.register_lowering(torch.ops.tnca.skinny_bmm.default, type_promotion_kind=None)
    def lower(a, a_padded, b):
        rows = a.get_size()[1]
        if isinstance(producer(b), (ir.Pointwise, ir.Reduction)):
            return L.sum_(L.mul(L.unsqueeze(a, -1), L.unsqueeze(b, 1)), axis=2)
        if a_padded is None:
            # realised pieces: a concatenation of buffers is written in place by each piece's kernel, where one of
            # unrealised pointwise pieces is a masked select whose int64 index compares are scalarised lane by lane
            zeros = L.full([a.get_size()[0], FRAGMENT_ROWS - rows, a.get_size()[2]], 0, dtype=a.get_dtype(),
                           device=a.get_device())
            a, zeros = realize_inputs(a, zeros)
            a_padded = L.cat([a, zeros], 1)
        return L.slice_(L.lowerings[aten.bmm.default](a_padded, b), 1, 0, rows)
    _library[0] = lib


def make(upstream):
    """The decomposition for `_scaled_dot_product_flash_attention_for_cpu`; `upstream` is the original rule."""
    import torch
    _register_skinny_bmm()

    def eligible(query, key, value, dropout_p):
        return (query.dtype in (torch.float16, torch.bfloat16) and key.dtype == query.dtype
                and value.dtype == query.dtype and query.dim() == key.dim() == value.dim() == 4
                and dropout_p == 0.0 and query.shape[3] == key.shape[3] == value.shape[3]
                and query.shape[1] % key.shape[1] == 0 and key.shape[1] == value.shape[1])

    def bmm(a, b, fill, pad_here=False):
        """torch.bmm; with `fill` (a < 16 rows, TNCA_SDPA_PAD_ROWS) the skinny product whose form the lowering chooses
        (`_register_skinny_bmm`: the matrix engine's 16-row template over `a` extended with `fill` zero rows when b is a
        buffer, Inductor's multiply and reduction over the real rows when b is a fusible producer). The extra rows are
        never read: row i of a product depends on row i of its left operand only, and the rows past a's are sliced off.
        `pad_here`: the extended copy of `a` is built here (cheap for the small q); else by the lowering, only when it
        takes the template (the probabilities: n x c elements)."""
        if not fill:
            return torch.bmm(a, b)
        padded = torch.cat([a, a.new_zeros(a.shape[0], fill, a.shape[2])], dim=1) if pad_here else None
        return torch.ops.tnca.skinny_bmm(a, padded, b)

    def rule(query, key, value, dropout_p=0.0, is_causal=False, *, attn_mask=None, scale=None):
        if not eligible(query, key, value, dropout_p):
            return upstream(query, key, value, dropout_p, is_causal, attn_mask=attn_mask, scale=scale)
        dtype = query.dtype
        batch, heads, length, width = query.shape
        kv_heads, kv_length = key.shape[1], key.shape[2]
        factor = float(scale) if scale is not None else 1.0 / math.sqrt(width)
        explicit = attn_mask is not None
        fold = _flag('TNCA_SDPA_FOLD') and not explicit
        pad_rows = _flag('TNCA_SDPA_PAD_ROWS')
        if kv_heads != heads and not fold:                   # grouped-query attention: the upstream expansion
            group = heads // kv_heads
            key = key.unsqueeze(2).expand(batch, kv_heads, group, kv_length, width).reshape(
                batch, heads, kv_length, width)
            value = value.unsqueeze(2).expand(batch, kv_heads, group, kv_length, width).reshape(
                batch, heads, kv_length, width)
            kv_heads = heads
        group = heads // kv_heads                            # query heads per K/V head, folded into the rows
        n = batch * kv_heads
        k3 = key.reshape(n, kv_length, width)
        v3 = value.reshape(n, kv_length, width)
        q4 = query.reshape(n, group, length, width)
        # Without a mask between the scale and the softmax, Inductor's scaled-softmax rewrite (joint_graph
        # `mul_softmax_pattern`) turns softmax(x * c) into a second maximum and a finiteness test inside the softmax
        # kernel (about 2.5x its words). The scale is then applied to q, before the first product, in binary32 and
        # rounded once to the operand dtype -- the way PyTorch's fp16 math path scales q and k.
        late = _flag('TNCA_SDPA_LATE_NORM') and not explicit
        prescale = not is_causal and not explicit
        if prescale:
            q4 = (q4.to(torch.float32) * factor).to(dtype)

        def scores_of(q, k, m, fill):
            """q [n, m, e] against k [n, c, e]: [n, m, c] in binary32. The template takes the whole 16-key tiles; the last
            c % 16 keys are a multiply and a sum (a template whose N is not a multiple of 16 loads its B tiles element by
            element)."""
            c = k.shape[1]
            main = c - c % FRAGMENT_ROWS if _flag('TNCA_SDPA_KEY_TAIL') else c
            parts = []
            if main:
                part = bmm(q, (k[:, :main] if main != c else k).transpose(1, 2), fill, pad_here=True)
                parts.append(part.to(torch.float32))
            if main != c:
                parts.append((q.to(torch.float32).unsqueeze(2) * k[:, main:].to(torch.float32).unsqueeze(1)).sum(dim=-1))
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

        def product(p, v, m, fill):
            """p [n, m, c] @ v [n, c, e] -> [n, m, e]: the GEMM template over the whole 16-key steps and, for the last
            c % 16 keys, a multiply and a sum. A template whose K is not a multiple of its 16-wide step masks EVERY load of
            its K loop (element-wise loads instead of descriptor transfers); a decode cache of p + 1 keys is never a
            multiple. The sum over the tail keys comes after the template's rounding, in binary32."""
            c = p.shape[2]
            main = c - c % FRAGMENT_ROWS if _flag('TNCA_SDPA_KEY_TAIL') else c
            out = None
            if main:
                out = bmm(p[:, :, :main] if main != c else p, v[:, :main], fill)
            if main != c:
                tail = (p[:, :, main:].to(torch.float32).unsqueeze(-1) * v[:, main:].to(torch.float32).unsqueeze(1)).sum(dim=2)
                out = tail.to(p.dtype) if out is None else (out.to(torch.float32) + tail).to(p.dtype)
            return out

        def attend(i0, i1):
            """Query rows [i0, i1) of every head against the keys that block can see; returns [n, group, i1 - i0, e]."""
            rows_n = i1 - i0
            cols_n = min(i1, kv_length) if (is_causal and not explicit) else kv_length
            q = q4[:, :, i0:i1].reshape(n, group * rows_n, width)
            k, v = k3[:, :cols_n], v3[:, :cols_n]
            m = group * rows_n
            fill = FRAGMENT_ROWS - m if (pad_rows and m < FRAGMENT_ROWS) else 0
            # scores: operands in their own dtype, binary32 accumulation inside the template
            scores = scores_of(q, k, m, fill).reshape(n, group, rows_n, cols_n)
            if not prescale:
                scores = scores * factor
            if is_causal:
                # int32 indices: an int64 compare is scalarised lane by lane (no 64-bit vector compare, about 13
                # instructions per score on the stand-in); row and column indices are far below 2**31
                rows = torch.arange(i0, i1, dtype=torch.int32, device=query.device).unsqueeze(-1)
                cols = torch.arange(cols_n, dtype=torch.int32, device=query.device).unsqueeze(0)
                scores = torch.where(cols <= rows, scores, float('-inf'))
            elif explicit:
                scores = scores.reshape(batch, heads, rows_n, cols_n)
                if attn_mask.dtype == torch.bool:
                    scores = torch.where(attn_mask, scores, float('-inf'))
                else:
                    scores = scores + attn_mask.to(torch.float32)
            if late:
                # Flash-attention's normalisation: the probabilities are exp(s - max), in (0, 1], rounded to the operand
                # dtype for the product; the row sum divides the product's result. The softmax kernel is then two passes
                # (max; exp, sum and the store in the operand dtype) where the divided form needs a third pass that reads
                # a binary32 row, divides and converts; small probabilities (1 / length) stay in the dtype's normal range.
                # No row of a causal or unmasked score block is empty (the key 0 is visible to every row).
                top = scores.amax(dim=-1, keepdim=True)
                unnormalised = torch.exp(scores - top)
                total = unnormalised.sum(dim=-1, keepdim=True)
                p = unnormalised.reshape(n, m, cols_n).to(dtype)
            else:
                probs = torch.softmax(scores, dim=-1)
                if explicit:
                    # a row without an admissible key gives 0, not NaN (upstream's _safe_softmax)
                    live = (scores != float('-inf')).any(dim=-1, keepdim=True)
                    probs = torch.where(live, probs, torch.zeros((), dtype=probs.dtype, device=probs.device))
                p = probs.reshape(n, m, cols_n).to(dtype)
            out = product(p, v, m, fill)
            if late:
                out = (out.to(torch.float32) / total.reshape(n, m, 1)).to(dtype)
            return out.reshape(n, group, rows_n, width)

        def token_major(piece, rows_n):
            # [n, group, rows, e] -> [rows, batch, heads, e], the layout of upstream's result (a copy)
            return piece.reshape(batch, heads, rows_n, width).permute(2, 0, 1, 3).contiguous(
                memory_format=torch.contiguous_format)

        chunk = causal_chunk(length, kv_length, is_causal and not explicit)
        if chunk:
            # Causal: query rows [i0, i1) see only the keys [0, i1): the blocks above the diagonal are not
            # computed (the same values: a masked score is exp(-inf) = 0 and adds nothing to a sum or a product).
            # Each block is copied into its slice of the result (one concatenation of realised buffers, which
            # Inductor writes in place), not gathered by a 16-way select in a pointwise kernel.
            out = torch.cat([token_major(attend(i0, min(i0 + chunk, length)), min(i0 + chunk, length) - i0)
                             for i0 in range(0, length, chunk)], dim=0)
        else:
            out = token_major(attend(0, length), length)
        out = out.permute(1, 2, 0, 3)
        return out, torch.empty(0, dtype=dtype, device=query.device)
    setattr(rule, _MARK, True)
    return rule
