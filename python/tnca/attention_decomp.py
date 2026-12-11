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

Structure beyond the dtype (each with an ablation knob, default on):

  * TNCA_SDPA_CAUSAL_CHUNK (128; 0 = off): a causal prefill is cut into blocks of query rows, and block [i0, i1) is
    multiplied only with the keys [0, i1): the score blocks above the diagonal are not computed. A masked score is
    exp(-inf) = 0 and adds nothing to a sum or a product, and the K order of every kept term is unchanged, so the
    result is bit-identical to the single-block form (tools/r42/sdpa/numeric_check.py).
  * TNCA_SDPA_FOLD (1; 0 = off): grouped-query attention without an explicit mask keeps K and V as they are and
    folds the G query heads that share a K/V head into the rows of the products ([b * kv_heads, G * l, e]), where
    the upstream form first copies K and V G times (`repeat_interleave`).
  * TNCA_SDPA_LATE_NORM (1; 0 = off): the softmax divides after the second product (flash-attention's form): the
    probabilities handed to it are exp(s - max) and the row sum divides its result; no third pass over the row.
  * TNCA_SDPA_KEY_TAIL (1; 0 = off): the keys past the last whole 16 of the second product go through a multiply and a sum
    (see `product`), the template keeps a K that is a multiple of its step.
  * TNCA_SDPA_PAD_ROWS (1; 0 = off): a product with fewer than 16 query rows (decode: l = 1, or the G rows of a
    grouped head) is extended with zero rows to the 16 rows of the matrix engine's fragment and runs on the GEMM
    template, where Inductor's default turns it into a multiply and a reduction with one program per score
    (QK^T) or per output element (PV, whose V column is walked with the row stride).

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


def make(upstream):
    """The decomposition for `_scaled_dot_product_flash_attention_for_cpu`; `upstream` is the original rule."""
    import torch
    
    def eligible(query, key, value, dropout_p):
        return (query.dtype in (torch.float16, torch.bfloat16) and key.dtype == query.dtype
                and value.dtype == query.dtype and query.dim() == key.dim() == value.dim() == 4
                and dropout_p == 0.0 and query.shape[3] == key.shape[3] == value.shape[3]
                and query.shape[1] % key.shape[1] == 0 and key.shape[1] == value.shape[1])

    def extend_rows(x, fill):
        """x [n, m, c] extended by `fill` rows to the matrix engine's 16: zero rows (a concatenation). The extra rows
        are never read: row i of a product depends on row i of its left operand only, and the product's rows past m
        are sliced off. TNCA_SDPA_PAD_VIEW=1, for a single real row, hands the template a view whose rows are all that
        row (stride 0) instead of a zero-filled copy: on the native device Inductor passes it to the template as it
        is (no kernel); on CPU tensors it is copied to a contiguous buffer first (the stand-in's path), so the
        stand-in cannot show its effect and it stays off."""
        if x.shape[1] == 1 and _flag('TNCA_SDPA_PAD_VIEW', '0'):
            return x.as_strided((x.shape[0], x.shape[1] + fill, x.shape[2]), (x.stride(0), 0, x.stride(2)),
                                x.storage_offset())
        return torch.cat([x, x.new_zeros(x.shape[0], fill, x.shape[2])], dim=1)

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
                qm = extend_rows(q, fill) if fill else q
                part = torch.bmm(qm, (k[:, :main] if main != c else k).transpose(1, 2))
                parts.append((part[:, :m] if fill else part).to(torch.float32))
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
                pm = p[:, :, :main] if main != c else p
                if fill:
                    pm = extend_rows(pm, fill)
                out = torch.bmm(pm, v[:, :main])
                if fill:
                    out = out[:, :m]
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
