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
  * TNCA_SDPA_PAD_ROWS (1; 0 = off): a product with fewer than 16 query rows (decode: l = 1, or the G rows of a
    grouped head) is padded with zero rows to the 16 rows of the matrix engine's fragment and runs on the GEMM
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

    def zero_pad_rows(x, fill):
        # zero rows to the fragment's 16: a concatenation with zeros (F.pad's lowering tests the row index as int64)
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
        prescale = not is_causal and not explicit
        if prescale:
            q4 = (q4.to(torch.float32) * factor).to(dtype)

        def attend(i0, i1):
            """Query rows [i0, i1) of every head against the keys that block can see; returns [n, group, i1 - i0, e]."""
            rows_n = i1 - i0
            cols_n = min(i1, kv_length) if (is_causal and not explicit) else kv_length
            q = q4[:, :, i0:i1].reshape(n, group * rows_n, width)
            k, v = k3[:, :cols_n], v3[:, :cols_n]
            m = group * rows_n
            fill = FRAGMENT_ROWS - m if (pad_rows and m < FRAGMENT_ROWS) else 0
            if fill:
                q = zero_pad_rows(q, fill)
            # scores: operands in their own dtype, binary32 accumulation inside the template
            scores = torch.bmm(q, k.transpose(1, 2))
            if fill:
                scores = scores[:, :m]
            scores = scores.to(torch.float32).reshape(n, group, rows_n, cols_n)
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
            probs = torch.softmax(scores, dim=-1)
            if explicit:
                # a row without an admissible key gives 0, not NaN (upstream's _safe_softmax)
                live = (scores != float('-inf')).any(dim=-1, keepdim=True)
                probs = torch.where(live, probs, torch.zeros((), dtype=probs.dtype, device=probs.device))
            p = probs.reshape(n, m, cols_n).to(dtype)
            if fill:
                p = zero_pad_rows(p, fill)
            out = torch.bmm(p, v)
            if fill:
                out = out[:, :m]
            return out.reshape(n, group, rows_n, width)

        chunk = causal_chunk(length, kv_length, is_causal and not explicit)
        if chunk:
            # Causal: query rows [i0, i1) see only the keys [0, i1): the blocks above the diagonal are not
            # computed (the same values: a masked score is exp(-inf) = 0 and adds nothing to a sum or a product).
            out = torch.cat([attend(i0, min(i0 + chunk, length)) for i0 in range(0, length, chunk)], dim=2)
        else:
            out = attend(0, length)
        out = out.reshape(batch, heads, length, width)
        out = out.permute(2, 0, 1, 3).contiguous(memory_format=torch.contiguous_format).permute(1, 2, 0, 3)
        return out, torch.empty(0, dtype=dtype, device=query.device)
    setattr(rule, _MARK, True)
    return rule
