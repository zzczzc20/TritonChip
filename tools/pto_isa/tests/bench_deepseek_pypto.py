"""DeepSeek & PyPTO Ecosystem Benchmark Suite on TritonChip PTO-ISA + R42 SystemC CA.

End-to-end verification (Path A: PTO-ISA C++23 __CPU_SIM vs Path B: TNCA-IR -> tnca_cc O2 -> R42 3-Core CA)
across three representative modern LLM / Megakernel workloads:

  1. DeepSeek MLA Decode (`deepseek_mla_decode`):
     - 1A `mla_rmsnorm_rope_cache_write`: Fused KV Latent RMSNorm + Decoupled Neox-RoPE + Paged Cache Writeback
     - 1B `mla_absorbed_attention_decode`: Matrix-Absorbed Multi-Head Latent Attention (16 query heads sharing
       1 compressed latent KV head C_KV[S_kv, d_c=64] + K_pe[S_kv, d_r=32]) with In-Tile Online Softmax

  2. PyPTO PagedAttention (`pypto_paged_attention`, modeled on pypto/examples/models/paged_attention/01_basic.py):
     - Non-contiguous Block-Table Paged KV Cache (indirect physical page table lookup):
     - 2A `paged_attn_disagg_4stage`: 4 separate InCore kernels (qk_matmul -> softmax_prep -> pv_matmul -> online_update)
       communicating through Global Memory (HBM) per KV block
     - 2B `paged_attn_fused_online`: Single fused PTO kernel keeping S_ij, m_i, l_i, P_bf16, and O_acc in registers

  3. DeepSeek Predicated MoE FP8 Expert Block (`deepseek_predicated_moe`, modeled on 03_moe_graph_predicate.py):
     - 3A `moe_router_topk2_dispatch`: Router Softmax + 2D ArgMax Top-2 Selection + Weight Renormalization
     - 3B `moe_expert_swiglu_dynfp8_ffn`: Gate/Up FP8 E4M3 GEMM + Fused SwiGLU + Per-Row Dynamic amax FP8 E4M3
       Quantization (in-register!) + Down (W2) FP8 E4M3 GEMM + Dequantization, comparing:
         * Unpredicated Static All-Expert Dispatch (16/16 experts executed)
         * On-Device Predicated Skip (`pto.if (recv_count[expert_id] > 0)`, 3/16 active experts)
     - 3C `moe_topk2_weighted_combine`: Token-level Top-2 expert output gather & weighted combine
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (
    REPO_ROOT / "compiler" / "python",
    REPO_ROOT / "python",
    REPO_ROOT / "tools" / "performance_harness" / "systemc",
    Path(__file__).resolve().parent,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tnca.aot import compile_aot
from tnca.runtime import Session
import tlm_backend

from tnca_pto.pto_ir import (
    PTOBuilder, PTOForOp, PTOIfOp, PTOKernel, PTOParam, PTOType, PTOValue, Stmt,
)
from tnca_pto.pto_emit_cpp import PTOCpuSimRunner
from tnca_pto.pto_to_tnca import lower_pto_to_tnca
from test_emitter_a import raw_bit_diff


# =============================================================================
# 1. Clean Pythonic Structured PTO-IR Authoring Helper
# =============================================================================
class PTOAuthor:
    """Ergonomic builder for Structured PTO-IR kernels (1:1 with PTO-ISA primitives)."""

    def __init__(self, name: str):
        self.kernel = PTOKernel(name=name)
        self.b = PTOBuilder(self.kernel)
        self._stack: List[List[Stmt]] = [self.kernel.body]

    @property
    def cur(self) -> List[Stmt]:
        return self._stack[-1]

    def ptr_param(self, name: str, elem_dtype: str) -> PTOValue:
        v = self.b.new_val(PTOType("ptr", (), "Scalar", elem_dtype), name)
        self.kernel.params.append(PTOParam(name, v))
        return v

    def scalar_param(self, name: str, dtype: str = "i32") -> PTOValue:
        v = self.b.new_val(PTOType(dtype, (), "Scalar"), name)
        self.kernel.params.append(PTOParam(name, v))
        return v

    def const_i32(self, val: int, hint: str = "ci") -> PTOValue:
        return self.b.emit(self.cur, "const", [PTOType("i32", (), "Scalar")], [], hint=hint, value=int(val))[0]

    def const_f32(self, val: float, hint: str = "cf") -> PTOValue:
        return self.b.emit(self.cur, "const", [PTOType("f32", (), "Scalar")], [], hint=hint, value=float(val))[0]

    def const_tile(self, shape: Tuple[int, ...], val: Any, dtype: str = "f32", loc: str = "Vec", hint: str = "ct") -> PTOValue:
        return self.b.emit(self.cur, "const", [PTOType(dtype, shape, loc)], [], hint=hint, value=val)[0]

    def pid(self, axis: int = 0) -> PTOValue:
        return self.b.emit(self.cur, "pid", [PTOType("i32", (), "Scalar")], [], hint=f"pid{axis}", axis=axis)[0]

    def sbin(self, kind: str, a: PTOValue, b: PTOValue, dtype: Optional[str] = None, hint: str = "sb") -> PTOValue:
        return self.b.emit(self.cur, "tbin", [PTOType(dtype or a.ty.dtype, (), "Scalar")], [a, b], hint=hint, kind=kind)[0]

    def scmp(self, pred: str, a: PTOValue, b: PTOValue, is_float: bool = False, hint: str = "sc") -> PTOValue:
        return self.b.emit(self.cur, "tcmp", [PTOType("i1", (), "Scalar")], [a, b], hint=hint, pred=pred, is_float=is_float)[0]

    def padd(self, ptr: PTOValue, off: PTOValue, hint: str = "pa") -> PTOValue:
        if off.ty.is_scalar:
            ty = PTOType("ptr", (), "Scalar", ptr.ty.ptr_elem)
        else:
            ty = PTOType("ptr", off.ty.shape, "Vec", ptr.ty.ptr_elem)
        return self.b.emit(self.cur, "taddptr", [ty], [ptr, off], hint=hint)[0]

    def sload(self, ptr: PTOValue, dtype: str = "i32", hint: str = "sld") -> PTOValue:
        return self.b.emit(self.cur, "tload_scalar", [PTOType(dtype, (), "Scalar")], [ptr], hint=hint)[0]

    def sstore(self, ptr: PTOValue, val: PTOValue):
        self.b.emit(self.cur, "tstore_scalar", [], [ptr, val], hint="sst")

    def tci(self, length: int, start: int = 0, hint: str = "iota") -> PTOValue:
        return self.b.emit(self.cur, "tci", [PTOType("i32", (length,), "Vec")], [], hint=hint, start=start, step=1)[0]

    def texpands(self, shape: Tuple[int, ...], scalar: PTOValue, hint: str = "expd") -> PTOValue:
        if scalar.ty.is_ptr:
            ty = PTOType("ptr", shape, "Vec", scalar.ty.ptr_elem)
        else:
            ty = PTOType(scalar.ty.dtype, shape, "Vec")
        return self.b.emit(self.cur, "texpands", [ty], [scalar], hint=hint)[0]

    def texpand_dims(self, src: PTOValue, axis: int, hint: str = "ed") -> PTOValue:
        sh = list(src.ty.shape)
        sh.insert(axis, 1)
        return self.b.emit(self.cur, "texpand_dims", [PTOType(src.ty.dtype, tuple(sh), "Vec")], [src], hint=hint, axis=axis)[0]

    def tbroadcast(self, src: PTOValue, shape: Tuple[int, ...], hint: str = "bc") -> PTOValue:
        return self.b.emit(self.cur, "tbroadcast", [PTOType(src.ty.dtype, shape, "Vec")], [src], hint=hint)[0]

    def treshape(self, src: PTOValue, shape: Tuple[int, ...], loc: str = "Vec", hint: str = "rsh") -> PTOValue:
        return self.b.emit(self.cur, "treshape", [PTOType(src.ty.dtype, shape, loc)], [src], hint=hint)[0]

    def ttrans(self, src: PTOValue, hint: str = "tr") -> PTOValue:
        R, C = src.ty.shape
        return self.b.emit(self.cur, "ttrans", [PTOType(src.ty.dtype, (C, R), "Vec")], [src], hint=hint)[0]

    def tload(self, base: PTOValue, shape: Tuple[int, int], dtype: str,
              r0: PTOValue, c0: PTOValue, rows: PTOValue, cols: PTOValue, rs: PTOValue, cs: PTOValue,
              loc: str = "Vec", hint: str = "ld") -> PTOValue:
        return self.b.emit(
            self.cur, "tload", [PTOType(dtype, shape, loc)],
            [base, r0, c0, rows, cols, rs, cs], hint=hint,
        )[0]

    def tstore(self, base: PTOValue, val: PTOValue,
               r0: PTOValue, c0: PTOValue, rows: PTOValue, cols: PTOValue, rs: PTOValue, cs: PTOValue):
        self.b.emit(self.cur, "tstore", [], [base, val, r0, c0, rows, cols, rs, cs], hint="st")

    def tgather(self, ptr_tile: PTOValue, dtype: str, mask: Optional[PTOValue] = None,
                other: Optional[PTOValue] = None, hint: str = "gth") -> PTOValue:
        ops = [ptr_tile]
        attrs: Dict[str, Any] = {}
        if mask is not None:
            ops.append(mask)
            attrs["has_mask"] = True
        if other is not None:
            ops.append(other)
            attrs["has_other"] = True
        return self.b.emit(self.cur, "tgather", [PTOType(dtype, ptr_tile.ty.shape, "Vec")], ops, hint=hint, **attrs)[0]

    def tscatter(self, ptr_tile: PTOValue, val: PTOValue, mask: Optional[PTOValue] = None):
        ops = [ptr_tile, val]
        attrs: Dict[str, Any] = {}
        if mask is not None:
            ops.append(mask)
            attrs["has_mask"] = True
        self.b.emit(self.cur, "tscatter", [], ops, hint="sct", **attrs)

    def tcvt(self, src: PTOValue, dst_dtype: str, kind: str = "", loc: str = "Vec", hint: str = "cvt") -> PTOValue:
        ty = PTOType(dst_dtype, src.ty.shape, "Scalar" if src.ty.is_scalar else loc)
        return self.b.emit(self.cur, "tcvt", [ty], [src], hint=hint, kind=kind)[0]

    def tbin(self, kind: str, a: PTOValue, b: PTOValue, hint: str = "tb") -> PTOValue:
        return self.b.emit(self.cur, "tbin", [PTOType(a.ty.dtype, a.ty.shape, "Vec")], [a, b], hint=hint, kind=kind)[0]

    def tun(self, kind: str, a: PTOValue, hint: str = "tu") -> PTOValue:
        return self.b.emit(self.cur, "tun", [PTOType(a.ty.dtype, a.ty.shape, "Vec")], [a], hint=hint, kind=kind)[0]

    def tfma(self, a: PTOValue, b: PTOValue, c: PTOValue, hint: str = "fma") -> PTOValue:
        return self.b.emit(self.cur, "tfma", [PTOType("f32", a.ty.shape, "Vec")], [a, b, c], hint=hint)[0]

    def tcmp(self, pred: str, a: PTOValue, b: PTOValue, is_float: bool = False, hint: str = "cmp") -> PTOValue:
        return self.b.emit(self.cur, "tcmp", [PTOType("i1", a.ty.shape, "Vec")], [a, b], hint=hint, pred=pred, is_float=is_float)[0]

    def tsel(self, cond: PTOValue, a: PTOValue, b: PTOValue, hint: str = "sel") -> PTOValue:
        return self.b.emit(self.cur, "tsel", [PTOType(a.ty.dtype, a.ty.shape, "Vec")], [cond, a, b], hint=hint)[0]

    def treduce(self, kind: str, src: PTOValue, axis: int = 1, keep_dims: bool = True, hint: str = "red") -> PTOValue:
        if len(src.ty.shape) == 1:
            rty = PTOType(src.ty.dtype, (), "Scalar")
        else:
            R, C = src.ty.shape
            if axis == 1:
                rty = PTOType(src.ty.dtype, (R, 1) if keep_dims else (R,), "Vec")
            else:
                rty = PTOType(src.ty.dtype, (1, C) if keep_dims else (C,), "Vec")
        return self.b.emit(self.cur, "treduce", [rty], [src], hint=hint, kind=kind, axis=axis)[0]

    def targreduce(self, kind: str, val_tile: PTOValue, idx_tile: PTOValue, axis: int = 1, hint: str = "arg") -> Tuple[PTOValue, PTOValue]:
        R, C = val_tile.ty.shape
        sh = (R, 1) if axis == 1 else (1, C)
        res = self.b.emit(
            self.cur, "targreduce",
            [PTOType(val_tile.ty.dtype, sh, "Vec"), PTOType(idx_tile.ty.dtype, sh, "Vec")],
            [val_tile, idx_tile], hint=hint, kind=kind, axis=axis,
        )
        return res[0], res[1]

    def tmatmul(self, a: PTOValue, b: PTOValue, hint: str = "mm") -> PTOValue:
        return self.b.emit(self.cur, "tmatmul", [PTOType("f32", (a.ty.shape[0], b.ty.shape[1]), "Acc")], [a, b], hint=hint)[0]

    def tmatmul_acc(self, acc: PTOValue, a: PTOValue, b: PTOValue, hint: str = "mma") -> PTOValue:
        return self.b.emit(self.cur, "tmatmul_acc", [PTOType("f32", (a.ty.shape[0], b.ty.shape[1]), "Acc")], [acc, a, b], hint=hint)[0]

    def for_range(self, lb: PTOValue, ub: PTOValue, step: PTOValue, init_vals: List[PTOValue],
                  body_fn: Callable[[PTOValue, List[PTOValue]], List[PTOValue]]) -> List[PTOValue]:
        iv = self.b.new_val(PTOType("i32", (), "Scalar"), "iv")
        iter_args = [self.b.new_val(v.ty, f"ia{i}") for i, v in enumerate(init_vals)]
        results = [self.b.new_val(v.ty, f"fr{i}") for i, v in enumerate(init_vals)]
        body: List[Stmt] = []
        self._stack.append(body)
        yield_vals = body_fn(iv, iter_args)
        self._stack.pop()
        self.cur.append(PTOForOp(
            iv=iv, lb=lb, ub=ub, step=step,
            init_vals=init_vals, iter_args=iter_args, results=results,
            body=body, yield_vals=yield_vals,
        ))
        return results

    def if_then(self, cond: PTOValue, then_fn: Callable[[], List[PTOValue]],
                else_fn: Optional[Callable[[], List[PTOValue]]] = None,
                result_types: Optional[List[PTOType]] = None) -> List[PTOValue]:
        results = [self.b.new_val(ty, f"ifr{i}") for i, ty in enumerate(result_types or [])]
        then_body: List[Stmt] = []
        self._stack.append(then_body)
        then_yield = then_fn() or []
        self._stack.pop()
        else_body: List[Stmt] = []
        else_yield: List[PTOValue] = []
        if else_fn is not None:
            self._stack.append(else_body)
            else_yield = else_fn() or []
            self._stack.pop()
        self.cur.append(PTOIfOp(
            cond=cond, results=results,
            then_body=then_body, then_yield=then_yield,
            else_body=else_body, else_yield=else_yield,
        ))
        return results


# =============================================================================
# 2. Suite 1: DeepSeek MLA Decode (Fused KV-Norm-RoPE-Write + Absorbed Attention)
# =============================================================================
def build_mla_rmsnorm_rope_cache_write(d_c: int = 64, d_r_half: int = 16) -> PTOKernel:
    """Kernel 1A: Fused KV Latent RMSNorm + Decoupled Neox-RoPE + Paged Cache Writeback.

    Grid: (N_tok // 16,) across R42 cores.
    Tiled in 16x16 VRF blocks (fitting comfortably inside R42's 64-VRF budget for ANY d_c = 64..512!):
      - Pass 1: Accumulate sum(x^2) across 16x16 latent column blocks
      - Pass 2: Normalize x * rsqrt(sum_x2 / d_c + 1e-6) * gamma -> bf16 and scatter to CKVCache[slot, :]
      - Pass 3: Rotate k_pe_in[16, 32] via split-half Neox RoPE (cos, sin) -> bf16 and scatter to KPeCache[slot, :]
    """
    a = PTOAuthor("mla_rmsnorm_rope_cache_write")
    p_lat = a.ptr_param("KVLatIn", "bf16")       # [N_tok, d_c]
    p_gam = a.ptr_param("Gamma", "f32")          # [1, d_c]
    p_kpe = a.ptr_param("KPeIn", "bf16")         # [N_tok, 2*d_r_half]
    p_cos = a.ptr_param("Cos", "f32")            # [N_tok, d_r_half]
    p_sin = a.ptr_param("Sin", "f32")            # [N_tok, d_r_half]
    p_slots = a.ptr_param("Slots", "i32")        # [N_tok]
    p_ckv_cache = a.ptr_param("CKVCache", "bf16")  # [MaxSlots, d_c]
    p_kpe_cache = a.ptr_param("KPeCache", "bf16")  # [MaxSlots, 2*d_r_half]
    n_tok = a.scalar_param("NTok", "i32")

    c0 = a.const_i32(0)
    c1 = a.const_i32(1)
    c16 = a.const_i32(16)
    c_dc = a.const_i32(d_c)
    c_drh = a.const_i32(d_r_half)
    c_dr = a.const_i32(2 * d_r_half)

    pid = a.pid(0)
    r0 = a.sbin("mul", pid, c16)

    # 1. Pass 1: Tiled 16x16 sum(x^2) over d_c columns (supports arbitrary d_c up to 512 in <36 VRF regs!)
    sum_init = a.const_tile((16, 1), 0.0, "f32")

    def sum_sq_body(coff: PTOValue, st: List[PTOValue]) -> List[PTOValue]:
        (acc_sq,) = st
        xb = a.tload(p_lat, (16, 16), "bf16", r0, coff, n_tok, c_dc, c_dc, c1)
        xf = a.tcvt(xb, "f32")
        part = a.treduce("sum", a.tbin("fmul", xf, xf), axis=1)
        return [a.tbin("fadd", acc_sq, part)]

    (sum_x2,) = a.for_range(c0, c_dc, c16, [sum_init], sum_sq_body)
    inv_d = a.const_tile((16, 1), 1.0 / float(d_c), "f32")
    eps = a.const_tile((16, 1), 1e-6, "f32")
    rstd = a.tun("rsqrt", a.tfma(sum_x2, inv_d, eps))

    # Load 16 token slot indices for paged KV writeback (1 VRF reg!)
    tok_idx = a.tbin("add", a.texpands((16,), r0), a.tci(16))
    slots_col = a.texpand_dims(a.tgather(a.padd(p_slots, tok_idx), "i32"), axis=1)  # [16, 1] -> 1 VRF reg!
    base_ckv_col = a.tbin("mul", slots_col, a.const_tile((16, 1), d_c, "i32"))      # [16, 1] -> 1 VRF reg!

    # 2. Pass 2: Tiled 16x16 normalize * gamma -> bf16 -> paged scatter!
    def norm_write_body(coff: PTOValue, _st: List[PTOValue]) -> List[PTOValue]:
        xb = a.tload(p_lat, (16, 16), "bf16", r0, coff, n_tok, c_dc, c_dc, c1)
        xf = a.tcvt(xb, "f32")
        gb = a.tbroadcast(a.tload(p_gam, (1, 16), "f32", c0, coff, c1, c_dc, c_dc, c1), (16, 16))
        xn = a.tbin("fmul", a.tbin("fmul", xf, a.tbroadcast(rstd, (16, 16))), gb)
        out_b = a.tcvt(xn, "bf16")
        col_ids = a.tbroadcast(a.texpand_dims(a.tbin("add", a.texpands((16,), coff), a.tci(16)), axis=0), (16, 16))
        offs = a.tbin("add", a.tbroadcast(base_ckv_col, (16, 16)), col_ids)
        a.tscatter(a.padd(p_ckv_cache, offs), out_b)
        return []

    a.for_range(c0, c_dc, c16, [], norm_write_body)

    # 3. Decoupled Neox-RoPE on k_pe_in[16, 32] = [x_even(16), x_odd(16)] (sequenced for <40 VRF regs)
    base_pe_col = a.tbin("mul", slots_col, a.const_tile((16, 1), 2 * d_r_half, "i32"))  # [16, 1] -> 1 VRF reg!

    ke1 = a.tcvt(a.tload(p_kpe, (16, 16), "bf16", r0, c0, n_tok, c_dr, c_dr, c1), "f32")
    cos1 = a.tload(p_cos, (16, 16), "f32", r0, c0, n_tok, c_drh, c_drh, c1)
    ke_cos = a.tbin("fmul", ke1, cos1)
    ko1 = a.tcvt(a.tload(p_kpe, (16, 16), "bf16", r0, c_drh, n_tok, c_dr, c_dr, c1), "f32")
    sin1 = a.tload(p_sin, (16, 16), "f32", r0, c0, n_tok, c_drh, c_drh, c1)
    out_e = a.tcvt(a.tbin("fsub", ke_cos, a.tbin("fmul", ko1, sin1)), "bf16")
    cols_e = a.tbroadcast(a.texpand_dims(a.tci(16, 0), axis=0), (16, 16))
    a.tscatter(a.padd(p_kpe_cache, a.tbin("add", a.tbroadcast(base_pe_col, (16, 16)), cols_e)), out_e)

    ko2 = a.tcvt(a.tload(p_kpe, (16, 16), "bf16", r0, c_drh, n_tok, c_dr, c_dr, c1), "f32")
    cos2 = a.tload(p_cos, (16, 16), "f32", r0, c0, n_tok, c_drh, c_drh, c1)
    ko_cos = a.tbin("fmul", ko2, cos2)
    ke2 = a.tcvt(a.tload(p_kpe, (16, 16), "bf16", r0, c0, n_tok, c_dr, c_dr, c1), "f32")
    sin2 = a.tload(p_sin, (16, 16), "f32", r0, c0, n_tok, c_drh, c_drh, c1)
    out_o = a.tcvt(a.tfma(ke2, sin2, ko_cos), "bf16")
    cols_o = a.tbroadcast(a.texpand_dims(a.tci(16, 16), axis=0), (16, 16))
    a.tscatter(a.padd(p_kpe_cache, a.tbin("add", a.tbroadcast(base_pe_col, (16, 16)), cols_o)), out_o)
    return a.kernel


def build_mla_absorbed_attention_decode(d_c: int = 64, d_r: int = 32) -> PTOKernel:
    """Kernel 1B: DeepSeek Matrix-Absorbed Multi-Head Latent Attention Decode with Online Softmax.

    16 query heads per sequence share ONE compressed latent KV head (100% 16x16 MMA occupancy at BS=1/seq!).
    Grid: (B, d_c // 16) -> pid_x = sequence batch idx, pid_y = latent output V-slice (16 cols).
    """
    assert d_c == 64 and d_r == 32
    a = PTOAuthor("mla_absorbed_attention_decode")
    p_qn = a.ptr_param("QNope", "bf16")          # [B*16, 64]
    p_qp = a.ptr_param("QPe", "bf16")            # [B*16, 32]
    p_ckv = a.ptr_param("CKVCache", "bf16")      # [B*S_kv, 64]
    p_kpe = a.ptr_param("KPeCache", "bf16")      # [B*S_kv, 32]
    p_out = a.ptr_param("OutLat", "f32")         # [B*16, 64]
    s_kv = a.scalar_param("SKv", "i32")          # S_kv (multiple of 16)
    n_q_rows = a.scalar_param("NQRows", "i32")   # B*16
    n_kv_rows = a.scalar_param("NKvRows", "i32") # B*S_kv
    sm_scale = a.scalar_param("SmScale", "f32")

    c0 = a.const_i32(0)
    c1 = a.const_i32(1)
    c16 = a.const_i32(16)
    c32 = a.const_i32(32)
    c48 = a.const_i32(48)
    c64 = a.const_i32(64)

    seq_id = a.pid(0)
    dv_id = a.pid(1)
    q_r0 = a.sbin("mul", seq_id, c16)
    kv_base = a.sbin("mul", seq_id, s_kv)
    dv_c0 = a.sbin("mul", dv_id, c16)

    scale_t = a.texpands((16, 16), sm_scale)
    m_init = a.const_tile((16, 1), -1.0e30, "f32")
    l_init = a.const_tile((16, 1), 0.0, "f32")
    o_init = a.const_tile((16, 16), 0.0, "f32")

    def loop_body(kv_off: PTOValue, state: List[PTOValue]) -> List[PTOValue]:
        m_prev, l_prev, o_prev = state
        kr = a.sbin("add", kv_base, kv_off)

        # Score = (Q_nope[16,64] @ C_KV[16,64]^T + Q_pe[16,32] @ K_pe[16,32]^T) * sm_scale
        acc_s = None
        for c_off in (c0, c16, c32, c48):
            qn_k = a.tload(p_qn, (16, 16), "bf16", q_r0, c_off, n_q_rows, c64, c64, c1, loc="Left")
            ck_k = a.tload(p_ckv, (16, 16), "bf16", kr, c_off, n_kv_rows, c64, c64, c1, loc="Vec")
            ck_t = a.ttrans(ck_k)
            acc_s = a.tmatmul(qn_k, ck_t) if acc_s is None else a.tmatmul_acc(acc_s, qn_k, ck_t)

        for c_off in (c0, c16):
            qp_k = a.tload(p_qp, (16, 16), "bf16", q_r0, c_off, n_q_rows, c32, c32, c1, loc="Left")
            kp_k = a.tload(p_kpe, (16, 16), "bf16", kr, c_off, n_kv_rows, c32, c32, c1, loc="Vec")
            kp_t = a.ttrans(kp_k)
            acc_s = a.tmatmul_acc(acc_s, qp_k, kp_t)

        s_vec = a.tbin("fmul", a.treshape(acc_s, (16, 16)), scale_t)

        # In-Tile Online Softmax update
        m_cur = a.treduce("max", s_vec, axis=1)
        m_new = a.tbin("fmax", m_prev, m_cur)
        alpha = a.tun("exp", a.tbin("fsub", m_prev, m_new))
        p_f32 = a.tun("exp", a.tbin("fsub", s_vec, a.tbroadcast(m_new, (16, 16))))
        p_sum = a.treduce("sum", p_f32, axis=1)
        l_new = a.tfma(alpha, l_prev, p_sum)

        # In-register BF16 narrowing + Absorbed Value accumulation P_bf16 @ C_KV[:, dv_c0:dv_c0+16]
        p_bf16 = a.tcvt(p_f32, "bf16")
        v_lat = a.tload(p_ckv, (16, 16), "bf16", kr, dv_c0, n_kv_rows, c64, c64, c1, loc="Right")
        o_part = a.treshape(a.tmatmul(p_bf16, v_lat), (16, 16))
        o_next = a.tfma(o_prev, a.tbroadcast(alpha, (16, 16)), o_part)
        return [m_new, l_new, o_next]

    _, l_fin, o_fin = a.for_range(c0, s_kv, c16, [m_init, l_init, o_init], loop_body)
    inv_l = a.tun("rcp", l_fin)
    o_norm = a.tbin("fmul", o_fin, a.tbroadcast(inv_l, (16, 16)))
    a.tstore(p_out, o_norm, q_r0, dv_c0, n_q_rows, c64, c64, c1)
    return a.kernel


def build_mla_absorbed_attention_multiacc(d_c: int = 64, d_r: int = 32) -> PTOKernel:
    """Kernel 1C: Co-Designed Multi-Accumulator Single-QK MLA Decode (grid = B x 1).

    Holds all 4 latent output tiles O_0..O_3 ([16, 64] total) simultaneously across R42's
    3 spare hardware Matrix Accumulators (a1..a3) + 16 VRF registers, eliminating the 4x
    redundant QK^T and SFU exp recomputation of Split-Dv fusion!
    """
    assert d_c == 64 and d_r == 32
    a = PTOAuthor("mla_absorbed_attention_multiacc")
    p_qn = a.ptr_param("QNope", "bf16")
    p_qp = a.ptr_param("QPe", "bf16")
    p_ckv = a.ptr_param("CKVCache", "bf16")
    p_kpe = a.ptr_param("KPeCache", "bf16")
    p_out = a.ptr_param("OutLat", "f32")
    s_kv = a.scalar_param("SKv", "i32")
    n_q_rows = a.scalar_param("NQRows", "i32")
    n_kv_rows = a.scalar_param("NKvRows", "i32")
    sm_scale = a.scalar_param("SmScale", "f32")

    c0, c1, c16, c32, c48, c64 = [a.const_i32(v) for v in (0, 1, 16, 32, 48, 64)]
    seq_id = a.pid(0)
    q_r0 = a.sbin("mul", seq_id, c16)
    kv_base = a.sbin("mul", seq_id, s_kv)

    scale_t = a.texpands((16, 16), sm_scale)
    m_init = a.const_tile((16, 1), -1.0e30, "f32")
    l_init = a.const_tile((16, 1), 0.0, "f32")
    o0_init = a.const_tile((16, 16), 0.0, "f32")
    o1_init = a.const_tile((16, 16), 0.0, "f32")
    o2_init = a.const_tile((16, 16), 0.0, "f32")
    o3_init = a.const_tile((16, 16), 0.0, "f32")

    def loop_body(kv_off: PTOValue, state: List[PTOValue]) -> List[PTOValue]:
        m_prev, l_prev, o0, o1, o2, o3 = state
        kr = a.sbin("add", kv_base, kv_off)

        acc_s = None
        for c_off in (c0, c16, c32, c48):
            ck_t = a.ttrans(a.tload(p_ckv, (16, 16), "bf16", kr, c_off, n_kv_rows, c64, c64, c1, loc="Vec"))
            qn_k = a.tload(p_qn, (16, 16), "bf16", q_r0, c_off, n_q_rows, c64, c64, c1, loc="Left")
            acc_s = a.tmatmul(qn_k, ck_t) if acc_s is None else a.tmatmul_acc(acc_s, qn_k, ck_t)
        for c_off in (c0, c16):
            kp_t = a.ttrans(a.tload(p_kpe, (16, 16), "bf16", kr, c_off, n_kv_rows, c32, c32, c1, loc="Vec"))
            qp_k = a.tload(p_qp, (16, 16), "bf16", q_r0, c_off, n_q_rows, c32, c32, c1, loc="Left")
            acc_s = a.tmatmul_acc(acc_s, qp_k, kp_t)

        s_vec = a.tbin("fmul", a.treshape(acc_s, (16, 16)), scale_t)
        m_cur = a.treduce("max", s_vec, axis=1)
        m_new = a.tbin("fmax", m_prev, m_cur)
        alpha = a.tun("exp", a.tbin("fsub", m_prev, m_new))
        p_f32 = a.tun("exp", a.tbin("fsub", s_vec, a.tbroadcast(m_new, (16, 16))))
        l_new = a.tfma(alpha, l_prev, a.treduce("sum", p_f32, axis=1))
        p_bf16 = a.tcvt(p_f32, "bf16")
        al_bc = a.tbroadcast(alpha, (16, 16))

        outs = []
        for o_prev_i, dv_off in ((o0, c0), (o1, c16), (o2, c32), (o3, c48)):
            v_lat = a.tload(p_ckv, (16, 16), "bf16", kr, dv_off, n_kv_rows, c64, c64, c1, loc="Right")
            o_part = a.treshape(a.tmatmul(p_bf16, v_lat), (16, 16))
            outs.append(a.tfma(o_prev_i, al_bc, o_part))
        return [m_new, l_new, outs[0], outs[1], outs[2], outs[3]]

    _, l_fin, o0_f, o1_f, o2_f, o3_f = a.for_range(
        c0, s_kv, c16, [m_init, l_init, o0_init, o1_init, o2_init, o3_init], loop_body
    )
    inv_l_bc = a.tbroadcast(a.tun("rcp", l_fin), (16, 16))
    for o_f, dv_off in ((o0_f, c0), (o1_f, c16), (o2_f, c32), (o3_f, c48)):
        a.tstore(p_out, a.tbin("fmul", o_f, inv_l_bc), q_r0, dv_off, n_q_rows, c64, c64, c1)
    return a.kernel


# =============================================================================
# 3. Suite 2: PyPTO PagedAttention — Disaggregated 4-Stage vs Fused Single-Kernel
# =============================================================================
def build_paged_attn_disagg_4stage(head_dim: int = 64) -> Tuple[PTOKernel, PTOKernel, PTOKernel, PTOKernel]:
    """PyPTO 01_basic.py style 4-stage InCore kernel pipeline over a Block-Table Paged KV Cache."""
    assert head_dim == 64

    # Stage 1: qk_matmul -> S_ij[B*16, 16] (f32) in GM
    a1 = PTOAuthor("pa_stage1_qk_matmul")
    q1 = a1.ptr_param("Q", "bf16")               # [B*16, 64]
    kp1 = a1.ptr_param("KPool", "bf16")          # [NumPhysPages*16, 64]
    bt1 = a1.ptr_param("BlockTable", "i32")      # [B, MaxPages]
    s1 = a1.ptr_param("Sij", "f32")              # [B*16, 16]
    blk1 = a1.scalar_param("BlkIdx", "i32")
    max_p1 = a1.scalar_param("MaxPages", "i32")
    nq1 = a1.scalar_param("NQRows", "i32")
    nkp1 = a1.scalar_param("NKPoolRows", "i32")
    sc1 = a1.scalar_param("SmScale", "f32")

    c0, c1, c16, c32, c48, c64 = [a1.const_i32(v) for v in (0, 1, 16, 32, 48, 64)]
    b_id = a1.pid(0)
    qr0 = a1.sbin("mul", b_id, c16)
    bt_off = a1.sbin("add", a1.sbin("mul", b_id, max_p1), blk1)
    phys_page = a1.sload(a1.padd(bt1, bt_off), "i32")
    kr0 = a1.sbin("mul", phys_page, c16)

    acc = None
    for coff in (c0, c16, c32, c48):
        qt = a1.tload(q1, (16, 16), "bf16", qr0, coff, nq1, c64, c64, c1, loc="Left")
        kt = a1.ttrans(a1.tload(kp1, (16, 16), "bf16", kr0, coff, nkp1, c64, c64, c1, loc="Vec"))
        acc = a1.tmatmul(qt, kt) if acc is None else a1.tmatmul_acc(acc, qt, kt)
    s_scaled = a1.tbin("fmul", a1.treshape(acc, (16, 16)), a1.texpands((16, 16), sc1))
    a1.tstore(s1, s_scaled, qr0, c0, nq1, c16, c16, c1)

    # Stage 2: softmax_prepare -> reads S_ij, m, l from GM; writes P_bf16, alpha, m, l back to GM
    a2 = PTOAuthor("pa_stage2_softmax_prep")
    s2 = a2.ptr_param("Sij", "f32")              # [B*16, 16]
    m2 = a2.ptr_param("MVec", "f32")             # [B*16, 1]
    l2 = a2.ptr_param("LVec", "f32")             # [B*16, 1]
    al2 = a2.ptr_param("Alpha", "f32")           # [B*16, 1]
    p2 = a2.ptr_param("Pij", "bf16")             # [B*16, 16]
    nq2 = a2.scalar_param("NQRows", "i32")

    c0_2, c1_2, c16_2 = [a2.const_i32(v) for v in (0, 1, 16)]
    qr2 = a2.sbin("mul", a2.pid(0), c16_2)
    s_in = a2.tload(s2, (16, 16), "f32", qr2, c0_2, nq2, c16_2, c16_2, c1_2)
    m_pr = a2.tload(m2, (16, 1), "f32", qr2, c0_2, nq2, c1_2, c1_2, c1_2)
    l_pr = a2.tload(l2, (16, 1), "f32", qr2, c0_2, nq2, c1_2, c1_2, c1_2)

    m_cu = a2.treduce("max", s_in, axis=1)
    m_nw = a2.tbin("fmax", m_pr, m_cu)
    alph = a2.tun("exp", a2.tbin("fsub", m_pr, m_nw))
    pf32 = a2.tun("exp", a2.tbin("fsub", s_in, a2.tbroadcast(m_nw, (16, 16))))
    l_nw = a2.tfma(alph, l_pr, a2.treduce("sum", pf32, axis=1))
    p_bf = a2.tcvt(pf32, "bf16")

    a2.tstore(m2, m_nw, qr2, c0_2, nq2, c1_2, c1_2, c1_2)
    a2.tstore(l2, l_nw, qr2, c0_2, nq2, c1_2, c1_2, c1_2)
    a2.tstore(al2, alph, qr2, c0_2, nq2, c1_2, c1_2, c1_2)
    a2.tstore(p2, p_bf, qr2, c0_2, nq2, c16_2, c16_2, c1_2)

    # Stage 3: pv_matmul -> reads P_bf16 & V_pool[phys_page], writes O_part[B*16, 64] (f32) to GM
    a3 = PTOAuthor("pa_stage3_pv_matmul")
    p3 = a3.ptr_param("Pij", "bf16")             # [B*16, 16]
    vp3 = a3.ptr_param("VPool", "bf16")          # [NumPhysPages*16, 64]
    bt3 = a3.ptr_param("BlockTable", "i32")
    op3 = a3.ptr_param("OPart", "f32")           # [B*16, 64]
    blk3 = a3.scalar_param("BlkIdx", "i32")
    max_p3 = a3.scalar_param("MaxPages", "i32")
    nq3 = a3.scalar_param("NQRows", "i32")
    nvp3 = a3.scalar_param("NVPoolRows", "i32")

    c0_3, c1_3, c16_3, c64_3 = [a3.const_i32(v) for v in (0, 1, 16, 64)]
    b3 = a3.pid(0)
    dv3 = a3.pid(1)
    qr3 = a3.sbin("mul", b3, c16_3)
    dvc3 = a3.sbin("mul", dv3, c16_3)
    bt_off3 = a3.sbin("add", a3.sbin("mul", b3, max_p3), blk3)
    pp3 = a3.sload(a3.padd(bt3, bt_off3), "i32")
    vr3 = a3.sbin("mul", pp3, c16_3)

    pt3 = a3.tload(p3, (16, 16), "bf16", qr3, c0_3, nq3, c16_3, c16_3, c1_3, loc="Left")
    vt3 = a3.tload(vp3, (16, 16), "bf16", vr3, dvc3, nvp3, c64_3, c64_3, c1_3, loc="Right")
    op_tile = a3.tmatmul(pt3, vt3)
    a3.tstore(op3, op_tile, qr3, dvc3, nq3, c64_3, c64_3, c1_3)

    # Stage 4: online_update -> reads O_acc, O_part, alpha, l_vec; updates O_acc (and normalizes if is_last!=0)
    a4 = PTOAuthor("pa_stage4_online_update")
    oa4 = a4.ptr_param("OAcc", "f32")            # [B*16, 64]
    op4 = a4.ptr_param("OPart", "f32")           # [B*16, 64]
    al4 = a4.ptr_param("Alpha", "f32")           # [B*16, 1]
    l4 = a4.ptr_param("LVec", "f32")             # [B*16, 1]
    is_last4 = a4.scalar_param("IsLast", "i32")
    nq4 = a4.scalar_param("NQRows", "i32")

    c0_4, c1_4, c16_4, c64_4 = [a4.const_i32(v) for v in (0, 1, 16, 64)]
    b4 = a4.pid(0)
    dv4 = a4.pid(1)
    qr4 = a4.sbin("mul", b4, c16_4)
    dvc4 = a4.sbin("mul", dv4, c16_4)

    o_cur = a4.tload(oa4, (16, 16), "f32", qr4, dvc4, nq4, c64_4, c64_4, c1_4)
    o_add = a4.tload(op4, (16, 16), "f32", qr4, dvc4, nq4, c64_4, c64_4, c1_4)
    al_v = a4.tload(al4, (16, 1), "f32", qr4, c0_4, nq4, c1_4, c1_4, c1_4)
    o_upd = a4.tfma(o_cur, a4.tbroadcast(al_v, (16, 16)), o_add)

    cond_last = a4.scmp("ne", is_last4, c0_4)

    def norm_branch():
        lv = a4.tload(l4, (16, 1), "f32", qr4, c0_4, nq4, c1_4, c1_4, c1_4)
        inv_lv = a4.tun("rcp", lv)
        return [a4.tbin("fmul", o_upd, a4.tbroadcast(inv_lv, (16, 16)))]

    [o_out4] = a4.if_then(cond_last, norm_branch, lambda: [o_upd], [PTOType("f32", (16, 16), "Vec")])
    a4.tstore(oa4, o_out4, qr4, dvc4, nq4, c64_4, c64_4, c1_4)

    return a1.kernel, a2.kernel, a3.kernel, a4.kernel


def build_paged_attn_fused_online(head_dim: int = 64) -> PTOKernel:
    """Variant 2B: Fused Single-Kernel In-Tile Online-Softmax PagedAttention (0 intermediate HBM writes)."""
    assert head_dim == 64
    a = PTOAuthor("paged_attn_fused_online")
    p_q = a.ptr_param("Q", "bf16")               # [B*16, 64]
    p_kp = a.ptr_param("KPool", "bf16")          # [NumPhysPages*16, 64]
    p_vp = a.ptr_param("VPool", "bf16")          # [NumPhysPages*16, 64]
    p_bt = a.ptr_param("BlockTable", "i32")      # [B, MaxPages]
    p_out = a.ptr_param("Out", "f32")            # [B*16, 64]
    num_pages = a.scalar_param("NumPages", "i32")
    max_pages = a.scalar_param("MaxPages", "i32")
    nq_rows = a.scalar_param("NQRows", "i32")
    npool_rows = a.scalar_param("NPoolRows", "i32")
    sm_scale = a.scalar_param("SmScale", "f32")

    c0, c1, c16, c32, c48, c64 = [a.const_i32(v) for v in (0, 1, 16, 32, 48, 64)]
    b_id = a.pid(0)
    dv_id = a.pid(1)
    qr0 = a.sbin("mul", b_id, c16)
    dvc0 = a.sbin("mul", dv_id, c16)
    bt_row_base = a.sbin("mul", b_id, max_pages)

    scale_t = a.texpands((16, 16), sm_scale)
    m_init = a.const_tile((16, 1), -1.0e30, "f32")
    l_init = a.const_tile((16, 1), 0.0, "f32")
    o_init = a.const_tile((16, 16), 0.0, "f32")

    def page_body(blk: PTOValue, state: List[PTOValue]) -> List[PTOValue]:
        m_prev, l_prev, o_prev = state
        phys_page = a.sload(a.padd(p_bt, a.sbin("add", bt_row_base, blk)), "i32")
        pr0 = a.sbin("mul", phys_page, c16)

        acc_s = None
        for coff in (c0, c16, c32, c48):
            kt = a.ttrans(a.tload(p_kp, (16, 16), "bf16", pr0, coff, npool_rows, c64, c64, c1, loc="Vec"))
            qt = a.tload(p_q, (16, 16), "bf16", qr0, coff, nq_rows, c64, c64, c1, loc="Left")
            acc_s = a.tmatmul(qt, kt) if acc_s is None else a.tmatmul_acc(acc_s, qt, kt)

        s_vec = a.tbin("fmul", a.treshape(acc_s, (16, 16)), scale_t)
        m_cur = a.treduce("max", s_vec, axis=1)
        m_new = a.tbin("fmax", m_prev, m_cur)
        alpha = a.tun("exp", a.tbin("fsub", m_prev, m_new))
        p_f32 = a.tun("exp", a.tbin("fsub", s_vec, a.tbroadcast(m_new, (16, 16))))
        l_new = a.tfma(alpha, l_prev, a.treduce("sum", p_f32, axis=1))

        # Match Stage 3 + Stage 4 rounding order bit-for-bit: O_next = O_prev * alpha + (P_bf16 @ V_page)
        p_bf16 = a.tcvt(p_f32, "bf16")
        vt = a.tload(p_vp, (16, 16), "bf16", pr0, dvc0, npool_rows, c64, c64, c1, loc="Right")
        o_part = a.treshape(a.tmatmul(p_bf16, vt), (16, 16))
        o_next = a.tfma(o_prev, a.tbroadcast(alpha, (16, 16)), o_part)
        return [m_new, l_new, o_next]

    _, l_fin, o_fin = a.for_range(c0, num_pages, c1, [m_init, l_init, o_init], page_body)
    inv_l = a.tun("rcp", l_fin)
    o_norm = a.tbin("fmul", o_fin, a.tbroadcast(inv_l, (16, 16)))
    a.tstore(p_out, o_norm, qr0, dvc0, nq_rows, c64, c64, c1)
    return a.kernel


def build_paged_attn_fused_multiacc(head_dim: int = 64) -> PTOKernel:
    """Variant 2C: Co-Designed Multi-Accumulator Single-QK Fused PagedAttention (grid = B x 1).

    Holds O_0..O_2 in hardware Matrix Accumulators a1..a3 (0 VRF cost!) and O_3 in 16 VRF regs,
    computing QK^T and Online Softmax once per KV page with zero intermediate HBM writes!
    """
    assert head_dim == 64
    a = PTOAuthor("paged_attn_fused_multiacc")
    p_q = a.ptr_param("Q", "bf16")
    p_kp = a.ptr_param("KPool", "bf16")
    p_vp = a.ptr_param("VPool", "bf16")
    p_bt = a.ptr_param("BlockTable", "i32")
    p_out = a.ptr_param("Out", "f32")
    num_pages = a.scalar_param("NumPages", "i32")
    max_pages = a.scalar_param("MaxPages", "i32")
    nq_rows = a.scalar_param("NQRows", "i32")
    npool_rows = a.scalar_param("NPoolRows", "i32")
    sm_scale = a.scalar_param("SmScale", "f32")

    c0, c1, c16, c32, c48, c64 = [a.const_i32(v) for v in (0, 1, 16, 32, 48, 64)]
    b_id = a.pid(0)
    qr0 = a.sbin("mul", b_id, c16)
    bt_row_base = a.sbin("mul", b_id, max_pages)

    scale_t = a.texpands((16, 16), sm_scale)
    m_init = a.const_tile((16, 1), -1.0e30, "f32")
    l_init = a.const_tile((16, 1), 0.0, "f32")
    o0_init = a.const_tile((16, 16), 0.0, "f32")
    o1_init = a.const_tile((16, 16), 0.0, "f32")
    o2_init = a.const_tile((16, 16), 0.0, "f32")
    o3_init = a.const_tile((16, 16), 0.0, "f32")

    def page_body(blk: PTOValue, state: List[PTOValue]) -> List[PTOValue]:
        m_prev, l_prev, o0, o1, o2, o3 = state
        phys_page = a.sload(a.padd(p_bt, a.sbin("add", bt_row_base, blk)), "i32")
        pr0 = a.sbin("mul", phys_page, c16)

        acc_s = None
        for coff in (c0, c16, c32, c48):
            kt = a.ttrans(a.tload(p_kp, (16, 16), "bf16", pr0, coff, npool_rows, c64, c64, c1, loc="Vec"))
            qt = a.tload(p_q, (16, 16), "bf16", qr0, coff, nq_rows, c64, c64, c1, loc="Left")
            acc_s = a.tmatmul(qt, kt) if acc_s is None else a.tmatmul_acc(acc_s, qt, kt)

        s_vec = a.tbin("fmul", a.treshape(acc_s, (16, 16)), scale_t)
        m_cur = a.treduce("max", s_vec, axis=1)
        m_new = a.tbin("fmax", m_prev, m_cur)
        alpha = a.tun("exp", a.tbin("fsub", m_prev, m_new))
        p_f32 = a.tun("exp", a.tbin("fsub", s_vec, a.tbroadcast(m_new, (16, 16))))
        l_new = a.tfma(alpha, l_prev, a.treduce("sum", p_f32, axis=1))
        p_bf16 = a.tcvt(p_f32, "bf16")
        al_bc = a.tbroadcast(alpha, (16, 16))

        outs = []
        for o_prev_i, dv_off in ((o0, c0), (o1, c16), (o2, c32), (o3, c48)):
            vt = a.tload(p_vp, (16, 16), "bf16", pr0, dv_off, npool_rows, c64, c64, c1, loc="Right")
            o_part = a.treshape(a.tmatmul(p_bf16, vt), (16, 16))
            outs.append(a.tfma(o_prev_i, al_bc, o_part))
        return [m_new, l_new, outs[0], outs[1], outs[2], outs[3]]

    _, l_fin, o0_f, o1_f, o2_f, o3_f = a.for_range(
        c0, num_pages, c1, [m_init, l_init, o0_init, o1_init, o2_init, o3_init], page_body
    )
    inv_l_bc = a.tbroadcast(a.tun("rcp", l_fin), (16, 16))
    for o_f, dv_off in ((o0_f, c0), (o1_f, c16), (o2_f, c32), (o3_f, c48)):
        a.tstore(p_out, a.tbin("fmul", o_f, inv_l_bc), qr0, dv_off, nq_rows, c64, c64, c1)
    return a.kernel


# =============================================================================
# 4. Suite 3: DeepSeek Predicated MoE FP8 Expert Block (Router + Predicated FFN + Combine)
# =============================================================================
def build_moe_router_topk2() -> PTOKernel:
    """Kernel 3A: DeepSeek MoE Router Softmax + 2D ArgMax Top-2 Selection + Weight Renormalization.

    Input: Logits[16, 16] (16 tokens x 16 experts, f32).
    Outputs: TopIdx[16, 2] (i32) and TopWeight[16, 2] (f32, normalized so w1 + w2 == 1).
    """
    a = PTOAuthor("moe_router_topk2")
    p_logits = a.ptr_param("Logits", "f32")      # [16, 16]
    p_idx1 = a.ptr_param("Idx1", "i32")          # [16, 1]
    p_idx2 = a.ptr_param("Idx2", "i32")          # [16, 1]
    p_w1 = a.ptr_param("W1", "f32")              # [16, 1]
    p_w2 = a.ptr_param("W2", "f32")              # [16, 1]

    c0, c1, c16 = [a.const_i32(v) for v in (0, 1, 16)]
    logits = a.tload(p_logits, (16, 16), "f32", c0, c0, c16, c16, c16, c1)

    # Row-wise Softmax over E=16 experts
    m_row = a.treduce("max", logits, axis=1)
    ex = a.tun("exp", a.tbin("fsub", logits, a.tbroadcast(m_row, (16, 16))))
    s_row = a.treduce("sum", ex, axis=1)
    probs = a.tbin("fmul", ex, a.tbroadcast(a.tun("rcp", s_row), (16, 16)))

    # Top-1 expert via 2D TARGREDUCE_MAX(axis=1)
    col_ids = a.tbroadcast(a.texpand_dims(a.tci(16), axis=0), (16, 16))
    v1, idx1 = a.targreduce("argmax", probs, col_ids, axis=1)

    # Mask out Top-1 expert with -1.0 and select Top-2 expert
    is_top1 = a.tcmp("eq", col_ids, a.tbroadcast(idx1, (16, 16)), is_float=False)
    neg_one = a.const_tile((16, 16), -1.0, "f32")
    masked_probs = a.tsel(is_top1, neg_one, probs)
    v2, idx2 = a.targreduce("argmax", masked_probs, col_ids, axis=1)

    # DeepSeek Top-K weight renormalization: w_k = v_k / (v1 + v2)
    inv_sum = a.tun("rcp", a.tbin("fadd", v1, v2))
    w1 = a.tbin("fmul", v1, inv_sum)
    w2 = a.tbin("fmul", v2, inv_sum)

    a.tstore(p_idx1, idx1, c0, c0, c16, c1, c1, c1)
    a.tstore(p_idx2, idx2, c0, c0, c16, c1, c1, c1)
    a.tstore(p_w1, w1, c0, c0, c16, c1, c1, c1)
    a.tstore(p_w2, w2, c0, c0, c16, c1, c1, c1)
    return a.kernel


def build_moe_expert_swiglu_dynfp8_ffn(predicated: bool = True) -> PTOKernel:
    """Kernel 3B: DeepSeek MoE Expert FP8 E4M3 FFN with Fused SwiGLU & In-Register Dynamic FP8 Quantization.

    Grid: (E=16,) -> pid_x = expert_id (0..15) across the 3 R42 cores.
    Shapes per expert:
      - X_exp:   [16, 64] e4m3  (dispatched expert input rows; rows >= recv_count[e] are masked)
      - W_gate:  [E*64, 16] e4m3 (k32 m.mma.dp.async.k32.e4m3, 64 MAC/cycle/core!)
      - W_up:    [E*64, 16] e4m3
      - Fused SwiGLU -> H_f32[16, 16] -> Per-Row amax Dynamic Quantization -> H_q[16, 16] e4m3 IN VRF!
      - W_down:  [E*16, 64] e4m3 (in-register H_q @ W_down + per-row deq_scale * valid_row_mask)
      - Y_exp:   [E*16, 64] f32
    When `predicated=True`, `pto.if (recv_count[e] > 0)` skips inactive experts on-device without host sync!
    """
    kname = "moe_expert_ffn_fp8_predicated" if predicated else "moe_expert_ffn_fp8_static"
    a = PTOAuthor(kname)
    p_x = a.ptr_param("XExp", "e4m3")            # [E*16, 64]
    p_wg = a.ptr_param("WGate", "e4m3")          # [E*64, 16]
    p_wu = a.ptr_param("WUp", "e4m3")            # [E*64, 16]
    p_wd = a.ptr_param("WDown", "e4m3")          # [E*16, 64]
    p_cnt = a.ptr_param("RecvCount", "i32")      # [E]
    p_y = a.ptr_param("YExp", "f32")             # [E*16, 64]

    c0, c1, c16, c32, c48, c64, c256, c1024 = [a.const_i32(v) for v in (0, 1, 16, 32, 48, 64, 256, 1024)]
    e_id = a.pid(0)
    cnt = a.sload(a.padd(p_cnt, e_id), "i32")

    def compute_expert() -> List[PTOValue]:
        xr0 = a.sbin("mul", e_id, c16)
        wr0 = a.sbin("mul", e_id, c64)
        wdr0 = a.sbin("mul", e_id, c16)

        # 1. Gate GEMM: X[16, 64] @ W_gate[64, 16] via two k32 E4M3 DP4 steps (interleaved loads -> <36 VRF regs!)
        x0 = a.tload(p_x, (16, 32), "e4m3", xr0, c0, c256, c64, c64, c1, loc="Left")
        wg0 = a.tload(p_wg, (32, 16), "e4m3", wr0, c0, c1024, c16, c16, c1, loc="Right")
        g_acc0 = a.tmatmul(x0, wg0)
        x1 = a.tload(p_x, (16, 32), "e4m3", xr0, c32, c256, c64, c64, c1, loc="Left")
        wg1 = a.tload(p_wg, (32, 16), "e4m3", a.sbin("add", wr0, c32), c0, c1024, c16, c16, c1, loc="Right")
        g_vec = a.treshape(a.tmatmul_acc(g_acc0, x1, wg1), (16, 16))

        # SiLU(G) = G / (1 + exp(-G)) (streaming fdiv frees G & denom row-by-row -> 51/64 VRF regs!)
        one = a.const_tile((16, 16), 1.0, "f32")
        denom = a.tbin("fadd", one, a.tun("exp", a.tun("neg", g_vec)))
        silu_g = a.tbin("fdiv", g_vec, denom)

        # 2. Up GEMM: X[16, 64] @ W_up[64, 16] (interleaved loads -> 50/64 VRF regs!) -> Fused SwiGLU H_f32 = silu(G) * U
        x0_u = a.tload(p_x, (16, 32), "e4m3", xr0, c0, c256, c64, c64, c1, loc="Left")
        wu0 = a.tload(p_wu, (32, 16), "e4m3", wr0, c0, c1024, c16, c16, c1, loc="Right")
        u_acc0 = a.tmatmul(x0_u, wu0)
        x1_u = a.tload(p_x, (16, 32), "e4m3", xr0, c32, c256, c64, c64, c1, loc="Left")
        wu1 = a.tload(p_wu, (32, 16), "e4m3", a.sbin("add", wr0, c32), c0, c1024, c16, c16, c1, loc="Right")
        u_vec = a.treshape(a.tmatmul_acc(u_acc0, x1_u, wu1), (16, 16))
        h_f32 = a.tbin("fmul", silu_g, u_vec)

        # 3. Fused Per-Row Dynamic FP8 E4M3 Quantization in VRF (0 HBM spill!)
        amax = a.treduce("max", a.tun("abs", h_f32), axis=1)                # [16, 1]
        amax_safe = a.tbin("fmax", amax, a.const_tile((16, 1), 1e-6, "f32"))
        inv_448 = a.const_tile((16, 1), 1.0 / 448.0, "f32")
        deq_scale = a.tbin("fmul", amax_safe, inv_448)                      # [16, 1]
        q_scale = a.tun("rcp", deq_scale)                                   # [16, 1]
        h_q = a.tcvt(a.tbin("fmul", h_f32, a.tbroadcast(q_scale, (16, 16))), "e4m3")

        # Mask out padding rows >= cnt so inactive token rows write exact 0.0f
        row_ids = a.texpand_dims(a.tci(16), axis=1)                         # [16, 1]
        cnt_col = a.texpands((16, 1), cnt)
        valid_r = a.tcmp("slt", row_ids, cnt_col, is_float=False)           # [16, 1]
        deq_masked = a.tsel(valid_r, deq_scale, a.const_tile((16, 1), 0.0, "f32"))

        # 4. Down (W2) FP8 E4M3 GEMM (H_q packed directly from VRF into MMA window!) + Dequant
        for n_off in (c0, c16, c32, c48):
            wd_n = a.tload(p_wd, (16, 16), "e4m3", wdr0, n_off, c256, c64, c64, c1, loc="Right")
            y_raw = a.treshape(a.tmatmul(h_q, wd_n), (16, 16))
            y_deq = a.tbin("fmul", y_raw, a.tbroadcast(deq_masked, (16, 16)))
            a.tstore(p_y, y_deq, xr0, n_off, c256, c64, c64, c1)
        return []

    if predicated:
        is_active = a.scmp("sgt", cnt, c0)
        a.if_then(is_active, compute_expert)
    else:
        compute_expert()
    return a.kernel


def build_moe_topk2_combine() -> PTOKernel:
    """Kernel 3C: MoE Top-2 Expert Output Gather & Weighted Combine.

    Grid: (4,) over the 4 column chunks (16 cols each) of hidden dim H=64 for M=16 tokens.
    For each token t in 0..15:
      Out[t, 16c:16c+16] = w1[t] * YExp[idx1[t], slot1[t], 16c:16c+16]
                         + w2[t] * YExp[idx2[t], slot2[t], 16c:16c+16]
    """
    a = PTOAuthor("moe_topk2_combine")
    p_yexp = a.ptr_param("YExp", "f32")          # [E*16, 64] flattened
    p_row1 = a.ptr_param("ExpRow1", "i32")       # [16] = idx1[t]*16 + slot1[t]
    p_row2 = a.ptr_param("ExpRow2", "i32")       # [16] = idx2[t]*16 + slot2[t]
    p_w1 = a.ptr_param("W1", "f32")              # [16, 1]
    p_w2 = a.ptr_param("W2", "f32")              # [16, 1]
    p_out = a.ptr_param("Out", "f32")            # [16, 64]

    c0, c1, c16, c64 = [a.const_i32(v) for v in (0, 1, 16, 64)]
    col_blk = a.pid(0)
    c_off = a.sbin("mul", col_blk, c16)

    t_iota = a.tci(16)
    r1_1d = a.tgather(a.padd(p_row1, t_iota), "i32")
    w1 = a.tload(p_w1, (16, 1), "f32", c0, c0, c16, c1, c1, c1)
    cols1 = a.tbroadcast(a.texpand_dims(a.tbin("add", a.texpands((16,), c_off), a.tci(16)), axis=0), (16, 16))
    s64_1 = a.const_tile((16, 16), 64, "i32")
    offs1 = a.tbin("add", a.tbin("mul", a.tbroadcast(a.texpand_dims(r1_1d, axis=1), (16, 16)), s64_1), cols1)
    y1_w = a.tbin("fmul", a.tgather(a.padd(p_yexp, offs1), "f32"), a.tbroadcast(w1, (16, 16)))

    r2_1d = a.tgather(a.padd(a.ptr_param if False else p_row2, a.tci(16)), "i32")
    w2 = a.tload(p_w2, (16, 1), "f32", c0, c0, c16, c1, c1, c1)
    cols2 = a.tbroadcast(a.texpand_dims(a.tbin("add", a.texpands((16,), c_off), a.tci(16)), axis=0), (16, 16))
    s64_2 = a.const_tile((16, 16), 64, "i32")
    offs2 = a.tbin("add", a.tbin("mul", a.tbroadcast(a.texpand_dims(r2_1d, axis=1), (16, 16)), s64_2), cols2)
    y2 = a.tgather(a.padd(p_yexp, offs2), "f32")
    combined = a.tfma(y2, a.tbroadcast(w2, (16, 16)), y1_w)
    a.tstore(p_out, combined, c0, c_off, c16, c64, c64, c1)
    return a.kernel


# =============================================================================
# 5. Dual-Path Runner (L0 PTO __CPU_SIM + L1 R42 3-Core SystemC CA) & SOL Analyzer
# =============================================================================
def compile_pto_to_r42(kernel: PTOKernel, out_dir: str) -> Tuple[str, Dict[str, Any]]:
    bfn, sig = lower_pto_to_tnca(kernel)
    art = os.path.join(out_dir, f"{kernel.name}.tnca")
    cr = compile_aot(
        bfn, kernel_name=kernel.name, signature=sig, source_kind="tnca-ir",
        profile="core-r42", options={"opt_level": 2}, output=art,
    )
    return art, cr.report


def alloc_upload(sess: Session, tensor: torch.Tensor, name: str):
    raw = bytes(tensor.contiguous().view(torch.uint8).reshape(-1).tolist())
    buf = sess.allocate(max(len(raw), 64), name=name)
    sess.upload(buf, raw)
    return buf


def download_like(sess: Session, buf: Any, template: torch.Tensor) -> torch.Tensor:
    nbytes = template.numel() * template.element_size()
    out_bytes = sess.download(buf, nbytes)
    out_u8 = torch.tensor(list(out_bytes), dtype=torch.uint8)
    return out_u8.view(template.dtype).reshape(template.shape).clone()


def compute_r42_sol(
    macs: int,
    vec_fp_ops: int,
    sfu_ops: int,
    mem_bytes: int,
    dtype: str,
    active_cores: int = 3,
) -> Dict[str, Any]:
    """R42 100 MHz 3-Core U280 Speed-of-Light (SOL) lower bounds (cycles).

    Reports BOTH:
      1. Strict ArchBench SOL (`archbench/bounds.py`: MACs across MMA+Vector, transcendentals >= 1 FP op,
         bytes across active core NoC/LSU ports at 16 B/cycle/core, max 48 B/cycle for 3 cores);
      2. Microarchitectural SFU-aware SOL (adding R42's 27-cycle/16-lane SFU occupancy ceiling).
    """
    mma_per_core = 64.0 if dtype == "e4m3" else 32.0
    vec_per_core = 16.0
    sfu_per_core = 16.0 / 27.0
    mem_per_core = 16.0  # r42-u280-ro32-cycle.cfg: noc_bytes_per_cycle=16

    mma_tot = active_cores * mma_per_core
    vec_tot = active_cores * vec_per_core
    sfu_tot = active_cores * sfu_per_core
    mem_tot = active_cores * mem_per_core

    other_fp = vec_fp_ops + sfu_ops
    cyc_compute_strict = max((macs + other_fp) / (mma_tot + vec_tot), other_fp / vec_tot) if (macs + other_fp) > 0 else 0.0
    cyc_mem = mem_bytes / mem_tot if mem_bytes > 0 else 0.0
    sol_strict = max(cyc_compute_strict, cyc_mem)
    bind_strict = "compute" if cyc_compute_strict >= cyc_mem else "memory"

    cyc_mma = macs / mma_tot
    cyc_vec = vec_fp_ops / vec_tot
    cyc_sfu = sfu_ops / sfu_tot
    uarch_terms = {"mma": cyc_mma, "vec_fp": cyc_vec, "sfu": cyc_sfu, "mem_noc": cyc_mem}
    bind_uarch = max(uarch_terms, key=uarch_terms.get)
    sol_uarch = uarch_terms[bind_uarch]

    return {
        "active_cores": active_cores,
        "sol_strict_cycles": round(sol_strict, 1),
        "binding_strict": bind_strict,
        "sol_uarch_cycles": round(sol_uarch, 1),
        "binding_uarch": bind_uarch,
        "terms_cycles": {k: round(v, 1) for k, v in uarch_terms.items()},
    }


def main():
    os.environ.setdefault("TNCA_TLM_BINARY", "/ca/build/tnca-chip")
    os.environ.setdefault(
        "TNCA_TLM_CONFIG",
        str(REPO_ROOT / "tools" / "performance_harness" / "systemc" / "configs" / "r42-u280-ro32-cycle.cfg"),
    )
    tlm_backend.register()
    torch.manual_seed(2026)

    runner = PTOCpuSimRunner()
    report_rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="bench_ds_pypto_") as td:
        print("=" * 108)
        print("TritonChip PTO-ISA x R42 3-Core SystemC CA — DeepSeek & PyPTO End-to-End Benchmark Suite")
        print("=" * 108)

        # =====================================================================
        # SUITE 1A: DeepSeek MLA Fused KV Latent RMSNorm + RoPE + Paged Write
        # =====================================================================
        k_mla_prep = build_mla_rmsnorm_rope_cache_write(d_c=64, d_r_half=16)
        art_mla_prep, rep_mla_prep = compile_pto_to_r42(k_mla_prep, td)

        n_tok = 48  # 3 tiles of 16 tokens across 3 R42 cores!
        max_slots = 96
        kv_lat_in = (torch.randn(n_tok, 64) * 0.5).to(torch.bfloat16)
        gamma = torch.randn(1, 64, dtype=torch.float32) * 0.2 + 1.0
        k_pe_in = (torch.randn(n_tok, 32) * 0.5).to(torch.bfloat16)
        angles = torch.randn(n_tok, 16, dtype=torch.float32)
        cos_t, sin_t = torch.cos(angles), torch.sin(angles)
        slots = torch.randperm(max_slots, dtype=torch.int32)[:n_tok].contiguous()

        ckv_a = torch.zeros(max_slots, 64, dtype=torch.bfloat16)
        kpe_a = torch.zeros(max_slots, 32, dtype=torch.bfloat16)
        runner.launch(k_mla_prep, (3,), [kv_lat_in, gamma, k_pe_in, cos_t, sin_t, slots, ckv_a, kpe_a, n_tok])
        ckv_a.zero_(); kpe_a.zero_()
        info_1a = runner.launch(k_mla_prep, (3,), [kv_lat_in, gamma, k_pe_in, cos_t, sin_t, slots, ckv_a, kpe_a, n_tok])

        with Session(profile="core-r42", backend="systemc-tlm-grid", physical_grid=True) as sess:
            mod = sess.load(art_mla_prep)
            b_lat = alloc_upload(sess, kv_lat_in, "KVLatIn")
            b_gam = alloc_upload(sess, gamma, "Gamma")
            b_kpe = alloc_upload(sess, k_pe_in, "KPeIn")
            b_cos = alloc_upload(sess, cos_t, "Cos")
            b_sin = alloc_upload(sess, sin_t, "Sin")
            b_sl = alloc_upload(sess, slots, "Slots")
            b_ckv = alloc_upload(sess, torch.zeros_like(ckv_a), "CKVCache")
            b_kpec = alloc_upload(sess, torch.zeros_like(kpe_a), "KPeCache")
            t0 = time.perf_counter()
            ev = sess.submit(mod, {
                "KVLatIn": b_lat, "Gamma": b_gam, "KPeIn": b_kpe, "Cos": b_cos, "Sin": b_sin,
                "Slots": b_sl, "CKVCache": b_ckv, "KPeCache": b_kpec, "NTok": n_tok,
            }, grid=(3, 1, 1))
            sess.wait(ev)
            ca_s_1a = time.perf_counter() - t0
            ckv_b = download_like(sess, b_ckv, ckv_a)
            kpe_b = download_like(sess, b_kpec, kpe_a)
            rec_1a = sess.dev.launches[-1]
            cyc_1a = int(ev.device_cycles or rec_1a["cycles"])

        # PyTorch FP32 reference check on active slots
        x_f = kv_lat_in.float()
        ref_ckv = (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
        ke_f, ko_f = k_pe_in[:, :16].float(), k_pe_in[:, 16:].float()
        ref_kpe = torch.cat([(ke_f * cos_t - ko_f * sin_t).to(torch.bfloat16),
                             (ko_f * cos_t + ke_f * sin_t).to(torch.bfloat16)], dim=-1)
        bd_1a_ckv, tot_1a_ckv, err_1a_ckv = raw_bit_diff(ckv_a, ckv_b)
        bd_1a_kpe, tot_1a_kpe, err_1a_kpe = raw_bit_diff(kpe_a, kpe_b)
        ref_err_1a = max(
            (ckv_a[slots.long()].float() - ref_ckv.float()).abs().max().item(),
            (kpe_a[slots.long()].float() - ref_kpe.float()).abs().max().item(),
        )
        bytes_1a = n_tok * (64 * 2 + 32 * 2 + 32 * 4 + 4 + 64 * 2 + 32 * 2) + 64 * 4
        sol_1a = compute_r42_sol(
            macs=0, vec_fp_ops=n_tok * (64 * 5 + 16 * 6), sfu_ops=n_tok * 1,
            mem_bytes=bytes_1a, dtype="bf16", active_cores=3,
        )
        report_rows.append({
            "suite": "1. DeepSeek MLA",
            "kernel": "1A mla_rmsnorm_rope_cache_write",
            "grid": "3x1",
            "bit_diff": f"{bd_1a_ckv + bd_1a_kpe}/{tot_1a_ckv + tot_1a_kpe}",
            "ref_max_err": ref_err_1a,
            "pto_l0_ms": round(info_1a["run_s"] * 1000.0, 3),
            "r42_ca_ms": round(ca_s_1a * 1000.0, 2),
            "r42_cycles": cyc_1a,
            "code_bytes": rep_mla_prep["code_bytes"],
            "eta_strict_pct": round(100.0 * sol_1a["sol_strict_cycles"] / cyc_1a, 2),
            "eta_uarch_pct": round(100.0 * sol_1a["sol_uarch_cycles"] / cyc_1a, 2),
            "sol": sol_1a,
            "pto_ops": k_mla_prep.op_histogram(),
        })

        # =====================================================================
        # SUITE 1B: DeepSeek MLA Matrix-Absorbed Attention Decode
        # =====================================================================
        k_mla_attn = build_mla_absorbed_attention_decode(d_c=64, d_r=32)
        art_mla_attn, rep_mla_attn = compile_pto_to_r42(k_mla_attn, td)

        B_mla, S_mla = 3, 128  # 3 decode sequences x 16 query heads x S_kv=128 compressed KV cache
        sm_scale_mla = 1.0 / math.sqrt(64.0 + 32.0)
        q_nope = (torch.randn(B_mla * 16, 64) * 0.4).to(torch.bfloat16)
        q_pe = (torch.randn(B_mla * 16, 32) * 0.4).to(torch.bfloat16)
        c_kv_cache = (torch.randn(B_mla * S_mla, 64) * 0.4).to(torch.bfloat16)
        k_pe_cache = (torch.randn(B_mla * S_mla, 32) * 0.4).to(torch.bfloat16)
        out_mla_a = torch.zeros(B_mla * 16, 64, dtype=torch.float32)

        mla_args = [q_nope, q_pe, c_kv_cache, k_pe_cache, out_mla_a, S_mla, B_mla * 16, B_mla * S_mla, sm_scale_mla]
        runner.launch(k_mla_attn, (B_mla, 4), mla_args)
        out_mla_a.zero_()
        info_1b = runner.launch(k_mla_attn, (B_mla, 4), mla_args)

        with Session(profile="core-r42", backend="systemc-tlm-grid", physical_grid=True) as sess:
            mod = sess.load(art_mla_attn)
            b_qn = alloc_upload(sess, q_nope, "QNope")
            b_qp = alloc_upload(sess, q_pe, "QPe")
            b_ck = alloc_upload(sess, c_kv_cache, "CKVCache")
            b_kp = alloc_upload(sess, k_pe_cache, "KPeCache")
            b_om = alloc_upload(sess, torch.zeros_like(out_mla_a), "OutLat")
            t0 = time.perf_counter()
            ev = sess.submit(mod, {
                "QNope": b_qn, "QPe": b_qp, "CKVCache": b_ck, "KPeCache": b_kp, "OutLat": b_om,
                "SKv": S_mla, "NQRows": B_mla * 16, "NKvRows": B_mla * S_mla, "SmScale": sm_scale_mla,
            }, grid=(B_mla, 4, 1))
            sess.wait(ev)
            ca_s_1b = time.perf_counter() - t0
            out_mla_b = download_like(sess, b_om, out_mla_a)
            cyc_1b = int(ev.device_cycles or sess.dev.launches[-1]["cycles"])

        # PyTorch MLA reference
        qn_3 = q_nope.view(B_mla, 16, 64).float()
        qp_3 = q_pe.view(B_mla, 16, 32).float()
        ck_3 = c_kv_cache.view(B_mla, S_mla, 64).float()
        kp_3 = k_pe_cache.view(B_mla, S_mla, 32).float()
        scores_ref = (torch.bmm(qn_3, ck_3.transpose(1, 2)) + torch.bmm(qp_3, kp_3.transpose(1, 2))) * sm_scale_mla
        probs_ref = torch.softmax(scores_ref, dim=-1).to(torch.bfloat16).float()
        ref_mla = torch.bmm(probs_ref, ck_3).reshape(B_mla * 16, 64)

        bd_1b, tot_1b, _ = raw_bit_diff(out_mla_a, out_mla_b)
        ref_err_1b = (out_mla_a - ref_mla).abs().max().item()
        # Algorithmic demand of MLA decode (B=3, H=16, S_kv=128, d_c=64, d_r=32, single-QK true demand!):
        macs_1b = B_mla * 16 * S_mla * ((64 + 32) + 64)  # QK (96) + PV (64)
        sfu_1b = B_mla * 1 * (S_mla // 16) * (16 + 256) + B_mla * 16  # True single-QK SFU demand!
        vec_1b = B_mla * 1 * (S_mla // 16) * (256 * 7)
        bytes_1b = B_mla * (16 * 96 * 2 + S_mla * 96 * 2 + 16 * 64 * 4)
        sol_1b = compute_r42_sol(macs=macs_1b, vec_fp_ops=vec_1b, sfu_ops=sfu_1b, mem_bytes=bytes_1b, dtype="bf16", active_cores=3)
        report_rows.append({
            "suite": "1. DeepSeek MLA",
            "kernel": "1B mla_absorbed_attn_split_dv (4x QK/SFU)",
            "grid": "3x4",
            "bit_diff": f"{bd_1b}/{tot_1b}",
            "ref_max_err": ref_err_1b,
            "pto_l0_ms": round(info_1b["run_s"] * 1000.0, 3),
            "r42_ca_ms": round(ca_s_1b * 1000.0, 2),
            "r42_cycles": cyc_1b,
            "code_bytes": rep_mla_attn["code_bytes"],
            "eta_strict_pct": round(100.0 * sol_1b["sol_strict_cycles"] / cyc_1b, 2),
            "eta_uarch_pct": round(100.0 * sol_1b["sol_uarch_cycles"] / cyc_1b, 2),
            "sol": sol_1b,
            "pto_ops": k_mla_attn.op_histogram(),
        })

        # 1C: Co-Designed Multi-Accumulator Single-QK MLA Decode (grid = 3x1)
        k_mla_ma = build_mla_absorbed_attention_multiacc(d_c=64, d_r=32)
        art_mla_ma, rep_mla_ma = compile_pto_to_r42(k_mla_ma, td)
        out_mla_1c_a = torch.zeros_like(out_mla_a)
        mla_1c_args = [q_nope, q_pe, c_kv_cache, k_pe_cache, out_mla_1c_a, S_mla, B_mla * 16, B_mla * S_mla, sm_scale_mla]
        runner.launch(k_mla_ma, (B_mla,), mla_1c_args)
        out_mla_1c_a.zero_()
        info_1c = runner.launch(k_mla_ma, (B_mla,), mla_1c_args)
        with Session(profile="core-r42", backend="systemc-tlm-grid", physical_grid=True) as sess:
            mod1c = sess.load(art_mla_ma)
            b_qn = alloc_upload(sess, q_nope, "QNope")
            b_qp = alloc_upload(sess, q_pe, "QPe")
            b_ck = alloc_upload(sess, c_kv_cache, "CKVCache")
            b_kp = alloc_upload(sess, k_pe_cache, "KPeCache")
            b_om = alloc_upload(sess, torch.zeros_like(out_mla_1c_a), "OutLat")
            t0 = time.perf_counter()
            ev1c = sess.submit(mod1c, {
                "QNope": b_qn, "QPe": b_qp, "CKVCache": b_ck, "KPeCache": b_kp, "OutLat": b_om,
                "SKv": S_mla, "NQRows": B_mla * 16, "NKvRows": B_mla * S_mla, "SmScale": sm_scale_mla,
            }, grid=(B_mla, 1, 1))
            sess.wait(ev1c)
            ca_s_1c = time.perf_counter() - t0
            out_mla_1c_b = download_like(sess, b_om, out_mla_1c_a)
            cyc_1c = int(ev1c.device_cycles or sess.dev.launches[-1]["cycles"])
        bd_1c, tot_1c, _ = raw_bit_diff(out_mla_1c_a, out_mla_1c_b)
        bd_1b_vs_1c, _, _ = raw_bit_diff(out_mla_b, out_mla_1c_b)
        report_rows.append({
            "suite": "1. DeepSeek MLA",
            "kernel": f"1C mla_absorbed_attn_multiacc (1B==1C {bd_1b_vs_1c}/{tot_1c})",
            "grid": "3x1",
            "bit_diff": f"{bd_1c}/{tot_1c}",
            "ref_max_err": (out_mla_1c_a - ref_mla).abs().max().item(),
            "pto_l0_ms": round(info_1c["run_s"] * 1000.0, 3),
            "r42_ca_ms": round(ca_s_1c * 1000.0, 2),
            "r42_cycles": cyc_1c,
            "speedup_vs_split_dv": round(cyc_1b / cyc_1c, 2),
            "code_bytes": rep_mla_ma["code_bytes"],
            "eta_strict_pct": round(100.0 * sol_1b["sol_strict_cycles"] / cyc_1c, 2),
            "eta_uarch_pct": round(100.0 * sol_1b["sol_uarch_cycles"] / cyc_1c, 2),
            "sol": sol_1b,
            "pto_ops": k_mla_ma.op_histogram(),
        })

        # =====================================================================
        # SUITE 2: PyPTO PagedAttention — 2A Disaggregated 4-Stage vs 2B Fused
        # =====================================================================
        k_pa1, k_pa2, k_pa3, k_pa4 = build_paged_attn_disagg_4stage(head_dim=64)
        k_pa_fused = build_paged_attn_fused_online(head_dim=64)
        art_pa1, rep_pa1 = compile_pto_to_r42(k_pa1, td)
        art_pa2, rep_pa2 = compile_pto_to_r42(k_pa2, td)
        art_pa3, rep_pa3 = compile_pto_to_r42(k_pa3, td)
        art_pa4, rep_pa4 = compile_pto_to_r42(k_pa4, td)
        art_paf, rep_paf = compile_pto_to_r42(k_pa_fused, td)

        B_pa, num_pages, max_pages, pool_pages = 3, 8, 8, 64  # S_kv = 128 scattered across 64 physical pages!
        sm_scale_pa = 1.0 / math.sqrt(64.0)
        q_pa = (torch.randn(B_pa * 16, 64) * 0.4).to(torch.bfloat16)
        k_pool = (torch.randn(pool_pages * 16, 64) * 0.4).to(torch.bfloat16)
        v_pool = (torch.randn(pool_pages * 16, 64) * 0.4).to(torch.bfloat16)
        perm_pages = torch.randperm(pool_pages, dtype=torch.int32)[: B_pa * num_pages]
        block_table = perm_pages.view(B_pa, max_pages).contiguous()

        # --- Run 2A: Disaggregated 4-Stage Pipeline on L0 PTO __CPU_SIM ---
        s_gm_a = torch.zeros(B_pa * 16, 16, dtype=torch.float32)
        m_gm_a = torch.full((B_pa * 16, 1), -1.0e30, dtype=torch.float32)
        l_gm_a = torch.zeros(B_pa * 16, 1, dtype=torch.float32)
        al_gm_a = torch.zeros(B_pa * 16, 1, dtype=torch.float32)
        p_gm_a = torch.zeros(B_pa * 16, 16, dtype=torch.bfloat16)
        op_gm_a = torch.zeros(B_pa * 16, 64, dtype=torch.float32)
        oa_gm_a = torch.zeros(B_pa * 16, 64, dtype=torch.float32)

        # Warmup compile all 4 kernels
        runner.launch(k_pa1, (B_pa,), [q_pa, k_pool, block_table, s_gm_a, 0, max_pages, B_pa * 16, pool_pages * 16, sm_scale_pa])
        runner.launch(k_pa2, (B_pa,), [s_gm_a, m_gm_a, l_gm_a, al_gm_a, p_gm_a, B_pa * 16])
        runner.launch(k_pa3, (B_pa, 4), [p_gm_a, v_pool, block_table, op_gm_a, 0, max_pages, B_pa * 16, pool_pages * 16])
        runner.launch(k_pa4, (B_pa, 4), [oa_gm_a, op_gm_a, al_gm_a, l_gm_a, 0, B_pa * 16])

        m_gm_a.fill_(-1.0e30); l_gm_a.zero_(); oa_gm_a.zero_()
        t0_pa2a = time.perf_counter()
        for blk in range(num_pages):
            is_last = 1 if (blk == num_pages - 1) else 0
            runner.launch(k_pa1, (B_pa,), [q_pa, k_pool, block_table, s_gm_a, blk, max_pages, B_pa * 16, pool_pages * 16, sm_scale_pa])
            runner.launch(k_pa2, (B_pa,), [s_gm_a, m_gm_a, l_gm_a, al_gm_a, p_gm_a, B_pa * 16])
            runner.launch(k_pa3, (B_pa, 4), [p_gm_a, v_pool, block_table, op_gm_a, blk, max_pages, B_pa * 16, pool_pages * 16])
            runner.launch(k_pa4, (B_pa, 4), [oa_gm_a, op_gm_a, al_gm_a, l_gm_a, is_last, B_pa * 16])
        l0_ms_2a = (time.perf_counter() - t0_pa2a) * 1000.0

        # --- Run 2A: Disaggregated 4-Stage Pipeline on R42 3-Core SystemC CA (resident HBM session!) ---
        with Session(profile="core-r42", backend="systemc-tlm-grid", physical_grid=True) as sess:
            m1, m2, m3, m4 = sess.load(art_pa1), sess.load(art_pa2), sess.load(art_pa3), sess.load(art_pa4)
            bq = alloc_upload(sess, q_pa, "Q")
            bkp = alloc_upload(sess, k_pool, "KPool")
            bvp = alloc_upload(sess, v_pool, "VPool")
            bbt = alloc_upload(sess, block_table, "BlockTable")
            bs = alloc_upload(sess, torch.zeros_like(s_gm_a), "Sij")
            bm = alloc_upload(sess, torch.full((B_pa * 16, 1), -1.0e30, dtype=torch.float32), "MVec")
            bl = alloc_upload(sess, torch.zeros_like(l_gm_a), "LVec")
            bal = alloc_upload(sess, torch.zeros_like(al_gm_a), "Alpha")
            bp = alloc_upload(sess, torch.zeros_like(p_gm_a), "Pij")
            bop = alloc_upload(sess, torch.zeros_like(op_gm_a), "OPart")
            boa = alloc_upload(sess, torch.zeros_like(oa_gm_a), "OAcc")

            stage_cycles = [0, 0, 0, 0]
            t0 = time.perf_counter()
            for blk in range(num_pages):
                is_last = 1 if (blk == num_pages - 1) else 0
                e1 = sess.submit(m1, {"Q": bq, "KPool": bkp, "BlockTable": bbt, "Sij": bs, "BlkIdx": blk,
                                      "MaxPages": max_pages, "NQRows": B_pa * 16, "NKPoolRows": pool_pages * 16,
                                      "SmScale": sm_scale_pa}, grid=(B_pa, 1, 1))
                sess.wait(e1)
                stage_cycles[0] += int(e1.device_cycles or sess.dev.launches[-1]["cycles"])

                e2 = sess.submit(m2, {"Sij": bs, "MVec": bm, "LVec": bl, "Alpha": bal, "Pij": bp, "NQRows": B_pa * 16},
                                 grid=(B_pa, 1, 1))
                sess.wait(e2)
                stage_cycles[1] += int(e2.device_cycles or sess.dev.launches[-1]["cycles"])

                e3 = sess.submit(m3, {"Pij": bp, "VPool": bvp, "BlockTable": bbt, "OPart": bop, "BlkIdx": blk,
                                      "MaxPages": max_pages, "NQRows": B_pa * 16, "NVPoolRows": pool_pages * 16},
                                 grid=(B_pa, 4, 1))
                sess.wait(e3)
                stage_cycles[2] += int(e3.device_cycles or sess.dev.launches[-1]["cycles"])

                e4 = sess.submit(m4, {"OAcc": boa, "OPart": bop, "Alpha": bal, "LVec": bl, "IsLast": is_last,
                                      "NQRows": B_pa * 16}, grid=(B_pa, 4, 1))
                sess.wait(e4)
                stage_cycles[3] += int(e4.device_cycles or sess.dev.launches[-1]["cycles"])
            ca_s_2a = time.perf_counter() - t0
            oa_gm_b = download_like(sess, boa, oa_gm_a)
            cyc_2a = sum(stage_cycles)

        # --- Run 2B: Fused Single-Kernel In-Tile PagedAttention on L0 + R42 CA ---
        out_paf_a = torch.zeros(B_pa * 16, 64, dtype=torch.float32)
        paf_args = [q_pa, k_pool, v_pool, block_table, out_paf_a, num_pages, max_pages, B_pa * 16, pool_pages * 16, sm_scale_pa]
        runner.launch(k_pa_fused, (B_pa, 4), paf_args)
        out_paf_a.zero_()
        info_2b = runner.launch(k_pa_fused, (B_pa, 4), paf_args)

        with Session(profile="core-r42", backend="systemc-tlm-grid", physical_grid=True) as sess:
            mf = sess.load(art_paf)
            bq = alloc_upload(sess, q_pa, "Q")
            bkp = alloc_upload(sess, k_pool, "KPool")
            bvp = alloc_upload(sess, v_pool, "VPool")
            bbt = alloc_upload(sess, block_table, "BlockTable")
            bof = alloc_upload(sess, torch.zeros_like(out_paf_a), "Out")
            t0 = time.perf_counter()
            ev = sess.submit(mf, {
                "Q": bq, "KPool": bkp, "VPool": bvp, "BlockTable": bbt, "Out": bof,
                "NumPages": num_pages, "MaxPages": max_pages, "NQRows": B_pa * 16,
                "NPoolRows": pool_pages * 16, "SmScale": sm_scale_pa,
            }, grid=(B_pa, 4, 1))
            sess.wait(ev)
            ca_s_2b = time.perf_counter() - t0
            out_paf_b = download_like(sess, bof, out_paf_a)
            cyc_2b = int(ev.device_cycles or sess.dev.launches[-1]["cycles"])

        # PyTorch PagedAttention golden reference
        ref_pa_list = []
        for b in range(B_pa):
            pages = block_table[b].long()
            k_seq = k_pool.view(pool_pages, 16, 64)[pages].reshape(num_pages * 16, 64).float()
            v_seq = v_pool.view(pool_pages, 16, 64)[pages].reshape(num_pages * 16, 64).float()
            qb = q_pa[b * 16 : (b + 1) * 16].float()
            p_seq = torch.softmax((qb @ k_seq.T) * sm_scale_pa, dim=-1).to(torch.bfloat16).float()
            ref_pa_list.append(p_seq @ v_seq)
        ref_pa = torch.cat(ref_pa_list, dim=0)

        bd_2a, tot_2a, _ = raw_bit_diff(oa_gm_a, oa_gm_b)
        bd_2b, tot_2b, _ = raw_bit_diff(out_paf_a, out_paf_b)
        bd_disagg_vs_fused, _, _ = raw_bit_diff(oa_gm_b, out_paf_b)
        ref_err_2b = (out_paf_a - ref_pa).abs().max().item()

        S_pa = num_pages * 16
        macs_pa = B_pa * 16 * S_pa * (64 + 64)
        sfu_pa = B_pa * 1 * num_pages * (16 + 256) + B_pa * 16  # True single-QK algorithmic SFU demand!
        vec_pa = B_pa * 1 * num_pages * (256 * 7)
        bytes_pa = B_pa * (16 * 64 * 2 + S_pa * 128 * 2 + num_pages * 4 + 16 * 64 * 4)
        sol_pa = compute_r42_sol(macs=macs_pa, vec_fp_ops=vec_pa, sfu_ops=sfu_pa, mem_bytes=bytes_pa, dtype="bf16", active_cores=3)

        # --- Run 2C: Co-Designed Multi-Accumulator Single-QK Fused PagedAttention (grid = 3x1) ---
        k_pa_ma = build_paged_attn_fused_multiacc(head_dim=64)
        art_pama, rep_pama = compile_pto_to_r42(k_pa_ma, td)
        out_pama_a = torch.zeros_like(out_paf_a)
        pama_args = [q_pa, k_pool, v_pool, block_table, out_pama_a, num_pages, max_pages, B_pa * 16, pool_pages * 16, sm_scale_pa]
        runner.launch(k_pa_ma, (B_pa,), pama_args)
        out_pama_a.zero_()
        info_2c = runner.launch(k_pa_ma, (B_pa,), pama_args)

        with Session(profile="core-r42", backend="systemc-tlm-grid", physical_grid=True) as sess:
            mma = sess.load(art_pama)
            bq = alloc_upload(sess, q_pa, "Q")
            bkp = alloc_upload(sess, k_pool, "KPool")
            bvp = alloc_upload(sess, v_pool, "VPool")
            bbt = alloc_upload(sess, block_table, "BlockTable")
            boma = alloc_upload(sess, torch.zeros_like(out_pama_a), "Out")
            t0 = time.perf_counter()
            ev2c = sess.submit(mma, {
                "Q": bq, "KPool": bkp, "VPool": bvp, "BlockTable": bbt, "Out": boma,
                "NumPages": num_pages, "MaxPages": max_pages, "NQRows": B_pa * 16,
                "NPoolRows": pool_pages * 16, "SmScale": sm_scale_pa,
            }, grid=(B_pa, 1, 1))
            sess.wait(ev2c)
            ca_s_2c = time.perf_counter() - t0
            out_pama_b = download_like(sess, boma, out_pama_a)
            cyc_2c = int(ev2c.device_cycles or sess.dev.launches[-1]["cycles"])

        bd_2c, tot_2c, _ = raw_bit_diff(out_pama_a, out_pama_b)
        bd_2a_vs_2c, _, _ = raw_bit_diff(oa_gm_b, out_pama_b)
        host_launch_cyc = 405467  # r42-u280-ro32-cycle.cfg PCIe/XRT launch overhead

        report_rows.append({
            "suite": "2. PyPTO PagedAttention",
            "kernel": "2A paged_attn_disagg_4stage (32 launches)",
            "grid": "3x1..3x4",
            "bit_diff": f"{bd_2a}/{tot_2a}",
            "ref_max_err": (oa_gm_a - ref_pa).abs().max().item(),
            "pto_l0_ms": round(l0_ms_2a, 3),
            "r42_ca_ms": round(ca_s_2a * 1000.0, 2),
            "r42_cycles": cyc_2a,
            "r42_board_e2e_cycles": cyc_2a + 32 * host_launch_cyc,
            "stage_cycles": {"qk": stage_cycles[0], "softmax": stage_cycles[1], "pv": stage_cycles[2], "update": stage_cycles[3]},
            "code_bytes": sum(r["code_bytes"] for r in (rep_pa1, rep_pa2, rep_pa3, rep_pa4)),
            "eta_strict_pct": round(100.0 * sol_pa["sol_strict_cycles"] / cyc_2a, 2),
            "eta_uarch_pct": round(100.0 * sol_pa["sol_uarch_cycles"] / cyc_2a, 2),
            "sol": sol_pa,
        })
        report_rows.append({
            "suite": "2. PyPTO PagedAttention",
            "kernel": f"2B paged_attn_fused_split_dv (4x QK/SFU, 2A==2B {bd_disagg_vs_fused}/{tot_2b})",
            "grid": "3x4",
            "bit_diff": f"{bd_2b}/{tot_2b}",
            "ref_max_err": ref_err_2b,
            "pto_l0_ms": round(info_2b["run_s"] * 1000.0, 3),
            "r42_ca_ms": round(ca_s_2b * 1000.0, 2),
            "r42_cycles": cyc_2b,
            "r42_board_e2e_cycles": cyc_2b + 1 * host_launch_cyc,
            "speedup_vs_2a_device": round(cyc_2a / cyc_2b, 2),
            "code_bytes": rep_paf["code_bytes"],
            "eta_strict_pct": round(100.0 * sol_pa["sol_strict_cycles"] / cyc_2b, 2),
            "eta_uarch_pct": round(100.0 * sol_pa["sol_uarch_cycles"] / cyc_2b, 2),
            "sol": sol_pa,
            "pto_ops": k_pa_fused.op_histogram(),
        })
        report_rows.append({
            "suite": "2. PyPTO PagedAttention",
            "kernel": f"2C paged_attn_fused_multiacc (1x QK/SFU, 2A==2C {bd_2a_vs_2c}/{tot_2c})",
            "grid": "3x1",
            "bit_diff": f"{bd_2c}/{tot_2c}",
            "ref_max_err": (out_pama_a - ref_pa).abs().max().item(),
            "pto_l0_ms": round(info_2c["run_s"] * 1000.0, 3),
            "r42_ca_ms": round(ca_s_2c * 1000.0, 2),
            "r42_cycles": cyc_2c,
            "r42_board_e2e_cycles": cyc_2c + 1 * host_launch_cyc,
            "speedup_vs_2a_device": round(cyc_2a / cyc_2c, 2),
            "speedup_vs_2b_device": round(cyc_2b / cyc_2c, 2),
            "speedup_vs_2a_board_e2e": round((cyc_2a + 32 * host_launch_cyc) / (cyc_2c + host_launch_cyc), 2),
            "code_bytes": rep_pama["code_bytes"],
            "eta_strict_pct": round(100.0 * sol_pa["sol_strict_cycles"] / cyc_2c, 2),
            "eta_uarch_pct": round(100.0 * sol_pa["sol_uarch_cycles"] / cyc_2c, 2),
            "sol": sol_pa,
            "pto_ops": k_pa_ma.op_histogram(),
        })

        # =====================================================================
        # SUITE 3: DeepSeek Predicated MoE FP8 Expert Block (Router + FFN + Combine)
        # =====================================================================
        k_router = build_moe_router_topk2()
        k_moe_static = build_moe_expert_swiglu_dynfp8_ffn(predicated=False)
        k_moe_pred = build_moe_expert_swiglu_dynfp8_ffn(predicated=True)
        k_combine = build_moe_topk2_combine()

        art_router, rep_router = compile_pto_to_r42(k_router, td)
        art_mstat, rep_mstat = compile_pto_to_r42(k_moe_static, td)
        art_mpred, rep_mpred = compile_pto_to_r42(k_moe_pred, td)
        art_comb, rep_comb = compile_pto_to_r42(k_combine, td)

        # Realistic skewed decode routing: 16 tokens routed to 3 hot experts out of E=16 (81.25% expert sparsity!)
        M_tok, E_exp, H_dim, I_dim = 16, 16, 64, 16
        logits_moe = torch.randn(M_tok, E_exp, dtype=torch.float32) * 0.3 - 4.0
        hot_experts = [2, 7, 13]
        for t in range(M_tok):
            e_a = hot_experts[t % 3]
            e_b = hot_experts[(t + 1) % 3]
            logits_moe[t, e_a] += 6.5 + 0.1 * (t % 5)
            logits_moe[t, e_b] += 5.5 + 0.07 * (t % 4)

        # 3A: Router Top-2 on L0 + R42 CA
        idx1_a = torch.zeros(M_tok, 1, dtype=torch.int32)
        idx2_a = torch.zeros(M_tok, 1, dtype=torch.int32)
        w1_a = torch.zeros(M_tok, 1, dtype=torch.float32)
        w2_a = torch.zeros(M_tok, 1, dtype=torch.float32)
        runner.launch(k_router, (1,), [logits_moe, idx1_a, idx2_a, w1_a, w2_a])
        info_3a = runner.launch(k_router, (1,), [logits_moe, idx1_a, idx2_a, w1_a, w2_a])

        with Session(profile="core-r42", backend="systemc-tlm-grid", physical_grid=True) as sess:
            mr = sess.load(art_router)
            blg = alloc_upload(sess, logits_moe, "Logits")
            bi1 = alloc_upload(sess, torch.zeros_like(idx1_a), "Idx1")
            bi2 = alloc_upload(sess, torch.zeros_like(idx2_a), "Idx2")
            bw1 = alloc_upload(sess, torch.zeros_like(w1_a), "W1")
            bw2 = alloc_upload(sess, torch.zeros_like(w2_a), "W2")
            t0 = time.perf_counter()
            ev = sess.submit(mr, {"Logits": blg, "Idx1": bi1, "Idx2": bi2, "W1": bw1, "W2": bw2}, grid=(1, 1, 1))
            sess.wait(ev)
            ca_s_3a = time.perf_counter() - t0
            idx1_b = download_like(sess, bi1, idx1_a)
            idx2_b = download_like(sess, bi2, idx2_a)
            w1_b = download_like(sess, bw1, w1_a)
            w2_b = download_like(sess, bw2, w2_a)
            cyc_3a = int(ev.device_cycles or sess.dev.launches[-1]["cycles"])

        probs_pt = torch.softmax(logits_moe, dim=-1)
        top_v_pt, top_i_pt = torch.topk(probs_pt, k=2, dim=-1)
        top_w_pt = top_v_pt / top_v_pt.sum(dim=-1, keepdim=True)
        bd_3a = sum(raw_bit_diff(x, y)[0] for x, y in ((idx1_a, idx1_b), (idx2_a, idx2_b), (w1_a, w1_b), (w2_a, w2_b)))
        ref_err_3a = max(
            (w1_a.squeeze(-1) - top_w_pt[:, 0]).abs().max().item(),
            (w2_a.squeeze(-1) - top_w_pt[:, 1]).abs().max().item(),
        )
        assert torch.equal(idx1_a.squeeze(-1).long(), top_i_pt[:, 0]) and torch.equal(idx2_a.squeeze(-1).long(), top_i_pt[:, 1])

        sol_3a = compute_r42_sol(
            macs=0, vec_fp_ops=256 * 5, sfu_ops=256 + 32,
            mem_bytes=256 * 4 + 16 * 4 * 4, dtype="bf16", active_cores=1,
        )
        report_rows.append({
            "suite": "3. DeepSeek Predicated MoE",
            "kernel": "3A moe_router_topk2",
            "grid": "1x1",
            "bit_diff": f"{bd_3a}/64",
            "ref_max_err": ref_err_3a,
            "pto_l0_ms": round(info_3a["run_s"] * 1000.0, 3),
            "r42_ca_ms": round(ca_s_3a * 1000.0, 2),
            "r42_cycles": cyc_3a,
            "code_bytes": rep_router["code_bytes"],
            "eta_strict_pct": round(100.0 * sol_3a["sol_strict_cycles"] / cyc_3a, 2),
            "eta_uarch_pct": round(100.0 * sol_3a["sol_uarch_cycles"] / cyc_3a, 2),
            "sol": sol_3a,
            "pto_ops": k_router.op_histogram(),
        })

        # Build dispatched per-expert FP8 buffers & recv_count[16] from Router Top-2 output!
        x_tokens = (torch.randn(M_tok, H_dim) * 0.5).to(torch.float8_e4m3fn)
        x_exp = torch.zeros(E_exp, 16, H_dim, dtype=torch.float8_e4m3fn)
        recv_count = torch.zeros(E_exp, dtype=torch.int32)
        exp_row1 = torch.zeros(M_tok, dtype=torch.int32)
        exp_row2 = torch.zeros(M_tok, dtype=torch.int32)
        for t in range(M_tok):
            e1, e2 = int(idx1_a[t, 0].item()), int(idx2_a[t, 0].item())
            s1, s2 = int(recv_count[e1].item()), int(recv_count[e2].item())
            x_exp[e1, s1] = x_tokens[t]
            x_exp[e2, s2] = x_tokens[t]
            exp_row1[t] = e1 * 16 + s1
            exp_row2[t] = e2 * 16 + s2
            recv_count[e1] += 1
            recv_count[e2] += 1
        x_exp_flat = x_exp.view(E_exp * 16, H_dim).contiguous()

        w_gate = (torch.randn(E_exp * H_dim, I_dim) * 0.35).to(torch.float8_e4m3fn)
        w_up = (torch.randn(E_exp * H_dim, I_dim) * 0.35).to(torch.float8_e4m3fn)
        w_down = (torch.randn(E_exp * I_dim, H_dim) * 0.35).to(torch.float8_e4m3fn)

        # 3B-Static (Unpredicated all 16 experts) vs 3B-Predicated (`pto.if recv_count[e] > 0`, 3/16 active!)
        y_stat_a = torch.zeros(E_exp * 16, H_dim, dtype=torch.float32)
        y_pred_a = torch.zeros(E_exp * 16, H_dim, dtype=torch.float32)
        runner.launch(k_moe_static, (E_exp,), [x_exp_flat, w_gate, w_up, w_down, recv_count, y_stat_a])
        y_stat_a.zero_()
        info_3bs = runner.launch(k_moe_static, (E_exp,), [x_exp_flat, w_gate, w_up, w_down, recv_count, y_stat_a])

        runner.launch(k_moe_pred, (E_exp,), [x_exp_flat, w_gate, w_up, w_down, recv_count, y_pred_a])
        y_pred_a.zero_()
        info_3bp = runner.launch(k_moe_pred, (E_exp,), [x_exp_flat, w_gate, w_up, w_down, recv_count, y_pred_a])

        with Session(profile="core-r42", backend="systemc-tlm-grid", physical_grid=True) as sess:
            ms, mp = sess.load(art_mstat), sess.load(art_mpred)
            bx = alloc_upload(sess, x_exp_flat, "XExp")
            bwg = alloc_upload(sess, w_gate, "WGate")
            bwu = alloc_upload(sess, w_up, "WUp")
            bwd = alloc_upload(sess, w_down, "WDown")
            bcnt = alloc_upload(sess, recv_count, "RecvCount")
            bys = alloc_upload(sess, torch.zeros_like(y_stat_a), "YStat")
            byp = alloc_upload(sess, torch.zeros_like(y_pred_a), "YPred")

            t0 = time.perf_counter()
            evs = sess.submit(ms, {"XExp": bx, "WGate": bwg, "WUp": bwu, "WDown": bwd, "RecvCount": bcnt, "YExp": bys},
                              grid=(E_exp, 1, 1))
            sess.wait(evs)
            ca_s_3bs = time.perf_counter() - t0
            cyc_3bs = int(evs.device_cycles or sess.dev.launches[-1]["cycles"])
            y_stat_b = download_like(sess, bys, y_stat_a)

            t0 = time.perf_counter()
            evp = sess.submit(mp, {"XExp": bx, "WGate": bwg, "WUp": bwu, "WDown": bwd, "RecvCount": bcnt, "YExp": byp},
                              grid=(E_exp, 1, 1))
            sess.wait(evp)
            ca_s_3bp = time.perf_counter() - t0
            cyc_3bp = int(evp.device_cycles or sess.dev.launches[-1]["cycles"])
            y_pred_b = download_like(sess, byp, y_pred_a)

        # PyTorch reference for FP8 SwiGLU + dynamic per-row FP8 E4M3 quant + Down GEMM
        ref_y_exp = torch.zeros(E_exp, 16, H_dim, dtype=torch.float32)
        n_active_exp = int((recv_count > 0).sum().item())
        for e in range(E_exp):
            cnt_e = int(recv_count[e].item())
            if cnt_e == 0:
                continue
            xe_f = x_exp[e].float()
            wge_f = w_gate[e * H_dim : (e + 1) * H_dim].float()
            wue_f = w_up[e * H_dim : (e + 1) * H_dim].float()
            wde_f = w_down[e * I_dim : (e + 1) * I_dim].float()
            ge = xe_f @ wge_f
            ue = xe_f @ wue_f
            he = (ge * torch.sigmoid(ge)) * ue
            deq = he.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 448.0
            hq = (he / deq).to(torch.float8_e4m3fn).float()
            ye = (hq @ wde_f) * deq
            ye[cnt_e:] = 0.0
            ref_y_exp[e] = ye
        ref_y_flat = ref_y_exp.view(E_exp * 16, H_dim)

        bd_3bs, tot_3b, _ = raw_bit_diff(y_stat_a, y_stat_b)
        bd_3bp, _, _ = raw_bit_diff(y_pred_a, y_pred_b)
        bd_stat_vs_pred, _, _ = raw_bit_diff(y_stat_b, y_pred_b)
        ref_err_3b = (y_pred_a - ref_y_flat).abs().max().item()

        # Algorithmic demand for ONLY the active experts (3 out of 16):
        macs_moe_active = n_active_exp * 16 * (H_dim * I_dim * 3)  # Gate + Up + Down per active expert
        sfu_moe_active = n_active_exp * (256 * 2 + 16)             # exp(-G) + rcp(denom) + rcp(deq_scale)
        vec_moe_active = n_active_exp * (256 * 5 + 1024)
        bytes_moe_active = n_active_exp * (16 * H_dim + 3 * H_dim * I_dim + 16 * H_dim * 4) + E_exp * 4
        sol_3b = compute_r42_sol(
            macs=macs_moe_active, vec_fp_ops=vec_moe_active, sfu_ops=sfu_moe_active,
            mem_bytes=bytes_moe_active, dtype="e4m3", active_cores=3,
        )
        report_rows.append({
            "suite": "3. DeepSeek Predicated MoE",
            "kernel": "3B-Static moe_expert_ffn_fp8 (16/16 experts)",
            "grid": "16x1",
            "bit_diff": f"{bd_3bs}/{tot_3b}",
            "ref_max_err": (y_stat_a - ref_y_flat).abs().max().item(),
            "pto_l0_ms": round(info_3bs["run_s"] * 1000.0, 3),
            "r42_ca_ms": round(ca_s_3bs * 1000.0, 2),
            "r42_cycles": cyc_3bs,
            "code_bytes": rep_mstat["code_bytes"],
            "eta_strict_pct": round(100.0 * sol_3b["sol_strict_cycles"] / cyc_3bs, 2),
            "eta_uarch_pct": round(100.0 * sol_3b["sol_uarch_cycles"] / cyc_3bs, 2),
            "sol": sol_3b,
        })
        report_rows.append({
            "suite": "3. DeepSeek Predicated MoE",
            "kernel": f"3B-Predicated moe_expert_ffn_fp8 ({n_active_exp}/16 active, S==P {bd_stat_vs_pred}/{tot_3b})",
            "grid": "16x1",
            "bit_diff": f"{bd_3bp}/{tot_3b}",
            "ref_max_err": ref_err_3b,
            "pto_l0_ms": round(info_3bp["run_s"] * 1000.0, 3),
            "r42_ca_ms": round(ca_s_3bp * 1000.0, 2),
            "r42_cycles": cyc_3bp,
            "speedup_vs_static_device": round(cyc_3bs / cyc_3bp, 2),
            "code_bytes": rep_mpred["code_bytes"],
            "eta_strict_pct": round(100.0 * sol_3b["sol_strict_cycles"] / cyc_3bp, 2),
            "eta_uarch_pct": round(100.0 * sol_3b["sol_uarch_cycles"] / cyc_3bp, 2),
            "sol": sol_3b,
            "pto_ops": k_moe_pred.op_histogram(),
        })

        # 3C: Weighted Top-2 Combine on L0 + R42 CA
        out_comb_a = torch.zeros(M_tok, H_dim, dtype=torch.float32)
        runner.launch(k_combine, (4,), [y_pred_a, exp_row1, exp_row2, w1_a, w2_a, out_comb_a])
        out_comb_a.zero_()
        info_3c = runner.launch(k_combine, (4,), [y_pred_a, exp_row1, exp_row2, w1_a, w2_a, out_comb_a])

        with Session(profile="core-r42", backend="systemc-tlm-grid", physical_grid=True) as sess:
            mc = sess.load(art_comb)
            bye = alloc_upload(sess, y_pred_b, "YExp")
            br1 = alloc_upload(sess, exp_row1, "ExpRow1")
            br2 = alloc_upload(sess, exp_row2, "ExpRow2")
            bw1 = alloc_upload(sess, w1_b, "W1")
            bw2 = alloc_upload(sess, w2_b, "W2")
            boc = alloc_upload(sess, torch.zeros_like(out_comb_a), "Out")
            t0 = time.perf_counter()
            evc = sess.submit(mc, {"YExp": bye, "ExpRow1": br1, "ExpRow2": br2, "W1": bw1, "W2": bw2, "Out": boc},
                              grid=(4, 1, 1))
            sess.wait(evc)
            ca_s_3c = time.perf_counter() - t0
            cyc_3c = int(evc.device_cycles or sess.dev.launches[-1]["cycles"])
            out_comb_b = download_like(sess, boc, out_comb_a)

        ref_comb = (
            w1_a * ref_y_flat[exp_row1.long()] + w2_a * ref_y_flat[exp_row2.long()]
        )
        bd_3c, tot_3c, _ = raw_bit_diff(out_comb_a, out_comb_b)
        ref_err_3c = (out_comb_a - ref_comb).abs().max().item()
        sol_3c = compute_r42_sol(
            macs=0, vec_fp_ops=M_tok * H_dim * 3, sfu_ops=0,
            mem_bytes=M_tok * H_dim * 4 * 3 + M_tok * 4 * 4, dtype="bf16", active_cores=3,
        )
        report_rows.append({
            "suite": "3. DeepSeek Predicated MoE",
            "kernel": "3C moe_topk2_combine",
            "grid": "4x1",
            "bit_diff": f"{bd_3c}/{tot_3c}",
            "ref_max_err": ref_err_3c,
            "pto_l0_ms": round(info_3c["run_s"] * 1000.0, 3),
            "r42_ca_ms": round(ca_s_3c * 1000.0, 2),
            "r42_cycles": cyc_3c,
            "code_bytes": rep_comb["code_bytes"],
            "eta_strict_pct": round(100.0 * sol_3c["sol_strict_cycles"] / cyc_3c, 2),
            "eta_uarch_pct": round(100.0 * sol_3c["sol_uarch_cycles"] / cyc_3c, 2),
            "sol": sol_3c,
            "pto_ops": k_combine.op_histogram(),
        })

        # Print formatted summary table
        hdr = (
            f"{'Benchmark / Kernel':<52} | {'L0 vs L1':<11} | {'Ref Err':>8} | "
            f"{'L0 ms':>6} | {'R42 cyc':>8} | {'SOL(S/U)':>11} | {'eta(S/U)%':>11} | {'Bind':<14}"
        )
        print(hdr)
        print("-" * len(hdr))
        for r in report_rows:
            s = r["sol"]
            sol_str = f"{int(s['sol_strict_cycles'])}/{int(s['sol_uarch_cycles'])}"
            eta_str = f"{r['eta_strict_pct']:.1f}/{r['eta_uarch_pct']:.1f}%"
            bind_str = f"{s['binding_strict'][:3]}/{s['binding_uarch']}"
            print(
                f"{r['kernel']:<52} | {r['bit_diff']:<11} | {r['ref_max_err']:>8.2e} | "
                f"{r['pto_l0_ms']:>6.2f} | {r['r42_cycles']:>8} | {sol_str:>11} | {eta_str:>11} | {bind_str:<14}"
            )

        print("-" * len(hdr))
        print(f"  [Suite 1 MLA Multi-Acc] Split-Dv 1B ({cyc_1b} cyc) -> Multi-Acc Single-QK 1C ({cyc_1c} cyc): "
              f"{cyc_1b / cyc_1c:.2f}x device speedup, 0-bit diff ({bd_1b_vs_1c}/{tot_1c})!")
        print(f"  [Suite 2 PagedAttn]     4-Stage Disagg 2A ({cyc_2a} dev cyc / {cyc_2a + 32*host_launch_cyc} board cyc) "
              f"-> Naive Split-Dv 2B ({cyc_2b} dev cyc) -> Multi-Acc Single-QK 2C ({cyc_2c} dev cyc / {cyc_2c + host_launch_cyc} board cyc): "
              f"{cyc_2a / cyc_2c:.2f}x pure device speedup ({cyc_2b / cyc_2c:.2f}x over Split-Dv, "
              f"{(cyc_2a + 32*host_launch_cyc) / (cyc_2c + host_launch_cyc):.1f}x board E2E speedup), 0-bit diff ({bd_2a_vs_2c}/{tot_2c})!")
        print(f"  [Suite 3 Predication]   DeepSeek MoE FP8 All-16 Static ({cyc_3bs} cyc) -> On-Device Predicated 3/16 ({cyc_3bp} cyc): "
              f"{cyc_3bs / cyc_3bp:.2f}x device speedup, 0-bit diff ({bd_stat_vs_pred}/{tot_3b})!")
        print(f"  [Suite 3 End-to-End]    Full MoE Block (Router + Predicated FFN + Combine): "
              f"{cyc_3a + cyc_3bp + cyc_3c} cyc vs Unpredicated {cyc_3a + cyc_3bs + cyc_3c} cyc "
              f"({(cyc_3a + cyc_3bs + cyc_3c) / (cyc_3a + cyc_3bp + cyc_3c):.2f}x total speedup)!")

        # Assert strict 0-bit diff across every single kernel!
        for r in report_rows:
            diff_n = int(r["bit_diff"].split("/")[0])
            assert diff_n == 0, f"Bit-exactness check failed on {r['kernel']}: {r['bit_diff']}"
        assert bd_1b_vs_1c == 0, f"MLA Split-Dv vs Multi-Acc differed: {bd_1b_vs_1c}"
        assert bd_disagg_vs_fused == 0 and bd_2a_vs_2c == 0, "PagedAttention variants differed!"
        assert bd_stat_vs_pred == 0, f"Static vs Predicated MoE differed: {bd_stat_vs_pred}"

        out_json = Path(os.environ.get("PTO_DEEPSEEK_BENCH_OUT", "/tmp/bench_deepseek_pypto_results.json"))
        out_json.write_text(json.dumps(report_rows, indent=2), encoding="utf-8")
        print(f"\nALL 8 KERNELS / PIPELINES PASSED STRICT 0-BIT DIFF (L0 PTO __CPU_SIM == L1 R42 3-Core CA)! Saved {out_json}")


if __name__ == "__main__":
    main()
