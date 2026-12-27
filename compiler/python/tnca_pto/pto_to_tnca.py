"""Emitter B: Structured PTO-IR -> TNCA-IR (tnca_cc.ir.Builder) -> .tnca machine code.

Lowers the EXACT SAME Structured PTOKernel consumed by Emitter A (PTO __CPU_SIM)
directly into tnca_cc.ir.Builder so it runs through the full R42 physical backend
(layout algebra, scalar/vector CSE, loop opt, Role Context SPMD, codegen, asm)
and executes on the calibrated R42 SystemC CA Simulator (and RTL / U280 FPGA).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    from .pto_ir import (
        PTOForOp, PTOIfOp, PTOKernel, PTOOp, PTOType, PTOValue, PTOWhileOp, Stmt,
    )
except ImportError:
    from pto_ir import (
        PTOForOp, PTOIfOp, PTOKernel, PTOOp, PTOType, PTOValue, PTOWhileOp, Stmt,
    )

VLEN = 16

_ELEM_BYTES = {
    "i1": 1, "i8": 1, "u8": 1, "e4m3": 1, "e5m2": 1,
    "i16": 2, "u16": 2, "f16": 2, "bf16": 2,
    "i32": 4, "u32": 4, "f32": 4,
    "i64": 8, "u64": 8, "f64": 8, "ptr": 8,
}
_SIZE_CODE = {1: "b", 2: "h", 4: "w", 8: "d"}
_FLOAT_DTYPES = {"f16", "bf16", "f32", "f64", "e4m3", "e5m2"}

_SIG_DTYPE = {
    "i1": "i1", "i8": "i8", "i16": "i16", "i32": "i32", "i64": "i64",
    "u8": "u8", "u16": "u16", "u32": "u32", "u64": "u64",
    "f16": "fp16", "bf16": "bf16", "f32": "fp32", "f64": "fp64",
    "e4m3": "fp8e4nv", "e5m2": "fp8e5",
}


def pto_kernel_signature(kernel: PTOKernel) -> Dict[str, str]:
    sig: Dict[str, str] = {}
    for p in kernel.params:
        ty = p.value.ty
        if ty.is_ptr:
            sig[p.name] = "*" + _SIG_DTYPE.get(ty.ptr_elem or "i8", "i8")
        else:
            sig[p.name] = _SIG_DTYPE.get(ty.dtype, ty.dtype)
    return sig


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


@dataclass
class ScalarVal:
    val: Any            # tnca_cc.ir.Value (SCALAR for int/ptr/i1, VECTOR-splat for float)
    dtype: str
    const_val: Optional[Any] = None


@dataclass
class VecTile:
    """1D or 2D tile held as row-major 16-lane TNCA vector/predicate chunks.

    Canonical chunk layout:
      - 1D `(N,)` or 2D column vector `(R, 1)`: `ceil(N_or_R / 16)` chunks.
      - 2D `(R, C)` with `C > 1`: `R * ceil(C / 16)` chunks (or lazy `_col_src` if broadcast from `(R, 1)`).
    """
    shape: Tuple[int, ...]
    dtype: str
    chunks: List[Any]   # flat list of TNCA VECTOR or PRED values (empty if lazy _col_src!)
    is_pred: bool = False
    is_iota: bool = False
    iota_start: int = 0
    const_val: Optional[Any] = None
    # Optional affine scalar base if this 1D tile is `scalar_base + arange(start, start+N)`
    affine_base: Optional[Any] = None  # SCALAR value (element offset) if unit-stride!
    _col_src: Optional["VecTile"] = None


def _tile_n_chunks(shape: Tuple[int, ...]) -> int:
    if len(shape) == 0:
        return 1
    if len(shape) == 1:
        return max(1, (shape[0] + VLEN - 1) // VLEN)
    R, C = shape[0], shape[1]
    if C == 1:
        return max(1, (R + VLEN - 1) // VLEN)
    return R * max(1, (C + VLEN - 1) // VLEN)


@dataclass
class AccTile:
    """16x16 f32 matrix tile living directly in a TNCA hardware Accumulator."""
    acc: Any
    shape: Tuple[int, int] = (16, 16)
    dtype: str = "f32"


@dataclass
class PackedMatTile:
    """2D matrix fragment packed into TNCA VECTOR registers ready for MMA windows."""
    regs: List[Any]
    shape: Tuple[int, int]
    dtype: str


@dataclass
class PtrVal:
    """Pointer scalar or tile with affine stride analysis for zero-overhead contiguous loads."""
    elem_dtype: str
    shape: Tuple[int, ...]
    base_s: Any                         # SCALAR device address (bytes)
    # For scalar ptr: base_s + elem_off_s * elem_bytes (if elem_off_s is None, just base_s)
    elem_off_s: Optional[Any] = None
    # For 1D contiguous unit-stride tile: row/vec starts at base_s + (elem_off_s + iota_start)*elem_bytes
    unit_stride_1d: bool = False
    iota_start: int = 0
    # For 1D general indexed tile (gather/scatter): list of index VECTORs (in elements!)
    idx_chunks: Optional[List[Any]] = None
    # For 2D affine tile: row_base_s + r * row_stride_s + col_base_s + c * col_stride_s
    row_base_s: Optional[Any] = None
    row_stride_s: Optional[Any] = None
    col_base_s: Optional[Any] = None
    col_stride_s: Optional[Any] = None
    col_unit_stride: bool = False


class PTOToTNCALowerer:
    def __init__(self, kernel: PTOKernel):
        self.pto = kernel
        self.b = None
        self.target = None
        self.env: Dict[str, Any] = {}
        self._lbl = 0
        self._mat_users: Dict[str, bool] = {}
        self._non_mat_users: Dict[str, bool] = {}
        self._use_counts: Dict[str, int] = {}
        self._chain_acc_results: Dict[str, bool] = {}
        self._pure_gemm_iter_args: Dict[str, bool] = {}
        self._inplace_acc_targets: Dict[str, Any] = {}
        self._inplace_vec_targets: Dict[str, List[Any]] = {}
        self._max_win_a: int = 0
        self._max_win_b: int = 0
        self._mma_win_a: Any = None
        self._mma_win_b: Any = None
        self._mma_bar: Any = None
        self._mma_scratch_acc: Any = None

    def _fresh_lbl(self, pfx: str = "L") -> str:
        self._lbl += 1
        return f"{pfx}_{self._lbl}"

    @staticmethod
    def _frag_regs_for(ty: PTOType) -> int:
        if not ty.is_tile or len(ty.shape) != 2:
            return 0
        R, C = ty.shape
        eb = _ELEM_BYTES.get(ty.dtype, 4)
        return (R * C * eb + 63) // 64

    def _scan_matmul_operands(self, stmts: List[Stmt]):
        """Pre-pass: analyze MMA window sizes, exclusive matmul loads, and accumulator chains."""
        mat_defs: Dict[str, PTOOp] = {}

        def walk(body: List[Stmt]):
            for st in body:
                if isinstance(st, PTOOp):
                    for opnd in st.operands:
                        self._use_counts[opnd.name] = self._use_counts.get(opnd.name, 0) + 1
                    if st.op == "tmatmul":
                        a_v, b_v = st.operands[0], st.operands[1]
                        self._mat_users[a_v.name] = True
                        self._mat_users[b_v.name] = True
                        if a_v.ty.dtype != "f32" or (self.target and self.target.has("matrix_f32")):
                            self._max_win_a = max(self._max_win_a, self._frag_regs_for(a_v.ty))
                            self._max_win_b = max(self._max_win_b, self._frag_regs_for(b_v.ty))
                        mat_defs[st.results[0].name] = st
                    elif st.op == "tmatmul_acc":
                        c_v, a_v, b_v = st.operands[0], st.operands[1], st.operands[2]
                        self._mat_users[a_v.name] = True
                        self._mat_users[b_v.name] = True
                        if a_v.ty.dtype != "f32" or (self.target and self.target.has("matrix_f32")):
                            self._max_win_a = max(self._max_win_a, self._frag_regs_for(a_v.ty))
                            self._max_win_b = max(self._max_win_b, self._frag_regs_for(b_v.ty))
                        mat_defs[st.results[0].name] = st
                    else:
                        for opnd in st.operands:
                            self._non_mat_users[opnd.name] = True
                elif isinstance(st, PTOForOp):
                    for iv in st.init_vals:
                        self._use_counts[iv.name] = self._use_counts.get(iv.name, 0) + 1
                        self._non_mat_users[iv.name] = True
                    walk(st.body)
                    for yv in st.yield_vals:
                        self._use_counts[yv.name] = self._use_counts.get(yv.name, 0) + 1
                    # Detect pure GEMM loop-carried accumulators: init is (16,16) f32, and yield traces
                    # exclusively through tmatmul_acc(c_in, ...) back to iter_arg!
                    for ia, yv in zip(st.iter_args, st.yield_vals):
                        if ia.ty.is_tile and ia.ty.shape == (16, 16) and ia.ty.dtype == "f32":
                            cur = yv.name
                            chain = []
                            ok = False
                            for _ in range(32):
                                if cur == ia.name:
                                    ok = (len(chain) > 0)
                                    break
                                mop = mat_defs.get(cur)
                                if mop is None or mop.op != "tmatmul_acc":
                                    break
                                if self._use_counts.get(cur, 0) != 1:
                                    break
                                chain.append(cur)
                                cur = mop.operands[0].name
                            if ok and ia.name not in self._non_mat_users:
                                self._pure_gemm_iter_args[ia.name] = True
                                for cn in chain:
                                    self._chain_acc_results[cn] = True
                elif isinstance(st, PTOIfOp):
                    self._use_counts[st.cond.name] = self._use_counts.get(st.cond.name, 0) + 1
                    self._non_mat_users[st.cond.name] = True
                    walk(st.then_body)
                    walk(st.else_body)
                    for yv in list(st.then_yield) + list(st.else_yield):
                        self._use_counts[yv.name] = self._use_counts.get(yv.name, 0) + 1
                        self._non_mat_users[yv.name] = True
                elif isinstance(st, PTOWhileOp):
                    walk(st.before_body)
                    walk(st.after_body)

        walk(stmts)

        # Also mark single-use non-loop matmul -> tmatmul_acc chains, OR immediate adjacent matmul -> (treshape) -> tfma/tbin!
        def mark_chains(body: List[Stmt]):
            for idx, st in enumerate(body):
                if isinstance(st, PTOOp) and st.op == "tmatmul_acc":
                    c_name = st.operands[0].name
                    if c_name in mat_defs and self._use_counts.get(c_name, 0) == 1 and c_name not in self._non_mat_users:
                        self._chain_acc_results[c_name] = True
                if isinstance(st, PTOOp) and st.op in ("tmatmul", "tmatmul_acc"):
                    m_res = st.results[0]
                    if m_res.ty.shape == (16, 16) and self._use_counts.get(m_res.name, 0) == 1:
                        nxt1 = body[idx + 1] if idx + 1 < len(body) else None
                        if isinstance(nxt1, PTOOp) and nxt1.op in ("tfma", "tbin") and any(o.name == m_res.name for o in nxt1.operands):
                            self._chain_acc_results[m_res.name] = True
                        elif (
                            isinstance(nxt1, PTOOp)
                            and nxt1.op == "treshape"
                            and nxt1.operands[0].name == m_res.name
                            and nxt1.results[0].ty.shape == (16, 16)
                            and self._use_counts.get(nxt1.results[0].name, 0) == 1
                        ):
                            rsh_name = nxt1.results[0].name
                            nxt2 = body[idx + 2] if idx + 2 < len(body) else None
                            if isinstance(nxt2, PTOOp) and nxt2.op in ("tfma", "tbin") and any(o.name == rsh_name for o in nxt2.operands):
                                self._chain_acc_results[m_res.name] = True
                elif isinstance(st, PTOForOp):
                    mark_chains(st.body)
                elif isinstance(st, PTOIfOp):
                    mark_chains(st.then_body)
                    mark_chains(st.else_body)

        mark_chains(stmts)

    def _get_mma_resources(self, a_regs_len: int, b_regs_len: int):
        b = self.b
        if self._mma_win_a is None:
            wa = max(self._max_win_a, a_regs_len, 8)
            wb = max(self._max_win_b, b_regs_len, 8)
            self._mma_win_a = b.window(wa, name="w_mma_a")
            self._mma_win_b = b.window(wb, name="w_mma_b")
            self._mma_bar = b.barrier(name="bar_mma")
        return self._mma_win_a, self._mma_win_b, self._mma_bar

    def _get_scratch_acc(self):
        if self._mma_scratch_acc is None:
            self._mma_scratch_acc = self.b.accumulator(name="acc_scratch")
        return self._mma_scratch_acc

    def build_fn(self):
        lowerer = self
        def _build(b, target):
            lowerer._run(b, target)
            b.exit()
        _build.__name__ = self.pto.name
        return _build

    def _run(self, b, target):
        self.b = b
        self.target = target
        self.env.clear()
        self._mat_users.clear()
        self._non_mat_users.clear()
        self._use_counts.clear()
        self._chain_acc_results.clear()
        self._pure_gemm_iter_args.clear()
        self._inplace_acc_targets.clear()
        self._inplace_vec_targets.clear()
        self._max_win_a = 0
        self._max_win_b = 0
        self._mma_win_a = None
        self._mma_win_b = None
        self._mma_bar = None
        self._mma_scratch_acc = None
        self._scan_matmul_operands(self.pto.body)

        arg_base = b.special("arg_base")
        for i, p in enumerate(self.pto.params):
            ty = p.value.ty
            off = 8 * i
            if ty.is_ptr:
                sv = b.sload(arg_base, offset=off, size="d", dtype="i64", comment=f"{p.name}: ptr")
                self.env[p.value.name] = PtrVal(elem_dtype=ty.ptr_elem or "i8", shape=(), base_s=sv)
            elif ty.dtype in ("i64", "u64"):
                sv = b.sload(arg_base, offset=off, size="d", dtype="i64", comment=f"{p.name}: i64")
                self.env[p.value.name] = ScalarVal(sv, ty.dtype)
            elif ty.dtype == "f32":
                sv = b.sload(arg_base, offset=off, size="w", dtype="i32", comment=f"{p.name}: f32")
                fv = b.splat(sv, dtype="f32")
                self.env[p.value.name] = ScalarVal(fv, "f32")
            else:
                sv = b.sload(arg_base, offset=off, size="sw", dtype="i32", comment=f"{p.name}: {ty.dtype}")
                self.env[p.value.name] = ScalarVal(sv, ty.dtype)

        self._lower_stmts(self.pto.body)

    def _k_f32(self, val: float):
        return self.b.vmovi(_f32_bits(val), dtype="f32")

    def _elem_bytes(self, dtype: str) -> int:
        return _ELEM_BYTES.get(dtype, 4)

    def _scale_bytes_s(self, elem_off_s, elem_dtype: str):
        eb = self._elem_bytes(elem_dtype)
        if eb == 1:
            return elem_off_s
        sh = {2: 1, 4: 2, 8: 3}[eb]
        return self.b.sbini("shl", elem_off_s, sh)

    def _ptr_addr_s(self, p: PtrVal, extra_elem_off_s=None):
        addr = p.base_s
        off = p.elem_off_s
        if extra_elem_off_s is not None:
            off = extra_elem_off_s if off is None else self.b.sbin("add", off, extra_elem_off_s)
        if off is not None:
            addr = self.b.sbin("add", addr, self._scale_bytes_s(off, p.elem_dtype))
        return addr

    def _ensure_vec_f32(self, v, dtype: str):
        if dtype == "f32":
            return v
        if dtype in ("f16", "bf16", "e4m3", "e5m2"):
            return self.b.vcvt(dtype, "f32", v)
        return v

    def _to_pred(self, item: VecTile) -> List[Any]:
        chunks = self._get_chunks(item)
        if item.is_pred:
            return chunks
        zero = self.b.vmovi(0, dtype="i32")
        return [self.b.vcmp("ne", ch, zero) for ch in chunks]

    def _pred_to_vec(self, p_chunk):
        one = self.b.vmovi(1, dtype="i32")
        zero = self.b.vmovi(0, dtype="i32")
        return self.b.vselect(p_chunk, one, zero)

    def _acc_to_vectile(self, at: AccTile) -> VecTile:
        rows = [self.b.acc_read(at.acc, self.b.const(r, dtype="i32")) for r in range(at.shape[0])]
        return VecTile(shape=at.shape, dtype="f32", chunks=rows)

    def _as_vec(self, val: Any) -> Any:
        if isinstance(val, AccTile):
            return self._acc_to_vectile(val)
        return val

    def _splat_col_row(self, col_vt: VecTile, row_i: int):
        b = self.b
        ch_i = row_i // VLEN
        lane_i = row_i % VLEN
        s_el = b.vextract(col_vt.chunks[ch_i], lane_i, dtype="i32")
        return b.splat(s_el, dtype=("f32" if col_vt.dtype in _FLOAT_DTYPES else "i32"))

    def _get_chunks(self, vt: VecTile) -> List[Any]:
        if vt.chunks:
            return vt.chunks
        assert vt._col_src is not None
        R, C = vt.shape
        cc = max(1, (C + VLEN - 1) // VLEN)
        out = []
        for row_i in range(R):
            spl = self._splat_col_row(vt._col_src, row_i)
            for _ in range(cc):
                out.append(spl)
        vt.chunks = out
        return out

    def _lower_stmts(self, stmts: List[Stmt]):
        for st in stmts:
            if isinstance(st, PTOOp):
                self._lower_op(st)
            elif isinstance(st, PTOForOp):
                self._lower_for(st)
            elif isinstance(st, PTOIfOp):
                self._lower_if(st)
            else:
                raise NotImplementedError(f"Emitter B unsupported stmt: {type(st).__name__}")

    def _lower_op(self, op: PTOOp):
        b = self.b
        kind = op.op
        res = op.results
        ops = op.operands
        attrs = op.attrs

        if kind == "const":
            r = res[0]
            val = attrs["value"]
            if r.ty.is_scalar:
                if r.ty.dtype in _FLOAT_DTYPES:
                    v = self._k_f32(float(val))
                    self.env[r.name] = ScalarVal(v, "f32", const_val=float(val))
                else:
                    s = b.const(int(val), dtype=("i64" if r.ty.dtype in ("i64", "u64") else "i32"))
                    self.env[r.name] = ScalarVal(s, r.ty.dtype, const_val=int(val))
            else:
                n_chunks = _tile_n_chunks(r.ty.shape)
                if r.ty.dtype in _FLOAT_DTYPES:
                    c_one = self._k_f32(float(val))
                    chunks = [c_one for _ in range(n_chunks)]
                    self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, chunks, const_val=float(val))
                elif r.ty.dtype == "i1":
                    c0 = b.vmovi(int(bool(val)), dtype="i32")
                    z = b.vmovi(0, dtype="i32")
                    p_one = b.vcmp("ne", c0, z)
                    chunks = [p_one for _ in range(n_chunks)]
                    self.env[r.name] = VecTile(r.ty.shape, "i1", chunks, is_pred=True, const_val=int(bool(val)))
                else:
                    c_one = b.vmovi(int(val), dtype="i32")
                    chunks = [c_one for _ in range(n_chunks)]
                    self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, chunks, const_val=int(val))
            return

        if kind == "pid":
            r = res[0]
            self.env[r.name] = ScalarVal(b.program_id(attrs.get("axis", 0)), r.ty.dtype)
            return

        if kind == "num_programs":
            r = res[0]
            self.env[r.name] = ScalarVal(b.num_programs(attrs.get("axis", 0)), r.ty.dtype)
            return

        if kind == "tci":
            r = res[0]
            start = int(attrs.get("start", 0))
            n = r.ty.numel
            n_ch = max(1, (n + VLEN - 1) // VLEN)
            chunks = []
            for ci in range(n_ch):
                base_off = start + ci * VLEN
                v = b.arange()
                if base_off != 0:
                    v = b.vbin("add", v, b.vmovi(base_off, dtype="i32"), dtype="i32")
                chunks.append(v)
            self.env[r.name] = VecTile(
                r.ty.shape, r.ty.dtype, chunks,
                is_iota=True, iota_start=start, affine_base=b.const(start, dtype="i32"),
            )
            return

        if kind == "texpands":
            r = res[0]
            src = self.env[ops[0].name]
            n_ch = _tile_n_chunks(r.ty.shape)
            if isinstance(src, PtrVal):
                self.env[r.name] = PtrVal(
                    elem_dtype=src.elem_dtype, shape=r.ty.shape,
                    base_s=src.base_s, elem_off_s=src.elem_off_s,
                )
                return
            assert isinstance(src, ScalarVal)
            if r.ty.dtype in _FLOAT_DTYPES:
                chunks = [src.val for _ in range(n_ch)]
                self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, chunks, const_val=src.const_val)
            elif r.ty.dtype == "i1":
                sv = b.splat(src.val, dtype="i32")
                z = b.vmovi(0, dtype="i32")
                p = b.vcmp("ne", sv, z)
                self.env[r.name] = VecTile(r.ty.shape, "i1", [p for _ in range(n_ch)], is_pred=True, const_val=src.const_val)
            else:
                sv = b.splat(src.val, dtype="i32")
                self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, [sv for _ in range(n_ch)], const_val=src.const_val)
            return

        if kind == "texpand_dims":
            r = res[0]
            src = self._as_vec(self.env[ops[0].name])
            if isinstance(src, PtrVal):
                self.env[r.name] = PtrVal(
                    elem_dtype=src.elem_dtype, shape=r.ty.shape,
                    base_s=src.base_s, elem_off_s=src.elem_off_s,
                    row_base_s=src.row_base_s, row_stride_s=src.row_stride_s,
                    col_base_s=src.col_base_s, col_stride_s=src.col_stride_s,
                    col_unit_stride=src.col_unit_stride,
                )
                return
            assert isinstance(src, VecTile)
            self.env[r.name] = VecTile(
                shape=r.ty.shape, dtype=src.dtype, chunks=list(self._get_chunks(src)),
                is_pred=src.is_pred, is_iota=src.is_iota, iota_start=src.iota_start,
                const_val=src.const_val, affine_base=src.affine_base,
            )
            return

        if kind == "tbroadcast":
            r = res[0]
            src = self._as_vec(self.env[ops[0].name])
            if isinstance(src, PtrVal):
                self.env[r.name] = PtrVal(
                    elem_dtype=src.elem_dtype, shape=r.ty.shape,
                    base_s=src.base_s, elem_off_s=src.elem_off_s,
                    row_base_s=src.row_base_s, row_stride_s=src.row_stride_s,
                    col_base_s=src.col_base_s, col_stride_s=src.col_stride_s,
                    col_unit_stride=src.col_unit_stride,
                )
                return
            assert isinstance(src, VecTile)
            R, C = r.ty.rows_cols
            if src.shape == (1, C):
                src_ch = self._get_chunks(src)
                out_chunks = []
                for _ in range(R):
                    out_chunks.extend(src_ch)
                vt = VecTile(
                    r.ty.shape, src.dtype, out_chunks,
                    is_pred=src.is_pred, is_iota=src.is_iota, iota_start=src.iota_start,
                    const_val=src.const_val, affine_base=src.affine_base,
                )
                if hasattr(src, "_affine_2d"):
                    vt._affine_2d = src._affine_2d
                self.env[r.name] = vt
            elif src.shape == (R, 1):
                # Lazy column broadcast when C > 1 saves 15 VRF registers in fused Online-Softmax / RMSNorm!
                self._get_chunks(src)
                vt = VecTile(
                    r.ty.shape, src.dtype, ([] if (C > 1 and not src.is_pred) else list(src.chunks)),
                    is_pred=src.is_pred, is_iota=src.is_iota, iota_start=src.iota_start,
                    const_val=src.const_val, affine_base=src.affine_base,
                    _col_src=(src if (C > 1 and not src.is_pred) else None),
                )
                if src.is_pred and C > 1:
                    vt.chunks = self._get_chunks(VecTile(r.ty.shape, "i32", [], _col_src=VecTile(src.shape, "i32", [self._pred_to_vec(p) for p in src.chunks])))
                    vt.chunks = [b.vcmp("ne", ch, b.vmovi(0, dtype="i32")) for ch in vt.chunks]
                if hasattr(src, "_affine_2d"):
                    vt._affine_2d = src._affine_2d
                self.env[r.name] = vt
            elif src.shape in ((1, 1), (1,)):
                n_ch = _tile_n_chunks(r.ty.shape)
                if src.is_pred:
                    iv = self._pred_to_vec(self._get_chunks(src)[0])
                    s_el = b.vextract(iv, 0, dtype="i32")
                    spl = b.splat(s_el, dtype="i32")
                    z = b.vmovi(0, dtype="i32")
                    p = b.vcmp("ne", spl, z)
                    self.env[r.name] = VecTile(r.ty.shape, "i1", [p for _ in range(n_ch)], is_pred=True, const_val=src.const_val)
                else:
                    s_el = b.vextract(self._get_chunks(src)[0], 0, dtype="i32")
                    spl = b.splat(s_el, dtype=("f32" if src.dtype in _FLOAT_DTYPES else "i32"))
                    self.env[r.name] = VecTile(r.ty.shape, src.dtype, [spl for _ in range(n_ch)], const_val=src.const_val)
            else:
                raise NotImplementedError(f"Emitter B broadcast {src.shape} -> {r.ty.shape}")
            return

        if kind == "treshape":
            r = res[0]
            raw_src = self.env[ops[0].name]
            if isinstance(raw_src, AccTile) and r.ty.shape == (16, 16) and r.ty.dtype == "f32":
                self.env[r.name] = raw_src
                return
            src = self._as_vec(raw_src)
            self.env[r.name] = VecTile(
                r.ty.shape, src.dtype, list(self._get_chunks(src)),
                is_pred=src.is_pred, is_iota=src.is_iota, iota_start=src.iota_start,
                const_val=src.const_val, affine_base=src.affine_base,
            )
            return

        if kind == "ttrans":
            self._lower_trans(op)
            return

        if kind == "taddptr":
            r = res[0]
            ptr = self.env[ops[0].name]
            off = self.env[ops[1].name]
            assert isinstance(ptr, PtrVal)
            if r.ty.is_scalar:
                assert isinstance(off, ScalarVal)
                new_off = off.val if ptr.elem_off_s is None else b.sbin("add", ptr.elem_off_s, off.val)
                self.env[r.name] = PtrVal(ptr.elem_dtype, (), ptr.base_s, elem_off_s=new_off)
                return
            if len(r.ty.shape) == 1 or (len(r.ty.shape) == 2 and r.ty.shape[0] == 1):
                assert isinstance(off, VecTile)
                off_ch = self._get_chunks(off)
                if off.affine_base is not None and (ptr.unit_stride_1d or ptr.idx_chunks is None):
                    new_off = off.affine_base if ptr.elem_off_s is None else b.sbin("add", ptr.elem_off_s, off.affine_base)
                    self.env[r.name] = PtrVal(
                        ptr.elem_dtype, r.ty.shape, ptr.base_s,
                        elem_off_s=new_off, unit_stride_1d=True,
                        idx_chunks=off_ch,
                    )
                else:
                    idx_ch = off_ch
                    if ptr.elem_off_s is not None:
                        sp = b.splat(ptr.elem_off_s, dtype="i32")
                        idx_ch = [b.vbin("add", sp, c, dtype="i32") for c in idx_ch]
                    self.env[r.name] = PtrVal(
                        ptr.elem_dtype, r.ty.shape, ptr.base_s,
                        unit_stride_1d=False, idx_chunks=idx_ch,
                    )
                return
            # 2D pointer tile: merge affine row/col provenance across chained taddptr ops, or general 2D gather/scatter!
            if isinstance(off, VecTile):
                off_ch = self._get_chunks(off)
                if ptr.elem_off_s is not None:
                    sp = b.splat(ptr.elem_off_s, dtype="i32")
                    off_ch = [b.vbin("add", sp, c, dtype="i32") for c in off_ch]
                aff = getattr(off, "_affine_2d", None)
                if aff is not None:
                    rb, rs, cb, cs, c_unit = aff
                    self.env[r.name] = PtrVal(
                        ptr.elem_dtype, r.ty.shape, ptr.base_s,
                        elem_off_s=ptr.elem_off_s,
                        row_base_s=rb if rb is not None else ptr.row_base_s,
                        row_stride_s=rs if rs is not None else ptr.row_stride_s,
                        col_base_s=cb if cb is not None else ptr.col_base_s,
                        col_stride_s=cs if cs is not None else ptr.col_stride_s,
                        col_unit_stride=(c_unit or ptr.col_unit_stride),
                        idx_chunks=off_ch,
                    )
                    return
                self.env[r.name] = PtrVal(
                    ptr.elem_dtype, r.ty.shape, ptr.base_s,
                    elem_off_s=ptr.elem_off_s,
                    row_base_s=ptr.row_base_s, row_stride_s=ptr.row_stride_s,
                    col_base_s=(off.affine_base if off.affine_base is not None else ptr.col_base_s),
                    col_stride_s=ptr.col_stride_s,
                    col_unit_stride=(True if off.affine_base is not None else ptr.col_unit_stride),
                    idx_chunks=off_ch,
                )
            return

        if kind == "tload_scalar":
            r = res[0]
            ptr = self.env[ops[0].name]
            addr = self._ptr_addr_s(ptr)
            sz = _SIZE_CODE[self._elem_bytes(r.ty.dtype)]
            s = b.sload(addr, offset=0, size=("sw" if r.ty.dtype == "i32" else sz), dtype=("i64" if r.ty.dtype == "i64" else "i32"))
            if r.ty.dtype in _FLOAT_DTYPES:
                v = b.splat(s, dtype="f32")
                self.env[r.name] = ScalarVal(self._ensure_vec_f32(v, r.ty.dtype), "f32")
            else:
                self.env[r.name] = ScalarVal(s, r.ty.dtype)
            return

        if kind == "tstore_scalar":
            ptr = self.env[ops[0].name]
            val = self.env[ops[1].name]
            addr = self._ptr_addr_s(ptr)
            sz = _SIZE_CODE[self._elem_bytes(ops[1].ty.dtype)]
            if isinstance(val, ScalarVal):
                sv = b.vextract(val.val, 0, dtype="i32") if val.dtype in _FLOAT_DTYPES else val.val
            else:
                sv = b.vextract(val.chunks[0], 0, dtype="i32")
            b.sstore(addr, sv, offset=0, size=sz)
            return

        if kind == "tgather":
            self._lower_load_tile(op)
            return

        if kind == "tscatter":
            self._lower_store_tile(op)
            return

        if kind == "tload":
            # Regular GlobalTensor tile load: (base, r0, c0, rows, cols, rs, cs)
            r = res[0]
            base_p = self.env[ops[0].name]
            r0 = self.env[ops[1].name].val
            c0 = self.env[ops[2].name].val
            rs = self.env[ops[5].name].val
            cs = self.env[ops[6].name].val
            p2d = PtrVal(
                elem_dtype=r.ty.dtype, shape=r.ty.shape, base_s=base_p.base_s,
                row_base_s=r0, row_stride_s=rs, col_base_s=c0, col_stride_s=cs,
                col_unit_stride=(self.env[ops[6].name].const_val == 1),
            )
            self._load_2d_ptr(r, p2d)
            return

        if kind == "tstore":
            # Regular GlobalTensor tile store: (base, val, r0, c0, rows, cols, rs, cs)
            base_p = self.env[ops[0].name]
            val = self.env[ops[1].name]
            if isinstance(val, AccTile):
                val = self._acc_to_vectile(val)
            r0 = self.env[ops[2].name].val
            c0 = self.env[ops[3].name].val
            rs = self.env[ops[6].name].val
            cs = self.env[ops[7].name].val
            p2d = PtrVal(
                elem_dtype=ops[1].ty.dtype, shape=ops[1].ty.shape, base_s=base_p.base_s,
                row_base_s=r0, row_stride_s=rs, col_base_s=c0, col_stride_s=cs,
                col_unit_stride=(self.env[ops[7].name].const_val == 1),
            )
            self._store_2d_ptr(p2d, val)
            return

        if kind == "tbin":
            self._lower_bin(op)
            return

        if kind == "tun":
            self._lower_un(op)
            return

        if kind == "tfma":
            r = res[0]
            a_raw, b_raw, c_raw = self.env[ops[0].name], self.env[ops[1].name], self.env[ops[2].name]
            if r.ty.is_scalar:
                a, bv, c = self._as_vec(a_raw), self._as_vec(b_raw), self._as_vec(c_raw)
                self.env[r.name] = ScalarVal(b.vfma(a.val, bv.val, c.val, dtype="f32"), "f32")
            elif len(r.ty.shape) == 2 and r.ty.shape == (16, 16):
                # Row-stream AccTile and lazy (16,1)->(16,16) broadcasts to keep peak VRF minimal!
                def row_of(x, m):
                    if isinstance(x, AccTile):
                        return b.acc_read(x.acc, b.const(m, dtype="i32"))
                    if isinstance(x, VecTile) and x._col_src is not None:
                        return self._splat_col_row(x._col_src, m)
                    return self._get_chunks(x)[m]
                target_acc = self._inplace_acc_targets.get(r.name)
                target_vec = self._inplace_vec_targets.get(r.name)
                if target_acc is not None:
                    for m in range(16):
                        vm = b.vfma(row_of(a_raw, m), row_of(b_raw, m), row_of(c_raw, m), dtype="f32")
                        b.acc_write(target_acc, b.const(m, dtype="i32"), vm)
                    self.env[r.name] = AccTile(acc=target_acc, shape=(16, 16), dtype="f32")
                elif target_vec is not None:
                    for m in range(16):
                        vm = b.vfma(row_of(a_raw, m), row_of(b_raw, m), row_of(c_raw, m), dtype="f32")
                        b._emit("assign", [], [target_vec[m], vm])
                    self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, list(target_vec))
                else:
                    chunks = [b.vfma(row_of(a_raw, m), row_of(b_raw, m), row_of(c_raw, m), dtype="f32") for m in range(16)]
                    self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, chunks)
            else:
                a, bv, c = self._as_vec(a_raw), self._as_vec(b_raw), self._as_vec(c_raw)
                chunks = [b.vfma(x, y, z, dtype="f32") for x, y, z in zip(self._get_chunks(a), self._get_chunks(bv), self._get_chunks(c))]
                self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, chunks)
            return

        if kind == "tcvt":
            self._lower_cvt(op)
            return

        if kind == "tcmp":
            self._lower_cmp(op)
            return

        if kind == "tsel":
            r = res[0]
            cond = self.env[ops[0].name]
            a, bv = self._as_vec(self.env[ops[1].name]), self._as_vec(self.env[ops[2].name])
            if r.ty.is_scalar:
                sc = b.splat(cond.val, dtype="i32")
                p = b.vcmp("ne", sc, b.vmovi(0, dtype="i32"))
                av = a.val if a.dtype in _FLOAT_DTYPES else b.splat(a.val, dtype="i32")
                bvv = bv.val if bv.dtype in _FLOAT_DTYPES else b.splat(bv.val, dtype="i32")
                sel = b.vselect(p, av, bvv)
                self.env[r.name] = ScalarVal(sel if r.ty.dtype in _FLOAT_DTYPES else b.vextract(sel, 0, dtype="i32"), r.ty.dtype)
            else:
                c_ch = self._get_chunks(cond)
                a_ch, b_ch = self._get_chunks(a), self._get_chunks(bv)
                z = None if cond.is_pred else b.vmovi(0, dtype="i32")
                chunks = []
                for idx in range(len(a_ch)):
                    p = c_ch[idx] if cond.is_pred else b.vcmp("ne", c_ch[idx], z)
                    chunks.append(b.vselect(p, a_ch[idx], b_ch[idx]))
                self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, chunks)
            return

        if kind == "treduce":
            self._lower_reduce(op)
            return

        if kind == "targreduce":
            self._lower_argreduce(op)
            return

        if kind == "tscan":
            self._lower_scan(op)
            return

        if kind in ("tmatmul", "tmatmul_acc"):
            self._lower_matmul(op)
            return

        if kind == "tfence":
            b.fence()
            return

        raise NotImplementedError(f"Emitter B unsupported PTO op: {kind}")

    def _load_2d_ptr(self, r: PTOValue, ptr: PtrVal):
        b = self.b
        R, C = r.ty.shape
        dt = r.ty.dtype
        eb = self._elem_bytes(dt)
        sz = _SIZE_CODE[eb]

        # Fast-path: if this 2D tile ONLY feeds tmatmul/tmatmul_acc, load packed MMA fragment registers directly!
        only_mat = self._mat_users.get(r.name, False) and not self._non_mat_users.get(r.name, False)
        if only_mat and ptr.row_base_s is not None and ptr.row_stride_s is not None:
            col_off_s = None
            if ptr.col_base_s is not None:
                if ptr.col_stride_s is not None and not ptr.col_unit_stride:
                    col_off_s = b.sbin("mul", ptr.col_base_s, ptr.col_stride_s)
                else:
                    col_off_s = ptr.col_base_s

            def row_addr(m_idx: int):
                rm = ptr.row_base_s if m_idx == 0 else b.sbini("add", ptr.row_base_s, m_idx)
                off = b.sbin("mul", rm, ptr.row_stride_s)
                if col_off_s is not None:
                    off = b.sbin("add", off, col_off_s)
                return b.sbin("add", ptr.base_s, self._scale_bytes_s(off, dt))

            if dt == "f32" and R == 16 and C == 16:
                rows = [b.load(row_addr(m), dtype="f32", size="w") for m in range(16)]
                if self.target.has("matrix_f32"):
                    self.env[r.name] = PackedMatTile(rows, (R, C), dt)
                else:
                    self.env[r.name] = VecTile((R, C), "f32", rows)
                return

            if dt in ("f16", "bf16") and R == 16 and C == 16:
                p_lo = b.vcmp("lt", b.arange(), b.vmovi(8, dtype="i32"))
                s8 = b.const(8, dtype="i32")
                regs = []
                for reg in range(8):
                    v_even = b.load(row_addr(2 * reg), mask=p_lo, other=0, dtype="i32", size="w")
                    v_odd = b.load(row_addr(2 * reg + 1), mask=p_lo, other=0, dtype="i32", size="w")
                    v_odd_hi = b.vshuffle("up", v_odd, s8, dtype="i32")
                    regs.append(b.vselect(p_lo, v_even, v_odd_hi))
                self.env[r.name] = PackedMatTile(regs, (R, C), dt)
                return

            if dt in ("e4m3", "e5m2") and R == 16 and C == 32:
                p_lo = b.vcmp("lt", b.arange(), b.vmovi(8, dtype="i32"))
                s8 = b.const(8, dtype="i32")
                regs = []
                for reg in range(8):
                    v_even = b.load(row_addr(2 * reg), mask=p_lo, other=0, dtype="i32", size="w")
                    v_odd = b.load(row_addr(2 * reg + 1), mask=p_lo, other=0, dtype="i32", size="w")
                    v_odd_hi = b.vshuffle("up", v_odd, s8, dtype="i32")
                    regs.append(b.vselect(p_lo, v_even, v_odd_hi))
                self.env[r.name] = PackedMatTile(regs, (R, C), dt)
                return

            if dt in ("e4m3", "e5m2") and R in (16, 32) and C == 16:
                iota = b.arange()
                p4 = b.vcmp("lt", iota, b.vmovi(4, dtype="i32"))
                p8 = b.vcmp("lt", iota, b.vmovi(8, dtype="i32"))
                p12 = b.vcmp("lt", iota, b.vmovi(12, dtype="i32"))
                s4 = b.const(4, dtype="i32")
                s8 = b.const(8, dtype="i32")
                s12 = b.const(12, dtype="i32")
                regs = []
                for reg in range(R // 4):
                    v0 = b.load(row_addr(4 * reg + 0), mask=p4, other=0, dtype="i32", size="w")
                    v1 = b.load(row_addr(4 * reg + 1), mask=p4, other=0, dtype="i32", size="w")
                    v2 = b.load(row_addr(4 * reg + 2), mask=p4, other=0, dtype="i32", size="w")
                    v3 = b.load(row_addr(4 * reg + 3), mask=p4, other=0, dtype="i32", size="w")
                    u01 = b.vselect(p4, v0, b.vshuffle("up", v1, s4, dtype="i32"))
                    u012 = b.vselect(p8, u01, b.vshuffle("up", v2, s8, dtype="i32"))
                    regs.append(b.vselect(p12, u012, b.vshuffle("up", v3, s12, dtype="i32")))
                self.env[r.name] = PackedMatTile(regs, (R, C), dt)
                return

        if C == 1:
            # Canonical (R, 1) column-vector load into ceil(R/16) registers!
            n_ch = max(1, (R + VLEN - 1) // VLEN)
            chunks = []
            rb_v = b.splat(ptr.row_base_s, dtype="i32")
            rs_v = b.splat(ptr.row_stride_s, dtype="i32")
            col_off_v = b.splat(ptr.col_base_s, dtype="i32") if ptr.col_base_s is not None else None
            for ci in range(n_ch):
                iota = b.arange()
                if ci > 0:
                    iota = b.vbin("add", iota, b.vmovi(ci * VLEN, dtype="i32"), dtype="i32")
                rm_v = b.vbin("add", rb_v, iota, dtype="i32")
                idx_v = b.vbin("mul", rm_v, rs_v, dtype="i32")
                if col_off_v is not None:
                    idx_v = b.vbin("add", idx_v, col_off_v, dtype="i32")
                mask_p = None
                if (ci + 1) * VLEN > R:
                    mask_p = b.vcmp("lt", iota, b.vmovi(R, dtype="i32"))
                chunks.append(b.gather(ptr.base_s, idx_v, mask=mask_p, other=0, dtype=dt, size=sz))
            self.env[r.name] = VecTile((R, 1), dt, chunks)
            return

        # Generic 2D row-wise contiguous load
        cc = max(1, (C + VLEN - 1) // VLEN)
        chunks = []
        for m in range(R):
            rm = ptr.row_base_s if m == 0 else b.sbini("add", ptr.row_base_s, m)
            off = b.sbin("mul", rm, ptr.row_stride_s)
            if ptr.col_base_s is not None:
                off = b.sbin("add", off, ptr.col_base_s)
            base_m = b.sbin("add", ptr.base_s, self._scale_bytes_s(off, dt))
            for cj in range(cc):
                v = b.load(base_m, offset=cj * VLEN * eb, dtype=dt, size=sz)
                chunks.append(v)
        self.env[r.name] = VecTile((R, C), dt, chunks)

    def _store_2d_ptr(self, ptr: PtrVal, val: VecTile):
        b = self.b
        R, C = val.shape
        dt = val.dtype
        eb = self._elem_bytes(dt)
        sz = _SIZE_CODE[eb]
        chunks = self._get_chunks(val)
        if C == 1:
            n_ch = max(1, (R + VLEN - 1) // VLEN)
            rb_v = b.splat(ptr.row_base_s, dtype="i32")
            rs_v = b.splat(ptr.row_stride_s, dtype="i32")
            col_off_v = b.splat(ptr.col_base_s, dtype="i32") if ptr.col_base_s is not None else None
            for ci in range(n_ch):
                iota = b.arange()
                if ci > 0:
                    iota = b.vbin("add", iota, b.vmovi(ci * VLEN, dtype="i32"), dtype="i32")
                rm_v = b.vbin("add", rb_v, iota, dtype="i32")
                idx_v = b.vbin("mul", rm_v, rs_v, dtype="i32")
                if col_off_v is not None:
                    idx_v = b.vbin("add", idx_v, col_off_v, dtype="i32")
                mask_p = None
                if (ci + 1) * VLEN > R:
                    mask_p = b.vcmp("lt", iota, b.vmovi(R, dtype="i32"))
                b.scatter(ptr.base_s, idx_v, chunks[ci], mask=mask_p, size=sz)
            return
        cc = max(1, (C + VLEN - 1) // VLEN)
        for m in range(R):
            rm = ptr.row_base_s if m == 0 else b.sbini("add", ptr.row_base_s, m)
            off = b.sbin("mul", rm, ptr.row_stride_s)
            if ptr.col_base_s is not None:
                off = b.sbin("add", off, ptr.col_base_s)
            base_m = b.sbin("add", ptr.base_s, self._scale_bytes_s(off, dt))
            for cj in range(cc):
                b.store(base_m, chunks[m * cc + cj], offset=cj * VLEN * eb, size=sz)

    def _lower_load_tile(self, op: PTOOp):
        b = self.b
        r = op.results[0]
        ptr = self.env[op.operands[0].name]
        has_mask = op.attrs.get("has_mask", False)
        has_other = op.attrs.get("has_other", False)
        mask_t = self.env[op.operands[1].name] if has_mask else None
        other_t = self.env[op.operands[2].name] if has_other else None

        if len(r.ty.shape) == 2 and ptr.row_base_s is not None and ptr.row_stride_s is not None:
            self._load_2d_ptr(r, ptr)
            return

        dt = r.ty.dtype
        eb = self._elem_bytes(dt)
        sz = _SIZE_CODE[eb]
        n_ch = _tile_n_chunks(r.ty.shape)
        other_imm = 0
        other_is_const = False
        if other_t is not None and other_t.const_val is not None:
            other_is_const = True
            other_imm = _f32_bits(other_t.const_val) if dt in _FLOAT_DTYPES else int(other_t.const_val)

        masks = self._to_pred(mask_t) if mask_t is not None else [None] * n_ch
        other_ch = self._get_chunks(other_t) if (other_t is not None and not other_is_const) else None
        chunks = []
        if ptr.unit_stride_1d:
            addr = self._ptr_addr_s(ptr)
            for ci in range(n_ch):
                v = b.load(addr, offset=ci * VLEN * eb, mask=masks[ci],
                           other=(other_imm if other_is_const else 0), dtype=dt, size=sz)
                if other_ch is not None and masks[ci] is not None:
                    v = b.vselect(masks[ci], v, other_ch[ci])
                chunks.append(v)
        else:
            for ci in range(n_ch):
                v = b.gather(ptr.base_s, ptr.idx_chunks[ci], mask=masks[ci],
                             other=(other_imm if other_is_const else 0), dtype=dt, size=sz)
                if other_ch is not None and masks[ci] is not None:
                    v = b.vselect(masks[ci], v, other_ch[ci])
                chunks.append(v)
        self.env[r.name] = VecTile(r.ty.shape, dt, chunks)

    def _lower_store_tile(self, op: PTOOp):
        b = self.b
        ptr = self.env[op.operands[0].name]
        val = self.env[op.operands[1].name]
        if isinstance(val, AccTile):
            val = self._acc_to_vectile(val)
        has_mask = op.attrs.get("has_mask", False)
        mask_t = self.env[op.operands[2].name] if has_mask else None

        if len(val.shape) == 2 and ptr.row_base_s is not None and ptr.row_stride_s is not None:
            self._store_2d_ptr(ptr, val)
            return

        dt = val.dtype
        eb = self._elem_bytes(dt)
        sz = _SIZE_CODE[eb]
        v_chunks = self._get_chunks(val)
        n_ch = len(v_chunks)
        masks = self._to_pred(mask_t) if mask_t is not None else [None] * n_ch
        if ptr.unit_stride_1d:
            addr = self._ptr_addr_s(ptr)
            for ci in range(n_ch):
                b.store(addr, v_chunks[ci], offset=ci * VLEN * eb, mask=masks[ci], size=sz)
        else:
            for ci in range(n_ch):
                b.scatter(ptr.base_s, ptr.idx_chunks[ci], v_chunks[ci], mask=masks[ci], size=sz)

    def _lower_bin(self, op: PTOOp):
        from tnca_cc import mathlib
        b = self.b
        r = op.results[0]
        bkind = op.attrs["kind"]
        a_raw = self.env[op.operands[0].name]
        b_raw = self.env[op.operands[1].name]

        if r.ty.is_scalar:
            a, bv = self._as_vec(a_raw), self._as_vec(b_raw)
            assert isinstance(a, ScalarVal) and isinstance(bv, ScalarVal)
            if r.ty.dtype in _FLOAT_DTYPES:
                if bkind == "fdiv":
                    out = mathlib.div(b, self._k_f32, a.val, bv.val, dtype="f32")
                elif bkind == "fdiv_ieee":
                    out = mathlib.div_ieee(b, self._k_f32, a.val, bv.val, dtype="f32")
                else:
                    vop = {"fadd": "add", "fsub": "sub", "fmul": "mul",
                           "fmax": "max", "fmin": "min", "fmax_prop": "max", "fmin_prop": "min"}[bkind]
                    fmm = "prop" if bkind.endswith("_prop") else None
                    out = b.vbin(vop, a.val, bv.val, dtype="f32", fmm=fmm)
                self.env[r.name] = ScalarVal(out, "f32")
            elif bkind in ("sdiv", "udiv", "srem", "urem"):
                signed = bkind in ("sdiv", "srem")
                rem = bkind in ("srem", "urem")
                d_const = int(bv.const_val) if isinstance(bv.const_val, int) else None
                out = self._scalar_int_div(a.val, bv.val, signed=signed, remainder=rem, divisor_const=d_const)
                self.env[r.name] = ScalarVal(out, r.ty.dtype)
            else:
                sop = {"add": "add", "sub": "sub", "mul": "mul", "and": "and", "or": "or",
                       "xor": "xor", "shl": "shl", "ashr": "ashr", "lshr": "lshr",
                       "smax": "max", "smin": "min", "umax": "maxu", "umin": "minu", "mulhiu": "mulhu"}[bkind]
                out = b.sbin(sop, a.val, bv.val)
                cv = None
                if a.const_val is not None and bv.const_val is not None and bkind == "add":
                    cv = a.const_val + bv.const_val
                elif a.const_val is not None and bv.const_val is not None and bkind == "mul":
                    cv = a.const_val * bv.const_val
                self.env[r.name] = ScalarVal(out, r.ty.dtype, const_val=cv)
            return

        # Tile binary op — row-stream AccTile if present so 16 rows aren't materialized at once!
        if r.ty.dtype in _FLOAT_DTYPES and len(r.ty.shape) == 2 and r.ty.shape == (16, 16) and (
            isinstance(a_raw, AccTile) or isinstance(b_raw, AccTile)
            or (isinstance(a_raw, VecTile) and a_raw._col_src is not None)
            or (isinstance(b_raw, VecTile) and b_raw._col_src is not None)
        ):
            def f_pair_acc(x, y):
                if bkind == "fdiv":
                    return mathlib.div(b, self._k_f32, x, y, dtype="f32")
                if bkind == "fdiv_ieee":
                    return mathlib.div_ieee(b, self._k_f32, x, y, dtype="f32")
                vop = {"fadd": "add", "fsub": "sub", "fmul": "mul",
                       "fmax": "max", "fmin": "min", "fmax_prop": "max", "fmin_prop": "min"}[bkind]
                fmm = "prop" if bkind.endswith("_prop") else None
                return b.vbin(vop, x, y, dtype="f32", fmm=fmm)

            def get_row16(item, m):
                if isinstance(item, AccTile):
                    return b.acc_read(item.acc, b.const(m, dtype="i32"))
                if isinstance(item, VecTile) and item._col_src is not None:
                    return self._splat_col_row(item._col_src, m)
                return self._get_chunks(item)[m]

            chunks = [f_pair_acc(get_row16(a_raw, m), get_row16(b_raw, m)) for m in range(16)]
            self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, chunks)
            return

        a, bv = self._as_vec(a_raw), self._as_vec(b_raw)
        assert isinstance(a, VecTile) and isinstance(bv, VecTile)
        if r.ty.dtype == "i1":
            pa, pb = self._to_pred(a), self._to_pred(bv)
            pop = {"and": "and", "or": "or", "xor": "xor"}[bkind]
            self.env[r.name] = VecTile(r.ty.shape, "i1", [b.pbin(pop, x, y) for x, y in zip(pa, pb)], is_pred=True)
            return

        if r.ty.dtype in _FLOAT_DTYPES:
            def f_pair(x, y):
                if bkind == "fdiv":
                    return mathlib.div(b, self._k_f32, x, y, dtype="f32")
                if bkind == "fdiv_ieee":
                    return mathlib.div_ieee(b, self._k_f32, x, y, dtype="f32")
                vop = {"fadd": "add", "fsub": "sub", "fmul": "mul",
                       "fmax": "max", "fmin": "min", "fmax_prop": "max", "fmin_prop": "min"}[bkind]
                fmm = "prop" if bkind.endswith("_prop") else None
                return b.vbin(vop, x, y, dtype="f32", fmm=fmm)

            # Row-streaming splat when one operand is a lazy (R, 1) -> (R, C) broadcast (saves 15 VRF regs!)
            if len(r.ty.shape) == 2 and r.ty.shape[1] > 1 and (a._col_src is not None or bv._col_src is not None):
                R, C = r.ty.shape
                cc = max(1, (C + VLEN - 1) // VLEN)
                chunks = []
                a_ch = None if a._col_src is not None else self._get_chunks(a)
                b_ch = None if bv._col_src is not None else self._get_chunks(bv)
                for m in range(R):
                    xa = self._splat_col_row(a._col_src, m) if a._col_src is not None else None
                    yb = self._splat_col_row(bv._col_src, m) if bv._col_src is not None else None
                    for cj in range(cc):
                        x = xa if xa is not None else a_ch[m * cc + cj]
                        y = yb if yb is not None else b_ch[m * cc + cj]
                        chunks.append(f_pair(x, y))
                self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, chunks)
                return

            chunks = [f_pair(x, y) for x, y in zip(self._get_chunks(a), self._get_chunks(bv))]
            self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, chunks)
            return

        # Integer tile binary op — row-stream lazy (R, 1) -> (R, C) column broadcasts + propagate 1D/2D affine provenance!
        if bkind in ("sdiv", "udiv", "srem", "urem"):
            signed = bkind in ("sdiv", "srem")
            rem = bkind in ("srem", "urem")
            d_const = int(bv.const_val) if isinstance(bv.const_val, int) else None
            chunks = [
                self._vec_int_div(x, y, signed=signed, remainder=rem, divisor_const=d_const)
                for x, y in zip(self._get_chunks(a), self._get_chunks(bv))
            ]
            self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, chunks)
            return

        vop = {"add": "add", "sub": "sub", "mul": "mul", "and": "and", "or": "or", "xor": "xor",
               "shl": "shl", "ashr": "ashr", "lshr": "lshr",
               "smax": "max", "smin": "min", "umax": "maxu", "umin": "minu", "mulhiu": "mulhu"}[bkind]
        if len(r.ty.shape) == 2 and r.ty.shape[1] > 1 and (a._col_src is not None or bv._col_src is not None):
            R, C = r.ty.shape
            cc = max(1, (C + VLEN - 1) // VLEN)
            chunks = []
            a_ch = None if a._col_src is not None else self._get_chunks(a)
            b_ch = None if bv._col_src is not None else self._get_chunks(bv)
            for m in range(R):
                xa = self._splat_col_row(a._col_src, m) if a._col_src is not None else None
                yb = self._splat_col_row(bv._col_src, m) if bv._col_src is not None else None
                for cj in range(cc):
                    x = xa if xa is not None else a_ch[m * cc + cj]
                    y = yb if yb is not None else b_ch[m * cc + cj]
                    chunks.append(b.vbin(vop, x, y, dtype="i32"))
        else:
            chunks = [b.vbin(vop, x, y, dtype="i32") for x, y in zip(self._get_chunks(a), self._get_chunks(bv))]
        out_t = VecTile(r.ty.shape, r.ty.dtype, chunks)

        # 1D affine unit-stride tracking: splat(S) + (base + arange) => (S + base) + arange
        if len(r.ty.shape) == 1 and bkind == "add":
            if a.affine_base is not None and bv.affine_base is None:
                # check if bv came from a splat of a scalar
                bv_s = self._splat_scalar_of(op.operands[1])
                if bv_s is not None:
                    out_t.affine_base = b.sbin("add", a.affine_base, bv_s)
            elif bv.affine_base is not None and a.affine_base is None:
                a_s = self._splat_scalar_of(op.operands[0])
                if a_s is not None:
                    out_t.affine_base = b.sbin("add", bv.affine_base, a_s)
        # 2D affine tracking: (rm[:, None] * sa_m) and ((k0 + rk[None, :]) * sa_k)
        if len(r.ty.shape) == 2:
            R2, C2 = r.ty.shape
            if bkind == "mul":
                rb = a.affine_base if a.affine_base is not None else bv.affine_base
                st_op = op.operands[1] if a.affine_base is not None else op.operands[0]
                st_s = self._splat_scalar_of(st_op)
                if rb is not None and st_s is not None:
                    is_row = (R2 > 1 and C2 == 1) or self._is_row_varying(op.operands[0] if a.affine_base is not None else op.operands[1])
                    if is_row:
                        out_t._affine_2d = (rb, st_s, None, None, False)
                    else:
                        c_unit = self._is_const_one(st_op)
                        out_t._affine_2d = (None, None, rb, st_s, c_unit)
            elif bkind == "add":
                a2 = getattr(a, "_affine_2d", None)
                b2 = getattr(bv, "_affine_2d", None)
                if a2 is not None and b2 is not None:
                    rb = a2[0] if a2[0] is not None else b2[0]
                    rs = a2[1] if a2[1] is not None else b2[1]
                    cb = a2[2] if a2[2] is not None else b2[2]
                    cs = a2[3] if a2[3] is not None else b2[3]
                    cu = a2[4] or b2[4]
                    out_t._affine_2d = (rb, rs, cb, cs, cu)
                elif a.affine_base is not None and bv.affine_base is None:
                    bv_s = self._splat_scalar_of(op.operands[1])
                    if bv_s is not None:
                        out_t.affine_base = b.sbin("add", a.affine_base, bv_s)
                elif bv.affine_base is not None and a.affine_base is None:
                    a_s = self._splat_scalar_of(op.operands[0])
                    if a_s is not None:
                        out_t.affine_base = b.sbin("add", bv.affine_base, a_s)
        self.env[r.name] = out_t

    def _scalar_int_div(self, a, bv, *, signed: bool, remainder: bool, divisor_const: Optional[int]):
        b = self.b
        z = b.const(0)
        if signed:
            ma = b.sbin("sub", z, b.scmp("lt", a, z))
            mb = b.sbin("sub", z, b.scmp("lt", bv, z))
            ua = b.sbin("sub", b.sbin("xor", a, ma), ma)
            ub = b.sbin("sub", b.sbin("xor", bv, mb), mb)
        else:
            ua, ub = a, bv
        if divisor_const is not None and divisor_const > 0:
            d = divisor_const
            if d == 1:
                uq, ur = ua, z
            elif d & (d - 1) == 0:
                uq = b.sbini("lshr", ua, d.bit_length() - 1)
                ur = b.sbini("and", ua, d - 1)
            else:
                l = (d - 1).bit_length()
                m = ((1 << 32) * ((1 << l) - d)) // d + 1
                t1 = b.sbini("lshr", b.sbin("mul", ua, b.const(m)), 32)
                t = b.sbin("add", t1, b.sbini("lshr", b.sbin("sub", ua, t1), 1))
                uq = b.sbini("lshr", t, l - 1) if l > 1 else t
                ur = b.sbin("sub", ua, b.sbini("mul", uq, d))
        else:
            uq = b.sbini("add", z, 0)
            ur = b.sbini("add", z, 0)
            done = self._fresh_lbl("sdiv_done")
            one = b.scmp("eq", ub, b.const(1))
            b._emit("assign", [], [uq, ua])
            b.branch_nz(one, done)
            b._emit("assign", [], [uq, z])
            bit = b.sbini("add", b.const(31), 0)
            loop = self._fresh_lbl("sdiv_loop")
            b.label(loop)
            digit = b.sbini("and", b.sbin("lshr", ua, bit), 1)
            r1 = b.sbin("or", b.sbini("shl", ur, 1), digit)
            take = b.sbin("sub", z, b.scmp("geu", r1, ub))
            b._emit("assign", [], [ur, b.sbin("sub", r1, b.sbin("and", ub, take))])
            b._emit("assign", [], [uq, b.sbin("or", uq, b.sbin("and", b.sbin("shl", b.const(1), bit), take))])
            b._emit("assign", [], [bit, b.sbini("sub", bit, 1)])
            b.branch_nz(b.scmp("ge", bit, z), loop)
            b.label(done)
        if not signed:
            return ur if remainder else uq
        if remainder:
            return b.sbin("sub", b.sbin("xor", ur, ma), ma)
        mq = b.sbin("xor", ma, mb)
        return b.sbin("sub", b.sbin("xor", uq, mq), mq)

    def _vec_int_div(self, a, divisor, *, signed: bool, remainder: bool, divisor_const: Optional[int]):
        b = self.b
        zero, one = b.vmovi(0, dtype="i32"), b.vmovi(1, dtype="i32")
        if signed:
            aneg = b.vcmp("lt", a, zero)
            bneg = b.vcmp("lt", divisor, zero)
            ua = b.vselect(aneg, b.vbin("sub", zero, a, dtype="i32"), a)
            ub = b.vselect(bneg, b.vbin("sub", zero, divisor, dtype="i32"), divisor)
        else:
            ua, ub = a, divisor
        if divisor_const is not None and divisor_const > 0:
            d = divisor_const
            if d == 1:
                res = zero if remainder else ua
            elif d & (d - 1) == 0:
                res = (
                    b.vbin("and", ua, b.vmovi(d - 1, dtype="i32"), dtype="i32")
                    if remainder
                    else b.vbin("lshr", ua, b.vmovi(d.bit_length() - 1, dtype="i32"), dtype="i32")
                )
            elif 2 < d < (1 << 31):
                l = (d - 1).bit_length()
                m = ((1 << 32) * ((1 << l) - d)) // d + 1
                t1 = b.vbin("mulhu", ua, b.vmovi(m, dtype="i32"), dtype="i32")
                t = b.vbin("add", t1, b.vbin("lshr", b.vbin("sub", ua, t1, dtype="i32"), one, dtype="i32"), dtype="i32")
                uq = b.vbin("lshr", t, b.vmovi(l - 1, dtype="i32"), dtype="i32") if l > 1 else t
                res = b.vbin("sub", ua, b.vbin("mul", uq, b.vmovi(d, dtype="i32"), dtype="i32"), dtype="i32") if remainder else uq
            else:
                res = None
            if res is not None:
                if not signed:
                    return res
                neg = aneg if remainder else b.pbin("xor", aneg, bneg)
                return b.vselect(neg, b.vbin("sub", zero, res, dtype="i32"), res)
        q, rem = b.vmovi(0, dtype="i32"), b.vmovi(0, dtype="i32")
        bit = b.sbini("add", b.const(31), 0)
        loop = self._fresh_lbl("vdiv_loop")
        b.label(loop)
        shift = b.splat(bit, dtype="i32")
        digit = b.vbin("and", b.vbin("lshr", ua, shift, dtype="i32"), one, dtype="i32")
        r1 = b.vbin("or", b.vbin("shl", rem, one, dtype="i32"), digit, dtype="i32")
        overflow = b.vcmp("lt", rem, zero)
        take = b.pbin("or", overflow, b.vcmp("geu", r1, ub))
        rnext = b.vselect(take, b.vbin("sub", r1, ub, dtype="i32"), r1)
        qnext = b.vbin("or", q, b.vselect(take, b.vbin("shl", one, shift, dtype="i32"), zero), dtype="i32")
        b._emit("assign", [], [rem, rnext])
        b._emit("assign", [], [q, qnext])
        b._emit("assign", [], [bit, b.sbini("sub", bit, 1)])
        b.branch_nz(b.scmp("ge", bit, b.const(0)), loop)
        res = rem if remainder else q
        if signed:
            neg = aneg if remainder else b.pbin("xor", aneg, bneg)
            res = b.vselect(neg, b.vbin("sub", zero, res, dtype="i32"), res)
        return res

    def _splat_scalar_of(self, val: PTOValue):
        """Find scalar TNCA Value if `val` was produced by texpands/const (walking broadcasts)."""
        def find_op(stmts, name):
            for st in stmts:
                if isinstance(st, PTOOp):
                    if any(r.name == name for r in st.results):
                        return st
                elif isinstance(st, PTOForOp):
                    f = find_op(st.body, name)
                    if f: return f
                elif isinstance(st, PTOIfOp):
                    f = find_op(st.then_body, name) or find_op(st.else_body, name)
                    if f: return f
            return None
        cur = val.name
        for _ in range(6):
            op = find_op(self.pto.body, cur)
            if op is None:
                return None
            if op.op == "texpands":
                sv = self.env[op.operands[0].name]
                return sv.val if isinstance(sv, ScalarVal) else None
            if op.op == "const" and op.attrs.get("value") is not None:
                return self.b.const(int(op.attrs["value"]), dtype="i32")
            if op.op in ("tbroadcast", "texpand_dims", "treshape"):
                cur = op.operands[0].name
                continue
            tv = self.env.get(cur)
            if isinstance(tv, VecTile) and tv.shape in ((1,), (1, 1)) and not tv.is_pred:
                return self.b.vextract(self._get_chunks(tv)[0], 0, dtype="i32")
            return None
        return None

    def _is_const_one(self, val: PTOValue) -> bool:
        tv = self.env.get(val.name)
        return getattr(tv, "const_val", None) == 1

    def _is_row_varying(self, val: PTOValue) -> bool:
        """True if a 2D tile was broadcast from (R, 1) (varies along rows)."""
        def find_op(stmts, name):
            for st in stmts:
                if isinstance(st, PTOOp):
                    if any(r.name == name for r in st.results):
                        return st
                elif isinstance(st, PTOForOp):
                    f = find_op(st.body, name)
                    if f: return f
            return None
        cur = val.name
        for _ in range(6):
            op = find_op(self.pto.body, cur)
            if op is None:
                return False
            if op.op == "tbroadcast":
                s_sh = op.operands[0].ty.shape
                return len(s_sh) == 2 and s_sh[1] == 1 and s_sh[0] > 1
            if op.op == "texpand_dims":
                return op.attrs.get("axis") == 1
            if op.op == "tbin":
                cur = op.operands[0].name
                continue
            return False
        return False

    def _lower_un(self, op: PTOOp):
        from tnca_cc import mathlib
        b = self.b
        r = op.results[0]
        ukind = op.attrs["kind"]
        src = self._as_vec(self.env[op.operands[0].name])

        def apply_u(v):
            if ukind in ("neg", "abs"):
                return b.vun(ukind, v, dtype="f32")
            if ukind == "exp2":
                return b.vun("exp2", v, dtype="f32")
            if ukind == "log2":
                return b.vun("log2", v, dtype="f32")
            if ukind == "exp":
                return mathlib.exp(b, self._k_f32, v, dtype="f32")
            if ukind == "log":
                return mathlib.log(b, self._k_f32, v, dtype="f32")
            if ukind == "rcp":
                return mathlib.rcp(b, self._k_f32, v, dtype="f32")
            if ukind == "rsqrt":
                return mathlib.rsqrt(b, self._k_f32, v, dtype="f32")
            if ukind == "sqrt":
                return mathlib.sqrt(b, self._k_f32, v, dtype="f32")
            if ukind in ("sin", "cos", "erf"):
                return getattr(mathlib, ukind)(b, self._k_f32, v, dtype="f32")
            raise NotImplementedError(f"Emitter B unary op: {ukind}")

        if r.ty.is_scalar:
            self.env[r.name] = ScalarVal(apply_u(src.val), "f32")
        else:
            self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, [apply_u(c) for c in self._get_chunks(src)])

    def _lower_cvt(self, op: PTOOp):
        b = self.b
        r = op.results[0]
        src_p = op.operands[0]
        src = self.env[src_p.name]
        ckind = op.attrs.get("kind", "")
        sdt, ddt = src_p.ty.dtype, r.ty.dtype

        if r.ty.is_scalar:
            assert isinstance(src, ScalarVal)
            if ckind == "sitofp":
                v = b.vcvt("s32", "f32", b.splat(src.val, dtype="i32"))
                self.env[r.name] = ScalarVal(v, "f32")
            elif ckind == "uitofp":
                v = b.vcvt("u32", "f32", b.splat(src.val, dtype="i32"))
                self.env[r.name] = ScalarVal(v, "f32")
            elif ckind == "fptosi":
                v = b.vcvt("f32", "s32", src.val)
                self.env[r.name] = ScalarVal(b.vextract(v, 0, dtype="i32"), "i32")
            elif ckind == "fptoui":
                v = b.vcvt("f32", "u32", src.val)
                self.env[r.name] = ScalarVal(b.vextract(v, 0, dtype="i32"), "u32")
            elif ckind in ("extsi", "extui", "trunci"):
                self.env[r.name] = ScalarVal(src.val, ddt, const_val=src.const_val)
            else:
                v = b.vcvt(sdt, ddt, src.val) if sdt != ddt else src.val
                self.env[r.name] = ScalarVal(v, ddt)
            return

        src = self._as_vec(src)
        assert isinstance(src, VecTile)
        src_chunks = self._get_chunks(src)
        if ckind in ("extsi", "extui", "trunci") or sdt == ddt:
            self.env[r.name] = VecTile(r.ty.shape, ddt, list(src_chunks), affine_base=src.affine_base)
            return
        cvt_src = {"i32": "s32", "u32": "u32"}.get(sdt, sdt)
        cvt_dst = {"i32": "s32", "u32": "u32"}.get(ddt, ddt)
        only_mat = self._mat_users.get(r.name, False) and not self._non_mat_users.get(r.name, False)
        if only_mat and r.ty.shape == (16, 16) and ddt in ("f16", "bf16"):
            # Pair-stream f32 -> f16/bf16 directly into 8 packed MMA registers (saves 16 VRF regs!)
            iota = b.arange()
            j = b.vbin("and", iota, b.vmovi(7, dtype="i32"), dtype="i32")
            idx_even = b.vbin("shl", j, b.vmovi(1, dtype="i32"), dtype="i32")
            idx_odd = b.vbin("or", idx_even, b.vmovi(1, dtype="i32"), dtype="i32")
            p_lo = b.vcmp("lt", iota, b.vmovi(8, dtype="i32"))
            m16 = b.vmovi(0xFFFF, dtype="i32")
            sh16 = b.vmovi(16, dtype="i32")
            regs = []
            for reg in range(8):
                c0 = b.vcvt(cvt_src, cvt_dst, src_chunks[2 * reg])
                c1 = b.vcvt(cvt_src, cvt_dst, src_chunks[2 * reg + 1])
                ev = b.vselect(p_lo, b.vshuffle("permute", c0, idx_even, dtype="i32"), b.vshuffle("permute", c1, idx_even, dtype="i32"))
                od = b.vselect(p_lo, b.vshuffle("permute", c0, idx_odd, dtype="i32"), b.vshuffle("permute", c1, idx_odd, dtype="i32"))
                regs.append(b.vbin("or", b.vbin("and", ev, m16, dtype="i32"), b.vbin("shl", od, sh16, dtype="i32"), dtype="i32"))
            self.env[r.name] = PackedMatTile(regs, (16, 16), ddt)
            return
        chunks = [b.vcvt(cvt_src, cvt_dst, c) for c in src_chunks]
        self.env[r.name] = VecTile(r.ty.shape, ddt, chunks)

    def _lower_cmp(self, op: PTOOp):
        b = self.b
        r = op.results[0]
        pred = op.attrs["pred"]
        is_f = op.attrs.get("is_float", False)
        a, bv = self._as_vec(self.env[op.operands[0].name]), self._as_vec(self.env[op.operands[1].name])
        cc_map = {
            "eq": "eq", "ne": "ne",
            "slt": "lt", "sle": "le", "sgt": "gt", "sge": "ge",
            "ult": "ltu", "ule": "leu", "ugt": "gtu", "uge": "geu",
            "lt": "lt", "le": "le", "gt": "gt", "ge": "ge",
            "o": "o", "uo": "uo",
        }
        cc = cc_map[pred]
        if r.ty.is_scalar:
            if is_f:
                p = b.vcmp(cc, a.val, bv.val)
                self.env[r.name] = ScalarVal(b.vextract(self._pred_to_vec(p), 0, dtype="i32"), "i1")
            else:
                self.env[r.name] = ScalarVal(b.scmp(cc, a.val, bv.val), "i1")
        else:
            a_ch, b_ch = self._get_chunks(a), self._get_chunks(bv)
            if len(a_ch) <= 4:
                chunks = [b.vcmp(cc, x, y) for x, y in zip(a_ch, b_ch)]
                self.env[r.name] = VecTile(r.ty.shape, "i1", chunks, is_pred=True)
            else:
                # core-r42 has 15 allocatable predicate regs (p1..p15); stream predicates to i32 0/1 chunks!
                chunks = [self._pred_to_vec(b.vcmp(cc, x, y)) for x, y in zip(a_ch, b_ch)]
                self.env[r.name] = VecTile(r.ty.shape, "i1", chunks, is_pred=False)

    def _transpose_16x16(self, rows_16: List[Any], dt: str) -> List[Any]:
        """In-register 4-stage XOR-butterfly 16x16 SIMD transpose (128 SIMD ops, 0 memory traffic)."""
        b = self.b
        vdt = "f32" if dt == "f32" else "i32"
        cur = list(rows_16)
        iota = b.arange()
        z = b.vmovi(0, dtype="i32")
        for stride in (1, 2, 4, 8):
            st_s = b.const(stride, dtype="i32")
            p_even = b.vcmp("eq", b.vbin("and", iota, b.vmovi(stride, dtype="i32"), dtype="i32"), z)
            nxt = [None] * 16
            for idx_a in range(16):
                if (idx_a & stride) != 0:
                    continue
                idx_b = idx_a | stride
                va, vb = cur[idx_a], cur[idx_b]
                va_x = b.vshuffle("xor", va, st_s, dtype=vdt)
                vb_x = b.vshuffle("xor", vb, st_s, dtype=vdt)
                nxt[idx_a] = b.vselect(p_even, va, vb_x)
                nxt[idx_b] = b.vselect(p_even, va_x, vb)
            cur = nxt
        return cur

    def _lower_trans(self, op: PTOOp):
        r = op.results[0]
        src = self._as_vec(self.env[op.operands[0].name])
        assert isinstance(src, VecTile) and len(src.shape) == 2
        R, C = src.shape
        assert R % 16 == 0 and C % 16 == 0, f"Emitter B ttrans requires multiples of 16, got {src.shape}"
        mr, mc = R // 16, C // 16
        s_chunks = self._get_chunks(src)
        # Destination has shape (C, R): mc block-rows x mr block-cols
        blocks_t = [[None for _ in range(mr)] for _ in range(mc)]
        for br in range(mr):
            for bc in range(mc):
                sub_16 = [s_chunks[(br * 16 + row_i) * mc + bc] for row_i in range(16)]
                blocks_t[bc][br] = self._transpose_16x16(sub_16, src.dtype)
        out_chunks = []
        for bc in range(mc):
            for row_o in range(16):
                for br in range(mr):
                    out_chunks.append(blocks_t[bc][br][row_o])
        vt = VecTile(r.ty.shape, r.ty.dtype, out_chunks)
        only_mat = self._mat_users.get(r.name, False) and not self._non_mat_users.get(r.name, False)
        if only_mat and r.ty.dtype in ("f16", "bf16", "e4m3", "e5m2"):
            self.env[r.name] = PackedMatTile(self._pack_vectile_to_regs(vt), r.ty.shape, r.ty.dtype)
        else:
            self.env[r.name] = vt

    def _lower_reduce(self, op: PTOOp):
        b = self.b
        r = op.results[0]
        src = self._as_vec(self.env[op.operands[0].name])
        rkind = op.attrs.get("kind", "sum")
        rop = {"sum": "add", "max": "max", "min": "min", "max_prop": "max", "min_prop": "min",
               "and": "and", "or": "or", "xor": "xor"}[rkind]
        fmm = "prop" if rkind.endswith("_prop") else None
        is_f = r.ty.dtype in _FLOAT_DTYPES
        vdt = "f32" if is_f else "i32"
        s_chunks = self._get_chunks(src)

        if len(src.shape) == 1:
            acc = s_chunks[0]
            for c in s_chunks[1:]:
                acc = b.vbin(rop, acc, c, dtype=vdt, fmm=fmm)
            mask_p = None
            if src.shape[0] < VLEN:
                mask_p = b.vcmp("lt", b.arange(), b.vmovi(src.shape[0], dtype="i32"))
            out = b.reduce(rop, acc, mask=mask_p, dtype=vdt, broadcast=is_f)
            self.env[r.name] = ScalarVal(out, "f32" if is_f else r.ty.dtype)
            return

        assert len(src.shape) == 2
        R, C = src.shape
        ax = op.attrs.get("axis", 0)
        if ax == 1:
            if C == 1:
                self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, list(s_chunks))
                return
            cc = max(1, (C + VLEN - 1) // VLEN)
            col_mask = None
            if C < VLEN:
                col_mask = b.vcmp("lt", b.arange(), b.vmovi(C, dtype="i32"))
            # Issue all row reductions first so they overlap in the pipeline, then pack into ceil(R/16) chunks!
            row_scalars = []
            for m in range(R):
                acc = s_chunks[m * cc]
                for cj in range(1, cc):
                    acc = b.vbin(rop, acc, s_chunks[m * cc + cj], dtype=vdt, fmm=fmm)
                row_scalars.append(b.reduce(rop, acc, mask=col_mask, dtype=vdt, broadcast=False))
            n_out = max(1, (R + VLEN - 1) // VLEN)
            out_chunks = []
            for ci in range(n_out):
                ov = self._k_f32(0.0) if is_f else b.vmovi(0, dtype="i32")
                for lane_i in range(VLEN):
                    m_idx = ci * VLEN + lane_i
                    if m_idx < R:
                        b.vinsert(ov, lane_i, row_scalars[m_idx])
                out_chunks.append(ov)
            self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, out_chunks)
            return

        # axis == 0: column-wise reduction (R, C) -> (1, C) or (C,)
        if C == 1:
            acc = s_chunks[0]
            for c in s_chunks[1:]:
                acc = b.vbin(rop, acc, c, dtype=vdt, fmm=fmm)
            rmask = b.vcmp("lt", b.arange(), b.vmovi(R, dtype="i32")) if R < VLEN else None
            red_v = b.reduce(rop, acc, mask=rmask, dtype=vdt, broadcast=True)
            self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, [red_v])
            return
        cc = max(1, (C + VLEN - 1) // VLEN)
        col_chunks = []
        for cj in range(cc):
            acc = s_chunks[0 * cc + cj]
            for m in range(1, R):
                acc = b.vbin(rop, acc, s_chunks[m * cc + cj], dtype=vdt, fmm=fmm)
            col_chunks.append(acc)
        self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, col_chunks)

    def _lower_argreduce(self, op: PTOOp):
        """1D and 2D dual-operand argmax/argmin matching TNCA tie-breaking (lowest index wins)."""
        b = self.b
        rv, ri = op.results[0], op.results[1]
        sv, si = self._as_vec(self.env[op.operands[0].name]), self._as_vec(self.env[op.operands[1].name])
        is_min = (op.attrs.get("kind") == "argmin")
        cc = "lt" if is_min else "gt"
        vdt = "f32" if rv.ty.dtype in _FLOAT_DTYPES else "i32"
        sv_ch, si_ch = self._get_chunks(sv), self._get_chunks(si)

        def pair_select(v_cand, i_cand, v_cur, i_cur):
            better_v = b.vcmp(cc, v_cand, v_cur)
            eq_v = b.vcmp("eq", v_cand, v_cur)
            better_i = b.vcmp("lt", i_cand, i_cur)
            take = b.pbin("or", better_v, b.pbin("and", eq_v, better_i))
            return b.vselect(take, v_cand, v_cur), b.vselect(take, i_cand, i_cur)

        def fold16(v, idx):
            for stride in (1, 2, 4, 8):
                st_s = b.const(stride, dtype="i32")
                v_sh = b.vshuffle("down", v, st_s, dtype=vdt)
                i_sh = b.vshuffle("down", idx, st_s, dtype="i32")
                v, idx = pair_select(v_sh, i_sh, v, idx)
            return v, idx

        if len(sv.shape) == 1:
            v, idx = sv_ch[0], si_ch[0]
            for c_v, c_i in zip(sv_ch[1:], si_ch[1:]):
                v, idx = pair_select(c_v, c_i, v, idx)
            v, idx = fold16(v, idx)
            s_v = b.vextract(v, 0, dtype="i32")
            self.env[rv.name] = ScalarVal(b.splat(s_v, dtype="f32") if vdt == "f32" else s_v, "f32" if vdt == "f32" else rv.ty.dtype)
            self.env[ri.name] = ScalarVal(b.vextract(idx, 0, dtype="i32"), ri.ty.dtype)
            return

        R, C = sv.shape
        ax = op.attrs.get("axis", 0)
        n_c = max(1, (C + VLEN - 1) // VLEN)
        if ax == 1:
            val_s, idx_s = [], []
            for m in range(R):
                v, idx = sv_ch[m * n_c], si_ch[m * n_c]
                for cj in range(1, n_c):
                    v, idx = pair_select(sv_ch[m * n_c + cj], si_ch[m * n_c + cj], v, idx)
                v, idx = fold16(v, idx)
                val_s.append(b.vextract(v, 0, dtype="i32"))
                idx_s.append(b.vextract(idx, 0, dtype="i32"))
            n_out = max(1, (R + VLEN - 1) // VLEN)
            v_out, i_out = [], []
            for ci in range(n_out):
                ov = self._k_f32(0.0) if vdt == "f32" else b.vmovi(0, dtype="i32")
                oi = b.vmovi(0, dtype="i32")
                for lane_i in range(VLEN):
                    m_idx = ci * VLEN + lane_i
                    if m_idx < R:
                        b.vinsert(ov, lane_i, val_s[m_idx])
                        b.vinsert(oi, lane_i, idx_s[m_idx])
                v_out.append(ov)
                i_out.append(oi)
            self.env[rv.name] = VecTile(rv.ty.shape, rv.ty.dtype, v_out)
            self.env[ri.name] = VecTile(ri.ty.shape, ri.ty.dtype, i_out)
            return

        # axis == 0
        v_cols, i_cols = [], []
        for cj in range(n_c):
            v, idx = sv_ch[0 * n_c + cj], si_ch[0 * n_c + cj]
            for m in range(1, R):
                v, idx = pair_select(sv_ch[m * n_c + cj], si_ch[m * n_c + cj], v, idx)
            v_cols.append(v)
            i_cols.append(idx)
        self.env[rv.name] = VecTile(rv.ty.shape, rv.ty.dtype, v_cols)
        self.env[ri.name] = VecTile(ri.ty.shape, ri.ty.dtype, i_cols)

    def _lower_scan(self, op: PTOOp):
        """Prefix scan via exact TNCA Hillis-Steele shuffle-up order (0-bit diff with R42 CA!)."""
        b = self.b
        r = op.results[0]
        src = self.env[op.operands[0].name]
        skind = op.attrs.get("kind", "sum")
        vop = {"sum": "add", "prod": "mul", "max": "max", "min": "min"}[skind]
        dt = "f32" if r.ty.dtype in _FLOAT_DTYPES else "i32"
        v = src.chunks[0]
        iota = b.arange()
        for stride in (1, 2, 4, 8):
            st_s = b.const(stride, dtype="i32")
            p = b.vcmp("ge", iota, b.splat(st_s, dtype="i32"))
            sh = b.vshuffle("up", v, st_s, dtype=dt)
            comb = b.vbin(vop, sh, v, dtype=dt)
            v = b.vselect(p, comb, v)
        self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, [v])

    def _pack_vectile_to_regs(self, vt: VecTile) -> List[Any]:
        """Pack an in-register sub-word VecTile into flat row-major MMA fragment registers (0 memory spills)."""
        b = self.b
        R, C = vt.shape
        dt = vt.dtype
        chunks = self._get_chunks(vt)
        if dt == "f32" and (R, C) == (16, 16):
            return list(chunks)

        iota = b.arange()
        if dt in ("f16", "bf16"):
            j = b.vbin("and", iota, b.vmovi(7, dtype="i32"), dtype="i32")
            idx_even = b.vbin("shl", j, b.vmovi(1, dtype="i32"), dtype="i32")
            idx_odd = b.vbin("or", idx_even, b.vmovi(1, dtype="i32"), dtype="i32")
            p_lo = b.vcmp("lt", iota, b.vmovi(8, dtype="i32"))
            m16 = b.vmovi(0xFFFF, dtype="i32")
            sh16 = b.vmovi(16, dtype="i32")

            def pack_pair_16(c0, c1):
                ev0 = b.vshuffle("permute", c0, idx_even, dtype="i32")
                ev1 = b.vshuffle("permute", c1, idx_even, dtype="i32")
                od0 = b.vshuffle("permute", c0, idx_odd, dtype="i32")
                od1 = b.vshuffle("permute", c1, idx_odd, dtype="i32")
                ev = b.vselect(p_lo, ev0, ev1)
                od = b.vselect(p_lo, od0, od1)
                return b.vbin("or", b.vbin("and", ev, m16, dtype="i32"), b.vbin("shl", od, sh16, dtype="i32"), dtype="i32")

            if (R, C) == (16, 16):
                return [pack_pair_16(chunks[2 * reg], chunks[2 * reg + 1]) for reg in range(8)]
            if (R, C) == (16, 32):
                return [pack_pair_16(chunks[2 * m], chunks[2 * m + 1]) for m in range(16)]
            if (R, C) == (32, 16):
                return [pack_pair_16(chunks[2 * reg], chunks[2 * reg + 1]) for reg in range(16)]

        if dt in ("e4m3", "e5m2"):
            j = b.vbin("and", iota, b.vmovi(3, dtype="i32"), dtype="i32")
            i0 = b.vbin("shl", j, b.vmovi(2, dtype="i32"), dtype="i32")
            i1 = b.vbin("or", i0, b.vmovi(1, dtype="i32"), dtype="i32")
            i2 = b.vbin("or", i0, b.vmovi(2, dtype="i32"), dtype="i32")
            i3 = b.vbin("or", i0, b.vmovi(3, dtype="i32"), dtype="i32")
            p4 = b.vcmp("lt", iota, b.vmovi(4, dtype="i32"))
            p8 = b.vcmp("lt", iota, b.vmovi(8, dtype="i32"))
            p12 = b.vcmp("lt", iota, b.vmovi(12, dtype="i32"))
            m8 = b.vmovi(0xFF, dtype="i32")

            def pack16_u8_to_4w(ch):
                b0 = b.vbin("and", b.vshuffle("permute", ch, i0, dtype="i32"), m8, dtype="i32")
                b1 = b.vbin("shl", b.vbin("and", b.vshuffle("permute", ch, i1, dtype="i32"), m8, dtype="i32"), b.vmovi(8, dtype="i32"), dtype="i32")
                b2 = b.vbin("shl", b.vbin("and", b.vshuffle("permute", ch, i2, dtype="i32"), m8, dtype="i32"), b.vmovi(16, dtype="i32"), dtype="i32")
                b3 = b.vbin("shl", b.vbin("and", b.vshuffle("permute", ch, i3, dtype="i32"), m8, dtype="i32"), b.vmovi(24, dtype="i32"), dtype="i32")
                return b.vbin("or", b.vbin("or", b0, b1, dtype="i32"), b.vbin("or", b2, b3, dtype="i32"), dtype="i32")

            def merge4(q0, q1, q2, q3):
                u01 = b.vselect(p4, q0, q1)
                u012 = b.vselect(p8, u01, q2)
                return b.vselect(p12, u012, q3)

            if (R, C) in ((16, 32), (32, 16), (16, 16)):
                n_regs = len(chunks) // 4
                regs = []
                for reg in range(n_regs):
                    q0 = pack16_u8_to_4w(chunks[4 * reg + 0])
                    q1 = pack16_u8_to_4w(chunks[4 * reg + 1])
                    q2 = pack16_u8_to_4w(chunks[4 * reg + 2])
                    q3 = pack16_u8_to_4w(chunks[4 * reg + 3])
                    regs.append(merge4(q0, q1, q2, q3))
                return regs

        raise NotImplementedError(f"Emitter B cannot pack VecTile shape={vt.shape} dtype={dt} to MMA fragment")

    def _lower_matmul(self, op: PTOOp):
        b = self.b
        r = op.results[0]
        if op.op == "tmatmul_acc":
            c_in = self.env[op.operands[0].name]
            a = self.env[op.operands[1].name]
            bv = self.env[op.operands[2].name]
        else:
            c_in = None
            a = self.env[op.operands[0].name]
            bv = self.env[op.operands[1].name]

        # Bit-exact f32 vector-FMA path when target lacks CAPABILITY0.MATRIX_F32 (matches frontend._dot_f32!)
        if a.dtype == "f32" and bv.dtype == "f32" and not self.target.has("matrix_f32"):
            a = self._as_vec(a)
            bv = self._as_vec(bv)
            assert isinstance(a, VecTile) and isinstance(bv, VecTile)
            a_ch, b_ch = self._get_chunks(a), self._get_chunks(bv)
            R, K = a.shape
            if isinstance(c_in, AccTile):
                acc = c_in.acc
                rows = [b.acc_read(acc, b.const(m, dtype="i32")) for m in range(R)]
            elif isinstance(c_in, VecTile):
                acc = None
                rows = list(self._get_chunks(c_in))
            else:
                acc = None
                rows = [self._k_f32(0.0) for _ in range(R)]
            out_rows = []
            for m in range(R):
                v = rows[m]
                for k in range(K):
                    a_mk = b.splat(b.vextract(a_ch[m], k, dtype="i32"), dtype="f32")
                    v = b.vfma(a_mk, b_ch[k], v, dtype="f32")
                if acc is not None:
                    b.acc_write(acc, b.const(m, dtype="i32"), v)
                out_rows.append(v)
            if acc is not None and self._chain_acc_results.get(r.name, False):
                self.env[r.name] = AccTile(acc=acc, shape=(R, bv.shape[1]), dtype="f32")
            else:
                self.env[r.name] = VecTile((R, bv.shape[1]), "f32", out_rows)
            return

        if isinstance(a, AccTile):
            a = self._acc_to_vectile(a)
        if isinstance(bv, AccTile):
            bv = self._acc_to_vectile(bv)

        if isinstance(a, PackedMatTile):
            a_regs = a.regs
        else:
            a_regs = getattr(a, "_packed_regs", None)
            if a_regs is None:
                a_regs = self._pack_vectile_to_regs(a)
                a._packed_regs = a_regs

        if isinstance(bv, PackedMatTile):
            b_regs = bv.regs
        else:
            b_regs = getattr(bv, "_packed_regs", None)
            if b_regs is None:
                b_regs = self._pack_vectile_to_regs(bv)
                bv._packed_regs = b_regs

        if c_in is not None:
            if isinstance(c_in, AccTile):
                acc = c_in.acc
            else:
                acc = self._get_scratch_acc()
                if isinstance(c_in, VecTile) and c_in.const_val == 0.0:
                    b.acc_zero(acc)
                else:
                    c_ch = self._get_chunks(c_in)
                    for row_i in range(16):
                        b.acc_write(acc, b.const(row_i, dtype="i32"), c_ch[row_i])
        else:
            acc = self._get_scratch_acc()
            b.acc_zero(acc)

        win_a, win_b, bar = self._get_mma_resources(len(a_regs), len(b_regs))
        for idx, vr in enumerate(a_regs):
            b.window_put(win_a, idx, vr)
        for idx, vr in enumerate(b_regs):
            b.window_put(win_b, idx, vr)

        K = a.shape[1]
        k_str = f"k{K}"
        tok = b.barrier_arm(bar, arrivals=0, ops=1)
        b.mma_async(acc, win_a, win_b, tok, dtype=a.dtype, k=k_str)
        b.barrier_wait(tok)
        at = AccTile(acc=acc, shape=(16, 16), dtype="f32")
        if self._chain_acc_results.get(r.name, False):
            self.env[r.name] = at
        else:
            self.env[r.name] = self._acc_to_vectile(at)

    def _clone_slot_for(self, val: Any, hint_name: str):
        b = self.b
        if isinstance(val, AccTile):
            val = self._acc_to_vectile(val)
        if isinstance(val, ScalarVal):
            if val.dtype in _FLOAT_DTYPES:
                slot = b.vbin("add", val.val, self._k_f32(0.0), dtype="f32")
            else:
                slot = b.sbin("add", val.val, b.const(0, dtype=("i64" if val.dtype in ("i64", "u64") else "i32")))
            return ("scalar", ScalarVal(slot, val.dtype))
        assert isinstance(val, VecTile)
        if val.is_pred:
            # Materialize predicate as i32 0/1 slot for safe cross-branch / loop assignment
            vecs = [b.sbin if False else b.vbin("add", self._pred_to_vec(p), b.vmovi(0, dtype="i32"), dtype="i32") for p in self._to_pred(val)]
            return ("pred_vec", VecTile(val.shape, "i1", [b.vcmp("ne", v, b.vmovi(0, dtype="i32")) for v in vecs], is_pred=True))
        vdt = "f32" if val.dtype in _FLOAT_DTYPES else "i32"
        z = self._k_f32(0.0) if vdt == "f32" else b.vmovi(0, dtype="i32")
        slots = [b.vbin("add", ch, z, dtype=vdt) for ch in self._get_chunks(val)]
        return ("tile", VecTile(val.shape, val.dtype, slots))

    def _lower_for(self, st: PTOForOp):
        b = self.b
        lb = self.env[st.lb.name].val
        ub = self.env[st.ub.name].val
        step = self.env[st.step.name].val

        iv = b.sbin("add", lb, b.const(0, dtype="i32"))
        self.env[st.iv.name] = ScalarVal(iv, st.iv.ty.dtype)

        carried = []
        acc_slots_used = 0
        for (ia, init_v), yv_pre in zip(zip(st.iter_args, st.init_vals), st.yield_vals):
            iv_val = self.env[init_v.name]
            # Store up to 3 (16, 16) f32 loop-carried tiles in dedicated hardware Accumulators (a1..a3 -> 0 VRF regs!)
            if (
                acc_slots_used < 3
                and isinstance(iv_val, (VecTile, AccTile))
                and iv_val.shape == (16, 16)
                and iv_val.dtype == "f32"
            ):
                acc_slots_used += 1
                acc = b.accumulator(name=f"acc_{ia.name}")
                if isinstance(iv_val, VecTile) and iv_val.const_val == 0.0:
                    b.acc_zero(acc)
                else:
                    iv_vec = self._as_vec(iv_val)
                    for row_i, ch in enumerate(self._get_chunks(iv_vec)):
                        b.acc_write(acc, b.const(row_i, dtype="i32"), ch)
                at = AccTile(acc=acc, shape=(16, 16), dtype="f32")
                self.env[ia.name] = at
                self._inplace_acc_targets[yv_pre.name] = acc
                carried.append(("acc", ia, at))
            else:
                kind_c, slot_obj = self._clone_slot_for(iv_val, ia.name)
                self.env[ia.name] = slot_obj
                if kind_c == "tile" and slot_obj.shape == (16, 16) and self._use_counts.get(yv_pre.name, 0) == 1:
                    self._inplace_vec_targets[yv_pre.name] = slot_obj.chunks
                carried.append((kind_c, ia, slot_obj))

        lbl_head = self._fresh_lbl("for_head")
        lbl_done = self._fresh_lbl("for_done")
        b.label(lbl_head)
        cond_done = b.scmp("ge", iv, ub)
        b.branch_nz(cond_done, lbl_done)

        self._lower_stmts(st.body)

        for (kind_c, ia, slot_obj), yv in zip(carried, st.yield_vals):
            y_val = self.env[yv.name]
            if kind_c == "acc":
                if isinstance(y_val, AccTile) and y_val.acc is slot_obj.acc:
                    pass
                else:
                    y_vec = self._as_vec(y_val)
                    for row_i, src_ch in enumerate(self._get_chunks(y_vec)):
                        b.acc_write(slot_obj.acc, b.const(row_i, dtype="i32"), src_ch)
            elif kind_c == "scalar":
                b._emit("assign", [], [slot_obj.val, y_val.val])
            else:
                y_val = self._as_vec(y_val)
                for dst_ch, src_ch in zip(slot_obj.chunks, self._get_chunks(y_val)):
                    if dst_ch is not src_ch:
                        b._emit("assign", [], [dst_ch, src_ch])

        next_iv = b.sbin("add", iv, step)
        b._emit("assign", [], [iv, next_iv])
        always = b.const(1, dtype="i32")
        b.branch_nz(always, lbl_head)
        b.label(lbl_done)

        for res_v, (_, _, slot_obj) in zip(st.results, carried):
            self.env[res_v.name] = slot_obj

    def _lower_if(self, st: PTOIfOp):
        b = self.b
        cond = self.env[st.cond.name].val
        lbl_else = self._fresh_lbl("if_else")
        lbl_end = self._fresh_lbl("if_end")

        # Pre-allocate mutable result slots if PTOIfOp yields values
        res_slots = []
        for res_v in st.results:
            ty = res_v.ty
            if ty.is_scalar:
                if ty.dtype in _FLOAT_DTYPES:
                    slot = b.vbin("add", self._k_f32(0.0), self._k_f32(0.0), dtype="f32")
                else:
                    dt_s = "i64" if ty.dtype in ("i64", "u64") else "i32"
                    slot = b.sbin("add", b.const(0, dtype=dt_s), b.const(0, dtype=dt_s))
                res_slots.append(("scalar", ScalarVal(slot, "f32" if ty.dtype in _FLOAT_DTYPES else ty.dtype)))
            else:
                n_ch = _tile_n_chunks(ty.shape)
                vdt = "f32" if ty.dtype in _FLOAT_DTYPES else "i32"
                z = self._k_f32(0.0) if vdt == "f32" else b.vmovi(0, dtype="i32")
                slots = [b.vbin("add", z, z, dtype=vdt) for _ in range(n_ch)]
                res_slots.append(("tile", VecTile(ty.shape, ty.dtype, slots)))

        def assign_yields(yvals):
            for (kind_s, slot_obj), yv in zip(res_slots, yvals):
                y_val = self.env[yv.name]
                if kind_s == "scalar":
                    b._emit("assign", [], [slot_obj.val, y_val.val])
                else:
                    y_val = self._as_vec(y_val)
                    for dst_ch, src_ch in zip(slot_obj.chunks, self._get_chunks(y_val)):
                        b._emit("assign", [], [dst_ch, src_ch])

        not_cond = b.scmp("eq", cond, b.const(0, dtype="i32"))
        b.branch_nz(not_cond, lbl_else)
        self._lower_stmts(st.then_body)
        if st.then_yield:
            assign_yields(st.then_yield)
        if st.else_body or st.else_yield:
            b.branch_nz(b.const(1, dtype="i32"), lbl_end)
            b.label(lbl_else)
            self._lower_stmts(st.else_body)
            if st.else_yield:
                assign_yields(st.else_yield)
            b.label(lbl_end)
        else:
            b.label(lbl_else)

        for res_v, (_, slot_obj) in zip(st.results, res_slots):
            self.env[res_v.name] = slot_obj


def lower_pto_to_tnca(kernel: PTOKernel, *, run_passes: bool = True):
    """Return (build_fn, signature_dict) ready for tnca.aot.compile_aot(..., source_kind='tnca-ir')."""
    if run_passes and "pto_pass_report" not in kernel.meta:
        try:
            from .passes import run_pto_passes
        except ImportError:
            from passes import run_pto_passes
        kernel, _ = run_pto_passes(kernel)
    return PTOToTNCALowerer(kernel).build_fn(), pto_kernel_signature(kernel)
