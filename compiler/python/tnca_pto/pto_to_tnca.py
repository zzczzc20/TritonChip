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
    """1D or 2D tile held as row-major 16-lane TNCA vector/predicate chunks."""
    shape: Tuple[int, ...]
    dtype: str
    chunks: List[Any]   # flat list of R * ceil(C/16) TNCA VECTOR or PRED values
    is_pred: bool = False
    is_iota: bool = False
    iota_start: int = 0
    const_val: Optional[Any] = None
    # Optional affine scalar base if this 1D tile is `scalar_base + arange(start, start+N)`
    affine_base: Optional[Any] = None  # SCALAR value (element offset) if unit-stride!


@dataclass
class AccTile:
    """16x16 f32 matrix tile living directly in a TNCA hardware Accumulator."""
    acc: Any
    shape: Tuple[int, int] = (16, 16)
    dtype: str = "f32"


@dataclass
class PackedMatTile:
    """2D matrix fragment loaded directly into a TNCA Window for m.mma.dp / m.mma.f32."""
    window: Any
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

    def _fresh_lbl(self, pfx: str = "L") -> str:
        self._lbl += 1
        return f"{pfx}_{self._lbl}"

    def _scan_matmul_operands(self, stmts: List[Stmt]):
        """Pre-pass: mark 2D loads that feed tmatmul/tmatmul_acc so we load directly into MMA windows."""
        for st in stmts:
            if isinstance(st, PTOOp):
                if st.op == "tmatmul":
                    self._mat_users[st.operands[0].name] = True
                    self._mat_users[st.operands[1].name] = True
                elif st.op == "tmatmul_acc":
                    self._mat_users[st.operands[1].name] = True
                    self._mat_users[st.operands[2].name] = True
            elif isinstance(st, PTOForOp):
                self._scan_matmul_operands(st.body)
            elif isinstance(st, PTOIfOp):
                self._scan_matmul_operands(st.then_body)
                self._scan_matmul_operands(st.else_body)
            elif isinstance(st, PTOWhileOp):
                self._scan_matmul_operands(st.before_body)
                self._scan_matmul_operands(st.after_body)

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
        if item.is_pred:
            return item.chunks
        zero = self.b.vmovi(0, dtype="i32")
        return [self.b.vcmp("ne", ch, zero) for ch in item.chunks]

    def _pred_to_vec(self, p_chunk):
        one = self.b.vmovi(1, dtype="i32")
        zero = self.b.vmovi(0, dtype="i32")
        return self.b.vselect(p_chunk, one, zero)

    def _acc_to_vectile(self, at: AccTile) -> VecTile:
        rows = [self.b.acc_read(at.acc, self.b.const(r, dtype="i32")) for r in range(at.shape[0])]
        return VecTile(shape=at.shape, dtype="f32", chunks=rows)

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
                R, C = r.ty.rows_cols
                n_chunks = R * max(1, (C + VLEN - 1) // VLEN)
                if r.ty.dtype in _FLOAT_DTYPES:
                    chunks = [self._k_f32(float(val)) for _ in range(n_chunks)]
                    self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, chunks, const_val=float(val))
                elif r.ty.dtype == "i1":
                    c0 = b.vmovi(int(bool(val)), dtype="i32")
                    z = b.vmovi(0, dtype="i32")
                    chunks = [b.vcmp("ne", c0, z) for _ in range(n_chunks)]
                    self.env[r.name] = VecTile(r.ty.shape, "i1", chunks, is_pred=True, const_val=int(bool(val)))
                else:
                    chunks = [b.vmovi(int(val), dtype="i32") for _ in range(n_chunks)]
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
            R, C = r.ty.rows_cols
            n_ch = R * max(1, (C + VLEN - 1) // VLEN)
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
            src = self.env[ops[0].name]
            ax = attrs.get("axis", 0)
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
            # Keep track of whether this is a column vector (R, 1) or row vector (1, C)
            self.env[r.name] = VecTile(
                shape=r.ty.shape, dtype=src.dtype, chunks=list(src.chunks),
                is_pred=src.is_pred, is_iota=src.is_iota, iota_start=src.iota_start,
                const_val=src.const_val, affine_base=src.affine_base,
            )
            return

        if kind == "tbroadcast":
            r = res[0]
            src = self.env[ops[0].name]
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
            cc = max(1, (C + VLEN - 1) // VLEN)
            if src.shape == (1, C):
                # Row broadcast across R rows: replicate chunks R times
                out_chunks = []
                for _ in range(R):
                    out_chunks.extend(src.chunks)
                vt = VecTile(
                    r.ty.shape, src.dtype, out_chunks,
                    is_pred=src.is_pred, is_iota=src.is_iota, iota_start=src.iota_start,
                    const_val=src.const_val, affine_base=src.affine_base,
                )
                if hasattr(src, "_affine_2d"):
                    vt._affine_2d = src._affine_2d
                self.env[r.name] = vt
            elif src.shape == (R, 1):
                # Column broadcast across C cols: extract each row element and splat!
                out_chunks = []
                for row_i in range(R):
                    ch_i = row_i // VLEN
                    lane_i = row_i % VLEN
                    s_el = b.vextract(src.chunks[ch_i], lane_i, dtype="i32")
                    spl = b.splat(s_el, dtype=("f32" if src.dtype in _FLOAT_DTYPES else "i32"))
                    for _ in range(cc):
                        out_chunks.append(spl)
                vt = VecTile(
                    r.ty.shape, src.dtype, out_chunks,
                    is_pred=src.is_pred, is_iota=src.is_iota, iota_start=src.iota_start,
                    const_val=src.const_val, affine_base=src.affine_base,
                )
                if hasattr(src, "_affine_2d"):
                    vt._affine_2d = src._affine_2d
                self.env[r.name] = vt
            else:
                raise NotImplementedError(f"Emitter B broadcast {src.shape} -> {r.ty.shape}")
            return

        if kind == "treshape":
            r = res[0]
            src = self.env[ops[0].name]
            if isinstance(src, AccTile):
                src = self._acc_to_vectile(src)
            self.env[r.name] = VecTile(r.ty.shape, src.dtype, list(src.chunks), is_pred=src.is_pred)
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
            if len(r.ty.shape) == 1:
                assert isinstance(off, VecTile)
                if off.affine_base is not None:
                    # Contiguous unit-stride 1D pointer!
                    new_off = off.affine_base if ptr.elem_off_s is None else b.sbin("add", ptr.elem_off_s, off.affine_base)
                    self.env[r.name] = PtrVal(
                        ptr.elem_dtype, r.ty.shape, ptr.base_s,
                        elem_off_s=new_off, unit_stride_1d=True,
                        idx_chunks=off.chunks,
                    )
                else:
                    # General indexed pointer (gather/scatter)!
                    idx_ch = off.chunks
                    if ptr.elem_off_s is not None:
                        sp = b.splat(ptr.elem_off_s, dtype="i32")
                        idx_ch = [b.vbin("add", sp, c, dtype="i32") for c in idx_ch]
                    self.env[r.name] = PtrVal(
                        ptr.elem_dtype, r.ty.shape, ptr.base_s,
                        unit_stride_1d=False, idx_chunks=idx_ch,
                    )
                return
            # 2D pointer tile: merge affine row/col provenance across chained taddptr ops!
            if isinstance(off, VecTile):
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
                        idx_chunks=off.chunks,
                    )
                    return
                self.env[r.name] = PtrVal(
                    ptr.elem_dtype, r.ty.shape, ptr.base_s,
                    elem_off_s=ptr.elem_off_s,
                    row_base_s=ptr.row_base_s, row_stride_s=ptr.row_stride_s,
                    col_base_s=(off.affine_base if off.affine_base is not None else ptr.col_base_s),
                    col_stride_s=ptr.col_stride_s,
                    col_unit_stride=(True if off.affine_base is not None else ptr.col_unit_stride),
                    idx_chunks=off.chunks,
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
            a, bv, c = self.env[ops[0].name], self.env[ops[1].name], self.env[ops[2].name]
            if r.ty.is_scalar:
                self.env[r.name] = ScalarVal(b.vfma(a.val, bv.val, c.val, dtype="f32"), "f32")
            else:
                chunks = [b.vfma(x, y, z, dtype="f32") for x, y, z in zip(a.chunks, bv.chunks, c.chunks)]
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
            a, bv = self.env[ops[1].name], self.env[ops[2].name]
            if r.ty.is_scalar:
                # Scalar select via predicate or branch
                sc = b.splat(cond.val, dtype="i32")
                p = b.vcmp("ne", sc, b.vmovi(0, dtype="i32"))
                av = a.val if a.dtype in _FLOAT_DTYPES else b.splat(a.val, dtype="i32")
                bvv = bv.val if bv.dtype in _FLOAT_DTYPES else b.splat(bv.val, dtype="i32")
                sel = b.vselect(p, av, bvv)
                self.env[r.name] = ScalarVal(sel if r.ty.dtype in _FLOAT_DTYPES else b.vextract(sel, 0, dtype="i32"), r.ty.dtype)
            else:
                ps = self._to_pred(cond)
                chunks = [b.vselect(p, x, y) for p, x, y in zip(ps, a.chunks, bv.chunks)]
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

        # Fast-path: if this 2D tile feeds tmatmul/tmatmul_acc, load packed MMA fragment directly into a Window!
        if self._mat_users.get(r.name) and ptr.row_base_s is not None and ptr.row_stride_s is not None:
            # Compute byte address of row m: base_s + ((row_base_s + m) * row_stride_s + col_base_s * col_stride_s) * eb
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
                if self.target.has("matrix_f32"):
                    win = b.window(16, name=f"w_{r.name}")
                    for m in range(16):
                        v = b.load(row_addr(m), dtype="f32", size="w")
                        b.window_put(win, m, v)
                    self.env[r.name] = PackedMatTile(win, (R, C), dt)
                    return
                # Target lacks matrix_f32 capability: load as 16 f32 row vectors for bit-exact vector FMA chain!
                rows = [b.load(row_addr(m), dtype="f32", size="w") for m in range(16)]
                self.env[r.name] = VecTile((R, C), "f32", rows)
                return

            if dt in ("f16", "bf16") and R == 16 and C == 16:
                # 16x16 x 2B = 512B = 8 registers; each row = 32B = 8 words (lanes 0..7)
                win = b.window(8, name=f"w_{r.name}")
                p_lo = b.vcmp("lt", b.arange(), b.vmovi(8, dtype="i32"))
                s8 = b.const(8, dtype="i32")
                for reg in range(8):
                    v_even = b.load(row_addr(2 * reg), mask=p_lo, other=0, dtype="i32", size="w")
                    v_odd = b.load(row_addr(2 * reg + 1), mask=p_lo, other=0, dtype="i32", size="w")
                    v_odd_hi = b.vshuffle("up", v_odd, s8, dtype="i32")
                    packed = b.vselect(p_lo, v_even, v_odd_hi)
                    b.window_put(win, reg, packed)
                self.env[r.name] = PackedMatTile(win, (R, C), dt)
                return

            if dt in ("e4m3", "e5m2") and R == 16 and C == 32:
                # A[16x32] x 1B = 512B = 8 registers; each row = 32B = 8 words (lanes 0..7)
                win = b.window(8, name=f"w_{r.name}")
                p_lo = b.vcmp("lt", b.arange(), b.vmovi(8, dtype="i32"))
                s8 = b.const(8, dtype="i32")
                for reg in range(8):
                    v_even = b.load(row_addr(2 * reg), mask=p_lo, other=0, dtype="i32", size="w")
                    v_odd = b.load(row_addr(2 * reg + 1), mask=p_lo, other=0, dtype="i32", size="w")
                    v_odd_hi = b.vshuffle("up", v_odd, s8, dtype="i32")
                    packed = b.vselect(p_lo, v_even, v_odd_hi)
                    b.window_put(win, reg, packed)
                self.env[r.name] = PackedMatTile(win, (R, C), dt)
                return

            if dt in ("e4m3", "e5m2") and R == 32 and C == 16:
                # B[32x16] x 1B = 512B = 8 registers; each row = 16B = 4 words (lanes 0..3)
                win = b.window(8, name=f"w_{r.name}")
                iota = b.arange()
                p4 = b.vcmp("lt", iota, b.vmovi(4, dtype="i32"))
                p8 = b.vcmp("lt", iota, b.vmovi(8, dtype="i32"))
                p12 = b.vcmp("lt", iota, b.vmovi(12, dtype="i32"))
                s4 = b.const(4, dtype="i32")
                s8 = b.const(8, dtype="i32")
                s12 = b.const(12, dtype="i32")
                for reg in range(8):
                    v0 = b.load(row_addr(4 * reg + 0), mask=p4, other=0, dtype="i32", size="w")
                    v1 = b.load(row_addr(4 * reg + 1), mask=p4, other=0, dtype="i32", size="w")
                    v2 = b.load(row_addr(4 * reg + 2), mask=p4, other=0, dtype="i32", size="w")
                    v3 = b.load(row_addr(4 * reg + 3), mask=p4, other=0, dtype="i32", size="w")
                    u01 = b.vselect(p4, v0, b.vshuffle("up", v1, s4, dtype="i32"))
                    u012 = b.vselect(p8, u01, b.vshuffle("up", v2, s8, dtype="i32"))
                    packed = b.vselect(p12, u012, b.vshuffle("up", v3, s12, dtype="i32"))
                    b.window_put(win, reg, packed)
                self.env[r.name] = PackedMatTile(win, (R, C), dt)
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
        cc = max(1, (C + VLEN - 1) // VLEN)
        for m in range(R):
            rm = ptr.row_base_s if m == 0 else b.sbini("add", ptr.row_base_s, m)
            off = b.sbin("mul", rm, ptr.row_stride_s)
            if ptr.col_base_s is not None:
                off = b.sbin("add", off, ptr.col_base_s)
            base_m = b.sbin("add", ptr.base_s, self._scale_bytes_s(off, dt))
            for cj in range(cc):
                b.store(base_m, val.chunks[m * cc + cj], offset=cj * VLEN * eb, size=sz)

    def _lower_load_tile(self, op: PTOOp):
        b = self.b
        r = op.results[0]
        ptr = self.env[op.operands[0].name]
        has_mask = op.attrs.get("has_mask", False)
        has_other = op.attrs.get("has_other", False)
        mask_t = self.env[op.operands[1].name] if has_mask else None
        other_t = self.env[op.operands[2].name] if has_other else None

        if len(r.ty.shape) == 2:
            self._load_2d_ptr(r, ptr)
            return

        dt = r.ty.dtype
        eb = self._elem_bytes(dt)
        sz = _SIZE_CODE[eb]
        n = r.ty.numel
        n_ch = max(1, (n + VLEN - 1) // VLEN)
        other_imm = 0
        other_is_const = False
        if other_t is not None and other_t.const_val is not None:
            other_is_const = True
            other_imm = _f32_bits(other_t.const_val) if dt in _FLOAT_DTYPES else int(other_t.const_val)

        masks = self._to_pred(mask_t) if mask_t is not None else [None] * n_ch
        chunks = []
        if ptr.unit_stride_1d:
            addr = self._ptr_addr_s(ptr)
            for ci in range(n_ch):
                v = b.load(addr, offset=ci * VLEN * eb, mask=masks[ci],
                           other=(other_imm if other_is_const else 0), dtype=dt, size=sz)
                if other_t is not None and not other_is_const and masks[ci] is not None:
                    v = b.vselect(masks[ci], v, other_t.chunks[ci])
                chunks.append(v)
        else:
            for ci in range(n_ch):
                v = b.gather(ptr.base_s, ptr.idx_chunks[ci], mask=masks[ci],
                             other=(other_imm if other_is_const else 0), dtype=dt, size=sz)
                if other_t is not None and not other_is_const and masks[ci] is not None:
                    v = b.vselect(masks[ci], v, other_t.chunks[ci])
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

        if len(val.shape) == 2:
            self._store_2d_ptr(ptr, val)
            return

        dt = val.dtype
        eb = self._elem_bytes(dt)
        sz = _SIZE_CODE[eb]
        n_ch = len(val.chunks)
        masks = self._to_pred(mask_t) if mask_t is not None else [None] * n_ch
        if ptr.unit_stride_1d:
            addr = self._ptr_addr_s(ptr)
            for ci in range(n_ch):
                b.store(addr, val.chunks[ci], offset=ci * VLEN * eb, mask=masks[ci], size=sz)
        else:
            for ci in range(n_ch):
                b.scatter(ptr.base_s, ptr.idx_chunks[ci], val.chunks[ci], mask=masks[ci], size=sz)

    def _lower_bin(self, op: PTOOp):
        from tnca_cc import mathlib
        b = self.b
        r = op.results[0]
        bkind = op.attrs["kind"]
        a = self.env[op.operands[0].name]
        bv = self.env[op.operands[1].name]

        if r.ty.is_scalar:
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
            else:
                sop = {"add": "add", "sub": "sub", "mul": "mul", "and": "and", "or": "or",
                       "xor": "xor", "shl": "shl", "ashr": "ashr", "lshr": "lshr",
                       "smax": "max", "smin": "min", "mulhiu": "mulhu"}[bkind]
                out = b.sbin(sop, a.val, bv.val)
                cv = None
                if a.const_val is not None and bv.const_val is not None and bkind == "add":
                    cv = a.const_val + bv.const_val
                elif a.const_val is not None and bv.const_val is not None and bkind == "mul":
                    cv = a.const_val * bv.const_val
                self.env[r.name] = ScalarVal(out, r.ty.dtype, const_val=cv)
            return

        # Tile binary op
        assert isinstance(a, VecTile) and isinstance(bv, VecTile)
        if r.ty.dtype == "i1":
            pa, pb = self._to_pred(a), self._to_pred(bv)
            pop = {"and": "and", "or": "or", "xor": "xor"}[bkind]
            self.env[r.name] = VecTile(r.ty.shape, "i1", [b.pbin(pop, x, y) for x, y in zip(pa, pb)], is_pred=True)
            return

        if r.ty.dtype in _FLOAT_DTYPES:
            chunks = []
            for x, y in zip(a.chunks, bv.chunks):
                if bkind == "fdiv":
                    chunks.append(mathlib.div(b, self._k_f32, x, y, dtype="f32"))
                elif bkind == "fdiv_ieee":
                    chunks.append(mathlib.div_ieee(b, self._k_f32, x, y, dtype="f32"))
                else:
                    vop = {"fadd": "add", "fsub": "sub", "fmul": "mul",
                           "fmax": "max", "fmin": "min", "fmax_prop": "max", "fmin_prop": "min"}[bkind]
                    fmm = "prop" if bkind.endswith("_prop") else None
                    chunks.append(b.vbin(vop, x, y, dtype="f32", fmm=fmm))
            self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, chunks)
            return

        # Integer tile binary op — ALSO propagate 1D/2D affine provenance for zero-overhead contiguous loads!
        vop = {"add": "add", "sub": "sub", "mul": "mul", "and": "and", "or": "or", "xor": "xor",
               "shl": "shl", "ashr": "ashr", "lshr": "lshr",
               "smax": "max", "smin": "min", "umax": "maxu", "umin": "minu", "mulhiu": "mulhu"}[bkind]
        chunks = [b.vbin(vop, x, y, dtype="i32") for x, y in zip(a.chunks, bv.chunks)]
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
            if op.op in ("tbroadcast", "texpand_dims"):
                cur = op.operands[0].name
                continue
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
        src = self.env[op.operands[0].name]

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
            self.env[r.name] = VecTile(r.ty.shape, r.ty.dtype, [apply_u(c) for c in src.chunks])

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

        if isinstance(src, AccTile):
            src = self._acc_to_vectile(src)
        assert isinstance(src, VecTile)
        if ckind in ("extsi", "extui", "trunci") or sdt == ddt:
            self.env[r.name] = VecTile(r.ty.shape, ddt, list(src.chunks), affine_base=src.affine_base)
            return
        cvt_src = {"i32": "s32", "u32": "u32"}.get(sdt, sdt)
        cvt_dst = {"i32": "s32", "u32": "u32"}.get(ddt, ddt)
        chunks = [b.vcvt(cvt_src, cvt_dst, c) for c in src.chunks]
        self.env[r.name] = VecTile(r.ty.shape, ddt, chunks)

    def _lower_cmp(self, op: PTOOp):
        b = self.b
        r = op.results[0]
        pred = op.attrs["pred"]
        is_f = op.attrs.get("is_float", False)
        a, bv = self.env[op.operands[0].name], self.env[op.operands[1].name]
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
            chunks = [b.vcmp(cc, x, y) for x, y in zip(a.chunks, bv.chunks)]
            self.env[r.name] = VecTile(r.ty.shape, "i1", chunks, is_pred=True)

    def _lower_reduce(self, op: PTOOp):
        b = self.b
        r = op.results[0]
        src = self.env[op.operands[0].name]
        rkind = op.attrs.get("kind", "sum")
        rop = {"sum": "add", "max": "max", "min": "min", "max_prop": "max", "min_prop": "min",
               "and": "and", "or": "or", "xor": "xor"}[rkind]
        is_f = r.ty.dtype in _FLOAT_DTYPES

        if len(src.shape) == 1:
            # Accumulate chunks lane-wise then single 16-lane hardware reduction!
            acc = src.chunks[0]
            for c in src.chunks[1:]:
                acc = b.vbin(rop, acc, c, dtype=("f32" if is_f else "i32"))
            out = b.reduce(rop, acc, dtype=("f32" if is_f else "i32"), broadcast=is_f)
            self.env[r.name] = ScalarVal(out, "f32" if is_f else r.ty.dtype)
            return
        raise NotImplementedError(f"Emitter B 2D reduce shape={src.shape}")

    def _lower_argreduce(self, op: PTOOp):
        """Dual-operand argmax/argmin via 4-step Hillis-Steele shuffle fold matching TNCA hardware."""
        b = self.b
        rv, ri = op.results[0], op.results[1]
        sv, si = self.env[op.operands[0].name], self.env[op.operands[1].name]
        is_min = (op.attrs.get("kind") == "argmin")
        cc = "lt" if is_min else "gt"
        v = sv.chunks[0]
        idx = si.chunks[0]
        for stride in (1, 2, 4, 8):
            st_s = b.const(stride, dtype="i32")
            v_sh = b.vshuffle("down", v, st_s, dtype="f32")
            i_sh = b.vshuffle("down", idx, st_s, dtype="i32")
            better_v = b.vcmp(cc, v_sh, v)
            eq_v = b.vcmp("eq", v_sh, v)
            better_i = b.vcmp("lt", i_sh, idx)
            take = b.pbin("or", better_v, b.pbin("and", eq_v, better_i))
            v = b.vselect(take, v_sh, v)
            idx = b.vselect(take, i_sh, idx)
        # Lane 0 holds the winning (val, idx)
        self.env[rv.name] = ScalarVal(b.splat(b.vextract(v, 0, dtype="i32"), dtype="f32"), "f32")
        self.env[ri.name] = ScalarVal(b.vextract(idx, 0, dtype="i32"), ri.ty.dtype)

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
        if isinstance(a, VecTile) and isinstance(bv, VecTile) and a.dtype == "f32" and bv.dtype == "f32":
            R, K = a.shape
            if isinstance(c_in, AccTile):
                acc = c_in.acc
                rows = [b.acc_read(acc, b.const(m, dtype="i32")) for m in range(R)]
            elif isinstance(c_in, VecTile):
                acc = None
                rows = list(c_in.chunks)
            else:
                acc = None
                rows = [self._k_f32(0.0) for _ in range(R)]
            out_rows = []
            for m in range(R):
                v = rows[m]
                for k in range(K):
                    a_mk = b.splat(b.vextract(a.chunks[m], k, dtype="i32"), dtype="f32")
                    v = b.vfma(a_mk, bv.chunks[k], v, dtype="f32")
                if acc is not None:
                    b.acc_write(acc, b.const(m, dtype="i32"), v)
                out_rows.append(v)
            if acc is not None:
                self.env[r.name] = AccTile(acc=acc, shape=(R, bv.shape[1]), dtype="f32")
            else:
                self.env[r.name] = VecTile((R, bv.shape[1]), "f32", out_rows)
            return

        if c_in is not None:
            if isinstance(c_in, AccTile):
                acc = c_in.acc
            else:
                acc = b.accumulator(name=f"acc_{r.name}")
                if isinstance(c_in, VecTile) and c_in.const_val == 0.0:
                    b.acc_zero(acc)
                else:
                    for row_i in range(16):
                        b.acc_write(acc, b.const(row_i, dtype="i32"), c_in.chunks[row_i])
        else:
            acc = b.accumulator(name=f"acc_{r.name}")
            b.acc_zero(acc)

        assert isinstance(a, PackedMatTile) and isinstance(bv, PackedMatTile), (
            f"Emitter B tmatmul expects PackedMatTile operands, got {type(a)}, {type(bv)}"
        )
        K = a.shape[1]
        k_str = f"k{K}"
        bar = b.barrier(name=f"bar_{r.name}")
        tok = b.barrier_arm(bar, arrivals=0, ops=1)
        b.mma_async(acc, a.window, bv.window, tok, dtype=a.dtype, k=k_str)
        b.barrier_wait(tok)
        self.env[r.name] = AccTile(acc=acc, shape=(16, 16), dtype="f32")

    def _lower_for(self, st: PTOForOp):
        b = self.b
        lb = self.env[st.lb.name].val
        ub = self.env[st.ub.name].val
        step = self.env[st.step.name].val

        # Allocate loop counter scalar initialized to lb
        iv = b.sbin("add", lb, b.const(0, dtype="i32"))
        self.env[st.iv.name] = ScalarVal(iv, st.iv.ty.dtype)

        # Initialize loop-carried iter_args (zero-init hardware Accumulator if 16x16 f32 zero!)
        carried = []
        for ia, init_v in zip(st.iter_args, st.init_vals):
            iv_val = self.env[init_v.name]
            if isinstance(iv_val, VecTile) and iv_val.shape == (16, 16) and iv_val.dtype == "f32" and iv_val.const_val == 0.0:
                acc = b.accumulator(name=f"acc_{ia.name}")
                b.acc_zero(acc)
                at = AccTile(acc=acc, shape=(16, 16), dtype="f32")
                self.env[ia.name] = at
                carried.append(("acc", ia, at))
            elif isinstance(iv_val, ScalarVal):
                slot = b.sbin("add", iv_val.val, b.const(0, dtype="i32")) if iv_val.dtype not in _FLOAT_DTYPES else b.vbin("add", iv_val.val, self._k_f32(0.0), dtype="f32")
                sv = ScalarVal(slot, iv_val.dtype)
                self.env[ia.name] = sv
                carried.append(("scalar", ia, sv))
            else:
                self.env[ia.name] = iv_val
                carried.append(("tile", ia, iv_val))

        lbl_head = self._fresh_lbl("for_head")
        lbl_done = self._fresh_lbl("for_done")
        b.label(lbl_head)
        cond_done = b.scmp("ge", iv, ub)
        b.branch_nz(cond_done, lbl_done)

        self._lower_stmts(st.body)

        # Update loop-carried values
        for (kind_c, ia, slot_obj), yv in zip(carried, st.yield_vals):
            y_val = self.env[yv.name]
            if kind_c == "acc":
                assert isinstance(y_val, AccTile) and y_val.acc is slot_obj.acc
            elif kind_c == "scalar":
                b._emit("assign", [], [slot_obj.val, y_val.val])
            else:
                for dst_ch, src_ch in zip(slot_obj.chunks, y_val.chunks):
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
        not_cond = b.scmp("eq", cond, b.const(0, dtype="i32"))
        b.branch_nz(not_cond, lbl_else)
        self._lower_stmts(st.then_body)
        if st.else_body:
            b.branch_nz(b.const(1, dtype="i32"), lbl_end)
            b.label(lbl_else)
            self._lower_stmts(st.else_body)
            b.label(lbl_end)
        else:
            b.label(lbl_else)


def lower_pto_to_tnca(kernel: PTOKernel):
    """Return (build_fn, signature_dict) ready for tnca.aot.compile_aot(..., source_kind='tnca-ir')."""
    return PTOToTNCALowerer(kernel).build_fn(), pto_kernel_signature(kernel)
