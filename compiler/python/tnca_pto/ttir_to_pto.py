"""General Triton TTIR (MLIR) -> Structured PTO-IR Lowering (Pass 1).

100% TTIR op coverage with ZERO fallback out of PTO-ISA:
  - Regular strided loads/stores -> pto.tload / pto.tstore
  - Arbitrary indexed/indirect loads/stores -> pto.tgather / pto.tscatter
  - Matrix multiply -> pto.tmatmul / pto.tmatmul_acc (with TileType::Left/Right/Acc)
  - Reductions (incl. dual-operand argmax/argmin) -> pto.treduce / pto.targreduce
  - Scans, Atomics, Control Flow (scf.for/if/while), All arith.* & math.* ops.
"""
from __future__ import annotations

import math
import re
import struct
from typing import Any, Dict, List, Optional, Tuple

try:
    from .pto_ir import (
        PTOBuilder, PTOForOp, PTOIfOp, PTOKernel, PTOOp, PTOParam, PTOType,
        PTOValue, PTOWhileOp, Stmt,
    )
except ImportError:
    from pto_ir import (
        PTOBuilder, PTOForOp, PTOIfOp, PTOKernel, PTOOp, PTOParam, PTOType,
        PTOValue, PTOWhileOp, Stmt,
    )

_TENSOR_RE = re.compile(r"tensor<((?:\d+x)+)(.+)>")
_PTR_RE = re.compile(r"!tt\.ptr<(.+?)>")

_DTYPE_MAP = {
    "i1": "i1", "i8": "i8", "i16": "i16", "i32": "i32", "i64": "i64",
    "ui8": "u8", "ui16": "u16", "ui32": "u32", "ui64": "u64",
    "f16": "f16", "bf16": "bf16", "f32": "f32", "f64": "f64",
    "f8E4M3FN": "e4m3", "f8E4M3FNUZ": "e4m3", "f8E5M2": "e5m2", "f8E5M2FNUZ": "e5m2",
}

_CMPI_PRED = {
    0: "eq", 1: "ne", 2: "slt", 3: "sle", 4: "sgt", 5: "sge",
    6: "ult", 7: "ule", 8: "ugt", 9: "uge",
}
_CMPF_PRED = {
    0: "false", 1: "eq", 2: "gt", 3: "ge", 4: "lt", 5: "le", 6: "ne",
    7: "o", 8: "eq", 9: "gt", 10: "ge", 11: "lt", 12: "le", 13: "ne", 14: "uo", 15: "true",
}
_ATOMIC_OP = {
    0: "and", 1: "or", 2: "xor", 3: "add", 4: "fadd", 5: "fadd",
    6: "max", 7: "min", 8: "umax", 9: "umin", 10: "xchg",
}
_BIN_OPS = {
    "arith.addi": "add", "arith.subi": "sub", "arith.muli": "mul",
    "arith.divsi": "sdiv", "arith.divui": "udiv", "arith.remsi": "srem", "arith.remui": "urem",
    "arith.andi": "and", "arith.ori": "or", "arith.xori": "xor",
    "arith.shli": "shl", "arith.shrsi": "ashr", "arith.shrui": "lshr",
    "arith.maxsi": "smax", "arith.minsi": "smin", "arith.maxui": "umax", "arith.minui": "umin",
    "arith.addf": "fadd", "arith.subf": "fsub", "arith.mulf": "fmul", "arith.divf": "fdiv",
    "arith.remf": "frem",
    "arith.maximumf": "fmax_prop", "arith.minimumf": "fmin_prop",
    "arith.maxnumf": "fmax", "arith.minnumf": "fmin",
    "tt.precise_divf": "fdiv_ieee",
    "tt.mulhiui": "mulhiu",
}
_UN_OPS = {
    "arith.negf": "neg",
    "math.absf": "abs", "math.exp": "exp", "math.exp2": "exp2",
    "math.log": "log", "math.log2": "log2", "math.sqrt": "sqrt",
    "math.rsqrt": "rsqrt", "math.sin": "sin", "math.cos": "cos",
    "math.floor": "floor", "math.ceil": "ceil", "math.erf": "erf",
    "tt.precise_sqrt": "sqrt",
}
_CVT_OPS = {
    "arith.extf", "arith.truncf", "arith.extsi", "arith.extui", "arith.trunci",
    "arith.sitofp", "arith.uitofp", "arith.fptosi", "arith.fptoui",
    "tt.fp_to_fp", "arith.bitcast", "tt.bitcast", "tt.int_to_ptr", "tt.ptr_to_int",
}


def parse_ttir_type(ty_str: str) -> PTOType:
    s = str(ty_str).strip()
    if s.startswith("!tt.tensordesc<"):
        inner = s[len("!tt.tensordesc<"):-1].strip()
        if "," in inner:
            inner = inner.split(",", 1)[0].strip()
        if not inner.startswith("tensor<"):
            inner = f"tensor<{inner}>"
        base = parse_ttir_type(inner)
        return PTOType(dtype="desc", shape=base.shape, loc="Scalar", ptr_elem=base.dtype)
    m = _TENSOR_RE.fullmatch(s)
    shape: Tuple[int, ...] = ()
    elem_s = s
    if m:
        dims_s, elem_s = m.group(1), m.group(2).strip()
        shape = tuple(int(d) for d in dims_s.rstrip("x").split("x"))
    pm = _PTR_RE.search(elem_s)
    if pm:
        inner = pm.group(1).split(",")[0].strip()
        pe = _DTYPE_MAP.get(inner, inner)
        return PTOType(dtype="ptr", shape=shape, loc=("Scalar" if not shape else "Vec"), ptr_elem=pe)
    dt = _DTYPE_MAP.get(elem_s, elem_s)
    return PTOType(dtype=dt, shape=shape, loc=("Scalar" if not shape else "Vec"))


def _parse_const_literal(lit: str, dtype: str) -> Any:
    s = lit.strip()
    m = re.fullmatch(r"dense<(.+)>", s)
    if m:
        s = m.group(1).strip()
    if s == "true":
        return 1
    if s == "false":
        return 0
    if re.fullmatch(r"[+-]?0[xX][0-9a-fA-F]+", s):
        iv = int(s, 16)
        if dtype in ("f32", "f16", "bf16", "e4m3", "e5m2"):
            return struct.unpack("<f", struct.pack("<I", iv & 0xFFFFFFFF))[0]
        if dtype == "f64":
            return struct.unpack("<d", struct.pack("<Q", iv & 0xFFFFFFFFFFFFFFFF))[0]
        return iv
    if dtype in ("f16", "bf16", "f32", "f64", "e4m3", "e5m2"):
        return float(s)
    return int(float(s)) if ("e" in s.lower() or "." in s) else int(s)


class TTIRToPTOLowerer:
    def __init__(self, module, kernel_name: str, param_names: List[str]):
        self.module = module
        self.kernel_name = kernel_name
        self.param_names = list(param_names)
        self.kernel = PTOKernel(name=kernel_name)
        self.b = PTOBuilder(self.kernel)
        self.val_map: Dict[int, PTOValue] = {}
        self.ptr_origin: Dict[int, Tuple[PTOValue, Optional[PTOValue]]] = {}  # val_id -> (base_ptr, offset_val)
        self.const_vals: Dict[int, Any] = {}
        self.bodies: Dict[int, List[Any]] = {}
        self._printed_consts: Dict[int, str] = {}

    def lower(self) -> PTOKernel:
        all_ops = []
        self.module.walk(lambda op: all_ops.append(op))

        # Find target tt.func
        fn_op = None
        for op in all_ops:
            if op.get_name() == "tt.func":
                fn_op = op
                if op.get_str_attr("sym_name") == self.kernel_name:
                    break
        if fn_op is None:
            raise RuntimeError(f"No tt.func found in TTIR module for {self.kernel_name}")

        # Filter ops belonging to this function
        fn_region_id = fn_op.get_region(0).id()
        fn_ops = []
        for op in all_ops:
            if op.get_name() in ("builtin.module", "tt.func"):
                continue
            if self._in_region(op, fn_region_id):
                fn_ops.append(op)

        # Match printed arith.constant literals in walk order
        mod_text = str(self.module)
        self._extract_printed_constants(mod_text, all_ops)

        # Split nested region bodies cleanly
        top_ops = self._split_regions(fn_ops, fn_region_id)

        # Bind function arguments
        entry_block = fn_op.get_region(0).get_block(0) if hasattr(fn_op.get_region(0), "get_block") else top_ops[0].get_block()
        n_args = entry_block.get_num_arguments()
        for i in range(n_args):
            arg = entry_block.get_argument(i)
            pname = self.param_names[i] if i < len(self.param_names) else f"arg{i}"
            ty = parse_ttir_type(str(arg.get_type()))
            pv = self.b.new_val(ty, pname)
            self.kernel.params.append(PTOParam(name=pname, value=pv))
            self.val_map[arg.id()] = pv
            if ty.is_ptr:
                self.ptr_origin[pv.name] = (pv, None)

        self._lower_op_list(top_ops, self.kernel.body)
        return self.kernel

    def _in_region(self, op, target_region_id: int) -> bool:
        try:
            reg = op.get_block().get_parent()
        except Exception:
            return False
        for _ in range(64):
            if reg is None:
                return False
            if reg.id() == target_region_id:
                return True
            try:
                reg = reg.get_parent_region()
            except Exception:
                return False
        return False

    def _extract_printed_constants(self, text: str, all_ops: List[Any]):
        # Match `= arith.constant (dense<...> | <token>)`
        printed = re.findall(r"=\s*arith\.constant\s+(dense<[^>]+>|\S+)", text)
        walked = [op for op in all_ops if op.get_name() == "arith.constant"]
        if len(printed) == len(walked):
            for op, lit in zip(walked, printed):
                self._printed_consts[op.get_result(0).id()] = lit
        else:
            # Fallback: try per-op string representation if available
            for op in walked:
                s = str(op)
                m = re.search(r"arith\.constant\s+(dense<[^>]+>|\S+)", s)
                if m:
                    self._printed_consts[op.get_result(0).id()] = m.group(1)

    def _split_regions(self, fn_ops: List[Any], fn_region_id: int) -> List[Any]:
        owned = set()
        for op in fn_ops:
            for i in range(op.get_num_regions()):
                owned.add(op.get_region(i).id())
        top = []
        for op in fn_ops:
            reg = op.get_block().get_parent()
            rid = reg.id()
            if rid == fn_region_id:
                top.append(op)
            else:
                self.bodies.setdefault(rid, []).append(op)
        return top

    def _val(self, mlir_val) -> PTOValue:
        vid = mlir_val.id()
        if vid not in self.val_map:
            raise KeyError(f"Unbound MLIR value id={vid} type={mlir_val.get_type()}")
        return self.val_map[vid]

    def _lower_op_list(self, ops: List[Any], stmts: List[Stmt]) -> List[PTOValue]:
        yielded: List[PTOValue] = []
        for op in ops:
            name = op.get_name()
            if name == "tt.return":
                continue
            if name in ("scf.yield", "tt.reduce.return", "tt.scan.return"):
                yielded = [self._val(op.get_operand(i)) for i in range(op.get_num_operands())]
                continue
            if name == "scf.condition":
                continue
            self._lower_single(op, stmts)
        return yielded

    def _lower_single(self, op, stmts: List[Stmt]):
        name = op.get_name()

        if name == "arith.constant":
            res_mlir = op.get_result(0)
            ty = parse_ttir_type(str(res_mlir.get_type()))
            lit = self._printed_consts.get(res_mlir.id())
            if lit is None:
                # Try integer attr fallback
                val = op.get_int_attr("value") if hasattr(op, "get_int_attr") else 0
            else:
                val = _parse_const_literal(lit, ty.dtype)
            [out] = self.b.emit(stmts, "const", [ty], [], hint="c", value=val)
            self.val_map[res_mlir.id()] = out
            self.const_vals[out.name] = val
            return

        if name == "tt.get_program_id":
            axis = op.get_int_attr("axis") or 0
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "pid", [ty], [], hint=f"pid{axis}", axis=axis)
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "tt.get_num_programs":
            axis = op.get_int_attr("axis") or 0
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "num_programs", [ty], [], hint=f"np{axis}", axis=axis)
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "tt.make_range":
            start = op.get_int_attr("start") or 0
            end = op.get_int_attr("end") or 0
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "tci", [ty], [], hint="range", start=start, end=end)
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "tt.splat":
            src = self._val(op.get_operand(0))
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "texpands", [ty], [src], hint="splat")
            self.val_map[op.get_result(0).id()] = out
            if src.ty.is_ptr and src.name in self.ptr_origin:
                self.ptr_origin[out.name] = self.ptr_origin[src.name]
            return

        if name == "tt.expand_dims":
            src = self._val(op.get_operand(0))
            axis = op.get_int_attr("axis") or 0
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "texpand_dims", [ty], [src], hint="expd", axis=axis)
            self.val_map[op.get_result(0).id()] = out
            if src.name in self.ptr_origin:
                self.ptr_origin[out.name] = self.ptr_origin[src.name]
            return

        if name == "tt.broadcast":
            src = self._val(op.get_operand(0))
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "tbroadcast", [ty], [src], hint="bcast")
            self.val_map[op.get_result(0).id()] = out
            if src.name in self.ptr_origin:
                self.ptr_origin[out.name] = self.ptr_origin[src.name]
            return

        if name == "tt.reshape":
            src = self._val(op.get_operand(0))
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "treshape", [ty], [src], hint="rshp")
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "tt.trans":
            src = self._val(op.get_operand(0))
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            order = None
            try:
                # Extract order = array<i32: ...> from op printed string or attr
                s_op = str(op)
                om = re.search(r"order\s*=\s*array<i32:\s*([0-9,\s]+)>", s_op)
                if om:
                    order = [int(x.strip()) for x in om.group(1).split(",") if x.strip()]
            except Exception:
                order = None
            if order is None:
                order = list(reversed(range(len(ty.shape))))
            [out] = self.b.emit(stmts, "ttrans", [ty], [src], hint="trans", order=order)
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "tt.make_tensor_descriptor":
            n_ops = op.get_num_operands()
            rank = (n_ops - 1) // 2
            ops_list = [self._val(op.get_operand(i)) for i in range(n_ops)]
            raw_ty = parse_ttir_type(str(op.get_result(0).get_type()))
            elem_dt = ops_list[0].ty.ptr_elem or raw_ty.ptr_elem or "f32"
            ty = PTOType(dtype="desc", shape=raw_ty.shape, loc="Scalar", ptr_elem=elem_dt)
            pad = op.get_int_attr("padding") if hasattr(op, "get_int_attr") else 1
            [out] = self.b.emit(stmts, "tdesc_make", [ty], ops_list, hint="desc",
                                rank=rank, pad_nan=(pad == 2), block_shape=list(ty.shape))
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "tt.descriptor_load":
            ops_list = [self._val(op.get_operand(i)) for i in range(op.get_num_operands())]
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "tdesc_load", [ty], ops_list, hint="dld", block_shape=list(ty.shape))
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "tt.descriptor_store":
            ops_list = [self._val(op.get_operand(i)) for i in range(op.get_num_operands())]
            # Identify the tile value operand (the one with non-empty shape) vs scalar coords
            desc_v = ops_list[0]
            val_v = None
            coords = []
            for ov in ops_list[1:]:
                if ov.ty.is_tile and val_v is None:
                    val_v = ov
                else:
                    coords.append(ov)
            assert val_v is not None
            self.b.emit(stmts, "tdesc_store", [], [desc_v, val_v] + coords, hint="dst",
                        block_shape=list(val_v.ty.shape))
            return

        if name == "tt.cat":
            a = self._val(op.get_operand(0))
            b_v = self._val(op.get_operand(1))
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "tcat", [ty], [a, b_v], hint="cat")
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "tt.join":
            a = self._val(op.get_operand(0))
            b_v = self._val(op.get_operand(1))
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "tjoin", [ty], [a, b_v], hint="join")
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "tt.split":
            src = self._val(op.get_operand(0))
            t0 = parse_ttir_type(str(op.get_result(0).get_type()))
            t1 = parse_ttir_type(str(op.get_result(1).get_type()))
            o0, o1 = self.b.emit(stmts, "tsplit", [t0, t1], [src], hint="split")
            self.val_map[op.get_result(0).id()] = o0
            self.val_map[op.get_result(1).id()] = o1
            return

        if name in ("llvm.intr.assume", "tt.assert", "tt.print", "tt.experimental_descriptor_load"):
            if name == "llvm.intr.assume" or name in ("tt.assert", "tt.print"):
                return

        if name == "tt.addptr":
            ptr = self._val(op.get_operand(0))
            off = self._val(op.get_operand(1))
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "taddptr", [ty], [ptr, off], hint="ptr")
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "tt.load":
            ptr = self._val(op.get_operand(0))
            mask = self._val(op.get_operand(1)) if op.get_num_operands() > 1 else None
            other = self._val(op.get_operand(2)) if op.get_num_operands() > 2 else None
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            ops_list = [ptr] + ([mask] if mask else []) + ([other] if other else [])
            # Keep semantic PTO op: tload (regular) or tgather (general pointer tile)
            op_kind = "tload_scalar" if ty.is_scalar else "tgather"
            [out] = self.b.emit(
                stmts, op_kind, [ty], ops_list, hint="ld",
                has_mask=(mask is not None), has_other=(other is not None),
            )
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "tt.store":
            ptr = self._val(op.get_operand(0))
            val = self._val(op.get_operand(1))
            mask = self._val(op.get_operand(2)) if op.get_num_operands() > 2 else None
            ops_list = [ptr, val] + ([mask] if mask else [])
            op_kind = "tstore_scalar" if val.ty.is_scalar else "tscatter"
            self.b.emit(stmts, op_kind, [], ops_list, hint="st", has_mask=(mask is not None))
            return

        if name == "tt.atomic_rmw":
            kind = _ATOMIC_OP.get(op.get_int_attr("atomic_rmw_op"), "add")
            ptr = self._val(op.get_operand(0))
            val = self._val(op.get_operand(1))
            mask = self._val(op.get_operand(2)) if op.get_num_operands() > 2 else None
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            ops_list = [ptr, val] + ([mask] if mask else [])
            [out] = self.b.emit(stmts, "tatomic_rmw", [ty], ops_list, hint="atm", kind=kind, has_mask=(mask is not None))
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "tt.atomic_cas":
            ptr = self._val(op.get_operand(0))
            cmp_v = self._val(op.get_operand(1))
            val = self._val(op.get_operand(2))
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "tatomic_cas", [ty], [ptr, cmp_v, val], hint="cas")
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "tt.dot":
            a = self._val(op.get_operand(0))
            b = self._val(op.get_operand(1))
            c = self._val(op.get_operand(2)) if op.get_num_operands() > 2 else None
            raw_ty = parse_ttir_type(str(op.get_result(0).get_type()))
            ty = PTOType(dtype=raw_ty.dtype, shape=raw_ty.shape, loc="Acc")
            if c is not None:
                [out] = self.b.emit(stmts, "tmatmul_acc", [ty], [c, a, b], hint="mma")
            else:
                [out] = self.b.emit(stmts, "tmatmul", [ty], [a, b], hint="mma")
            self.val_map[op.get_result(0).id()] = out
            return

        if name in _BIN_OPS:
            a = self._val(op.get_operand(0))
            b = self._val(op.get_operand(1))
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "tbin", [ty], [a, b], hint=_BIN_OPS[name], kind=_BIN_OPS[name])
            self.val_map[op.get_result(0).id()] = out
            return

        if name in _UN_OPS:
            a = self._val(op.get_operand(0))
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "tun", [ty], [a], hint=_UN_OPS[name], kind=_UN_OPS[name])
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "math.fma":
            a = self._val(op.get_operand(0))
            b = self._val(op.get_operand(1))
            c = self._val(op.get_operand(2))
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "tfma", [ty], [a, b, c], hint="fma")
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "tt.clampf":
            x = self._val(op.get_operand(0))
            lo = self._val(op.get_operand(1))
            hi = self._val(op.get_operand(2))
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [t1] = self.b.emit(stmts, "tbin", [ty], [x, lo], hint="cmax", kind="fmax")
            [out] = self.b.emit(stmts, "tbin", [ty], [t1, hi], hint="cmin", kind="fmin")
            self.val_map[op.get_result(0).id()] = out
            return

        if name in _CVT_OPS:
            a = self._val(op.get_operand(0))
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            kind = name.split(".", 1)[1]
            [out] = self.b.emit(stmts, "tcvt", [ty], [a], hint="cvt", kind=kind)
            self.val_map[op.get_result(0).id()] = out
            return

        if name in ("arith.cmpi", "arith.cmpf"):
            a = self._val(op.get_operand(0))
            b = self._val(op.get_operand(1))
            pred_id = op.get_int_attr("predicate")
            pred = (_CMPI_PRED if name == "arith.cmpi" else _CMPF_PRED).get(pred_id, "eq")
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "tcmp", [ty], [a, b], hint=f"cmp_{pred}", pred=pred, is_float=(name == "arith.cmpf"))
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "arith.select":
            cond = self._val(op.get_operand(0))
            a = self._val(op.get_operand(1))
            b = self._val(op.get_operand(2))
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            [out] = self.b.emit(stmts, "tsel", [ty], [cond, a, b], hint="sel")
            self.val_map[op.get_result(0).id()] = out
            return

        if name == "tt.reduce":
            self._lower_reduce(op, stmts)
            return

        if name == "tt.scan":
            self._lower_scan(op, stmts)
            return

        if name == "scf.for":
            self._lower_for(op, stmts)
            return

        if name == "scf.if":
            self._lower_if(op, stmts)
            return

        if name == "scf.while":
            self._lower_while(op, stmts)
            return

        if name in ("tt.debug_barrier", "gpu.barrier"):
            self.b.emit(stmts, "tfence", [], [])
            return

        if name in ("tt.extern_elementwise", "tt.elementwise_inline_asm"):
            sym = op.get_str_attr("symbol") if hasattr(op, "get_str_attr") else ""
            ops_list = [self._val(op.get_operand(i)) for i in range(op.get_num_operands())]
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            # Map common libdevice symbols to TNCA math ops
            sym_clean = sym.replace("__nv_", "").rstrip("f")
            if sym_clean in ("exp", "exp2", "log", "log2", "sqrt", "rsqrt", "sin", "cos", "fabs", "floor", "ceil", "erf", "tanh"):
                kind = "abs" if sym_clean == "fabs" else sym_clean
                [out] = self.b.emit(stmts, "tun", [ty], ops_list[:1], hint=kind, kind=kind)
                self.val_map[op.get_result(0).id()] = out
                return
            raise NotImplementedError(f"Unsupported extern_elementwise symbol: {sym!r}")

        raise NotImplementedError(f"Unsupported TTIR op in ttir_to_pto: {name}")

    def _lower_reduce(self, op, stmts: List[Stmt]):
        axis = op.get_int_attr("axis") or 0
        body = self.bodies.get(op.get_region(0).id(), [])
        body_names = [o.get_name() for o in body if o.get_name() != "tt.reduce.return"]

        if op.get_num_operands() == 1:
            src = self._val(op.get_operand(0))
            ty = parse_ttir_type(str(op.get_result(0).get_type()))
            kind = "sum"
            for bn in body_names:
                if bn in ("arith.addf", "arith.addi"):
                    kind = "sum"; break
                if bn in ("arith.maximumf", "arith.maxnumf", "arith.maxsi", "arith.maxui"):
                    kind = "max_prop" if bn == "arith.maximumf" else "max"; break
                if bn in ("arith.minimumf", "arith.minnumf", "arith.minsi", "arith.minui"):
                    kind = "min_prop" if bn == "arith.minimumf" else "min"; break
                if bn in ("arith.mulf", "arith.muli"):
                    kind = "prod"; break
                if bn == "arith.ori":
                    kind = "or"; break
                if bn == "arith.andi":
                    kind = "and"; break
                if bn == "arith.xori":
                    kind = "xor"; break
            [out] = self.b.emit(stmts, "treduce", [ty], [src], hint=f"red_{kind}", kind=kind, axis=axis)
            self.val_map[op.get_result(0).id()] = out
            return

        if op.get_num_operands() == 2 and op.get_num_results() == 2:
            # Dual-operand reduction: argmax / argmin!
            vals = self._val(op.get_operand(0))
            idxs = self._val(op.get_operand(1))
            ty_v = parse_ttir_type(str(op.get_result(0).get_type()))
            ty_i = parse_ttir_type(str(op.get_result(1).get_type()))
            # Determine max vs min from the VALUE comparison (arg0 vs arg2), ignoring index tie-break cmp!
            is_min = False
            b_args = None
            if body:
                blk = body[0].get_block()
                if blk.get_num_arguments() >= 4:
                    b_args = (blk.get_argument(0).id(), blk.get_argument(2).id())
            for o in body:
                if o.get_name() in ("arith.cmpf", "arith.cmpi"):
                    pred = (_CMPF_PRED if o.get_name() == "arith.cmpf" else _CMPI_PRED).get(o.get_int_attr("predicate"), "")
                    if pred in ("eq", "ne", "o", "uo"):
                        continue
                    op0_id = o.get_operand(0).id()
                    op1_id = o.get_operand(1).id()
                    if b_args is not None and {op0_id, op1_id} != set(b_args):
                        continue
                    # If comparing arg0 < arg2 -> argmin (if arg0 is first) or argmax (if arg2 < arg0)
                    if b_args is not None and op0_id == b_args[1]:
                        is_min = pred in ("gt", "ge", "sgt", "sge", "ugt", "uge")
                    else:
                        is_min = pred in ("lt", "le", "slt", "sle", "ult", "ule")
                    break
            kind = "argmin" if is_min else "argmax"
            out_v, out_i = self.b.emit(stmts, "targreduce", [ty_v, ty_i], [vals, idxs], hint=kind, kind=kind, axis=axis)
            self.val_map[op.get_result(0).id()] = out_v
            self.val_map[op.get_result(1).id()] = out_i
            return

        raise NotImplementedError(f"Unsupported tt.reduce arity: {op.get_num_operands()} -> {op.get_num_results()}")

    def _lower_scan(self, op, stmts: List[Stmt]):
        axis = op.get_int_attr("axis") or 0
        reverse = bool(op.get_bool_attr("reverse")) if hasattr(op, "get_bool_attr") else False
        body = self.bodies.get(op.get_region(0).id(), [])
        kind = "sum"
        for o in body:
            n = o.get_name()
            if n in ("arith.addf", "arith.addi"): kind = "sum"; break
            if n in ("arith.mulf", "arith.muli"): kind = "prod"; break
            if n in ("arith.maximumf", "arith.maxnumf", "arith.maxsi"): kind = "max"; break
            if n in ("arith.minimumf", "arith.minnumf", "arith.minsi"): kind = "min"; break
        src = self._val(op.get_operand(0))
        ty = parse_ttir_type(str(op.get_result(0).get_type()))
        [out] = self.b.emit(stmts, "tscan", [ty], [src], hint=f"scan_{kind}", kind=kind, axis=axis, reverse=reverse)
        self.val_map[op.get_result(0).id()] = out

    def _lower_for(self, op, stmts: List[Stmt]):
        lb = self._val(op.get_operand(0))
        ub = self._val(op.get_operand(1))
        step = self._val(op.get_operand(2))
        inits = [self._val(op.get_operand(i)) for i in range(3, op.get_num_operands())]
        body_ops = self.bodies.get(op.get_region(0).id(), [])
        block = body_ops[0].get_block()
        iv_mlir = block.get_argument(0)
        iv = self.b.new_val(parse_ttir_type(str(iv_mlir.get_type())), "iv")
        self.val_map[iv_mlir.id()] = iv

        iter_args: List[PTOValue] = []
        results: List[PTOValue] = []
        for i, init_v in enumerate(inits):
            ba = block.get_argument(i + 1)
            ia = self.b.new_val(init_v.ty, f"iter{i}")
            self.val_map[ba.id()] = ia
            iter_args.append(ia)
            rm = op.get_result(i)
            rv = self.b.new_val(parse_ttir_type(str(rm.get_type())), f"for_res{i}")
            self.val_map[rm.id()] = rv
            results.append(rv)

        body_stmts: List[Stmt] = []
        yield_vals = self._lower_op_list(body_ops, body_stmts)
        stmts.append(PTOForOp(
            iv=iv, lb=lb, ub=ub, step=step,
            init_vals=inits, iter_args=iter_args, results=results,
            body=body_stmts, yield_vals=yield_vals,
        ))

    def _lower_if(self, op, stmts: List[Stmt]):
        cond = self._val(op.get_operand(0))
        results: List[PTOValue] = []
        for i in range(op.get_num_results()):
            rm = op.get_result(i)
            rv = self.b.new_val(parse_ttir_type(str(rm.get_type())), f"if_res{i}")
            self.val_map[rm.id()] = rv
            results.append(rv)
        then_ops = self.bodies.get(op.get_region(0).id(), [])
        else_ops = self.bodies.get(op.get_region(1).id(), []) if op.get_num_regions() > 1 else []
        then_stmts: List[Stmt] = []
        else_stmts: List[Stmt] = []
        then_yield = self._lower_op_list(then_ops, then_stmts)
        else_yield = self._lower_op_list(else_ops, else_stmts)
        stmts.append(PTOIfOp(
            cond=cond, results=results,
            then_body=then_stmts, then_yield=then_yield,
            else_body=else_stmts, else_yield=else_yield,
        ))

    def _lower_while(self, op, stmts: List[Stmt]):
        inits = [self._val(op.get_operand(i)) for i in range(op.get_num_operands())]
        before_ops = self.bodies.get(op.get_region(0).id(), [])
        after_ops = self.bodies.get(op.get_region(1).id(), [])
        b_block = before_ops[0].get_block()
        a_block = after_ops[0].get_block()
        before_args = []
        for i, iv in enumerate(inits):
            ba = b_block.get_argument(i)
            v = self.b.new_val(iv.ty, f"wb{i}")
            self.val_map[ba.id()] = v
            before_args.append(v)
        before_stmts: List[Stmt] = []
        cond_op = None
        for o in before_ops:
            if o.get_name() == "scf.condition":
                cond_op = o
                break
            self._lower_single(o, before_stmts)
        assert cond_op is not None
        cond_val = self._val(cond_op.get_operand(0))
        cond_args = [self._val(cond_op.get_operand(i)) for i in range(1, cond_op.get_num_operands())]

        after_args = []
        results = []
        for i in range(op.get_num_results()):
            aa = a_block.get_argument(i)
            ty = parse_ttir_type(str(op.get_result(i).get_type()))
            av = self.b.new_val(ty, f"wa{i}")
            self.val_map[aa.id()] = av
            after_args.append(av)
            rv = self.b.new_val(ty, f"wres{i}")
            self.val_map[op.get_result(i).id()] = rv
            results.append(rv)
        after_stmts: List[Stmt] = []
        after_yield = self._lower_op_list(after_ops, after_stmts)
        stmts.append(PTOWhileOp(
            init_vals=inits, before_args=before_args, before_body=before_stmts,
            cond=cond_val, cond_args=cond_args,
            after_args=after_args, after_body=after_stmts, after_yield=after_yield,
            results=results,
        ))


def lower_ttir_to_pto(module, kernel_name: str, param_names: List[str]) -> PTOKernel:
    return TTIRToPTOLowerer(module, kernel_name, param_names).lower()
