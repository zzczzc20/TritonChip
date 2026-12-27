"""Emitter A: Structured PTO-IR -> PTO-ISA C++23 (__CPU_SIM, PTO_CPU_SIM_TARGET_TNCA).

Emits clean, standalone PTO-ISA C++23 source code (#include <pto/pto-inst.hpp>)
targeting our bit-exact PTO_CPU_SIM_TARGET_TNCA functional simulator, compiles
to a shared library with g++ -std=c++23, and executes across the Triton grid.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import struct
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from .pto_ir import (
        PTOForOp, PTOIfOp, PTOKernel, PTOOp, PTOType, PTOValue, PTOWhileOp, Stmt,
    )
except ImportError:
    from pto_ir import (
        PTOForOp, PTOIfOp, PTOKernel, PTOOp, PTOType, PTOValue, PTOWhileOp, Stmt,
    )

_CPP_SCALAR = {
    "i1": "uint8_t",
    "i8": "int8_t",
    "i16": "int16_t",
    "i32": "int32_t",
    "i64": "int64_t",
    "u8": "uint8_t",
    "u16": "uint16_t",
    "u32": "uint32_t",
    "u64": "uint64_t",
    "f16": "pto::half",
    "bf16": "pto::bfloat16_t",
    "f32": "float",
    "f64": "double",
    "e4m3": "pto::float8_e4m3_t",
    "e5m2": "pto::float8_e5m2_t",
}

_CTYPES_SCALAR = {
    "i1": ctypes.c_uint8,
    "i8": ctypes.c_int8,
    "i16": ctypes.c_int16,
    "i32": ctypes.c_int32,
    "i64": ctypes.c_int64,
    "u8": ctypes.c_uint8,
    "u16": ctypes.c_uint16,
    "u32": ctypes.c_uint32,
    "u64": ctypes.c_uint64,
    "f16": ctypes.c_uint16,
    "bf16": ctypes.c_uint16,
    "f32": ctypes.c_float,
    "f64": ctypes.c_double,
    "e4m3": ctypes.c_uint8,
    "e5m2": ctypes.c_uint8,
}

_FLOAT_DTYPES = {"f16", "bf16", "f32", "f64", "e4m3", "e5m2"}

_TILE_BIN_MAP = {
    "add": "pto::TADD", "fadd": "pto::TADD",
    "sub": "pto::TSUB", "fsub": "pto::TSUB",
    "mul": "pto::TMUL", "fmul": "pto::TMUL",
    "sdiv": "pto::TDIV", "fdiv": "pto::TDIV",
    "fdiv_ieee": "pto::TDIV_IEEE",
    "udiv": "pto::TUDIV",
    "srem": "pto::TREM", "frem": "pto::TREM",
    "urem": "pto::TUREM",
    "and": "pto::TAND", "or": "pto::TOR", "xor": "pto::TXOR",
    "shl": "pto::TSHL", "ashr": "pto::TSHR", "lshr": "pto::TLSHR",
    "smax": "pto::TMAX", "fmax": "pto::TMAX",
    "smin": "pto::TMIN", "fmin": "pto::TMIN",
    "fmax_prop": "pto::TMAX_PROP", "fmin_prop": "pto::TMIN_PROP",
    "umax": "pto::TUMAX", "umin": "pto::TUMIN",
    "mulhiu": "pto::TMULHIU",
}

_TILE_UN_MAP = {
    "neg": "pto::TNEG", "abs": "pto::TABS",
    "exp": "pto::TEXP", "exp2": "pto::TEXP2",
    "log": "pto::TLOG", "log2": "pto::TLOG2",
    "sqrt": "pto::TSQRT", "rsqrt": "pto::TRSQRT", "rcp": "pto::TRCP",
    "sin": "pto::TSIN", "cos": "pto::TCOS",
    "floor": "pto::TFLOOR", "ceil": "pto::TCEIL",
    "erf": "pto::TERF", "tanh": "pto::TTANH",
}

_CMP_MODE_MAP = {
    "eq": ("pto::CmpMode::EQ", False),
    "ne": ("pto::CmpMode::NE", False),
    "slt": ("pto::CmpMode::LT", False),
    "sle": ("pto::CmpMode::LE", False),
    "sgt": ("pto::CmpMode::GT", False),
    "sge": ("pto::CmpMode::GE", False),
    "ult": ("pto::CmpMode::LT", True),
    "ule": ("pto::CmpMode::LE", True),
    "ugt": ("pto::CmpMode::GT", True),
    "uge": ("pto::CmpMode::GE", True),
    "lt": ("pto::CmpMode::LT", False),
    "le": ("pto::CmpMode::LE", False),
    "gt": ("pto::CmpMode::GT", False),
    "ge": ("pto::CmpMode::GE", False),
    "o": ("pto::CmpMode::O", False),
    "uo": ("pto::CmpMode::UO", False),
}

_FCMP_CC_MAP = {
    "eq": 0, "ne": 1, "lt": 2, "le": 3, "gt": 4, "ge": 5, "o": 10, "uo": 11,
}

_ATOMIC_ENUM = {
    "add": "pto::AtomicOp::ADD",
    "fadd": "pto::AtomicOp::ADD",
    "max": "pto::AtomicOp::MAX",
    "umax": "pto::AtomicOp::MAX",
    "min": "pto::AtomicOp::MIN",
    "umin": "pto::AtomicOp::MIN",
    "and": "pto::AtomicOp::AND",
    "or": "pto::AtomicOp::OR",
    "xor": "pto::AtomicOp::XOR",
    "xchg": "pto::AtomicOp::XCHG",
}


def cpp_elem_type(ty: PTOType) -> str:
    if ty.is_ptr:
        inner = _CPP_SCALAR.get(ty.ptr_elem or "i8", "uint8_t")
        return f"{inner}*"
    return _CPP_SCALAR[ty.dtype]


def cpp_type(ty: PTOType) -> str:
    if ty.dtype == "desc":
        elem = _CPP_SCALAR.get(ty.ptr_elem or "i8", "uint8_t")
        return f"pto::TensorDesc<{elem}, {max(1, len(ty.shape))}>"
    elem = cpp_elem_type(ty)
    if ty.is_scalar:
        return elem
    r, c = ty.rows_cols
    loc = ty.loc if ty.loc in ("Vec", "Left", "Right", "Acc", "Mat") else "Vec"
    return f"pto::Tile<pto::TileType::{loc}, {elem}, {r}, {c}>"


def cpp_literal(val: Any, dtype: str) -> str:
    if dtype == "f32":
        f = float(val)
        bits = struct.unpack("<I", struct.pack("<f", f))[0]
        return f"tnca_numeric::floating(0x{bits:08x}U)"
    if dtype == "f64":
        f = float(val)
        if math.isnan(f):
            return "std::numeric_limits<double>::quiet_NaN()"
        if math.isinf(f):
            return ("-" if f < 0 else "") + "std::numeric_limits<double>::infinity()"
        return repr(f)
    if dtype in ("f16", "bf16", "e4m3", "e5m2"):
        f = float(val)
        bits = struct.unpack("<I", struct.pack("<f", f))[0]
        tname = _CPP_SCALAR[dtype]
        return f"pto::tnca_detail::from_f32_bits<{tname}>(0x{bits:08x}U)"
    if dtype == "i1":
        return "uint8_t(1)" if int(val) else "uint8_t(0)"
    if dtype == "i64":
        iv = int(val)
        if iv == -(1 << 63):
            return "std::numeric_limits<int64_t>::min()"
        return f"int64_t({iv}LL)"
    if dtype == "u64":
        return f"uint64_t({int(val) & 0xFFFFFFFFFFFFFFFF}ULL)"
    if dtype == "i32":
        iv = int(val)
        if iv == -(1 << 31):
            return "std::numeric_limits<int32_t>::min()"
        return f"int32_t({iv})"
    if dtype == "u32":
        return f"uint32_t({int(val) & 0xFFFFFFFF}U)"
    tname = _CPP_SCALAR.get(dtype, "int32_t")
    return f"static_cast<{tname}>({int(val)})"


class PTOCppEmitter:
    def __init__(self, kernel: PTOKernel):
        self.kernel = kernel
        self._tmp = 0

    def _fresh(self, pfx: str = "tmp") -> str:
        self._tmp += 1
        return f"_{pfx}_{self._tmp}"

    def emit(self) -> str:
        lines: List[str] = [
            "// Auto-generated by TritonChip PTO-ISA Emitter A (pto_emit_cpp.py)",
            "// Target: hw-native-sys/pto-isa (__CPU_SIM + PTO_CPU_SIM_TARGET_TNCA)",
            "#include <pto/pto-inst.hpp>",
            "#include <cstdint>",
            "#include <cmath>",
            "#include <limits>",
            "",
            "using namespace pto;",
            "",
        ]
        # Kernel body function (per CTA / program_id)
        kname = self.kernel.name
        k_params = ["int32_t _pid_x", "int32_t _pid_y", "int32_t _pid_z",
                    "int32_t _grid_x", "int32_t _grid_y", "int32_t _grid_z"]
        for p in self.kernel.params:
            k_params.append(f"{cpp_type(p.value.ty)} {p.value.name}")
        lines.append(f"static void {kname}_cta({', '.join(k_params)}) {{")
        lines.append("    (void)_pid_x; (void)_pid_y; (void)_pid_z;")
        lines.append("    (void)_grid_x; (void)_grid_y; (void)_grid_z;")
        for p in self.kernel.params:
            lines.append(f"    (void){p.value.name};")
        self._emit_stmts(self.kernel.body, lines, indent="    ")
        lines.append("}")
        lines.append("")

        # C ABI grid launcher
        abi_params = ["int32_t _grid_x", "int32_t _grid_y", "int32_t _grid_z"]
        call_args = ["_px", "_py", "_pz", "_grid_x", "_grid_y", "_grid_z"]
        for p in self.kernel.params:
            ty = p.value.ty
            if ty.is_ptr:
                abi_params.append(f"void* _raw_{p.value.name}")
                call_args.append(f"reinterpret_cast<{cpp_elem_type(ty)}>(_raw_{p.value.name})")
            elif ty.dtype in ("f16", "bf16"):
                abi_params.append(f"uint16_t _raw_{p.value.name}")
                call_args.append(f"{_CPP_SCALAR[ty.dtype]}::from_bits(_raw_{p.value.name})")
            elif ty.dtype in ("e4m3", "e5m2"):
                abi_params.append(f"uint8_t _raw_{p.value.name}")
                call_args.append(f"{_CPP_SCALAR[ty.dtype]}::from_bits(_raw_{p.value.name})")
            else:
                abi_params.append(f"{_CPP_SCALAR[ty.dtype]} _raw_{p.value.name}")
                call_args.append(f"_raw_{p.value.name}")

        lines.append(f'extern "C" void launch_{kname}({", ".join(abi_params)}) {{')
        lines.append("    for (int32_t _pz = 0; _pz < _grid_z; ++_pz)")
        lines.append("        for (int32_t _py = 0; _py < _grid_y; ++_py)")
        lines.append("            for (int32_t _px = 0; _px < _grid_x; ++_px)")
        lines.append(f"                {kname}_cta({', '.join(call_args)});")
        lines.append("}")
        lines.append("")
        return "\n".join(lines)

    def _emit_stmts(self, stmts: List[Stmt], lines: List[str], indent: str):
        for st in stmts:
            if isinstance(st, PTOOp):
                self._emit_op(st, lines, indent)
            elif isinstance(st, PTOForOp):
                self._emit_for(st, lines, indent)
            elif isinstance(st, PTOIfOp):
                self._emit_if(st, lines, indent)
            elif isinstance(st, PTOWhileOp):
                self._emit_while(st, lines, indent)

    def _emit_op(self, op: PTOOp, lines: List[str], ind: str):
        kind = op.op
        res = op.results
        ops = op.operands
        attrs = op.attrs

        if kind == "const":
            r = res[0]
            val = attrs["value"]
            if r.ty.is_scalar:
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = {cpp_literal(val, r.ty.dtype)};")
            else:
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
                if isinstance(val, (list, tuple)):
                    for idx, elem in enumerate(val):
                        lines.append(f"{ind}{r.name}.buf[{idx}] = {cpp_literal(elem, r.ty.dtype)};")
                else:
                    lines.append(f"{ind}pto::TEXPANDS({r.name}, {cpp_literal(val, r.ty.dtype)});")
            return

        if kind == "pid":
            r = res[0]
            ax = attrs.get("axis", 0)
            src = ("_pid_x", "_pid_y", "_pid_z")[ax]
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = static_cast<{cpp_type(r.ty)}>({src});")
            return

        if kind == "num_programs":
            r = res[0]
            ax = attrs.get("axis", 0)
            src = ("_grid_x", "_grid_y", "_grid_z")[ax]
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = static_cast<{cpp_type(r.ty)}>({src});")
            return

        if kind == "tci":
            r = res[0]
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            lines.append(f"{ind}pto::TCI({r.name}, {int(attrs.get('start', 0))}, {int(attrs.get('step', 1))});")
            return

        if kind == "texpands":
            r = res[0]
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            lines.append(f"{ind}pto::TEXPANDS({r.name}, {ops[0].name});")
            return

        if kind == "texpand_dims":
            r = res[0]
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            lines.append(f"{ind}pto::TRESHAPE({r.name}, {ops[0].name});")
            return

        if kind == "tbroadcast":
            r = res[0]
            src = ops[0]
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            if len(r.ty.shape) <= 2 and len(src.ty.shape) <= 2:
                lines.append(f"{ind}pto::TBROADCAST({r.name}, {src.name});")
            else:
                # General N-D broadcast over flat row-major buffers
                self._emit_nd_broadcast(r, src, lines, ind)
            return

        if kind == "treshape":
            r = res[0]
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            lines.append(f"{ind}pto::TRESHAPE({r.name}, {ops[0].name});")
            return

        if kind == "ttrans":
            r = res[0]
            src = ops[0]
            order = attrs.get("order")
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            if len(r.ty.shape) == 2 and (order is None or order == [1, 0]):
                lines.append(f"{ind}pto::TTRANS({r.name}, {src.name});")
            else:
                self._emit_nd_transpose(r, src, order or list(reversed(range(len(r.ty.shape)))), lines, ind)
            return

        if kind == "tdesc_make":
            r = res[0]
            rank = attrs["rank"]
            pad_nan = "true" if attrs.get("pad_nan", False) else "false"
            base = ops[0]
            exts = ops[1:1 + rank]
            strs = ops[1 + rank:1 + 2 * rank]
            et = _CPP_SCALAR.get(r.ty.ptr_elem or "i8", "uint8_t")
            ext_s = ", ".join(f"static_cast<int64_t>({e.name})" for e in exts)
            str_s = ", ".join(f"static_cast<int64_t>({s.name})" for s in strs)
            lines.append(f"{ind}pto::TensorDesc<{et}, {rank}> {r.name}{{{base.name}, {{{ext_s}}}, {{{str_s}}}, {pad_nan}}};")
            return

        if kind == "tdesc_load":
            r = res[0]
            desc = ops[0]
            coords = ops[1:]
            bshape = attrs["block_shape"]
            rank = len(bshape)
            c_s = ", ".join(f"static_cast<int64_t>({c.name})" for c in coords)
            b_s = ", ".join(str(int(d)) for d in bshape)
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            lines.append(f"{ind}pto::TLOAD_DESC({r.name}, {desc.name}, std::array<int64_t, {rank}>{{{c_s}}}, std::array<int64_t, {rank}>{{{b_s}}});")
            return

        if kind == "tdesc_store":
            desc, val = ops[0], ops[1]
            coords = ops[2:]
            bshape = attrs["block_shape"]
            rank = len(bshape)
            c_s = ", ".join(f"static_cast<int64_t>({c.name})" for c in coords)
            b_s = ", ".join(str(int(d)) for d in bshape)
            lines.append(f"{ind}pto::TSTORE_DESC({desc.name}, {val.name}, std::array<int64_t, {rank}>{{{c_s}}}, std::array<int64_t, {rank}>{{{b_s}}});")
            return

        if kind == "tcat":
            r = res[0]
            a, b_v = ops[0], ops[1]
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            i = self._fresh("ci")
            na = a.ty.numel
            lines.append(f"{ind}for (size_t {i} = 0; {i} < {na}; ++{i}) {{ {r.name}.buf[{i}] = {a.name}.buf[{i}]; {r.name}.buf[{na} + {i}] = {b_v.name}.buf[{i}]; }}")
            return

        if kind == "tjoin":
            r = res[0]
            a, b_v = ops[0], ops[1]
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            i = self._fresh("ji")
            na = a.ty.numel
            lines.append(f"{ind}for (size_t {i} = 0; {i} < {na}; ++{i}) {{ {r.name}.buf[2 * {i}] = {a.name}.buf[{i}]; {r.name}.buf[2 * {i} + 1] = {b_v.name}.buf[{i}]; }}")
            return

        if kind == "tsplit":
            r0, r1 = res[0], res[1]
            src = ops[0]
            lines.append(f"{ind}{cpp_type(r0.ty)} {r0.name};")
            lines.append(f"{ind}{cpp_type(r1.ty)} {r1.name};")
            i = self._fresh("si")
            n0 = r0.ty.numel
            lines.append(f"{ind}for (size_t {i} = 0; {i} < {n0}; ++{i}) {{ {r0.name}.buf[{i}] = {src.name}.buf[2 * {i}]; {r1.name}.buf[{i}] = {src.name}.buf[2 * {i} + 1]; }}")
            return

        if kind == "taddptr":
            r = res[0]
            p, off = ops[0], ops[1]
            if r.ty.is_scalar:
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = {p.name} + static_cast<int64_t>({off.name});")
            else:
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
                lines.append(f"{ind}pto::TADDPTR({r.name}, {p.name}, {off.name});")
            return

        if kind == "tload_scalar":
            r = res[0]
            ptr = ops[0]
            has_mask = attrs.get("has_mask", False)
            has_other = attrs.get("has_other", False)
            if has_mask and has_other:
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = ({ops[1].name} != 0) ? *({ptr.name}) : {ops[2].name};")
            elif has_mask:
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = ({ops[1].name} != 0) ? *({ptr.name}) : {cpp_type(r.ty)}{{}};")
            else:
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = *({ptr.name});")
            return

        if kind == "tstore_scalar":
            ptr, val = ops[0], ops[1]
            if attrs.get("has_mask", False):
                lines.append(f"{ind}if ({ops[2].name} != 0) *({ptr.name}) = {val.name};")
            else:
                lines.append(f"{ind}*({ptr.name}) = {val.name};")
            return

        if kind == "tgather":
            r = res[0]
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            has_mask = attrs.get("has_mask", False)
            has_other = attrs.get("has_other", False)
            if has_mask and has_other:
                lines.append(f"{ind}pto::TGATHER_PTR({r.name}, {ops[0].name}, {ops[1].name}, {ops[2].name});")
            elif has_mask:
                lines.append(f"{ind}pto::TGATHER_PTR({r.name}, {ops[0].name}, {ops[1].name});")
            else:
                lines.append(f"{ind}pto::TGATHER_PTR({r.name}, {ops[0].name});")
            return

        if kind == "tscatter":
            if attrs.get("has_mask", False):
                lines.append(f"{ind}pto::TSCATTER_PTR({ops[0].name}, {ops[1].name}, {ops[2].name});")
            else:
                lines.append(f"{ind}pto::TSCATTER_PTR({ops[0].name}, {ops[1].name});")
            return

        if kind == "tload":
            # Regular GlobalTensor tile load (used by reverse PTO-IR / TileLang kernels)
            r = res[0]
            base, r0, c0, rows, cols, rs, cs = ops[0], ops[1], ops[2], ops[3], ops[4], ops[5], ops[6]
            gt = self._fresh("gt")
            et = cpp_elem_type(r.ty)
            lines.append(f"{ind}pto::GlobalTensor<{et}, pto::Shape<>, pto::Stride<>> {gt}("
                         f"{base.name}, pto::Shape<>({rows.name}, {cols.name}), pto::Stride<>({rs.name}, {cs.name}));")
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            lines.append(f"{ind}pto::TLOAD({r.name}, {gt}, {r0.name}, {c0.name});")
            return

        if kind == "tstore":
            base, val, r0, c0, rows, cols, rs, cs = ops[0], ops[1], ops[2], ops[3], ops[4], ops[5], ops[6], ops[7]
            gt = self._fresh("gt")
            et = cpp_elem_type(val.ty)
            lines.append(f"{ind}pto::GlobalTensor<{et}, pto::Shape<>, pto::Stride<>> {gt}("
                         f"{base.name}, pto::Shape<>({rows.name}, {cols.name}), pto::Stride<>({rs.name}, {cs.name}));")
            lines.append(f"{ind}pto::TSTORE({gt}, {val.name}, {r0.name}, {c0.name});")
            return

        if kind == "tatomic_rmw":
            r = res[0]
            aop = _ATOMIC_ENUM[attrs.get("kind", "add")]
            if r.ty.is_scalar:
                if attrs.get("has_mask", False):
                    lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = ({ops[2].name} != 0) ? "
                                 f"pto::tnca_atomic_cell<{aop}>(*({ops[0].name}), {ops[1].name}) : {cpp_type(r.ty)}{{}};")
                else:
                    lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = pto::tnca_atomic_cell<{aop}>(*({ops[0].name}), {ops[1].name});")
            else:
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
                if attrs.get("has_mask", False):
                    lines.append(f"{ind}pto::TATOMIC_RMW_PTR<{aop}>({r.name}, {ops[0].name}, {ops[1].name}, {ops[2].name});")
                else:
                    lines.append(f"{ind}pto::TATOMIC_RMW_PTR<{aop}>({r.name}, {ops[0].name}, {ops[1].name});")
            return

        if kind == "tatomic_cas":
            r = res[0]
            if r.ty.is_scalar:
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = *({ops[0].name});")
                lines.append(f"{ind}if (std::memcmp({ops[0].name}, &{ops[1].name}, sizeof({cpp_type(r.ty)})) == 0) *({ops[0].name}) = {ops[2].name};")
            else:
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
                lines.append(f"{ind}pto::TATOMIC_CAS_PTR({r.name}, {ops[0].name}, {ops[1].name}, {ops[2].name});")
            return

        if kind == "tmatmul":
            r = res[0]
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            lines.append(f"{ind}pto::TMATMUL({r.name}, {ops[0].name}, {ops[1].name});")
            return

        if kind == "tmatmul_acc":
            r = res[0]
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            lines.append(f"{ind}pto::TMATMUL_ACC({r.name}, {ops[0].name}, {ops[1].name}, {ops[2].name});")
            return

        if kind == "tmmv_dp":
            r = res[0]
            acc_flag = "true" if attrs.get("accumulate", False) else "false"
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            if attrs.get("accumulate", False) and len(ops) == 3:
                lines.append(f"{ind}pto::TMOV({r.name}, {ops[0].name});")
                lines.append(f"{ind}pto::TMMV_DP({r.name}, {ops[1].name}, {ops[2].name}, true);")
            else:
                lines.append(f"{ind}pto::TMMV_DP({r.name}, {ops[0].name}, {ops[1].name}, {acc_flag});")
            return

        if kind == "tbin":
            r = res[0]
            bkind = attrs["kind"]
            if r.ty.is_scalar:
                expr = self._scalar_bin_expr(bkind, r.ty.dtype, ops[0].name, ops[1].name)
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = {expr};")
            else:
                fn = _TILE_BIN_MAP[bkind]
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
                lines.append(f"{ind}{fn}({r.name}, {ops[0].name}, {ops[1].name});")
            return

        if kind == "tun":
            r = res[0]
            ukind = attrs["kind"]
            if r.ty.is_scalar:
                expr = self._scalar_un_expr(ukind, r.ty.dtype, ops[0].name)
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = {expr};")
            else:
                fn = _TILE_UN_MAP[ukind]
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
                lines.append(f"{ind}{fn}({r.name}, {ops[0].name});")
            return

        if kind == "tfma":
            r = res[0]
            if r.ty.is_scalar:
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = pto::tnca_detail::scalar_ffma({ops[0].name}, {ops[1].name}, {ops[2].name});")
            else:
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
                lines.append(f"{ind}pto::TFMA({r.name}, {ops[0].name}, {ops[1].name}, {ops[2].name});")
            return

        if kind == "tcvt":
            r = res[0]
            ckind = attrs.get("kind", "")
            src = ops[0]
            if r.ty.is_scalar:
                if ckind == "bitcast":
                    lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = pto::tnca_detail::scalar_bitcast<{cpp_type(r.ty)}>({src.name});")
                elif ckind == "extui":
                    ut = f"std::make_unsigned_t<{cpp_type(src.ty)}>"
                    lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = static_cast<{cpp_type(r.ty)}>(static_cast<{ut}>({src.name}));")
                elif ckind == "uitofp":
                    ut = f"std::make_unsigned_t<{cpp_type(src.ty)}>"
                    lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = pto::tnca_detail::scalar_cvt<{cpp_type(r.ty)}>(static_cast<{ut}>({src.name}));")
                elif ckind == "fptoui":
                    ut = f"std::make_unsigned_t<{cpp_type(r.ty)}>"
                    lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = static_cast<{cpp_type(r.ty)}>(pto::tnca_detail::scalar_cvt<{ut}>({src.name}));")
                else:
                    lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = pto::tnca_detail::scalar_cvt<{cpp_type(r.ty)}>({src.name});")
            else:
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
                if ckind == "bitcast":
                    lines.append(f"{ind}pto::TBITCAST({r.name}, {src.name});")
                else:
                    lines.append(f"{ind}pto::TCVT({r.name}, {src.name});")
            return

        if kind == "tcmp":
            r = res[0]
            pred = attrs["pred"]
            is_f = attrs.get("is_float", False)
            if pred in ("true", "false"):
                lit = "uint8_t(1)" if pred == "true" else "uint8_t(0)"
                if r.ty.is_scalar:
                    lines.append(f"{ind}uint8_t {r.name} = {lit};")
                else:
                    lines.append(f"{ind}{cpp_type(r.ty)} {r.name}; pto::TEXPANDS({r.name}, {lit});")
                return
            if r.ty.is_scalar:
                expr = self._scalar_cmp_expr(pred, is_f, ops[0].ty.dtype, ops[0].name, ops[1].name)
                lines.append(f"{ind}uint8_t {r.name} = {expr};")
            else:
                cmode, is_u = _CMP_MODE_MAP[pred]
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
                lines.append(f"{ind}pto::TCMP({r.name}, {ops[0].name}, {ops[1].name}, {cmode}, {'true' if is_u else 'false'});")
            return

        if kind == "tsel":
            r = res[0]
            if r.ty.is_scalar:
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = ({ops[0].name} != 0) ? {ops[1].name} : {ops[2].name};")
            else:
                lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
                lines.append(f"{ind}pto::TSEL({r.name}, {ops[0].name}, {ops[1].name}, {ops[2].name});")
            return

        if kind == "treduce":
            self._emit_reduce(op, lines, ind)
            return

        if kind == "targreduce":
            self._emit_argreduce(op, lines, ind)
            return

        if kind == "tscan":
            r = res[0]
            src = ops[0]
            skind = {"sum": 0, "prod": 1, "max": 2, "min": 3}[attrs.get("kind", "sum")]
            ax = attrs.get("axis", 0)
            eff_ax = 1 if len(src.ty.shape) == 1 else ax
            rev = "true" if attrs.get("reverse", False) else "false"
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            lines.append(f"{ind}pto::TSCAN_OP<{skind}>({r.name}, {src.name}, {eff_ax}, {rev});")
            return

        if kind == "tfence":
            lines.append(f"{ind}pto::TFENCE();")
            return

        raise NotImplementedError(f"Emitter A unsupported PTO op: {kind}")

    def _emit_reduce(self, op: PTOOp, lines: List[str], ind: str):
        r = op.results[0]
        src = op.operands[0]
        rkind = op.attrs.get("kind", "sum")
        ax = op.attrs.get("axis", 0)
        nd = len(src.ty.shape)
        row_fn = {
            "sum": "pto::TROWSUM", "max": "pto::TROWMAX", "min": "pto::TROWMIN",
            "max_prop": "pto::TROWMAX_PROP", "min_prop": "pto::TROWMIN_PROP",
            "prod": "pto::TROWPROD", "and": "pto::TROWAND", "or": "pto::TROWOR", "xor": "pto::TROWXOR",
        }[rkind]
        col_fn = {
            "sum": "pto::TCOLSUM", "max": "pto::TCOLMAX", "min": "pto::TCOLMIN",
            "max_prop": "pto::TCOLMAX_PROP", "min_prop": "pto::TCOLMIN_PROP",
            "prod": "pto::TCOLPROD", "and": "pto::TCOLAND", "or": "pto::TCOLOR", "xor": "pto::TCOLXOR",
        }[rkind]
        elem = cpp_elem_type(r.ty)
        if nd == 1:
            tmp = self._fresh("red1")
            lines.append(f"{ind}pto::Tile<pto::TileType::Vec, {elem}, 1, 1> {tmp};")
            lines.append(f"{ind}{row_fn}({tmp}, {src.name});")
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name} = {tmp}.at(0, 0);")
        elif nd == 2:
            R, C = src.ty.shape
            lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
            if ax == 1:
                tmp = self._fresh("redr")
                lines.append(f"{ind}pto::Tile<pto::TileType::Vec, {elem}, {R}, 1> {tmp};")
                lines.append(f"{ind}{row_fn}({tmp}, {src.name});")
                lines.append(f"{ind}pto::TRESHAPE({r.name}, {tmp});")
            else:
                lines.append(f"{ind}{col_fn}({r.name}, {src.name});")
        else:
            # General N-D reduce along arbitrary axis
            self._emit_nd_reduce(r, src, rkind, ax, lines, ind)

    def _emit_argreduce(self, op: PTOOp, lines: List[str], ind: str):
        rv, ri = op.results[0], op.results[1]
        sv, si = op.operands[0], op.operands[1]
        is_min = "true" if op.attrs.get("kind") == "argmin" else "false"
        ax = op.attrs.get("axis", 0)
        nd = len(sv.ty.shape)
        ev, ei = cpp_elem_type(rv.ty), cpp_elem_type(ri.ty)
        if nd == 1:
            tv, ti = self._fresh("arv"), self._fresh("ari")
            lines.append(f"{ind}pto::Tile<pto::TileType::Vec, {ev}, 1, 1> {tv};")
            lines.append(f"{ind}pto::Tile<pto::TileType::Vec, {ei}, 1, 1> {ti};")
            lines.append(f"{ind}pto::TARGREDUCE_PAIR<{is_min}>({tv}, {ti}, {sv.name}, {si.name}, 1);")
            lines.append(f"{ind}{cpp_type(rv.ty)} {rv.name} = {tv}.at(0, 0);")
            lines.append(f"{ind}{cpp_type(ri.ty)} {ri.name} = {ti}.at(0, 0);")
        else:
            R, C = sv.ty.rows_cols
            lines.append(f"{ind}{cpp_type(rv.ty)} {rv.name};")
            lines.append(f"{ind}{cpp_type(ri.ty)} {ri.name};")
            if ax == 1:
                tv, ti = self._fresh("arv"), self._fresh("ari")
                lines.append(f"{ind}pto::Tile<pto::TileType::Vec, {ev}, {R}, 1> {tv};")
                lines.append(f"{ind}pto::Tile<pto::TileType::Vec, {ei}, {R}, 1> {ti};")
                lines.append(f"{ind}pto::TARGREDUCE_PAIR<{is_min}>({tv}, {ti}, {sv.name}, {si.name}, 1);")
                lines.append(f"{ind}pto::TRESHAPE({rv.name}, {tv});")
                lines.append(f"{ind}pto::TRESHAPE({ri.name}, {ti});")
            else:
                lines.append(f"{ind}pto::TARGREDUCE_PAIR<{is_min}>({rv.name}, {ri.name}, {sv.name}, {si.name}, 0);")

    def _emit_nd_transpose(self, r: PTOValue, src: PTOValue, order: List[int], lines: List[str], ind: str):
        sshape = src.ty.shape
        dshape = r.ty.shape
        nd = len(dshape)
        s_strides = [1] * nd
        d_strides = [1] * nd
        for i in range(nd - 2, -1, -1):
            s_strides[i] = s_strides[i + 1] * sshape[i + 1]
            d_strides[i] = d_strides[i + 1] * dshape[i + 1]
        idx = self._fresh("ti")
        lines.append(f"{ind}for (size_t {idx} = 0; {idx} < {r.ty.numel}; ++{idx}) {{")
        # dst dim k corresponds to src dim order[k]
        terms = []
        for k in range(nd):
            sdim = order[k]
            terms.append(f"(({idx} / {d_strides[k]}) % {dshape[k]}) * {s_strides[sdim]}")
        s_expr = " + ".join(terms) if terms else "0"
        lines.append(f"{ind}    {r.name}.buf[{idx}] = {src.name}.buf[{s_expr}];")
        lines.append(f"{ind}}}")

    def _emit_nd_broadcast(self, r: PTOValue, src: PTOValue, lines: List[str], ind: str):
        dshape = r.ty.shape
        sshape = src.ty.shape
        # Pad src shape on left with 1s
        pad_s = (1,) * (len(dshape) - len(sshape)) + sshape
        # Compute strides
        d_strides, s_strides = [1] * len(dshape), [1] * len(dshape)
        for i in range(len(dshape) - 2, -1, -1):
            d_strides[i] = d_strides[i + 1] * dshape[i + 1]
            s_strides[i] = s_strides[i + 1] * pad_s[i + 1]
        idx = self._fresh("bi")
        lines.append(f"{ind}for (size_t {idx} = 0; {idx} < {r.ty.numel}; ++{idx}) {{")
        terms = []
        for i in range(len(dshape)):
            if pad_s[i] > 1:
                terms.append(f"(({idx} / {d_strides[i]}) % {dshape[i]}) * {s_strides[i]}")
        s_expr = " + ".join(terms) if terms else "0"
        lines.append(f"{ind}    {r.name}.buf[{idx}] = {src.name}.buf[{s_expr}];")
        lines.append(f"{ind}}}")

    def _emit_nd_reduce(self, r: PTOValue, src: PTOValue, rkind: str, ax: int, lines: List[str], ind: str):
        sh = src.ty.shape
        outer = 1
        for d in sh[:ax]: outer *= d
        mid = sh[ax]
        inner = 1
        for d in sh[ax + 1:]: inner *= d
        lines.append(f"{ind}{cpp_type(r.ty)} {r.name};")
        o, i, k = self._fresh("ro"), self._fresh("ri"), self._fresh("rk")
        lines.append(f"{ind}for (int {o} = 0; {o} < {outer}; ++{o}) for (int {i} = 0; {i} < {inner}; ++{i}) {{")
        if r.ty.dtype in _FLOAT_DTYPES and rkind in ("sum", "max", "min", "max_prop", "min_prop"):
            vec = self._fresh("rv")
            lines.append(f"{ind}    std::vector<uint32_t> {vec}({mid});")
            lines.append(f"{ind}    for (int {k} = 0; {k} < {mid}; ++{k}) {vec}[{k}] = pto::tnca_detail::to_f32_bits({src.name}.buf[({o} * {mid} + {k}) * {inner} + {i}]);")
            if rkind == "sum":
                lines.append(f"{ind}    {r.name}.buf[{o} * {inner} + {i}] = pto::tnca_detail::from_f32_bits<{cpp_elem_type(r.ty)}>(pto::tnca_detail::tree_reduce_f32_add({vec}));")
            else:
                is_m = "true" if "max" in rkind else "false"
                mode = "1" if "prop" in rkind else "0"
                lines.append(f"{ind}    {r.name}.buf[{o} * {inner} + {i}] = pto::tnca_detail::from_f32_bits<{cpp_elem_type(r.ty)}>(pto::tnca_detail::tree_reduce_f32_minmax({vec}, {is_m}, {mode}));")
        else:
            acc = self._fresh("ra")
            lines.append(f"{ind}    auto {acc} = {src.name}.buf[{o} * {mid} * {inner} + {i}];")
            lines.append(f"{ind}    for (int {k} = 1; {k} < {mid}; ++{k}) {{ auto _v = {src.name}.buf[({o} * {mid} + {k}) * {inner} + {i}];")
            if rkind == "sum": lines.append(f"{ind}        {acc} = {acc} + _v;")
            elif rkind == "prod": lines.append(f"{ind}        {acc} = {acc} * _v;")
            elif "max" in rkind: lines.append(f"{ind}        {acc} = (_v > {acc}) ? _v : {acc};")
            elif "min" in rkind: lines.append(f"{ind}        {acc} = (_v < {acc}) ? _v : {acc};")
            elif rkind == "and": lines.append(f"{ind}        {acc} = {acc} & _v;")
            elif rkind == "or": lines.append(f"{ind}        {acc} = {acc} | _v;")
            elif rkind == "xor": lines.append(f"{ind}        {acc} = {acc} ^ _v;")
            lines.append(f"{ind}    }}")
            lines.append(f"{ind}    {r.name}.buf[{o} * {inner} + {i}] = {acc};")
        lines.append(f"{ind}}}")

    def _emit_assign(self, dst: PTOValue, src: PTOValue, lines: List[str], ind: str):
        if dst.ty.is_tile and src.ty.is_tile and dst.ty.loc != src.ty.loc:
            lines.append(f"{ind}pto::TMOV({dst.name}, {src.name});")
        else:
            lines.append(f"{ind}{dst.name} = {src.name};")

    def _emit_for(self, st: PTOForOp, lines: List[str], ind: str):
        for res_v, init_v in zip(st.results, st.init_vals):
            if res_v.ty.is_tile and init_v.ty.is_tile and res_v.ty.loc != init_v.ty.loc:
                lines.append(f"{ind}{cpp_type(res_v.ty)} {res_v.name}; pto::TMOV({res_v.name}, {init_v.name});")
            else:
                lines.append(f"{ind}{cpp_type(res_v.ty)} {res_v.name} = {init_v.name};")
        lines.append(f"{ind}for ({cpp_type(st.iv.ty)} {st.iv.name} = {st.lb.name}; {st.iv.name} < {st.ub.name}; {st.iv.name} += {st.step.name}) {{")
        for ia, res_v in zip(st.iter_args, st.results):
            lines.append(f"{ind}    {cpp_type(ia.ty)} {ia.name} = {res_v.name};")
        self._emit_stmts(st.body, lines, ind + "    ")
        for res_v, yv in zip(st.results, st.yield_vals):
            self._emit_assign(res_v, yv, lines, ind + "    ")
        lines.append(f"{ind}}}")

    def _emit_if(self, st: PTOIfOp, lines: List[str], ind: str):
        for res_v in st.results:
            lines.append(f"{ind}{cpp_type(res_v.ty)} {res_v.name}{{}};")
        lines.append(f"{ind}if ({st.cond.name} != 0) {{")
        self._emit_stmts(st.then_body, lines, ind + "    ")
        for res_v, yv in zip(st.results, st.then_yield):
            self._emit_assign(res_v, yv, lines, ind + "    ")
        if st.else_body or st.else_yield:
            lines.append(f"{ind}}} else {{")
            self._emit_stmts(st.else_body, lines, ind + "    ")
            for res_v, yv in zip(st.results, st.else_yield):
                self._emit_assign(res_v, yv, lines, ind + "    ")
        lines.append(f"{ind}}}")

    def _emit_while(self, st: PTOWhileOp, lines: List[str], ind: str):
        state_vars = []
        for idx, init_v in enumerate(st.init_vals):
            sv = self._fresh(f"ws{idx}")
            state_vars.append(sv)
            lines.append(f"{ind}{cpp_type(init_v.ty)} {sv} = {init_v.name};")
        for res_v in st.results:
            lines.append(f"{ind}{cpp_type(res_v.ty)} {res_v.name}{{}};")
        lines.append(f"{ind}while (true) {{")
        for ba, sv in zip(st.before_args, state_vars):
            lines.append(f"{ind}    {cpp_type(ba.ty)} {ba.name} = {sv};")
        self._emit_stmts(st.before_body, lines, ind + "    ")
        lines.append(f"{ind}    if ({st.cond.name} == 0) {{")
        for res_v, ca in zip(st.results, st.cond_args):
            self._emit_assign(res_v, ca, lines, ind + "        ")
        lines.append(f"{ind}        break;")
        lines.append(f"{ind}    }}")
        for aa, ca in zip(st.after_args, st.cond_args):
            lines.append(f"{ind}    {cpp_type(aa.ty)} {aa.name} = {ca.name};")
        self._emit_stmts(st.after_body, lines, ind + "    ")
        for sv, yv in zip(state_vars, st.after_yield):
            lines.append(f"{ind}    pto::TMOV({sv}, {yv.name});" if yv.ty.is_tile else f"{ind}    {sv} = {yv.name};")
        lines.append(f"{ind}}}")

    def _scalar_bin_expr(self, bkind: str, dtype: str, a: str, b: str) -> str:
        t = _CPP_SCALAR[dtype]
        if dtype in _FLOAT_DTYPES and dtype != "f64":
            fmap = {
                "fadd": f"pto::tnca_detail::scalar_fadd({a}, {b})",
                "fsub": f"pto::tnca_detail::scalar_fsub({a}, {b})",
                "fmul": f"pto::tnca_detail::scalar_fmul({a}, {b})",
                "fdiv": f"pto::tnca_detail::scalar_fdiv({a}, {b}, false)",
                "fdiv_ieee": f"pto::tnca_detail::scalar_fdiv({a}, {b}, true)",
                "fmax": f"pto::tnca_detail::scalar_fmax({a}, {b}, 0)",
                "fmin": f"pto::tnca_detail::scalar_fmin({a}, {b}, 0)",
                "fmax_prop": f"pto::tnca_detail::scalar_fmax({a}, {b}, 1)",
                "fmin_prop": f"pto::tnca_detail::scalar_fmin({a}, {b}, 1)",
                "frem": f"pto::tnca_detail::from_f32_bits<{t}>(tnca_numeric::bits(std::fmod(tnca_numeric::floating(pto::tnca_detail::to_f32_bits({a})), tnca_numeric::floating(pto::tnca_detail::to_f32_bits({b})))))",
            }
            return fmap[bkind]
        if dtype == "f64":
            return {
                "fadd": f"({a} + {b})", "fsub": f"({a} - {b})", "fmul": f"({a} * {b})",
                "fdiv": f"({a} / {b})", "fdiv_ieee": f"({a} / {b})",
                "fmax": f"std::fmax({a}, {b})", "fmin": f"std::fmin({a}, {b})",
                "fmax_prop": f"((std::isnan({a}) || std::isnan({b})) ? std::numeric_limits<double>::quiet_NaN() : std::fmax({a}, {b}))",
                "fmin_prop": f"((std::isnan({a}) || std::isnan({b})) ? std::numeric_limits<double>::quiet_NaN() : std::fmin({a}, {b}))",
                "frem": f"std::fmod({a}, {b})",
            }[bkind]
        ut = f"std::make_unsigned_t<{t}>"
        imap = {
            "add": f"static_cast<{t}>({a} + {b})",
            "sub": f"static_cast<{t}>({a} - {b})",
            "mul": f"static_cast<{t}>({a} * {b})",
            "sdiv": f"({b} != 0 ? static_cast<{t}>({a} / {b}) : {t}(0))",
            "udiv": f"(static_cast<{ut}>({b}) != 0 ? static_cast<{t}>(static_cast<{ut}>({a}) / static_cast<{ut}>({b})) : {t}(0))",
            "srem": f"({b} != 0 ? static_cast<{t}>({a} % {b}) : {t}(0))",
            "urem": f"(static_cast<{ut}>({b}) != 0 ? static_cast<{t}>(static_cast<{ut}>({a}) % static_cast<{ut}>({b})) : {t}(0))",
            "and": f"static_cast<{t}>({a} & {b})",
            "or": f"static_cast<{t}>({a} | {b})",
            "xor": f"static_cast<{t}>({a} ^ {b})",
            "shl": f"static_cast<{t}>({a} << {b})",
            "ashr": f"static_cast<{t}>({a} >> {b})",
            "lshr": f"static_cast<{t}>(static_cast<{ut}>({a}) >> static_cast<{ut}>({b}))",
            "smax": f"({a} > {b} ? {a} : {b})",
            "smin": f"({a} < {b} ? {a} : {b})",
            "umax": f"(static_cast<{ut}>({a}) > static_cast<{ut}>({b}) ? {a} : {b})",
            "umin": f"(static_cast<{ut}>({a}) < static_cast<{ut}>({b}) ? {a} : {b})",
            "mulhiu": f"static_cast<{t}>(tnca_numeric::multiply_high(static_cast<uint64_t>({a}), static_cast<uint64_t>({b}), false))",
        }
        return imap[bkind]

    def _scalar_un_expr(self, ukind: str, dtype: str, a: str) -> str:
        if dtype == "f64":
            return {
                "neg": f"(-{a})", "abs": f"std::fabs({a})", "exp": f"std::exp({a})",
                "exp2": f"std::exp2({a})", "log": f"std::log({a})", "log2": f"std::log2({a})",
                "sqrt": f"std::sqrt({a})", "rsqrt": f"(1.0 / std::sqrt({a}))", "rcp": f"(1.0 / {a})",
                "sin": f"std::sin({a})", "cos": f"std::cos({a})",
                "floor": f"std::floor({a})", "ceil": f"std::ceil({a})",
                "erf": f"std::erf({a})", "tanh": f"std::tanh({a})",
            }[ukind]
        return f"pto::tnca_detail::scalar_f{ukind}({a})"

    def _scalar_cmp_expr(self, pred: str, is_f: bool, dtype: str, a: str, b: str) -> str:
        if is_f and dtype != "f64":
            cc = _FCMP_CC_MAP[pred]
            return f"pto::tnca_detail::scalar_fcmp({a}, {b}, {cc})"
        if is_f and dtype == "f64":
            return {
                "eq": f"uint8_t({a} == {b})", "ne": f"uint8_t({a} != {b})",
                "lt": f"uint8_t({a} < {b})", "le": f"uint8_t({a} <= {b})",
                "gt": f"uint8_t({a} > {b})", "ge": f"uint8_t({a} >= {b})",
                "o": f"uint8_t(!std::isnan({a}) && !std::isnan({b}))",
                "uo": f"uint8_t(std::isnan({a}) || std::isnan({b}))",
            }[pred]
        t = _CPP_SCALAR[dtype]
        ut = f"std::make_unsigned_t<{t}>"
        if pred.startswith("u"):
            op = {"ult": "<", "ule": "<=", "ugt": ">", "uge": ">="}[pred]
            return f"uint8_t(static_cast<{ut}>({a}) {op} static_cast<{ut}>({b}))"
        op = {"eq": "==", "ne": "!=", "slt": "<", "sle": "<=", "sgt": ">", "sge": ">="}[pred]
        return f"uint8_t({a} {op} {b})"


def emit_pto_cpp(kernel: PTOKernel, *, run_passes: bool = True) -> str:
    if run_passes and "pto_pass_report" not in kernel.meta:
        try:
            from .passes import run_pto_passes
        except ImportError:
            from passes import run_pto_passes
        kernel, _ = run_pto_passes(kernel)
    return PTOCppEmitter(kernel).emit()


class PTOCpuSimRunner:
    def __init__(
        self,
        pto_isa_include: Optional[str] = None,
        tnca_inc: Optional[str] = None,
        cache_dir: str = "/tmp/pto_cpu_sim_cache",
        cxx: str = "g++",
    ):
        if os.environ.get("PTO_DISABLE_CPU_SIM", "0") == "1":
            raise RuntimeError("PTO __CPU_SIM is disabled in hardware scoring mode (PTO_DISABLE_CPU_SIM=1)")
        repo_root = Path(__file__).resolve().parents[3]
        self.repo_root = repo_root
        self.workspace_pto_inc = str(repo_root / "tools" / "pto_isa" / "include")
        default_upstream = "/opt/pto-isa/include" if Path("/opt/pto-isa/include").exists() else "/work/pto-isa/include"
        self.pto_isa_include = pto_isa_include or os.environ.get("PTO_ISA_INCLUDE") or default_upstream
        default_tnca_inc = str(repo_root / "tools" / "performance_harness" / "systemc" / "include")
        self.tnca_inc = tnca_inc or os.environ.get("TNCA_INC") or (
            default_tnca_inc if Path(default_tnca_inc).exists() else "/work/tnca-inc"
        )
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_sfu_header()
        self.cxx = cxx
        self._libs: Dict[str, Tuple[ctypes.CDLL, Any, float]] = {}

    def _ensure_sfu_header(self) -> None:
        hdr_name = "tnca_sfu_tables_generated.hpp"
        if (Path(self.tnca_inc) / hdr_name).exists() or (self.cache_dir / hdr_name).exists():
            return
        gen_py = self.repo_root / "tools" / "performance_harness" / "systemc" / "generate_sfu.py"
        sfu_x = self.repo_root / "xls" / "tnca_sfu_tables.x"
        if gen_py.exists() and sfu_x.exists():
            import sys as _sys
            subprocess.run(
                [_sys.executable, str(gen_py), str(sfu_x), str(self.cache_dir / hdr_name)],
                check=True, capture_output=True, text=True,
            )

    def _instr_header_hash(self) -> str:
        hdr = Path(self.workspace_pto_inc) / "pto" / "cpu" / "tnca" / "pto_instr.hpp"
        if hdr.exists():
            return hashlib.sha256(hdr.read_bytes()).hexdigest()[:16]
        return "no_ws_hdr"

    def compile(self, kernel: PTOKernel, *, run_passes: bool = True) -> Tuple[Path, Path, float]:
        if os.environ.get("PTO_DISABLE_CPU_SIM", "0") == "1":
            raise RuntimeError("PTO __CPU_SIM is disabled in hardware scoring mode (PTO_DISABLE_CPU_SIM=1)")
        if run_passes and "pto_pass_report" not in kernel.meta:
            try:
                from .passes import run_pto_passes
            except ImportError:
                from passes import run_pto_passes
            kernel, _ = run_pto_passes(kernel)
        cpp_src = emit_pto_cpp(kernel, run_passes=False)
        h_in = (cpp_src + "\n//hdr:" + self._instr_header_hash()).encode("utf-8")
        h = hashlib.sha256(h_in).hexdigest()[:16]
        cpp_path = self.cache_dir / f"{kernel.name}_{h}.cpp"
        so_path = self.cache_dir / f"{kernel.name}_{h}.so"
        t0 = time.perf_counter()
        if not so_path.exists():
            cpp_path.write_text(cpp_src, encoding="utf-8")
            cmd = [
                self.cxx, "-std=c++23", "-O2", "-fPIC", "-shared",
                "-D__CPU_SIM", "-DPTO_CPU_SIM_TARGET_TNCA",
                f"-I{self.workspace_pto_inc}",
                "-isystem", str(self.pto_isa_include),
                f"-I{self.tnca_inc}",
                f"-I{self.cache_dir}",
                str(cpp_path), "-o", str(so_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"g++ compile failed for {kernel.name} ({cpp_path}):\n{proc.stderr}\n"
                    f"--- C++ source ---\n{cpp_src[:2000]}"
                )
        dt = time.perf_counter() - t0
        return cpp_path, so_path, dt

    def launch(self, kernel: PTOKernel, grid: Tuple[int, ...], args: List[Any], *, run_passes: bool = True) -> Dict[str, float]:
        if os.environ.get("PTO_DISABLE_CPU_SIM", "0") == "1":
            raise RuntimeError("PTO __CPU_SIM is disabled in hardware scoring mode (PTO_DISABLE_CPU_SIM=1)")
        cpp_path, so_path, compile_s = self.compile(kernel, run_passes=run_passes)
        key = str(so_path)
        if key not in self._libs:
            lib = ctypes.CDLL(key)
            fn = getattr(lib, f"launch_{kernel.name}")
            argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
            for p in kernel.params:
                if p.value.ty.is_ptr:
                    argtypes.append(ctypes.c_void_p)
                else:
                    argtypes.append(_CTYPES_SCALAR[p.value.ty.dtype])
            fn.argtypes = argtypes
            fn.restype = None
            self._libs[key] = (lib, fn, compile_s)
        _, fn, _ = self._libs[key]

        gx = int(grid[0]) if len(grid) > 0 else 1
        gy = int(grid[1]) if len(grid) > 1 else 1
        gz = int(grid[2]) if len(grid) > 2 else 1

        c_args: List[Any] = [gx, gy, gz]
        for p, a in zip(kernel.params, args):
            ty = p.value.ty
            if ty.is_ptr:
                if hasattr(a, "data_ptr"):
                    c_args.append(ctypes.c_void_p(int(a.data_ptr())))
                elif hasattr(a, "ctypes"):
                    c_args.append(ctypes.c_void_p(int(a.ctypes.data)))
                else:
                    c_args.append(ctypes.c_void_p(int(a)))
            elif ty.dtype in ("f32", "f64"):
                c_args.append(float(a))
            elif ty.dtype == "i1":
                c_args.append(1 if a else 0)
            else:
                c_args.append(int(a))

        t0 = time.perf_counter()
        fn(*c_args)
        run_s = time.perf_counter() - t0
        return {"compile_s": compile_s, "run_s": run_s, "cpp_path": str(cpp_path)}
