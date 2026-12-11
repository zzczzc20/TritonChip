"""Structured PTO-IR: Logical Tile Virtual ISA representation for TritonChip / TNCA.

1:1 aligned with hw-native-sys/pto-isa + PTO_CPU_SIM_TARGET_TNCA extensions:
  - Emitter A (pto_emit_cpp.py) emits standard/extended PTO-ISA C++23 -> g++ -D__CPU_SIM -DPTO_CPU_SIM_TARGET_TNCA
    (Bit-Exact Functional Simulation Layer, zero fallback holes).
  - Emitter B (pto_to_tnca.py) lowers the exact same PTO-IR -> TNCA-IR -> tnca_cc physical backend
    (SystemC CA / RTL / U280 FPGA Performance & Hardware Execution Layer).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union


VALID_DTYPES = (
    "i1", "i8", "i16", "i32", "i64",
    "u8", "u16", "u32", "u64",
    "f16", "bf16", "f32", "f64",
    "e4m3", "e5m2",
    "ptr",
)

VALID_LOCS = ("Scalar", "Vec", "Left", "Right", "Acc", "Mat")


@dataclass(frozen=True)
class PTOType:
    dtype: str                             # scalar element dtype or 'ptr'
    shape: Tuple[int, ...] = ()            # () = scalar; (N,) = 1D tile; (R, C) = 2D tile
    loc: str = "Vec"                       # Scalar | Vec | Left | Right | Acc | Mat
    ptr_elem: Optional[str] = None         # element dtype when dtype == 'ptr'

    @property
    def is_scalar(self) -> bool:
        return len(self.shape) == 0

    @property
    def is_tile(self) -> bool:
        return len(self.shape) > 0

    @property
    def is_ptr(self) -> bool:
        return self.dtype == "ptr"

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def rows_cols(self) -> Tuple[int, int]:
        if len(self.shape) == 0:
            return (1, 1)
        if len(self.shape) == 1:
            return (1, self.shape[0])
        if len(self.shape) == 2:
            return (self.shape[0], self.shape[1])
        r = 1
        for d in self.shape[:-1]:
            r *= d
        return (r, self.shape[-1])

    def pretty(self) -> str:
        el = f"ptr<{self.ptr_elem}>" if self.is_ptr else self.dtype
        if self.is_scalar:
            return el
        sh = "x".join(str(d) for d in self.shape)
        return f"!pto.tile<{self.loc}, {sh}x{el}>"


@dataclass
class PTOValue:
    name: str
    ty: PTOType

    def __repr__(self) -> str:
        return f"%{self.name}:{self.ty.pretty()}"


@dataclass
class PTOOp:
    op: str                                # e.g., 'tload', 'tstore', 'tgather', 'tscatter', 'tbin', 'tmatmul', ...
    results: List[PTOValue] = field(default_factory=list)
    operands: List[PTOValue] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)

    def format(self, indent: str = "  ") -> str:
        res_s = ", ".join(f"%{r.name}" for r in self.results)
        ops_s = ", ".join(f"%{o.name}" for o in self.operands)
        attr_items = [f"{k}={v!r}" for k, v in self.attrs.items() if v is not None]
        attr_s = f" {{{', '.join(attr_items)}}}" if attr_items else ""
        ty_s = ""
        if self.results:
            ty_s = " : " + ", ".join(r.ty.pretty() for r in self.results)
        if res_s:
            return f"{indent}{res_s} = pto.{self.op}({ops_s}){attr_s}{ty_s}"
        return f"{indent}pto.{self.op}({ops_s}){attr_s}"


@dataclass
class PTOForOp:
    iv: PTOValue
    lb: PTOValue
    ub: PTOValue
    step: PTOValue
    init_vals: List[PTOValue]
    iter_args: List[PTOValue]
    results: List[PTOValue]
    body: List[Stmt] = field(default_factory=list)
    yield_vals: List[PTOValue] = field(default_factory=list)

    def format(self, indent: str = "  ") -> str:
        res_s = (", ".join(f"%{r.name}" for r in self.results) + " = ") if self.results else ""
        iters = ", ".join(f"%{a.name} = %{i.name}" for a, i in zip(self.iter_args, self.init_vals))
        it_s = f" iter_args({iters})" if iters else ""
        lines = [f"{indent}{res_s}pto.for %{self.iv.name} = %{self.lb.name} to %{self.ub.name} step %{self.step.name}{it_s} {{"]
        for st in self.body:
            lines.append(st.format(indent + "  "))
        if self.yield_vals:
            lines.append(f"{indent}  pto.yield " + ", ".join(f"%{y.name}" for y in self.yield_vals))
        lines.append(f"{indent}}}")
        return "\n".join(lines)


@dataclass
class PTOIfOp:
    cond: PTOValue
    results: List[PTOValue]
    then_body: List[Stmt] = field(default_factory=list)
    then_yield: List[PTOValue] = field(default_factory=list)
    else_body: List[Stmt] = field(default_factory=list)
    else_yield: List[PTOValue] = field(default_factory=list)

    def format(self, indent: str = "  ") -> str:
        res_s = (", ".join(f"%{r.name}" for r in self.results) + " = ") if self.results else ""
        lines = [f"{indent}{res_s}pto.if %{self.cond.name} {{"]
        for st in self.then_body:
            lines.append(st.format(indent + "  "))
        if self.then_yield:
            lines.append(f"{indent}  pto.yield " + ", ".join(f"%{y.name}" for y in self.then_yield))
        if self.else_body or self.else_yield:
            lines.append(f"{indent}}} else {{")
            for st in self.else_body:
                lines.append(st.format(indent + "  "))
            if self.else_yield:
                lines.append(f"{indent}  pto.yield " + ", ".join(f"%{y.name}" for y in self.else_yield))
        lines.append(f"{indent}}}")
        return "\n".join(lines)


@dataclass
class PTOWhileOp:
    init_vals: List[PTOValue]
    before_args: List[PTOValue]
    before_body: List[Stmt]
    cond: PTOValue
    cond_args: List[PTOValue]
    after_args: List[PTOValue]
    after_body: List[Stmt]
    after_yield: List[PTOValue]
    results: List[PTOValue]

    def format(self, indent: str = "  ") -> str:
        res_s = (", ".join(f"%{r.name}" for r in self.results) + " = ") if self.results else ""
        lines = [f"{indent}{res_s}pto.while {{"]
        for st in self.before_body:
            lines.append(st.format(indent + "  "))
        lines.append(f"{indent}  pto.condition %{self.cond.name}")
        lines.append(f"{indent}}} do {{")
        for st in self.after_body:
            lines.append(st.format(indent + "  "))
        if self.after_yield:
            lines.append(f"{indent}  pto.yield " + ", ".join(f"%{y.name}" for y in self.after_yield))
        lines.append(f"{indent}}}")
        return "\n".join(lines)


Stmt = Union[PTOOp, PTOForOp, PTOIfOp, PTOWhileOp]


@dataclass
class PTOParam:
    name: str
    value: PTOValue


@dataclass
class PTOKernel:
    name: str
    params: List[PTOParam] = field(default_factory=list)
    body: List[Stmt] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def dump_pto(self) -> str:
        ps = ", ".join(f"%{p.value.name}: {p.value.ty.pretty()}" for p in self.params)
        lines = [f"pto.func @{self.name}({ps}) {{"]
        for st in self.body:
            lines.append(st.format("  "))
        lines.append("  pto.return")
        lines.append("}")
        return "\n".join(lines)

    def op_histogram(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        def walk(stmts: List[Stmt]):
            for st in stmts:
                if isinstance(st, PTOOp):
                    key = st.op
                    if "kind" in st.attrs:
                        key = f"{st.op}.{st.attrs['kind']}"
                    counts[key] = counts.get(key, 0) + 1
                elif isinstance(st, PTOForOp):
                    counts["for"] = counts.get("for", 0) + 1
                    walk(st.body)
                elif isinstance(st, PTOIfOp):
                    counts["if"] = counts.get("if", 0) + 1
                    walk(st.then_body)
                    walk(st.else_body)
                elif isinstance(st, PTOWhileOp):
                    counts["while"] = counts.get("while", 0) + 1
                    walk(st.before_body)
                    walk(st.after_body)
        walk(self.body)
        return counts


class PTOBuilder:
    def __init__(self, kernel: PTOKernel):
        self.kernel = kernel
        self._seq = 0

    def new_val(self, ty: PTOType, hint: str = "v") -> PTOValue:
        self._seq += 1
        clean = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in hint)
        return PTOValue(f"{clean}_{self._seq}", ty)

    def emit(self, stmts: List[Stmt], op: str, res_types: List[PTOType],
             operands: List[PTOValue], hint: str = "v", **attrs: Any) -> List[PTOValue]:
        results = [self.new_val(ty, hint) for ty in res_types]
        stmts.append(PTOOp(op=op, results=results, operands=operands, attrs=attrs))
        return results
