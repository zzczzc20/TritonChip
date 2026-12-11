"""TritonChip PTO-ISA integration package (Logical Tile Virtual ISA + Dual-Emitter).

Provides:
  - pto_ir: Structured Logical Tile Virtual ISA representation (.pto)
  - ttir_to_pto: General Triton TTIR (MLIR) -> Structured PTO-IR lowering
  - pto_emit_cpp: Emitter A (PTO-IR -> PTO-ISA C++23 __CPU_SIM + PTO_CPU_SIM_TARGET_TNCA)
  - pto_to_tnca: Emitter B (PTO-IR -> TNCA-IR -> tnca_cc physical backend -> .tnca)
"""
from .pto_ir import (
    PTOBuilder,
    PTOForOp,
    PTOIfOp,
    PTOKernel,
    PTOOp,
    PTOParam,
    PTOType,
    PTOValue,
    PTOWhileOp,
)
from .ttir_to_pto import lower_ttir_to_pto
from .pto_emit_cpp import PTOCpuSimRunner, emit_pto_cpp
from .pto_to_tnca import lower_pto_to_tnca, pto_kernel_signature

__all__ = [
    "PTOBuilder",
    "PTOForOp",
    "PTOIfOp",
    "PTOKernel",
    "PTOOp",
    "PTOParam",
    "PTOType",
    "PTOValue",
    "PTOWhileOp",
    "PTOCpuSimRunner",
    "emit_pto_cpp",
    "lower_ttir_to_pto",
    "lower_pto_to_tnca",
    "pto_kernel_signature",
]
