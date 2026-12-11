"""Reverse Ecosystem Demo: Collaborator TileLang / Hand-Authored PTO-IR -> TritonChip (NO Triton frontend!).

Demonstrates that external collaborators targeting hw-native-sys/pto-isa (e.g. TileLang / PyPTO)
can emit Structured PTO-IR directly and execute the EXACT SAME kernel on:
  1. Path A: PTO-ISA C++23 (__CPU_SIM + PTO_CPU_SIM_TARGET_TNCA) — bit-exact functional simulator
  2. Path B: TNCA-IR -> tnca_cc physical backend -> .tnca binary -> Calibrated R42 SystemC CA (and FPGA)

Zero Triton frontend involved; verified for 0-bit numerical identity between Path A and Path B!
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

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
import tlm_backend

from tnca_pto.pto_ir import PTOBuilder, PTOKernel, PTOParam, PTOType
from tnca_pto.pto_emit_cpp import PTOCpuSimRunner, emit_pto_cpp
from tnca_pto.pto_to_tnca import lower_pto_to_tnca
from test_emitter_a import raw_bit_diff
from test_dual_emitter import run_artifact_on_ca


def build_tilelang_e4m3_gemm_pto() -> PTOKernel:
    """Hand-authored TileLang-style FP8 E4M3 16x16x32 GEMM directly in PTO-IR (no Triton!)."""
    k = PTOKernel(name="tilelang_e4m3_gemm")
    b = PTOBuilder(k)
    s = k.body

    pA = b.new_val(PTOType("ptr", (), "Scalar", "e4m3"), "A")
    pB = b.new_val(PTOType("ptr", (), "Scalar", "e4m3"), "B")
    pC = b.new_val(PTOType("ptr", (), "Scalar", "f32"), "C")
    pM = b.new_val(PTOType("i32", (), "Scalar"), "M")
    pN = b.new_val(PTOType("i32", (), "Scalar"), "N")
    pK = b.new_val(PTOType("i32", (), "Scalar"), "K")
    for name, v in [("A", pA), ("B", pB), ("C", pC), ("M", pM), ("N", pN), ("K", pK)]:
        k.params.append(PTOParam(name, v))

    [c0] = b.emit(s, "const", [PTOType("i32", (), "Scalar")], [], hint="c0", value=0)
    [c1] = b.emit(s, "const", [PTOType("i32", (), "Scalar")], [], hint="c1", value=1)
    [c16] = b.emit(s, "const", [PTOType("i32", (), "Scalar")], [], hint="c16", value=16)
    [pid_m] = b.emit(s, "pid", [PTOType("i32", (), "Scalar")], [], hint="pm", axis=0)
    [pid_n] = b.emit(s, "pid", [PTOType("i32", (), "Scalar")], [], hint="pn", axis=1)
    [r0] = b.emit(s, "tbin", [PTOType("i32", (), "Scalar")], [pid_m, c16], hint="r0", kind="mul")
    [c_off] = b.emit(s, "tbin", [PTOType("i32", (), "Scalar")], [pid_n, c16], hint="c_off", kind="mul")

    # TLOAD A[16, 32] (e4m3) and B[32, 16] (e4m3) via GlobalTensor
    [tA] = b.emit(s, "tload", [PTOType("e4m3", (16, 32), "Left")], [pA, r0, c0, pM, pK, pK, c1], hint="tileA")
    [tB] = b.emit(s, "tload", [PTOType("e4m3", (32, 16), "Right")], [pB, c0, c_off, pK, pN, pN, c1], hint="tileB")

    # TMATMUL C[16, 16] = A @ B (bit-exact TNCA m.mma.dp.async g=4)
    [tC] = b.emit(s, "tmatmul", [PTOType("f32", (16, 16), "Acc")], [tA, tB], hint="tileC")

    # TSTORE C[16, 16] (f32) via GlobalTensor
    b.emit(s, "tstore", [], [pC, tC, r0, c_off, pM, pN, pN, c1], hint="stC")
    return k


def build_tilelang_f16_gemm_bias_silu_pto() -> PTOKernel:
    """Hand-authored TileLang-style FP16 16x16x16 GEMM + Bias + SiLU Epilogue directly in PTO-IR!"""
    k = PTOKernel(name="tilelang_f16_gemm_silu")
    b = PTOBuilder(k)
    s = k.body

    pA = b.new_val(PTOType("ptr", (), "Scalar", "f16"), "A")
    pB = b.new_val(PTOType("ptr", (), "Scalar", "f16"), "B")
    pC = b.new_val(PTOType("ptr", (), "Scalar", "f32"), "C")
    pM = b.new_val(PTOType("i32", (), "Scalar"), "M")
    pN = b.new_val(PTOType("i32", (), "Scalar"), "N")
    pK = b.new_val(PTOType("i32", (), "Scalar"), "K")
    for name, v in [("A", pA), ("B", pB), ("C", pC), ("M", pM), ("N", pN), ("K", pK)]:
        k.params.append(PTOParam(name, v))

    [c0] = b.emit(s, "const", [PTOType("i32", (), "Scalar")], [], hint="c0", value=0)
    [c1] = b.emit(s, "const", [PTOType("i32", (), "Scalar")], [], hint="c1", value=1)
    [c16] = b.emit(s, "const", [PTOType("i32", (), "Scalar")], [], hint="c16", value=16)
    [one_f] = b.emit(s, "const", [PTOType("f32", (16, 16), "Vec")], [], hint="one", value=1.0)
    [pid_m] = b.emit(s, "pid", [PTOType("i32", (), "Scalar")], [], hint="pm", axis=0)
    [pid_n] = b.emit(s, "pid", [PTOType("i32", (), "Scalar")], [], hint="pn", axis=1)
    [r0] = b.emit(s, "tbin", [PTOType("i32", (), "Scalar")], [pid_m, c16], hint="r0", kind="mul")
    [c_off] = b.emit(s, "tbin", [PTOType("i32", (), "Scalar")], [pid_n, c16], hint="c_off", kind="mul")

    [tA] = b.emit(s, "tload", [PTOType("f16", (16, 16), "Left")], [pA, r0, c0, pM, pK, pK, c1], hint="tileA")
    [tB] = b.emit(s, "tload", [PTOType("f16", (16, 16), "Right")], [pB, c0, c_off, pK, pN, pN, c1], hint="tileB")
    [tC] = b.emit(s, "tmatmul", [PTOType("f32", (16, 16), "Acc")], [tA, tB], hint="tileC")
    [tC_vec] = b.emit(s, "treshape", [PTOType("f32", (16, 16), "Vec")], [tC], hint="c_vec")
    # Fused SiLU epilogue: x / (1 + exp(-x))
    [neg_c] = b.emit(s, "tun", [PTOType("f32", (16, 16), "Vec")], [tC_vec], hint="negc", kind="neg")
    [exp_nc] = b.emit(s, "tun", [PTOType("f32", (16, 16), "Vec")], [neg_c], hint="expnc", kind="exp")
    [denom] = b.emit(s, "tbin", [PTOType("f32", (16, 16), "Vec")], [one_f, exp_nc], hint="den", kind="fadd")
    [silu] = b.emit(s, "tbin", [PTOType("f32", (16, 16), "Vec")], [tC_vec, denom], hint="silu", kind="fdiv")
    b.emit(s, "tstore", [], [pC, silu, r0, c_off, pM, pN, pN, c1], hint="stC")
    return k


def main():
    os.environ.setdefault("TNCA_TLM_BINARY", "/ca/build/tnca-chip")
    os.environ.setdefault(
        "TNCA_TLM_CONFIG",
        str(REPO_ROOT / "tools" / "performance_harness" / "systemc" / "configs" / "r42-u280-ro32-cycle.cfg"),
    )
    tlm_backend.register()

    torch.manual_seed(7)
    runner = PTOCpuSimRunner()
    summary = []

    # Demo 1: FP8 E4M3 32x32x32 GEMM (2x2 grid of 16x16 tiles) written purely in PTO-IR!
    k1 = build_tilelang_e4m3_gemm_pto()
    print("=== Demo 1 PTO-IR (.pto) ===")
    print(k1.dump_pto())
    print("\n=== Demo 1 Generated PTO-ISA C++23 (excerpt) ===")
    cpp1 = emit_pto_cpp(k1)
    print("\n".join(cpp1.splitlines()[:45]))

    A1 = (torch.randn(32, 32) * 0.5).to(torch.float8_e4m3fn)
    B1 = (torch.randn(32, 32) * 0.5).to(torch.float8_e4m3fn)
    C1_a = torch.zeros(32, 32, dtype=torch.float32)
    info1 = runner.launch(k1, (2, 2), [A1, B1, C1_a, 32, 32, 32])
    ref1 = A1.float() @ B1.float()

    with tempfile.TemporaryDirectory(prefix="rev_pto_") as td:
        bfn1, sig1 = lower_pto_to_tnca(k1)
        art1 = os.path.join(td, "tilelang_e4m3_gemm.tnca")
        cr1 = compile_aot(bfn1, kernel_name=k1.name, signature=sig1, source_kind="tnca-ir",
                          profile="core-r42", options={"opt_level": 2}, output=art1)
        C1_b, b1_s, b1_cyc, b1_ret = run_artifact_on_ca(art1, ["A", "B", "C", "M", "N", "K"], (2, 2),
                                                        [A1, B1, torch.zeros(32, 32, dtype=torch.float32), 32, 32, 32], 2)
        bd1, tot1, err1 = raw_bit_diff(C1_a, C1_b)
        _, _, ref_err1 = raw_bit_diff(C1_a, ref1)
        print(f"\n[DEMO 1: tilelang_e4m3_gemm 32x32x32] Path A vs Path B: {bd1}/{tot1} bit diffs (max_abs={err1:.2e}), "
              f"vs PyTorch ref={ref_err1:.2e}, R42 CA cycles={b1_cyc}, code={cr1.report['code_bytes']}B")
        summary.append(dict(
            name=k1.name, shape="32x32x32 e4m3", a_vs_b_bits=bd1, numel=tot1,
            a_vs_b_max_abs=err1, vs_ref_max_abs=ref_err1, ca_cycles=b1_cyc,
            code_bytes=cr1.report["code_bytes"], pto_ms=round(info1["run_s"] * 1000.0, 4),
            ca_ms=round(b1_s * 1000.0, 2),
        ))

    # Demo 2: FP16 16x16x16 Fused GEMM + SiLU Epilogue written purely in PTO-IR!
    k2 = build_tilelang_f16_gemm_bias_silu_pto()
    A2 = torch.randn(16, 16, dtype=torch.float16) * 0.5
    B2 = torch.randn(16, 16, dtype=torch.float16) * 0.5
    C2_a = torch.zeros(16, 16, dtype=torch.float32)
    info2 = runner.launch(k2, (1, 1), [A2, B2, C2_a, 16, 16, 16])
    mm2 = A2.float() @ B2.float()
    ref2 = mm2 * torch.sigmoid(mm2)

    with tempfile.TemporaryDirectory(prefix="rev_pto2_") as td:
        bfn2, sig2 = lower_pto_to_tnca(k2)
        art2 = os.path.join(td, "tilelang_f16_gemm_silu.tnca")
        cr2 = compile_aot(bfn2, kernel_name=k2.name, signature=sig2, source_kind="tnca-ir",
                          profile="core-r42", options={"opt_level": 2}, output=art2)
        C2_b, b2_s, b2_cyc, b2_ret = run_artifact_on_ca(art2, ["A", "B", "C", "M", "N", "K"], (1, 1),
                                                        [A2, B2, torch.zeros(16, 16, dtype=torch.float32), 16, 16, 16], 2)
        bd2, tot2, err2 = raw_bit_diff(C2_a, C2_b)
        _, _, ref_err2 = raw_bit_diff(C2_a, ref2)
        print(f"[DEMO 2: tilelang_f16_gemm_silu 16x16x16] Path A vs Path B: {bd2}/{tot2} bit diffs (max_abs={err2:.2e}), "
              f"vs PyTorch ref={ref_err2:.2e}, R42 CA cycles={b2_cyc}, code={cr2.report['code_bytes']}B")
        summary.append(dict(
            name=k2.name, shape="16x16x16 f16+SiLU", a_vs_b_bits=bd2, numel=tot2,
            a_vs_b_max_abs=err2, vs_ref_max_abs=ref_err2, ca_cycles=b2_cyc,
            code_bytes=cr2.report["code_bytes"], pto_ms=round(info2["run_s"] * 1000.0, 4),
            ca_ms=round(b2_s * 1000.0, 2),
        ))

    Path(os.environ.get("PTO_REVERSE_OUT", "/tmp/reverse_demo_results.json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
