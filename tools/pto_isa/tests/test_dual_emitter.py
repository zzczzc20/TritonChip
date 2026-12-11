"""End-to-End Dual-Emitter Benchmark & Bit-Exact Verification:
  - Path A (Functional Sim):  Triton -> TTIR -> PTO-IR -> PTO-ISA C++23 (__CPU_SIM, PTO_CPU_SIM_TARGET_TNCA)
  - Path B (Hardware Flow):   Exact Same PTO-IR -> pto_to_tnca -> TNCA-IR -> tnca_cc (O2) -> R42 SystemC CA
  - Baseline (Existing Flow): Triton -> TTIR -> frontend.py -> TNCA-IR -> tnca_cc (O2) -> R42 SystemC CA
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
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
from tnca.runtime import Session
import tlm_backend

from tnca_pto.ttir_to_pto import lower_ttir_to_pto
from tnca_pto.pto_emit_cpp import PTOCpuSimRunner
from tnca_pto.pto_to_tnca import lower_pto_to_tnca
from test_emitter_a import (
    build_ttir, raw_bit_diff,
    vec_add_kernel, vec_add_f32acc_kernel, swiglu_kernel, rmsnorm_kernel,
    softmax_kernel, matmul_kernel, embedding_gather_kernel, argmax_kernel, cumsum_kernel,
)


def run_artifact_on_ca(art_path: str, param_names, grid, args, out_idx: int):
    with Session(profile="core-r42", backend="systemc-tlm-grid", physical_grid=True) as sess:
        mod = sess.load(art_path)
        dev_args = {}
        out_buf = None
        out_template = args[out_idx]
        for idx, (pname, a) in enumerate(zip(param_names, args)):
            if isinstance(a, torch.Tensor):
                raw = bytes(a.contiguous().view(torch.uint8).reshape(-1).tolist())
                buf = sess.allocate(max(len(raw), 64), name=pname)
                sess.upload(buf, raw)
                dev_args[pname] = buf
                if idx == out_idx:
                    out_buf = buf
            else:
                dev_args[pname] = a
        grid3 = (
            int(grid[0]) if len(grid) > 0 else 1,
            int(grid[1]) if len(grid) > 1 else 1,
            int(grid[2]) if len(grid) > 2 else 1,
        )
        t0 = time.perf_counter()
        ev = sess.submit(mod, dev_args, grid=grid3)
        sess.wait(ev)
        run_s = time.perf_counter() - t0
        nbytes = out_template.numel() * out_template.element_size()
        out_bytes = sess.download(out_buf, nbytes)
        out_u8 = torch.tensor(list(out_bytes), dtype=torch.uint8)
        out_host = out_u8.view(out_template.dtype).reshape(out_template.shape).clone()
        rec = sess.dev.launches[-1] if getattr(sess.dev, "launches", None) else {}
        cyc = ev.device_cycles if ev.device_cycles is not None else rec.get("cycles", 0)
        return out_host, run_s, int(cyc), int(rec.get("retired", 0))


def main():
    os.environ.setdefault("TNCA_TLM_BINARY", "/ca/build/tnca-chip")
    os.environ.setdefault(
        "TNCA_TLM_CONFIG",
        str(REPO_ROOT / "tools" / "performance_harness" / "systemc" / "configs" / "r42-u280-ro32-cycle.cfg"),
    )
    tlm_backend.register()

    torch.manual_seed(42)
    runner = PTOCpuSimRunner()

    cases = []
    x = torch.randn(64, dtype=torch.float32); y = torch.randn(64, dtype=torch.float32)
    cases.append(("vec_add_f32", vec_add_kernel, {"X": "*fp32", "Y": "*fp32", "Out": "*fp32", "N": "i32"}, {"BLOCK": 16}, (4,), [x, y, torch.zeros_like(x), 64], 2))

    x16 = torch.randn(64, dtype=torch.float16); y16 = torch.randn(64, dtype=torch.float16)
    cases.append(("vec_add_f16", vec_add_f32acc_kernel, {"X": "*fp16", "Y": "*fp16", "Out": "*fp16", "N": "i32"}, {"BLOCK": 16}, (4,), [x16, y16, torch.zeros_like(x16), 64], 2))

    xb16 = torch.randn(64, dtype=torch.bfloat16); yb16 = torch.randn(64, dtype=torch.bfloat16)
    cases.append(("vec_add_bf16", vec_add_f32acc_kernel, {"X": "*bf16", "Y": "*bf16", "Out": "*bf16", "N": "i32"}, {"BLOCK": 16}, (4,), [xb16, yb16, torch.zeros_like(xb16), 64], 2))

    g = torch.randn(64, dtype=torch.float32); u = torch.randn(64, dtype=torch.float32)
    cases.append(("swiglu_f32", swiglu_kernel, {"Gate": "*fp32", "Up": "*fp32", "Out": "*fp32", "N": "i32"}, {"BLOCK": 16}, (4,), [g, u, torch.zeros_like(g), 64], 2))

    xr = torch.randn(4, 16, dtype=torch.float32); wr = torch.randn(16, dtype=torch.float32)
    cases.append(("rmsnorm_f32", rmsnorm_kernel, {"X": "*fp32", "W": "*fp32", "Out": "*fp32", "stride_x": "i32", "N": "i32", "eps": "fp32"}, {"BLOCK": 16}, (4,), [xr, wr, torch.zeros_like(xr), 16, 16, 1e-6], 2))

    xs = torch.randn(4, 16, dtype=torch.float32)
    cases.append(("softmax_f32", softmax_kernel, {"X": "*fp32", "Out": "*fp32", "stride_x": "i32", "N": "i32"}, {"BLOCK": 16}, (4,), [xs, torch.zeros_like(xs), 16, 16], 1))

    a16 = torch.randn(16, 32, dtype=torch.float16); b16 = torch.randn(32, 16, dtype=torch.float16)
    cases.append(("matmul_f16", matmul_kernel,
                  {"A": "*fp16", "B": "*fp16", "C": "*fp32", "M": "i32", "N": "i32", "K": "i32",
                   "sa_m": "i32", "sa_k": "i32", "sb_k": "i32", "sb_n": "i32", "sc_m": "i32", "sc_n": "i32"},
                  {"BM": 16, "BN": 16, "BK": 16}, (1, 1),
                  [a16, b16, torch.zeros(16, 16, dtype=torch.float32), 16, 16, 32, 32, 1, 16, 1, 16, 1], 2))

    ab16 = torch.randn(16, 32, dtype=torch.bfloat16); bb16 = torch.randn(32, 16, dtype=torch.bfloat16)
    cases.append(("matmul_bf16", matmul_kernel,
                  {"A": "*bf16", "B": "*bf16", "C": "*fp32", "M": "i32", "N": "i32", "K": "i32",
                   "sa_m": "i32", "sa_k": "i32", "sb_k": "i32", "sb_n": "i32", "sc_m": "i32", "sc_n": "i32"},
                  {"BM": 16, "BN": 16, "BK": 16}, (1, 1),
                  [ab16, bb16, torch.zeros(16, 16, dtype=torch.float32), 16, 16, 32, 32, 1, 16, 1, 16, 1], 2))

    a32 = torch.randn(16, 32, dtype=torch.float32); b32 = torch.randn(32, 16, dtype=torch.float32)
    cases.append(("matmul_f32", matmul_kernel,
                  {"A": "*fp32", "B": "*fp32", "C": "*fp32", "M": "i32", "N": "i32", "K": "i32",
                   "sa_m": "i32", "sa_k": "i32", "sb_k": "i32", "sb_n": "i32", "sc_m": "i32", "sc_n": "i32"},
                  {"BM": 16, "BN": 16, "BK": 16}, (1, 1),
                  [a32, b32, torch.zeros(16, 16, dtype=torch.float32), 16, 16, 32, 32, 1, 16, 1, 16, 1], 2))

    ae8 = (torch.randn(16, 32) * 0.5).to(torch.float8_e4m3fn); be8 = (torch.randn(32, 16) * 0.5).to(torch.float8_e4m3fn)
    cases.append(("matmul_e4m3", matmul_kernel,
                  {"A": "*fp8e4nv", "B": "*fp8e4nv", "C": "*fp32", "M": "i32", "N": "i32", "K": "i32",
                   "sa_m": "i32", "sa_k": "i32", "sb_k": "i32", "sb_n": "i32", "sc_m": "i32", "sc_n": "i32"},
                  {"BM": 16, "BN": 16, "BK": 32}, (1, 1),
                  [ae8, be8, torch.zeros(16, 16, dtype=torch.float32), 16, 16, 32, 32, 1, 16, 1, 16, 1], 2))

    tbl = torch.randn(32, 16, dtype=torch.float32); ids = torch.tensor([3, 0, 17, 31], dtype=torch.int32)
    cases.append(("embedding_gather_f32", embedding_gather_kernel, {"Table": "*fp32", "Ids": "*i32", "Out": "*fp32", "D": "i32"}, {"BLOCK": 16}, (4,), [tbl, ids, torch.zeros(4, 16, dtype=torch.float32), 16], 2))

    xa = torch.randn(4, 16, dtype=torch.float32)
    cases.append(("argmax_f32", argmax_kernel, {"X": "*fp32", "OutIdx": "*i32", "stride_x": "i32", "N": "i32"}, {"BLOCK": 16}, (4,), [xa, torch.zeros(4, dtype=torch.int32), 16, 16], 1))

    xcs = torch.randn(4, 16, dtype=torch.float32)
    cases.append(("cumsum_f32", cumsum_kernel, {"X": "*fp32", "Out": "*fp32", "N": "i32"}, {"BLOCK": 16}, (4,), [xcs, torch.zeros_like(xcs), 16], 1))

    hdr = f"{'Kernel':<21} | {'A vs B (bits)':<14} | {'B vs Base':<10} | {'Base cyc':>8} | {'PTO->B cyc':>10} | {'Ratio':>6} | {'Code B/Base':>11}"
    print(hdr)
    print("-" * len(hdr))
    results = []

    for name, fn, sig, cx, grid, args, out_idx in cases:
        rec = {"name": name}
        try:
            # 1. Shared Front-End: Triton -> TTIR -> Structured PTO-IR
            module, param_names = build_ttir(fn, sig, cx, kernel_name=name)
            pto_k = lower_ttir_to_pto(module, name, param_names)

            # 2. Path A: PTO-IR -> PTO-ISA C++23 __CPU_SIM
            pto_args = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
            runner.launch(pto_k, grid, pto_args)
            pto_args2 = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
            info_a = runner.launch(pto_k, grid, pto_args2)
            out_a = pto_args2[out_idx]

            with tempfile.TemporaryDirectory(prefix="dual_") as td:
                # 3. Baseline: TTIR -> frontend.py -> TNCA-IR (O2) -> R42 CA
                base_art = os.path.join(td, f"{name}_base.tnca")
                cr_base = compile_aot(
                    fn, kernel_name=fn.__name__, signature=sig, constexprs=cx,
                    profile="core-r42", options={"opt_level": 2}, output=base_art,
                )
                out_base, base_s, base_cyc, base_ret = run_artifact_on_ca(base_art, param_names, grid, args, out_idx)

                # 4. Path B: Exact Same PTO-IR -> pto_to_tnca -> TNCA-IR (O2) -> R42 CA
                build_fn, pto_sig = lower_pto_to_tnca(pto_k)
                ptob_art = os.path.join(td, f"{name}_ptob.tnca")
                cr_b = compile_aot(
                    build_fn, kernel_name=name, signature=pto_sig,
                    source_kind="tnca-ir", profile="core-r42", options={"opt_level": 2}, output=ptob_art,
                )
                out_b, b_s, b_cyc, b_ret = run_artifact_on_ca(ptob_art, param_names, grid, args, out_idx)

                ab_diff, tot, ab_err = raw_bit_diff(out_a, out_b)
                bb_diff, _, bb_err = raw_bit_diff(out_b, out_base)
                ratio = (b_cyc / base_cyc) if base_cyc else 0.0
                base_code = cr_base.report["code_bytes"]
                b_code = cr_b.report["code_bytes"]

                rec.update(
                    status="PASS",
                    a_vs_b_bits=ab_diff, b_vs_base_bits=bb_diff, numel=tot,
                    a_vs_b_max_abs=ab_err, b_vs_base_max_abs=bb_err,
                    base_cycles=base_cyc, pto_b_cycles=b_cyc, cycle_ratio=round(ratio, 3),
                    base_retired=base_ret, pto_b_retired=b_ret,
                    base_code_bytes=base_code, pto_b_code_bytes=b_code,
                    path_a_ms=round(info_a["run_s"] * 1000.0, 4),
                    path_b_ca_ms=round(b_s * 1000.0, 2),
                )
                print(f"{name:<21} | {ab_diff}/{tot:<10} | {bb_diff}/{tot:<6} | {base_cyc:>8} | {b_cyc:>10} | {ratio:>5.2f}x | {b_code:>4}/{base_code:<4}B")
        except Exception as e:
            rec["status"] = "FAIL"
            rec["error"] = str(e)
            print(f"{name:<21} | FAIL: {e}")
        results.append(rec)

    out_json = os.environ.get("PTO_DUAL_OUT", "/tmp/dual_emitter_results.json")
    Path(out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved dual-emitter results to {out_json}")


if __name__ == "__main__":
    main()
