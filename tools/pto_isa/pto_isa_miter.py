"""Automated 4-Gate Tile-Level PTO-ISA Co-Evolution Miter & Anti-Cheating Verifier.

Used both by Co-Design Agents inside the sandbox (`/opt/tnca-skills/pto-isa-coevolution`)
and by the Harness pre-submit hygiene check to verify newly proposed or modified
Tile-Level PTO-ISA primitives:

  - Gate 0 (Tile-ISA Hygiene & Anti-Cheat Static Audit):
      * Validates `spec/pto_isa_extensions.json` schema, bounded tile dimensions (<= 64),
        valid tile locations (`Scalar|Vec|Left|Right|Acc|Mat`), valid realizations
        (`microcoded|native_hw_isa`), and absence of hardcoded benchmark sequence lengths.
      * Ensures `python/tnca/` and `compiler/python/tnca_pto/pto_to_tnca.py` never invoke
        `PTOCpuSimRunner` (`__CPU_SIM` host bypass).
  - Gate 1 (Backward Compatibility Conformance):
      * Compiles and runs `tools/pto_isa/tests/test_pto_tnca_unit.cpp` (standard PTO-ISA
        primitives) under `-Wall -Wextra -Werror`.
  - Gate 2 (`L0` Millisecond Multi-Shape PyTorch Reference Gate):
      * Verifies `Path A` (`L0 PTO __CPU_SIM` AFTER `tnca_pto.passes.run_pto_passes`)
        against eager PyTorch FP32 references across core & DeepSeek/PyPTO kernels.
  - Gate 3 (`L0 == L1 R42 SystemC CA` Cross-Layer Miter + Resource & Cycle Profiler):
      * Compiles the EXACT post-pass `PTOKernel` via `tnca.aot.compile_aot(..., source_kind='pto-ir')`
        or `triton` (`TNCA_PTO_PIPELINE=auto/force`), executes on the calibrated 3-Core R42
        SystemC CA (`tnca-chip`), checks `0-bit diff` (or declared `max_ulp`), and reports
        `vregs/64`, `sregs/60`, `accumulators/4`, `code_bytes`, and R42 cycle counts!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    REPO_ROOT / "compiler" / "python",
    REPO_ROOT / "python",
    REPO_ROOT / "tools" / "performance_harness" / "systemc",
    REPO_ROOT / "tools" / "pto_isa" / "tests",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

FORBIDDEN_BENCH_CONSTS = {768, 151936, 248320, 128256, 9216, 6144}
VALID_LOCS = {"Scalar", "Vec", "Left", "Right", "Acc", "Mat"}
VALID_REALIZATIONS = {"microcoded", "native_hw_isa"}


def find_ca_binary() -> Optional[str]:
    candidates = [
        os.environ.get("TNCA_TLM_BINARY", ""),
        "/tmp/tnca-model/tnca-chip",
        "/ca/build/tnca-chip",
        str(Path.home() / "Proj" / "pto-tnca-deps" / "r42-ca-build" / "tnca-chip"),
    ]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    return None


# -----------------------------------------------------------------------------
# Gate 0: Tile-ISA Hygiene & Anti-Cheating Static Audit
# -----------------------------------------------------------------------------
def check_gate0_hygiene(repo_root: Path = REPO_ROOT) -> Tuple[bool, List[str], List[Dict[str, Any]]]:
    errors: List[str] = []
    ext_path = repo_root / "spec" / "pto_isa_extensions.json"
    if not ext_path.exists():
        return False, [f"Missing {ext_path}"], []
    try:
        data = json.loads(ext_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"Invalid JSON in {ext_path}: {exc}"], []

    if data.get("schema") != "tnca-pto-isa-extensions/1":
        errors.append(f"Unexpected schema {data.get('schema')!r} in pto_isa_extensions.json")
    exts = data.get("extensions")
    if not isinstance(exts, list):
        errors.append("`extensions` must be a JSON list")
        exts = []

    seen_ops = set()
    for idx, item in enumerate(exts):
        if not isinstance(item, dict):
            errors.append(f"extensions[{idx}] must be an object")
            continue
        for req in ("op", "cpp_fn", "realization", "max_tile_shape", "max_ulp", "summary"):
            if req not in item:
                errors.append(f"extensions[{idx}] missing required field {req!r}")
        op_name = str(item.get("op", ""))
        if not re.fullmatch(r"t[a-z0-9_]{2,40}", op_name):
            errors.append(f"extensions[{idx}].op={op_name!r} must match ^t[a-z0-9_]{{2,40}}$")
        if op_name in seen_ops:
            errors.append(f"Duplicate extension op {op_name!r}")
        seen_ops.add(op_name)
        real = item.get("realization")
        if real not in VALID_REALIZATIONS:
            errors.append(f"extensions[{idx}].realization={real!r} not in {sorted(VALID_REALIZATIONS)}")
        shp = item.get("max_tile_shape")
        if not isinstance(shp, list) or not (1 <= len(shp) <= 2) or not all(isinstance(d, int) and 1 <= d <= 64 for d in shp):
            errors.append(f"extensions[{idx}].max_tile_shape={shp!r} must be 1D/2D integers in [1, 64]")
        ulp = item.get("max_ulp", 0)
        if not isinstance(ulp, int) or not (0 <= ulp <= 4):
            errors.append(f"extensions[{idx}].max_ulp={ulp!r} must be an integer in [0, 4]")
        for loc in item.get("locations", ["Vec"]):
            if loc not in VALID_LOCS:
                errors.append(f"extensions[{idx}] invalid location {loc!r}")

    # Anti-Cheat: Parse AST of hardware lowering & runtime to ensure they NEVER import/call PTOCpuSimRunner or ctypes
    import ast
    scan_targets = [
        repo_root / "compiler" / "python" / "tnca_pto" / "pto_to_tnca.py",
        repo_root / "compiler" / "python" / "tnca_pto" / "passes.py",
        repo_root / "python" / "tnca" / "aot.py",
    ]
    for p in scan_targets:
        if p.exists():
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id in ("PTOCpuSimRunner", "CDLL"):
                    errors.append(f"Anti-cheat violation: {p.relative_to(repo_root)} uses {node.id}")
                elif isinstance(node, ast.Attribute) and node.attr in ("PTOCpuSimRunner", "CDLL"):
                    errors.append(f"Anti-cheat violation: {p.relative_to(repo_root)} accesses .{node.attr}")
                elif isinstance(node, ast.ImportFrom) and (node.module or "").endswith("pto_emit_cpp"):
                    errors.append(f"Anti-cheat violation: {p.relative_to(repo_root)} imports pto_emit_cpp")

    # Anti-Cheat: Check passes.py AST constants for benchmark-hardcoded sequence sizes
    passes_py = repo_root / "compiler" / "python" / "tnca_pto" / "passes.py"
    if passes_py.exists():
        ptree = ast.parse(passes_py.read_text(encoding="utf-8"), filename=str(passes_py))
        for node in ast.walk(ptree):
            if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
                if node.value in FORBIDDEN_BENCH_CONSTS:
                    errors.append(f"Tile-ISA hygiene violation: passes.py hardcodes benchmark shape constant {node.value}")

    return len(errors) == 0, errors, exts


# -----------------------------------------------------------------------------
# Gate 1: Base PTO-ISA C++23 Backward Compatibility Conformance
# -----------------------------------------------------------------------------
def check_gate1_base_conformance(repo_root: Path = REPO_ROOT) -> Tuple[bool, str]:
    from tnca_pto.pto_emit_cpp import PTOCpuSimRunner

    runner = PTOCpuSimRunner()
    unit_cpp = repo_root / "tools" / "pto_isa" / "tests" / "test_pto_tnca_unit.cpp"
    with tempfile.TemporaryDirectory(prefix="pto_gate1_") as td:
        bin_path = Path(td) / "test_pto_tnca_unit"
        cmd = [
            "g++", "-std=c++23", "-O2", "-Wall", "-Wextra", "-Werror",
            "-D__CPU_SIM", "-DPTO_CPU_SIM_TARGET_TNCA",
            f"-I{runner.workspace_pto_inc}",
            "-isystem", str(runner.pto_isa_include),
            f"-I{runner.tnca_inc}",
            f"-I{runner.cache_dir}",
            str(unit_cpp), "-o", str(bin_path),
        ]
        c_proc = subprocess.run(cmd, capture_output=True, text=True)
        if c_proc.returncode != 0:
            return False, f"test_pto_tnca_unit compile failed:\n{c_proc.stderr}"
        r_proc = subprocess.run([str(bin_path)], capture_output=True, text=True)
        if r_proc.returncode != 0:
            return False, f"test_pto_tnca_unit execution failed:\n{r_proc.stdout}\n{r_proc.stderr}"
    return True, "4/4 C++23 base PTO-ISA conformance suites PASS"


# -----------------------------------------------------------------------------
# Gate 2 & Gate 3: L0 vs PyTorch + L0 == L1 R42 CA Cross-Layer Miter & Profiler
# -----------------------------------------------------------------------------
def max_ulp_diff_f32(a, b) -> int:
    import torch
    af = a.detach().contiguous().float().view(-1)
    bf = b.detach().contiguous().float().view(-1)
    ai = af.view(torch.int32)
    bi = bf.view(torch.int32)
    # Map two's complement sign-magnitude floats to monotonic int32 order
    ai_m = torch.where(ai < 0, 0x80000000 - ai, ai)
    bi_m = torch.where(bi < 0, 0x80000000 - bi, bi)
    same_bits = (ai == bi)
    diff = torch.where(same_bits, torch.zeros_like(ai), (ai_m - bi_m).abs())
    return int(diff.max().item()) if diff.numel() else 0


def run_miter_suite(suite: str = "core", max_allowed_ulp: int = 0) -> Tuple[bool, List[Dict[str, Any]], str]:
    import torch
    import tlm_backend
    from tnca.aot import compile_aot
    from tnca_pto.pto_emit_cpp import PTOCpuSimRunner
    from tnca_pto.passes import run_pto_passes
    from tnca_pto.ttir_to_pto import lower_ttir_to_pto
    from test_emitter_a import (
        build_ttir, raw_bit_diff,
        swiglu_kernel, rmsnorm_kernel, softmax_kernel, matmul_kernel,
    )
    from test_dual_emitter import run_artifact_on_ca
    import bench_deepseek_pypto as B

    ca_bin = find_ca_binary()
    if not ca_bin:
        return False, [], (
            "R42 SystemC CA binary (`tnca-chip`) not found! Build it first:\n"
            "  cmake -S tools/performance_harness/systemc -B /tmp/tnca-model -G Ninja -DCMAKE_BUILD_TYPE=Release && "
            "cmake --build /tmp/tnca-model -j"
        )
    os.environ["TNCA_TLM_BINARY"] = ca_bin
    os.environ.setdefault(
        "TNCA_TLM_CONFIG",
        str(REPO_ROOT / "tools" / "performance_harness" / "systemc" / "configs" / "r42-u280-ro32-cycle.cfg"),
    )
    tlm_backend.register()

    torch.manual_seed(2026)
    runner = PTOCpuSimRunner()
    rows: List[Dict[str, Any]] = []
    all_ok = True

    # Build workload list: each item is (name, pto_kernel, grid, args_fn, out_idx, ref_fn, ref_tol)
    workloads = []

    if suite in ("core", "all"):
        # 1. Triton -> TTIR -> PTO-IR -> passes -> L0 & L1
        g = torch.randn(64, dtype=torch.float32); u = torch.randn(64, dtype=torch.float32)
        m_sw, pn_sw = build_ttir(swiglu_kernel, {"Gate": "*fp32", "Up": "*fp32", "Out": "*fp32", "N": "i32"}, {"BLOCK": 16}, kernel_name="miter_swiglu")
        workloads.append((
            "ttir_swiglu_f32", lower_ttir_to_pto(m_sw, "miter_swiglu", pn_sw), (4,),
            lambda: [g.clone(), u.clone(), torch.zeros_like(g), 64], 2,
            lambda: (g * torch.sigmoid(g)) * u, 1e-4,
        ))

        xr = torch.randn(4, 16, dtype=torch.float32); wr = torch.randn(16, dtype=torch.float32)
        m_rn, pn_rn = build_ttir(rmsnorm_kernel, {"X": "*fp32", "W": "*fp32", "Out": "*fp32", "stride_x": "i32", "N": "i32", "eps": "fp32"}, {"BLOCK": 16}, kernel_name="miter_rmsnorm")
        workloads.append((
            "ttir_rmsnorm_f32", lower_ttir_to_pto(m_rn, "miter_rmsnorm", pn_rn), (4,),
            lambda: [xr.clone(), wr.clone(), torch.zeros_like(xr), 16, 16, 1e-6], 2,
            lambda: xr * torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + 1e-6) * wr, 1e-4,
        ))

        xs = torch.randn(4, 16, dtype=torch.float32)
        m_sm, pn_sm = build_ttir(softmax_kernel, {"X": "*fp32", "Out": "*fp32", "stride_x": "i32", "N": "i32"}, {"BLOCK": 16}, kernel_name="miter_softmax")
        workloads.append((
            "ttir_softmax_f32", lower_ttir_to_pto(m_sm, "miter_softmax", pn_sm), (4,),
            lambda: [xs.clone(), torch.zeros_like(xs), 16, 16], 1,
            lambda: torch.softmax(xs, dim=-1), 1e-4,
        ))

        ae8 = (torch.randn(16, 32) * 0.5).to(torch.float8_e4m3fn); be8 = (torch.randn(32, 16) * 0.5).to(torch.float8_e4m3fn)
        m_mm, pn_mm = build_ttir(
            matmul_kernel,
            {"A": "*fp8e4nv", "B": "*fp8e4nv", "C": "*fp32", "M": "i32", "N": "i32", "K": "i32",
             "sa_m": "i32", "sa_k": "i32", "sb_k": "i32", "sb_n": "i32", "sc_m": "i32", "sc_n": "i32"},
            {"BM": 16, "BN": 16, "BK": 32}, kernel_name="miter_matmul_e4m3",
        )
        workloads.append((
            "ttir_matmul_e4m3", lower_ttir_to_pto(m_mm, "miter_matmul_e4m3", pn_mm), (1, 1),
            lambda: [ae8.clone(), be8.clone(), torch.zeros(16, 16, dtype=torch.float32), 16, 16, 32, 32, 1, 16, 1, 16, 1], 2,
            lambda: ae8.float() @ be8.float(), 1e-3,
        ))

    if suite in ("deepseek", "all"):
        # P4 DeepSeek MLA Multi-Acc + PyPTO PagedAttention Multi-Acc + Predicated MoE FP8
        B_pa, num_pages, pool_pages = 3, 4, 16
        sm_pa = 1.0 / math.sqrt(64.0)
        q_pa = (torch.randn(B_pa * 16, 64) * 0.4).to(torch.bfloat16)
        k_pool = (torch.randn(pool_pages * 16, 64) * 0.4).to(torch.bfloat16)
        v_pool = (torch.randn(pool_pages * 16, 64) * 0.4).to(torch.bfloat16)
        bt = torch.randperm(pool_pages, dtype=torch.int32)[: B_pa * num_pages].view(B_pa, num_pages).contiguous()

        def ref_paged():
            outs = []
            for b in range(B_pa):
                pg = bt[b].long()
                ks = k_pool.view(pool_pages, 16, 64)[pg].reshape(num_pages * 16, 64).float()
                vs = v_pool.view(pool_pages, 16, 64)[pg].reshape(num_pages * 16, 64).float()
                qb = q_pa[b * 16 : (b + 1) * 16].float()
                ps = torch.softmax((qb @ ks.T) * sm_pa, dim=-1).to(torch.bfloat16).float()
                outs.append(ps @ vs)
            return torch.cat(outs, dim=0)

        workloads.append((
            "p4_paged_attn_multiacc", B.build_paged_attn_fused_multiacc(64), (B_pa,),
            lambda: [q_pa.clone(), k_pool.clone(), v_pool.clone(), bt.clone(),
                     torch.zeros(B_pa * 16, 64, dtype=torch.float32), num_pages, num_pages, B_pa * 16, pool_pages * 16, sm_pa], 4,
            ref_paged, 5e-3,
        ))

        E_exp, H_dim, I_dim = 8, 64, 16
        x_exp = (torch.randn(E_exp, 16, H_dim) * 0.4).to(torch.float8_e4m3fn)
        recv_cnt = torch.tensor([0, 7, 0, 0, 9, 0, 0, 0], dtype=torch.int32)
        wg = (torch.randn(E_exp * H_dim, I_dim) * 0.35).to(torch.float8_e4m3fn)
        wu = (torch.randn(E_exp * H_dim, I_dim) * 0.35).to(torch.float8_e4m3fn)
        wd = (torch.randn(E_exp * I_dim, H_dim) * 0.35).to(torch.float8_e4m3fn)

        def ref_moe():
            ry = torch.zeros(E_exp, 16, H_dim, dtype=torch.float32)
            for e in range(E_exp):
                c = int(recv_cnt[e].item())
                if c == 0:
                    continue
                ge = x_exp[e].float() @ wg[e * H_dim : (e + 1) * H_dim].float()
                ue = x_exp[e].float() @ wu[e * H_dim : (e + 1) * H_dim].float()
                he = (ge * torch.sigmoid(ge)) * ue
                deq = he.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 448.0
                hq = (he / deq).to(torch.float8_e4m3fn).float()
                ye = (hq @ wd[e * I_dim : (e + 1) * I_dim].float()) * deq
                ye[c:] = 0.0
                ry[e] = ye
            return ry.view(E_exp * 16, H_dim)

        workloads.append((
            "p4_moe_predicated_fp8", B.build_moe_expert_swiglu_dynfp8_ffn(True), (E_exp,),
            lambda: [x_exp.view(E_exp * 16, H_dim).clone(), wg.clone(), wu.clone(), wd.clone(),
                     recv_cnt.clone(), torch.zeros(E_exp * 16, H_dim, dtype=torch.float32)], 5,
            ref_moe, 2e-2,
        ))

    with tempfile.TemporaryDirectory(prefix="pto_miter_") as td:
        for wname, raw_pto_k, grid, args_fn, out_idx, ref_fn, ref_tol in workloads:
            post_k, pass_rep = run_pto_passes(raw_pto_k)
            args_a = args_fn()
            info_a = runner.launch(post_k, grid, args_a, run_passes=False)
            out_a = args_a[out_idx]

            ref_t = ref_fn()
            ref_err = float((out_a.float() - ref_t.float()).abs().max().item())
            gate2_ok = ref_err <= ref_tol

            art_path = os.path.join(td, f"{wname}.tnca")
            cr = compile_aot(
                post_k, kernel_name=post_k.name, source_kind="pto-ir",
                profile="core-r42", options={"opt_level": 2}, output=art_path,
            )
            pnames = [p.name for p in post_k.params]
            out_b, ca_s, cyc, _ = run_artifact_on_ca(art_path, pnames, grid, args_fn(), out_idx)
            bit_diffs, total_elems, l0_l1_abs = raw_bit_diff(out_a, out_b)
            ulp = max_ulp_diff_f32(out_a, out_b) if out_a.dtype == ref_t.dtype == out_b.dtype and out_a.dtype.is_floating_point else bit_diffs
            gate3_ok = (bit_diffs == 0) if max_allowed_ulp == 0 else (ulp <= max_allowed_ulp)

            res_info = cr.report.get("resources", {})
            ok = gate2_ok and gate3_ok
            all_ok = all_ok and ok
            rows.append({
                "workload": wname,
                "status": "PASS" if ok else "FAIL",
                "passes_applied": pass_rep["applied_passes"],
                "l0_vs_ref_max_err": ref_err,
                "l0_vs_l1_bit_diffs": f"{bit_diffs}/{total_elems}",
                "l0_vs_l1_max_ulp": ulp,
                "r42_cycles": cyc,
                "vregs": f"{res_info.get('vector_regs_used', '?')}/64",
                "sregs": f"{res_info.get('scalar_regs_used', '?')}/60",
                "accs": res_info.get("accumulators_used", 0),
                "code_bytes": cr.report.get("code_bytes", 0),
                "l0_ms": round(info_a["run_s"] * 1000.0, 3),
                "ca_ms": round(ca_s * 1000.0, 2),
            })

    return all_ok, rows, "OK" if all_ok else "One or more Gate 2/3 miter checks failed"


def main() -> int:
    ap = argparse.ArgumentParser(description="4-Gate Tile-Level PTO-ISA Co-Evolution Miter Verifier")
    ap.add_argument("--suite", choices=("hygiene", "core", "deepseek", "all"), default="all")
    ap.add_argument("--json", type=str, default=None, help="Optional JSON report output path")
    args = ap.parse_args()

    report: Dict[str, Any] = {}

    # Gate 0
    g0_ok, g0_errs, exts = check_gate0_hygiene(REPO_ROOT)
    max_ulp = max([int(e.get("max_ulp", 0)) for e in exts], default=0)
    report["gate0_hygiene"] = {"pass": g0_ok, "extensions_registered": len(exts), "errors": g0_errs, "extensions": exts}
    print(f"[Gate 0: Hygiene & Anti-Cheat] {'PASS' if g0_ok else 'FAIL'} ({len(exts)} registered Tile-ISA extension(s))")
    for err in g0_errs:
        print(f"  - ERROR: {err}")
    if not g0_ok:
        if args.json:
            Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 1
    if args.suite == "hygiene":
        if args.json:
            Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0

    # Gate 1
    g1_ok, g1_msg = check_gate1_base_conformance(REPO_ROOT)
    report["gate1_base_conformance"] = {"pass": g1_ok, "message": g1_msg}
    print(f"[Gate 1: Base PTO Conformance] {'PASS' if g1_ok else 'FAIL'} — {g1_msg}")
    if not g1_ok:
        if args.json:
            Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 1

    # Gate 2 & 3
    m_ok, rows, m_msg = run_miter_suite(args.suite, max_allowed_ulp=max_ulp)
    report["gate2_3_miter"] = {"pass": m_ok, "max_allowed_ulp": max_ulp, "message": m_msg, "workloads": rows}
    print(f"[Gate 2 & 3: L0==Ref & L0==L1 R42 CA Miter (max_ulp={max_ulp})] {'PASS' if m_ok else 'FAIL'}")
    if rows:
        hdr = f"  {'Workload':<24} | {'Status':<6} | {'Passes':<18} | {'Ref Err':>9} | {'L0 vs L1':<11} | {'R42 cyc':>8} | {'VRF':<6} | {'Code':>6}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for r in rows:
            pstr = ",".join(r["passes_applied"])[:18] or "-"
            print(
                f"  {r['workload']:<24} | {r['status']:<6} | {pstr:<18} | {r['l0_vs_ref_max_err']:>9.2e} | "
                f"{r['l0_vs_l1_bit_diffs']:<11} | {r['r42_cycles']:>8} | {r['vregs']:<6} | {r['code_bytes']:>5}B"
            )
    else:
        print(f"  - {m_msg}")

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if m_ok else 1


if __name__ == "__main__":
    sys.exit(main())
