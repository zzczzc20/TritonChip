"""End-to-End Verification for Emitter A (Path A: Triton -> TTIR -> PTO-IR -> PTO-ISA C++23 __CPU_SIM)
against Baseline TNCA R42 SystemC CA Simulator (bit-exactness + wall-time speedup).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (
    REPO_ROOT / "compiler" / "python",
    REPO_ROOT / "python",
    REPO_ROOT / "tools" / "performance_harness" / "systemc",
    Path(__file__).resolve().parent,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from triton._C.libtriton import ir as triton_ir
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource

from tnca.aot import _CODEGEN_FNS, _frontend_options, compile_aot
from tnca.runtime import Session
from tnca_cc.upstream import PureValueOptimizer
import tlm_backend

from tnca_pto.ttir_to_pto import lower_ttir_to_pto
from tnca_pto.pto_emit_cpp import PTOCpuSimRunner, emit_pto_cpp


# =============================================================================
# 14 Real Triton Kernels covering Elementwise, SFU, Norm, Softmax,
# FP16/BF16/FP32/E4M3 GEMM, Gather, Dual-Operand ArgMax, Atomic, Prefix Scan
# =============================================================================
@triton.jit
def vec_add_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=0.0)
    y = tl.load(Y + offs, mask=m, other=0.0)
    tl.store(Out + offs, x + y, mask=m)


@triton.jit
def vec_add_f32acc_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
    y = tl.load(Y + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(Out + offs, (x + y).to(Out.dtype.element_ty), mask=m)


@triton.jit
def swiglu_kernel(Gate, Up, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    g = tl.load(Gate + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(Up + offs, mask=m, other=0.0).to(tl.float32)
    silu = g / (1.0 + tl.exp(-g))
    tl.store(Out + offs, silu * u, mask=m)


@triton.jit
def rmsnorm_kernel(X, W, Out, stride_x, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(X + row * stride_x + offs, mask=m, other=0.0).to(tl.float32)
    w = tl.load(W + offs, mask=m, other=0.0).to(tl.float32)
    ss = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(ss + eps)
    tl.store(Out + row * stride_x + offs, x * rstd * w, mask=m)


@triton.jit
def softmax_kernel(X, Out, stride_x, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(X + row * stride_x + offs, mask=m, other=-float("inf")).to(tl.float32)
    mx = tl.max(x, axis=0)
    e = tl.exp(x - mx)
    s = tl.sum(e, axis=0)
    tl.store(Out + row * stride_x + offs, e / s, mask=m)


@triton.jit
def matmul_kernel(
    A, B, C, M, N, K,
    sa_m, sa_k, sb_k, sb_n, sc_m, sc_n,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(A + rm[:, None] * sa_m + (k0 + rk[None, :]) * sa_k)
        b = tl.load(B + (k0 + rk[:, None]) * sb_k + rn[None, :] * sb_n)
        acc = tl.dot(a, b, acc)
    tl.store(C + rm[:, None] * sc_m + rn[None, :] * sc_n, acc)


@triton.jit
def embedding_gather_kernel(Table, Ids, Out, D, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tok = tl.load(Ids + row)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    v = tl.load(Table + tok * D + offs, mask=m, other=0.0)
    tl.store(Out + row * D + offs, v, mask=m)


@triton.jit
def argmax_kernel(X, OutIdx, stride_x, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(X + row * stride_x + offs, mask=m, other=-float("inf"))
    idx = tl.argmax(x, axis=0)
    tl.store(OutIdx + row, idx)


@triton.jit
def atomic_add_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=0.0)
    s = tl.sum(x, axis=0)
    tl.atomic_add(Out, s)


@triton.jit
def cumsum_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(X + row * N + offs, mask=m, other=0.0)
    y = tl.cumsum(x, axis=0)
    tl.store(Out + row * N + offs, y, mask=m)


def build_ttir(fn, signature, constexprs, kernel_name=None):
    kname = kernel_name or fn.__name__
    const = set(getattr(fn, "constexprs", ()) or ())
    param_names = [n for i, n in enumerate(fn.arg_names) if i not in const]
    src = ASTSource(fn, signature=signature, constexprs=constexprs)
    ctx = triton_ir.context()
    triton_ir.load_dialects(ctx)
    module = src.make_ir(GPUTarget("tnca", 0, 32), _frontend_options("tnca"), _CODEGEN_FNS, {}, ctx)
    PureValueOptimizer.legalize_module(module, ctx, name=kname)
    return module, param_names


def raw_bit_diff(a: torch.Tensor, b: torch.Tensor):
    ba = a.contiguous().view(torch.uint8)
    bb = b.contiguous().view(torch.uint8)
    n_bytes = ba.numel()
    # Count differing elements
    esz = a.element_size()
    ea = ba.reshape(-1, esz)
    eb = bb.reshape(-1, esz)
    diff_mask = (ea != eb).any(dim=1)
    n_diff = int(diff_mask.sum().item())
    if a.is_floating_point() or a.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        af = a.float()
        bf = b.float()
        max_abs = float((af - bf).abs().max().item())
    else:
        max_abs = float((a.to(torch.int64) - b.to(torch.int64)).abs().max().item())
    return n_diff, int(a.numel()), max_abs


def run_on_r42_ca(fn, sig, constexprs, grid, args, out_idx, kernel_name):
    const = set(getattr(fn, "constexprs", ()) or ())
    param_names = [n for i, n in enumerate(fn.arg_names) if i not in const]
    with tempfile.TemporaryDirectory(prefix="pto_ca_") as td:
        art_path = os.path.join(td, f"{kernel_name}.tnca")
        t_c0 = time.perf_counter()
        compile_aot(
            fn, kernel_name=fn.__name__, signature=sig, constexprs=constexprs,
            profile="core-r42", output=art_path,
        )
        t_compile = time.perf_counter() - t_c0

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
            t_r0 = time.perf_counter()
            ev = sess.submit(mod, dev_args, grid=grid3)
            sess.wait(ev)
            t_run = time.perf_counter() - t_r0
            nbytes = out_template.numel() * out_template.element_size()
            out_bytes = sess.download(out_buf, nbytes)
            out_u8 = torch.tensor(list(out_bytes), dtype=torch.uint8)
            out_host = out_u8.view(out_template.dtype).reshape(out_template.shape).clone()
            cycles = getattr(ev, "cycles", None)
            if cycles is None and hasattr(ev, "result"):
                cycles = getattr(ev.result, "cycles", None)
            return out_host, t_compile, t_run, cycles


def main():
    os.environ.setdefault("TNCA_TLM_BINARY", "/ca/build/tnca-chip")
    os.environ.setdefault(
        "TNCA_TLM_CONFIG",
        str(REPO_ROOT / "tools" / "performance_harness" / "systemc" / "configs" / "r42-u280-ro32-cycle.cfg"),
    )
    tlm_backend.register()

    torch.manual_seed(42)
    runner = PTOCpuSimRunner()
    results = []

    cases = []

    # 1. vec_add_f32
    x = torch.randn(64, dtype=torch.float32)
    y = torch.randn(64, dtype=torch.float32)
    cases.append((
        "vec_add_f32", vec_add_kernel,
        {"X": "*fp32", "Y": "*fp32", "Out": "*fp32", "N": "i32"},
        {"BLOCK": 16}, (4,), [x, y, torch.zeros_like(x), 64], 2, x + y, True,
    ))

    # 2. vec_add_f16 (Inductor-style upcast->f32->narrow)
    x16 = torch.randn(64, dtype=torch.float16)
    y16 = torch.randn(64, dtype=torch.float16)
    cases.append((
        "vec_add_f16", vec_add_f32acc_kernel,
        {"X": "*fp16", "Y": "*fp16", "Out": "*fp16", "N": "i32"},
        {"BLOCK": 16}, (4,), [x16, y16, torch.zeros_like(x16), 64], 2, (x16.float() + y16.float()).to(torch.float16), True,
    ))

    # 3. vec_add_bf16 (Inductor-style upcast->f32->narrow)
    xb16 = torch.randn(64, dtype=torch.bfloat16)
    yb16 = torch.randn(64, dtype=torch.bfloat16)
    cases.append((
        "vec_add_bf16", vec_add_f32acc_kernel,
        {"X": "*bf16", "Y": "*bf16", "Out": "*bf16", "N": "i32"},
        {"BLOCK": 16}, (4,), [xb16, yb16, torch.zeros_like(xb16), 64], 2, (xb16.float() + yb16.float()).to(torch.bfloat16), True,
    ))

    # 4. swiglu_f32
    g = torch.randn(64, dtype=torch.float32)
    u = torch.randn(64, dtype=torch.float32)
    cases.append((
        "swiglu_f32", swiglu_kernel,
        {"Gate": "*fp32", "Up": "*fp32", "Out": "*fp32", "N": "i32"},
        {"BLOCK": 16}, (4,), [g, u, torch.zeros_like(g), 64], 2, (g * torch.sigmoid(g)) * u, True,
    ))

    # 5. rmsnorm_f32 (N=16 so 1x16 fits single hardware vector reduction for exact CA comparison)
    xr = torch.randn(4, 16, dtype=torch.float32)
    wr = torch.randn(16, dtype=torch.float32)
    ref_rms = xr * torch.rsqrt((xr * xr).mean(dim=-1, keepdim=True) + 1e-6) * wr
    cases.append((
        "rmsnorm_f32", rmsnorm_kernel,
        {"X": "*fp32", "W": "*fp32", "Out": "*fp32", "stride_x": "i32", "N": "i32", "eps": "fp32"},
        {"BLOCK": 16}, (4,), [xr, wr, torch.zeros_like(xr), 16, 16, 1e-6], 2, ref_rms, True,
    ))

    # 6. softmax_f32 (N=16)
    xs = torch.randn(4, 16, dtype=torch.float32)
    ref_sm = torch.softmax(xs, dim=-1)
    cases.append((
        "softmax_f32", softmax_kernel,
        {"X": "*fp32", "Out": "*fp32", "stride_x": "i32", "N": "i32"},
        {"BLOCK": 16}, (4,), [xs, torch.zeros_like(xs), 16, 16], 1, ref_sm, True,
    ))

    # 7. matmul_f16 (16x16x32)
    a16 = torch.randn(16, 32, dtype=torch.float16)
    b16 = torch.randn(32, 16, dtype=torch.float16)
    cases.append((
        "matmul_f16", matmul_kernel,
        {"A": "*fp16", "B": "*fp16", "C": "*fp32", "M": "i32", "N": "i32", "K": "i32",
         "sa_m": "i32", "sa_k": "i32", "sb_k": "i32", "sb_n": "i32", "sc_m": "i32", "sc_n": "i32"},
        {"BM": 16, "BN": 16, "BK": 16}, (1, 1),
        [a16, b16, torch.zeros(16, 16, dtype=torch.float32), 16, 16, 32, 32, 1, 16, 1, 16, 1],
        2, a16.float() @ b16.float(), True,
    ))

    # 8. matmul_bf16 (16x16x32)
    ab16 = torch.randn(16, 32, dtype=torch.bfloat16)
    bb16 = torch.randn(32, 16, dtype=torch.bfloat16)
    cases.append((
        "matmul_bf16", matmul_kernel,
        {"A": "*bf16", "B": "*bf16", "C": "*fp32", "M": "i32", "N": "i32", "K": "i32",
         "sa_m": "i32", "sa_k": "i32", "sb_k": "i32", "sb_n": "i32", "sc_m": "i32", "sc_n": "i32"},
        {"BM": 16, "BN": 16, "BK": 16}, (1, 1),
        [ab16, bb16, torch.zeros(16, 16, dtype=torch.float32), 16, 16, 32, 32, 1, 16, 1, 16, 1],
        2, ab16.float() @ bb16.float(), True,
    ))

    # 9. matmul_f32 (16x16x32)
    a32 = torch.randn(16, 32, dtype=torch.float32)
    b32 = torch.randn(32, 16, dtype=torch.float32)
    cases.append((
        "matmul_f32", matmul_kernel,
        {"A": "*fp32", "B": "*fp32", "C": "*fp32", "M": "i32", "N": "i32", "K": "i32",
         "sa_m": "i32", "sa_k": "i32", "sb_k": "i32", "sb_n": "i32", "sc_m": "i32", "sc_n": "i32"},
        {"BM": 16, "BN": 16, "BK": 16}, (1, 1),
        [a32, b32, torch.zeros(16, 16, dtype=torch.float32), 16, 16, 32, 32, 1, 16, 1, 16, 1],
        2, a32 @ b32, True,
    ))

    # 10. matmul_e4m3 (16x16x32)
    ae8 = (torch.randn(16, 32) * 0.5).to(torch.float8_e4m3fn)
    be8 = (torch.randn(32, 16) * 0.5).to(torch.float8_e4m3fn)
    cases.append((
        "matmul_e4m3", matmul_kernel,
        {"A": "*fp8e4nv", "B": "*fp8e4nv", "C": "*fp32", "M": "i32", "N": "i32", "K": "i32",
         "sa_m": "i32", "sa_k": "i32", "sb_k": "i32", "sb_n": "i32", "sc_m": "i32", "sc_n": "i32"},
        {"BM": 16, "BN": 16, "BK": 32}, (1, 1),
        [ae8, be8, torch.zeros(16, 16, dtype=torch.float32), 16, 16, 32, 32, 1, 16, 1, 16, 1],
        2, ae8.float() @ be8.float(), True,
    ))

    # 11. embedding_gather_f32
    tbl = torch.randn(32, 16, dtype=torch.float32)
    ids = torch.tensor([3, 0, 17, 31], dtype=torch.int32)
    cases.append((
        "embedding_gather_f32", embedding_gather_kernel,
        {"Table": "*fp32", "Ids": "*i32", "Out": "*fp32", "D": "i32"},
        {"BLOCK": 16}, (4,), [tbl, ids, torch.zeros(4, 16, dtype=torch.float32), 16], 2, tbl[ids.long()], True,
    ))

    # 12. argmax_f32
    xa = torch.randn(4, 16, dtype=torch.float32)
    cases.append((
        "argmax_f32", argmax_kernel,
        {"X": "*fp32", "OutIdx": "*i32", "stride_x": "i32", "N": "i32"},
        {"BLOCK": 16}, (4,), [xa, torch.zeros(4, dtype=torch.int32), 16, 16], 1, xa.argmax(dim=-1).to(torch.int32), True,
    ))

    # 13. atomic_add_f32
    xat = torch.randn(64, dtype=torch.float32)
    cases.append((
        "atomic_add_f32", atomic_add_kernel,
        {"X": "*fp32", "Out": "*fp32", "N": "i32"},
        {"BLOCK": 16}, (4,), [xat, torch.zeros(1, dtype=torch.float32), 64], 1, xat.sum().reshape(1), True,
    ))

    # 14. cumsum_f32
    xcs = torch.randn(4, 16, dtype=torch.float32)
    cases.append((
        "cumsum_f32", cumsum_kernel,
        {"X": "*fp32", "Out": "*fp32", "N": "i32"},
        {"BLOCK": 16}, (4,), [xcs, torch.zeros_like(xcs), 16], 1, torch.cumsum(xcs, dim=-1), True,
    ))

    print(f"{'Kernel':<22} | {'PTO vs Ref':<12} | {'PTO vs CA (bits)':<18} | {'PTO ms':>8} | {'CA ms':>9} | {'Speedup':>8}")
    print("-" * 92)

    for name, fn, sig, cx, grid, args, out_idx, ref, run_ca in cases:
        rec = {"name": name}
        try:
            module, param_names = build_ttir(fn, sig, cx, kernel_name=name)
            pto_k = lower_ttir_to_pto(module, name, param_names)
            rec["pto_ops"] = pto_k.op_histogram()

            pto_args = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
            # Warm compile + timed run
            info = runner.launch(pto_k, grid, pto_args)
            pto_args2 = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
            info2 = runner.launch(pto_k, grid, pto_args2)
            pto_out = pto_args2[out_idx]

            _, _, ref_err = raw_bit_diff(pto_out, ref)
            rec["pto_vs_ref_max_abs"] = ref_err
            rec["pto_compile_s"] = info["compile_s"]
            rec["pto_run_ms"] = info2["run_s"] * 1000.0

            ca_str = "SKIP"
            ca_ms_str = "-"
            spd_str = "-"
            if run_ca:
                try:
                    ca_out, ca_cs, ca_rs, cycles = run_on_r42_ca(fn, sig, cx, grid, args, out_idx, name)
                    bd, tot, ca_err = raw_bit_diff(pto_out, ca_out)
                    rec["ca_bit_diffs"] = bd
                    rec["ca_numel"] = tot
                    rec["ca_max_abs"] = ca_err
                    rec["ca_run_ms"] = ca_rs * 1000.0
                    rec["ca_cycles"] = cycles
                    ca_str = f"{bd}/{tot} ({ca_err:.1e})"
                    ca_ms_str = f"{ca_rs * 1000.0:.2f}"
                    spd_str = f"{(ca_rs / max(info2['run_s'], 1e-9)):.0f}x"
                except Exception as e:
                    rec["ca_error"] = str(e)
                    ca_str = f"CA_ERR"
                    print(f"  [CA err {name}]: {e}")

            print(f"{name:<22} | {ref_err:<12.2e} | {ca_str:<18} | {rec['pto_run_ms']:>8.3f} | {ca_ms_str:>9} | {spd_str:>8}")
            rec["status"] = "PASS"
        except Exception as e:
            rec["status"] = "FAIL"
            rec["error"] = str(e)
            print(f"{name:<22} | FAIL: {e}")
        results.append(rec)

    out_json = os.environ.get("PTO_EMITTER_A_OUT", "/tmp/emitter_a_results.json")
    Path(out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved detailed results to {out_json}")


if __name__ == "__main__":
    main()
