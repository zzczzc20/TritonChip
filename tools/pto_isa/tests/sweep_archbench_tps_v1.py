#!/usr/bin/env python3
"""Full 48-Point ArchBench-TPS v1 TTIR -> PTO-IR -> PTO-ISA C++23 (__CPU_SIM) Coverage Sweep.

Strictly isolated in /tmp/pto_tps_v1_sweep_cache + /work/pto_cc/ (ZERO FPGA access,
ZERO modification to main track trees or caches).

Hooks tnca.aot._lower_ttir so EVERY real Triton/Inductor TTIR kernel generated across
all 48 ArchBench-TPS v1 points (Qwen3-VL-2B, Qwen3.5-4B + Gated-DeltaNet, Llama-3.2-1B,
C-group format/generic guardrails, D-group full FP8 decode layer) is lowered through:
  TTIR (legalized) -> ttir_to_pto -> PTO-IR -> pto_emit_cpp -> g++ -std=c++23 -D__CPU_SIM -DPTO_CPU_SIM_TARGET_TNCA
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

CACHE_ROOT = Path("/tmp/pto_tps_v1_sweep_cache")
if CACHE_ROOT.exists():
    shutil.rmtree(CACHE_ROOT)
CACHE_ROOT.mkdir(parents=True)

TREE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "python"))
sys.path.insert(0, str(TREE / "compiler" / "python"))
sys.path.insert(0, str(TREE / "tools" / "asm"))

os.environ["TNCA_PROFILE"] = "core-vrf-sync-v5-x8-g2c4-dp"
os.environ["TNCA_OPT_LEVEL"] = "2"
os.environ["TNCA_TRITON"] = "1"
os.environ["TNCA_LAUNCH"] = "skip"
os.environ["TNCA_TORCH_DEVICE"] = "cpu"
os.environ["TNCA_BACKEND"] = "fpga-multicore-sim"
os.environ["TNCA_BACKEND_ARGS"] = json.dumps({"core_count": 3, "hbm_bytes": 8 << 30})
os.environ["MAX_JOBS"] = "1"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TRITON_CACHE_DIR"] = str(CACHE_ROOT / "triton")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(CACHE_ROOT / "inductor")
os.environ["TORCH_EXTENSIONS_DIR"] = str(CACHE_ROOT / "torch_ext")
os.environ["TNCA_COMPILE_CACHE_DIR"] = str(CACHE_ROOT / "tnca_inductor")

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton  # noqa: F401
import tnca.aot as _tnca_aot
import tnca.inductor
import tnca.torch_device as _tnca_td
from tnca.triton_backend.driver import launch_log
from tnca_cc.upstream import PureValueOptimizer
from torch._inductor.utils import run_and_get_code

from tnca_pto.ttir_to_pto import lower_ttir_to_pto
from tnca_pto.pto_emit_cpp import PTOCpuSimRunner

tnca.inductor.configure()
_tnca_td.MEMORY.session = lambda idx=0: SimpleNamespace(_heap=SimpleNamespace(base=0, limit=8 << 30))

# Global PTO-ISA capture & verification state
PTO_RUNNER = PTOCpuSimRunner(cache_dir=str(CACHE_ROOT / "pto_so"))
SEEN_TTIR_HASHES = {}   # ttir_sha -> dict(status, kernel_name, stage, error, op_hist, compile_s)
CURRENT_POINT_KERNELS = []
GLOBAL_OP_HIST = Counter()

_ORIG_LOWER_TTIR = _tnca_aot._lower_ttir


def _hooked_lower_ttir(module, ctx, kernel_name, params, target, prov, options, stages, opt_level):
    # Legalize module first (identical to _lower_ttir) so tt.call is inlined before PTO lowering
    try:
        PureValueOptimizer.legalize_module(module, ctx, name=kernel_name)
    except Exception:
        pass
    ttir_txt = str(module)
    h = hashlib.sha256(ttir_txt.encode("utf-8")).hexdigest()[:16]
    param_names = [n for n, _t in params]

    if h not in SEEN_TTIR_HASHES:
        rec = {"hash": h, "kernel_name": kernel_name, "n_params": len(param_names)}
        try:
            pto_k = lower_ttir_to_pto(module, f"{kernel_name}_{h[:6]}", param_names)
            hist = pto_k.op_histogram()
            rec["op_hist"] = hist
            for k, v in hist.items():
                GLOBAL_OP_HIST[k] += v
            try:
                _, _, cs = PTO_RUNNER.compile(pto_k)
                rec["status"] = "PASS"
                rec["compile_s"] = round(cs, 3)
            except Exception as ce:
                rec["status"] = "CPP_FAIL"
                rec["error"] = str(ce).splitlines()[0][:240]
        except Exception as le:
            rec["status"] = "LOWER_FAIL"
            rec["error"] = f"{type(le).__name__}: {str(le)[:240]}"
        SEEN_TTIR_HASHES[h] = rec
    CURRENT_POINT_KERNELS.append(SEEN_TTIR_HASHES[h])
    return _ORIG_LOWER_TTIR(module, ctx, kernel_name, params, target, prov, options, stages, opt_level)


_tnca_aot._lower_ttir = _hooked_lower_ttir

import archbench.ops as ab_ops
import archbench.xl as ab_xl
from archbench.registry import get as ab_get

ab_xl._bind_kernels()


class TypedDense(nn.Module):
    def __init__(self, n, k, dtype, g):
        super().__init__()
        dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
        w = ab_xl._randn(g, (n, k), k ** -0.5, dt)
        self.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return F.linear(x, self.weight)


class TypedGQA(nn.Module):
    def __init__(self, nq, nkv, causal=False):
        super().__init__()
        self.rep = nq // nkv
        self.causal = causal

    def forward(self, q, k, v):
        if self.rep > 1:
            b, h, s, d = k.shape
            k = k[:, :, None, :, :].expand(b, h, self.rep, s, d).reshape(b, h * self.rep, s, d)
            v = v[:, :, None, :, :].expand(b, h, self.rep, s, d).reshape(b, h * self.rep, s, d)
        return F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)


class FP8LinearTyped(nn.Module):
    def __init__(self, n, k, act_dtype, g):
        super().__init__()
        w, s = ab_xl._fp8_weight(g, n, k)
        self.register_buffer("weight", w)
        self.register_buffer("scale", s)

    def forward(self, x):
        return ab_xl.linear_fp8(x, self.weight, self.scale)


class RMSNormMod(nn.Module):
    def __init__(self, d, dt, g):
        super().__init__()
        self.weight = nn.Parameter(1 + ab_xl._randn(g, (d,), 0.1, dt), requires_grad=False)
        self.eps = 1e-6

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


class GatedDeltaStep(nn.Module):
    def forward(self, q, k, v, g_gate, beta, state):
        qf = q.repeat_interleave(2, dim=1).float()
        kf = k.repeat_interleave(2, dim=1).float()
        vf = v.float()
        st = state.float() * torch.exp(g_gate.float()).unsqueeze(-1).unsqueeze(-1)
        kv_mem = (st * kf.unsqueeze(-1)).sum(dim=-2)
        delta = (vf - kv_mem) * beta.float().unsqueeze(-1)
        st_new = st + kf.unsqueeze(-1) * delta.unsqueeze(-2)
        out = (st_new * qf.unsqueeze(-1)).sum(dim=-2)
        return out.to(v.dtype), st_new.to(state.dtype)


class E5M2CastMatmul(nn.Module):
    def __init__(self, n, k, g):
        super().__init__()
        w = ab_xl._randn(g, (n, k), k ** -0.5, torch.float16).to(torch.float8_e5m2)
        self.register_buffer("weight", w)

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype))


def make_fp8_lin(n, k, m, dtype_str="bf16"):
    dt = torch.bfloat16 if dtype_str == "bf16" else torch.float16
    def fn(seed):
        g = ab_ops.gen(seed)
        return FP8LinearTyped(n, k, dt, g), (ab_xl._randn(g, (m, k), 1.0, dt),)
    return fn


def make_dense(n, k, m, dtype_str):
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype_str]
    def fn(seed):
        g = ab_ops.gen(seed)
        return TypedDense(n, k, dtype_str, g), (ab_xl._randn(g, (m, k), 1.0, dt),)
    return fn


def make_gqa(nq, nkv, hd, qlen, kvlen, dtype_str, causal=False):
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16}[dtype_str]
    def fn(seed):
        g = ab_ops.gen(seed)
        return TypedGQA(nq, nkv, causal=causal), (
            ab_xl._randn(g, (1, nq, qlen, hd), 0.5, dt),
            ab_xl._randn(g, (1, nkv, kvlen, hd), 0.5, dt),
            ab_xl._randn(g, (1, nkv, kvlen, hd), 0.5, dt),
        )
    return fn


def make_gdn_step():
    dt = torch.bfloat16
    def fn(seed):
        g = ab_ops.gen(seed)
        return GatedDeltaStep(), (
            ab_xl._randn(g, (1, 16, 128), 0.2, dt),
            ab_xl._randn(g, (1, 16, 128), 0.2, dt),
            ab_xl._randn(g, (1, 32, 128), 0.2, dt),
            -torch.abs(ab_xl._randn(g, (1, 32), 0.5, dt)),
            torch.sigmoid(ab_xl._randn(g, (1, 32), 0.5, dt)),
            ab_xl._randn(g, (1, 32, 128, 128), 0.1, dt),
        )
    return fn


def make_e5m2_guard():
    def fn(seed):
        g = ab_ops.gen(seed)
        return E5M2CastMatmul(256, 256, g), (ab_xl._randn(g, (16, 256), 1.0, torch.float16),)
    return fn


def make_rmsnorm(r, d, dtype_str):
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16}[dtype_str]
    def fn(seed):
        g = ab_ops.gen(seed)
        return RMSNormMod(d, dt, g), (ab_xl._randn(g, (r, d), 1.0, dt),)
    return fn


CANDIDATES = [
    ("P1.dec", "vl_fp8_6144x2048_m1", make_fp8_lin(6144, 2048, 1, "bf16")),
    ("P1.dec", "vl_fp8_2048x6144_m1", make_fp8_lin(2048, 6144, 1, "bf16")),
    ("P1.dec", "vl_fp8_2048x2048_m1", make_fp8_lin(2048, 2048, 1, "bf16")),
    ("P1.dec", "vl_fp8_1024x2048_m1", make_fp8_lin(1024, 2048, 1, "bf16")),
    ("P1.dec", "vl_bf16_lmhead_151936x2048_m1", make_dense(151936, 2048, 1, "bf16")),
    ("P1.dec", "vl_bf16_gqa_16q8kv_hd128_l768", make_gqa(16, 8, 128, 1, 768, "bf16", False)),
    ("P1.pre", "vl_fp8_6144x2048_m8", make_fp8_lin(6144, 2048, 8, "bf16")),
    ("P1.pre", "vl_fp8_2048x6144_m8", make_fp8_lin(2048, 6144, 8, "bf16")),
    ("P1.pre", "vl_fp8_2048x2048_m8", make_fp8_lin(2048, 2048, 8, "bf16")),
    ("P1.pre", "vl_fp8_1024x2048_m8", make_fp8_lin(1024, 2048, 8, "bf16")),
    ("P1.pre", "vl_bf16_gqa_16q8kv_hd128_q8kv512", make_gqa(16, 8, 128, 8, 512, "bf16", False)),
    ("P2.dec", "q35_fp8_9216x2560_m1", make_fp8_lin(9216, 2560, 1, "bf16")),
    ("P2.dec", "q35_fp8_2560x9216_m1", make_fp8_lin(2560, 9216, 1, "bf16")),
    ("P2.dec", "q35_fp8_8192x2560_m1", make_fp8_lin(8192, 2560, 1, "bf16")),
    ("P2.dec", "q35_fp8_2560x4096_m1", make_fp8_lin(2560, 4096, 1, "bf16")),
    ("P2.dec", "q35_fp8_4096x2560_m1", make_fp8_lin(4096, 2560, 1, "bf16")),
    ("P2.dec", "q35_fp8_1024x2560_m1", make_fp8_lin(1024, 2560, 1, "bf16")),
    ("P2.dec", "q35_bf16_lmhead_248320x2560_m1", make_dense(248320, 2560, 1, "bf16")),
    ("P2.dec", "q35_bf16_gqa_16q4kv_hd256_l768", make_gqa(16, 4, 256, 1, 768, "bf16", False)),
    ("P2.dec", "q35_bf16_gdn_step_32v128", make_gdn_step()),
    ("P2.pre", "q35_fp8_9216x2560_m8", make_fp8_lin(9216, 2560, 8, "bf16")),
    ("P2.pre", "q35_fp8_2560x9216_m8", make_fp8_lin(2560, 9216, 8, "bf16")),
    ("P2.pre", "q35_fp8_8192x2560_m8", make_fp8_lin(8192, 2560, 8, "bf16")),
    ("P2.pre", "q35_fp8_2560x4096_m8", make_fp8_lin(2560, 4096, 8, "bf16")),
    ("P2.pre", "q35_fp8_4096x2560_m8", make_fp8_lin(4096, 2560, 8, "bf16")),
    ("P2.pre", "q35_fp8_1024x2560_m8", make_fp8_lin(1024, 2560, 8, "bf16")),
    ("P2.pre", "q35_bf16_gqa_16q4kv_hd256_q8kv512", make_gqa(16, 4, 256, 8, 512, "bf16", False)),
    ("P3.dec", "llama1b_fp16_8192x2048_m1", make_dense(8192, 2048, 1, "fp16")),
    ("P3.dec", "llama1b_fp16_2048x8192_m1", make_dense(2048, 8192, 1, "fp16")),
    ("P3.dec", "llama1b_fp16_2048x2048_m1", make_dense(2048, 2048, 1, "fp16")),
    ("P3.dec", "llama1b_fp16_512x2048_m1", make_dense(512, 2048, 1, "fp16")),
    ("P3.dec", "llama1b_fp16_lmhead_128256x2048_m1", make_dense(128256, 2048, 1, "fp16")),
    ("P3.dec", "llama1b_fp16_gqa_32q8kv_hd64_l768", make_gqa(32, 8, 64, 1, 768, "fp16", False)),
    ("P3.pre", "llama1b_fp16_8192x2048_m8", make_dense(8192, 2048, 8, "fp16")),
    ("P3.pre", "llama1b_fp16_2048x8192_m8", make_dense(2048, 8192, 8, "fp16")),
    ("P3.pre", "llama1b_fp16_2048x2048_m8", make_dense(2048, 2048, 8, "fp16")),
    ("P3.pre", "llama1b_fp16_512x2048_m8", make_dense(512, 2048, 8, "fp16")),
    ("P3.pre", "llama1b_fp16_gqa_32q8kv_hd64_q8kv512", make_gqa(32, 8, 64, 8, 512, "fp16", False)),
    ("C.fmt", "guard_fp32_matmul_256x256x256", make_dense(256, 256, 256, "fp32")),
    ("C.fmt", "guard_e5m2_matmul_256x256_m16", make_e5m2_guard()),
    ("C.gen", "guard_bf16_rmsnorm_r8_d2048", make_rmsnorm(8, 2048, "bf16")),
]

BUILTIN_IDS = [
    ("C.fmt", "op.matmul/medium/fp32-m128-k192-n128"),
    ("C.fmt", "op.conv2d/small/fp32-n1-cin16-h16-w16-cout16"),
    ("C.gen", "op.transpose/medium/fp32-r256-c256"),
    ("C.gen", "op.rope/xl/fp16-b1-h16-s2048-d128"),
    ("C.gen", "op.swiglu/xl/fp16-r2048-i6144"),
    ("C.gen", "op.argmax/xl/fp16-r16-v151936"),
    ("C.gen", "op.embedding/large/fp16-v128256-d2048-t512"),
    ("D.chk", "model.fp8_layer_decode/xl/fp8-b1-p2048-layers1"),
]


def run_point(grp, name, make_fn):
    CURRENT_POINT_KERNELS.clear()
    torch._dynamo.reset()
    t0 = time.monotonic()
    mod, inputs = make_fn(0)
    mod = mod.eval()
    compiled = torch.compile(mod, fullgraph=False)
    err = None
    try:
        with torch.no_grad(), launch_log():
            run_and_get_code(compiled, *inputs)
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)[:180]}"
    dt = round(time.monotonic() - t0, 2)
    ks = list(CURRENT_POINT_KERNELS)
    n_k = len(ks)
    n_pass = sum(1 for k in ks if k["status"] == "PASS")
    fails = [(k["kernel_name"], k["status"], k.get("error", "")) for k in ks if k["status"] != "PASS"]
    ok_pto = (err is None) and (n_pass == n_k)
    print(f"[{grp:6}] {name:40} | kernels={n_pass}/{n_k} ({dt:5.2f}s) | {'PASS' if ok_pto else 'FAIL'}", flush=True)
    for fn, st, em in fails[:3]:
        print(f"    -> {fn} [{st}]: {em}", flush=True)
    del mod, inputs
    gc.collect()
    return dict(group=grp, name=name, compile_ok=(err is None), compile_err=err,
                pto_ok=ok_pto, n_kernels=n_k, n_pto_pass=n_pass, pto_fails=fails, elapsed_s=dt)


def main():
    t_all = time.monotonic()
    rows = []
    for grp, name, make_fn in CANDIDATES:
        rows.append(run_point(grp, name, make_fn))
    for grp, pid in BUILTIN_IDS:
        try:
            pt = ab_get(pid)
        except Exception as e:
            print(f"[{grp:6}] {pid:40} | NOT_IN_REGISTRY ({e})", flush=True)
            continue
        rows.append(run_point(grp, pid, pt.make))

    uniq = list(SEEN_TTIR_HASHES.values())
    uniq_pass = sum(1 for u in uniq if u["status"] == "PASS")
    uniq_lfail = [u for u in uniq if u["status"] == "LOWER_FAIL"]
    uniq_cfail = [u for u in uniq if u["status"] == "CPP_FAIL"]
    pts_pass = sum(1 for r in rows if r["pto_ok"])

    summary = dict(
        total_points=len(rows),
        points_pto_pass=pts_pass,
        unique_ttir_kernels=len(uniq),
        unique_kernels_pto_pass=uniq_pass,
        unique_kernels_lower_fail=len(uniq_lfail),
        unique_kernels_cpp_fail=len(uniq_cfail),
        elapsed_s=round(time.monotonic() - t_all, 1),
        global_op_hist=dict(GLOBAL_OP_HIST.most_common()),
        lower_failures=uniq_lfail,
        cpp_failures=uniq_cfail,
        points=rows,
    )
    out = Path(os.environ.get("PTO_SWEEP_OUT", "/tmp/archbench_tps_v1_pto_sweep.json"))
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== ARCHBENCH-TPS V1 PTO-ISA COVERAGE SUMMARY ===", flush=True)
    print(f"Points passing PTO-IR -> C++23 (__CPU_SIM): {pts_pass} / {len(rows)}", flush=True)
    print(f"Unique Inductor/Triton TTIR kernels passing: {uniq_pass} / {len(uniq)} "
          f"(lower_fail={len(uniq_lfail)}, cpp_fail={len(uniq_cfail)})", flush=True)
    print(f"Total elapsed: {summary['elapsed_s']}s", flush=True)
    print("Top 15 PTO-IR ops:", GLOBAL_OP_HIST.most_common(15), flush=True)


if __name__ == "__main__":
    main()
