#!/usr/bin/env python3
"""tnca.gemv_linear as a model calls it, against the Hub FP8 kernel on the same simulated device.

    gemv_model_check.py --out DIR [--shape N,K ...] [--three-core] [--head N,K]

One row of bfloat16 activations through

  hub    kernels-community/finegrained-fp8 `matmul_2d` (the vendored, unchanged copy), compiled by the TNCA Triton
         backend for the dp profile: what FP8Linear runs today;
  gemv   `tnca.gemv_linear.linear` inside a torch.compile(fullgraph=True) graph (a custom operator followed by a
         compiled add), the weight packed by `pack_fp8` and placed on the device as a module buffer.

Both on one session whose machine is TNCA_SESSION_PROFILE=core-r42-gemv while the Triton kernels are compiled
for TNCA_PROFILE (the dp profile). The two results are compared bit for bit, and each with the CPU reference
(`fp8_block_reference`). `--head` adds a bfloat16 projection against torch's own on the CPU (close, not equal:
the device sums in groups of two with one rounding each). RTL simulation, not a board result.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'python'), str(ROOT / 'compiler/python'), str(ROOT / 'tools/asm'),
                str(ROOT / 'tools/performance_harness'), str(ROOT / 'tools/r41'), str(ROOT / 'tools/r40'),
                str(ROOT / 'tools/model')]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--shape', action='append', default=[], metavar='N,K')
    ap.add_argument('--head', action='append', default=[], metavar='N,K')
    ap.add_argument('--profile', default='core-vrf-sync-v5-x8-g2c4-dp')
    ap.add_argument('--machine', default='core-r42-gemv')
    ap.add_argument('--three-core', action='store_true')
    ap.add_argument('--image', default=str(ROOT / 'tools/r42/images/r42_gemv_sim.tcl'))
    ap.add_argument('--memory-bytes', type=int, default=1 << 24)
    ap.add_argument('--skip-hub', action='store_true', help='only the gemv path and the CPU reference')
    ap.add_argument('--debug', action='store_true', help='read the staged codes and scales back and model the product from them')
    a = ap.parse_args()
    shapes = [tuple(int(v) for v in s.split(',')) for s in a.shape] or ([] if a.head else [(256, 256)])
    heads = [tuple(int(v) for v in s.split(',')) for s in a.head]
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(TNCA_TORCH_DEVICE='native', TNCA_INDEX_OPT='1', TNCA_TRITON='1', TNCA_GEMV='1',
               TRITON_CACHE_DIR=str(out / 'triton-cache'), TORCHINDUCTOR_CACHE_DIR=str(out / 'inductor-cache'),
               TNCA_GEMV_CACHE=str(out / 'gemv-cache'), TNCA_PROFILE=a.profile, TNCA_SESSION_PROFILE=a.machine,
               TNCA_GEMV_PROFILE=a.machine, TNCA_DEADLINE='40000000000', TNCA_HOST_TIMEOUT='40000')
    if a.three_core:
        import link_budget_rtl
        args, _identity = link_budget_rtl.backend_args(a.memory_bytes, a.image, a.machine)
        env.update(TNCA_BACKEND='fpga-multicore-sim', TNCA_BACKEND_ARGS=json.dumps(args))
    else:
        from tnca import device as tdevice
        tdevice.prepare(a.machine, verbose=False)
    os.environ.update(env)
    import torch
    import tnca.torch_device as device
    device.register()
    import fp8_block_reference as ref
    import fp8_kernels_cases as fk
    from archbench import fp8_hub
    from tnca import gemv_linear as G
    from tnca.triton_backend import driver
    ref.set_dot_mode(ref.dot_mode_for_profile(a.profile))
    G.operator()                 # defined before any graph is traced, as install_gemv does

    class Layer(torch.nn.Module):
        def __init__(self, n, packed, scales, kind):
            super().__init__()
            self.n, self.kind = n, kind
            self.register_buffer('packed', packed, persistent=False)
            self.register_buffer('scales', scales, persistent=False)

        def forward(self, x, bias):
            return G.linear(x, self.packed, self.scales, self.n, self.kind) + bias

    def rel(got, want):
        g, w = got.float(), want.float()
        return float((g - w).norm() / w.norm().clamp_min(1e-30))

    rows = []
    status = 0
    for n, k in shapes:
        A, W, Ws = fk.inputs(1, n, k, torch.bfloat16)
        x = A.reshape(1, 1, k).contiguous()
        bias = torch.zeros(n, dtype=torch.bfloat16)
        layer = Layer(n, G.pack_fp8(W), G.scale_table(Ws, n), G.KIND_FP8).to('tnca')
        with driver.launch_summary() as summary:
            got = torch.compile(layer, backend='inductor', fullgraph=True)(x.to('tnca'), bias.to('tnca'))
            got_cpu = got.cpu().reshape(n)
        gemv_cycles = {name: v['device_cycles'] for name, v in summary.finish()['by_kernel'].items()}
        row = dict(kind='fp8', n=n, k=k, gemv_cycles=gemv_cycles)
        cpu = ref.block_dynamic(A, W, Ws, [128, 128], torch.bfloat16, ieee=True).reshape(n)
        row['gemv_vs_cpu_rel_l2'] = rel(got_cpu, cpu)
        if a.debug:
            # what the kernel staged, read back: its codes and scales, and the exact product from them
            import numpy as np
            sys.path.insert(0, str(ROOT / 'tools/r42'))
            import gemv_bench as GB
            import gemv_linear_bench as GL
            from tnca.torch_device import MEMORY
            from tnca_cc import gemv as GV
            state = G._state(MEMORY.session())
            block = bytes(MEMORY.session().download(state.block, GV.RT_BYTES + 64))[state.block_offset:]
            xq = np.frombuffer(block[GV.RT_STAGE:][:k], dtype=np.uint8)
            sx = np.frombuffer(block[GV.RT_SCALES:][:k // 128 * 4], dtype=np.float32)
            q_ref, s_ref = ref.act_quant_inline(A.reshape(1, k).float().reshape(k // 128, 128), True)
            q_codes = q_ref.to(torch.float8_e4m3fn).view(torch.uint8).numpy().reshape(k)
            w_codes = W.view(torch.uint8).numpy().reshape(n * k)
            sw = G.scale_table(Ws, n).numpy()
            exact = GL.to_bf16(GB.reference_scaled(xq, w_codes, n, k, sx, sw))
            exact_ref_codes = GL.to_bf16(GB.reference_scaled(q_codes, w_codes, n, k, s_ref.numpy().reshape(-1), sw))
            got_bits = got_cpu.view(torch.int16).numpy().view(np.uint16)
            row['debug'] = dict(codes_differ=int((xq != q_codes).sum()),
                                scales_device=[float(v) for v in sx], scales_ref=[float(v) for v in s_ref.reshape(-1)],
                                device_equals_model_of_staged=bool((got_bits == exact).all()),
                                model_of_reference_codes_equals_cpu=bool(
                                    (exact_ref_codes == cpu.view(torch.int16).numpy().view(np.uint16)).all()),
                                first_code_diffs=[(int(i), int(xq[i]), int(q_codes[i]))
                                                  for i in np.flatnonzero(xq != q_codes)[:6]])
        row['gemv_vs_cpu_bitwise'] = bool(torch.equal(got_cpu.view(torch.int16), cpu.view(torch.int16)))
        if not a.skip_hub:
            with driver.launch_summary() as summary:
                hub = fp8_hub.matmul_2d(fk.dev(A), fk.dev(W), fk.dev(Ws), [128, 128], torch.bfloat16)
                hub_cpu = hub.cpu().reshape(n)
            row['hub_cycles'] = {name: v['device_cycles'] for name, v in summary.finish()['by_kernel'].items()}
            differ = (got_cpu.view(torch.int16) != hub_cpu.view(torch.int16))
            row['gemv_vs_hub_bitwise'] = not bool(differ.any())
            row['gemv_vs_hub_differ'] = int(differ.sum())
            row['gemv_vs_hub_rel_l2'] = rel(got_cpu, hub_cpu)
            row['hub_vs_cpu_rel_l2'] = rel(hub_cpu, cpu)
            if row['gemv_vs_hub_rel_l2'] > 1e-2:
                status = 1
        if row['gemv_vs_cpu_rel_l2'] > 1e-2:
            status = 1
        rows.append(row)
        print(json.dumps(row), flush=True)
    for n, k in heads:
        torch.manual_seed(7)
        W = torch.randn(n, k, dtype=torch.bfloat16)
        x = torch.randn(1, 1, k, dtype=torch.bfloat16)
        bias = torch.zeros(n, dtype=torch.bfloat16)
        layer = Layer(n, G.pack_bf16(W), torch.zeros(2), G.KIND_BF16).to('tnca')
        with driver.launch_summary() as summary:
            got = torch.compile(layer, backend='inductor', fullgraph=True)(x.to('tnca'), bias.to('tnca'))
            got_cpu = got.cpu().reshape(n)
        want = (x.reshape(k).double() @ W.double().T).to(torch.bfloat16)
        row = dict(kind='bf16', n=n, k=k,
                   gemv_cycles={name: v['device_cycles'] for name, v in summary.finish()['by_kernel'].items()},
                   gemv_vs_cpu_rel_l2=rel(got_cpu, want),
                   differ=int((got_cpu.view(torch.int16) != want.view(torch.int16)).sum()))
        if row['gemv_vs_cpu_rel_l2'] > 1e-2:
            status = 1
        rows.append(row)
        print(json.dumps(row), flush=True)
    (out / 'gemv_model_check.json').write_text(json.dumps(dict(
        schema='tnca-gemv-model-check/1', evidence='RTL simulation, not a board result', profile=a.profile,
        machine=a.machine, backend=os.environ.get('TNCA_BACKEND', 'sim-file'), rows=rows), indent=1) + '\n')
    return status


if __name__ == '__main__':
    sys.exit(main())
