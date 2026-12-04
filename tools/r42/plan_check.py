#!/usr/bin/env python3
"""tnca.plan.Plan against the per-launch path, on the three-core RTL bench.

    plan_check.py --out DIR [--passes 3]

A compiled function of several kernels (a block-scaled FP8 linear layer on the matrix-vector path, a normalisation,
an in-place feedback of its result into its own input) is run once under graph capture, made into a launch plan,
and the plan is run for `--passes` passes in one task. The same number of ordinary calls on a copy of the input is
the reference: the result buffers must be equal bit for bit. Also reports what a pass writes (argument blocks,
code) and the device cycles of each path. RTL simulation, not a board result.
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
    ap.add_argument('--passes', type=int, default=3)
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--profile', default='core-vrf-sync-v5-x8-g2c4-dp')
    ap.add_argument('--machine', default='core-r42-gemv')
    ap.add_argument('--image', default=str(ROOT / 'tools/r42/images/r42_gemv_sim.tcl'))
    ap.add_argument('--memory-bytes', type=int, default=1 << 24)
    a = ap.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    import link_budget_rtl
    args, _identity = link_budget_rtl.backend_args(a.memory_bytes, a.image, a.machine)
    os.environ.update(TNCA_TORCH_DEVICE='native', TNCA_INDEX_OPT='1', TNCA_TRITON='1', TNCA_GEMV='1',
                      TRITON_CACHE_DIR=str(out / 'triton-cache'), TORCHINDUCTOR_CACHE_DIR=str(out / 'inductor-cache'),
                      TNCA_GEMV_CACHE=str(out / 'gemv-cache'), TNCA_PROFILE=a.profile, TNCA_SESSION_PROFILE=a.machine,
                      TNCA_GEMV_PROFILE=a.machine, TNCA_DEADLINE='40000000000', TNCA_HOST_TIMEOUT='40000',
                      TNCA_BACKEND='fpga-multicore-sim', TNCA_BACKEND_ARGS=json.dumps(args))
    import torch
    import tnca.torch_device as device
    device.register()
    import fp8_kernels_cases as fk
    from tnca import gemv_linear as G
    from tnca.plan import Plan
    from tnca.torch_device import MEMORY
    from tnca.torch_device.graph import Graph, graph
    from tnca.triton_backend import driver
    G.operator()
    n = a.n

    class Step(torch.nn.Module):
        """x <- normalised W . x: a square layer, so its result can be its next input."""
        def __init__(self, packed, scales):
            super().__init__()
            self.register_buffer('packed', packed, persistent=False)
            self.register_buffer('scales', scales, persistent=False)

        def forward(self, x):
            y = G.linear(x, self.packed, self.scales, n, G.KIND_FP8).float()
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)
            x.copy_(y.to(x.dtype))                    # the feedback, on the device
            return y.to(torch.bfloat16)

    A, W, Ws = fk.inputs(1, n, n, torch.bfloat16)
    start = A.reshape(1, 1, n).contiguous()
    step = torch.compile(Step(G.pack_fp8(W), G.scale_table(Ws, n)).to('tnca'), backend='inductor', fullgraph=True)

    # the per-launch path: `passes` + 1 ordinary calls (the first also compiles)
    x_ref = start.to('tnca')
    with driver.launch_summary() as summary:
        for _ in range(a.passes + 1):
            y_ref = step(x_ref)
        want_x, want_y = x_ref.cpu(), y_ref.cpu()
    ordinary = summary.finish()

    # the plan: one captured call, then `passes` passes of its launches in one task
    x = start.to('tnca')
    captured = Graph()
    with graph(captured):
        y = step(x)
    plan = Plan.from_graph(captured, name='plan-check')
    facts = plan.describe()
    session = MEMORY.session()
    event = session.run_plan(plan, a.passes)
    session.wait(event)
    if not event.ok:
        raise SystemExit(f'the plan failed: {event.error}')
    got_x, got_y = x.cpu(), y.cpu()
    plan.close()
    per_pass = len(event.plan_results) // a.passes
    record = dict(schema='tnca-plan-check/1', evidence='RTL simulation, not a board result', passes=a.passes,
                  plan=facts, entries_per_pass=per_pass,
                  x_equal=bool(torch.equal(got_x.view(torch.int16), want_x.view(torch.int16))),
                  y_equal=bool(torch.equal(got_y.view(torch.int16), want_y.view(torch.int16))),
                  plan_cycles_per_pass=event.device_cycles // a.passes,
                  ordinary_cycles_per_call=(ordinary['device_cycles'] or 0) // (a.passes + 1),
                  ordinary_launches_per_call=ordinary['launches'] // (a.passes + 1),
                  kernels=sorted({name for kind, name in event.plan_entries if kind == 'launch'}))
    print(json.dumps(record))
    (out / 'plan_check.json').write_text(json.dumps(record, indent=1) + '\n')
    return 0 if record['x_equal'] and record['y_equal'] else 1


if __name__ == '__main__':
    sys.exit(main())
