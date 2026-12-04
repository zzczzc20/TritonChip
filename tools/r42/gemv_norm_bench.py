#!/usr/bin/env python3
"""The model's RMS norm of one row as tnca_cc.gemv.build_rms_norm emits it.

    gemv_norm_bench.py --width 2048                                         single-core RTL device
    gemv_norm_bench.py --width 2048 --three-core
    gemv_norm_bench.py --width 2048 --tlm-config CFG --tlm-binary BIN

Checked against the same arithmetic in binary64 from the bfloat16 inputs (the scaled row rounded to bfloat16,
then the product with the weight rounded to bfloat16): the number of elements whose pattern differs and the
largest distance in bfloat16 steps (the kernel's mean is a binary32 sum in an order of its own, so a pattern
on a rounding tie may differ by one step), and the words around the result, which must be untouched.

RTL simulation, or with --tlm-config a model prediction; never board.
"""
import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / 'tools/r41', ROOT / 'tools/model', ROOT / 'tools/asm', ROOT / 'compiler/python', ROOT / 'python',
          ROOT / 'tools/r42'):
    sys.path.insert(0, str(p))

from gemv_attention_bench import ordered                                   # noqa: E402
from gemv_linear_bench import from_bf16, to_bf16                           # noqa: E402


def reference(x, weight, eps):
    """The patterns of the norm in binary64 from bfloat16 patterns."""
    xf, wf = from_bf16(x).astype(np.float64), from_bf16(weight).astype(np.float64)
    n = xf / np.sqrt((xf * xf).mean() + eps)
    return to_bf16((from_bf16(to_bf16(n.astype(np.float32))).astype(np.float64) * wf).astype(np.float32))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--width', type=int, default=2048)
    ap.add_argument('--eps', type=float, default=1e-6)
    ap.add_argument('--scale', type=float, default=1.0, help='standard deviation of the row')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--offset', type=int, default=0, help='bytes x, w and out sit past a 64-byte line (0: the line path)')
    ap.add_argument('--profile', default='core-r42-gemv')
    ap.add_argument('--three-core', action='store_true')
    ap.add_argument('--image', default=str(ROOT / 'tools/r42/images/r42_gemv_sim.tcl'))
    ap.add_argument('--memory-bytes', type=int, default=1 << 24)
    ap.add_argument('--tlm-config')
    ap.add_argument('--tlm-binary', default=os.environ.get('TNCA_TLM_BINARY'))
    ap.add_argument('--tlm-set', action='append', default=[], metavar='KEY=VALUE')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--keep')
    a = ap.parse_args()

    from tnca import aot, device
    from tnca.runtime import Session
    from tnca_cc import gemv as GV

    rng = np.random.default_rng(a.seed)
    W = a.width
    x = to_bf16((a.scale * rng.standard_normal(W)).astype(np.float32))
    weight = to_bf16((1.0 + 0.3 * rng.standard_normal(W)).astype(np.float32))

    if a.tlm_config:
        sys.path.insert(0, str(ROOT / 'tools/performance_harness/systemc'))
        import tlm_backend
        tlm_backend.register()
        cfg_values = dict(line.split('=', 1) for line in Path(a.tlm_config).read_text().split() if '=' in line)
        cfg_values.update(mtx_mv='1')
        cfg_values.update(dict(item.split('=', 1) for item in a.tlm_set))
        cfg = Path(f'/tmp/gemv-norm-tlm-{os.getpid()}.cfg')
        cfg.write_text(''.join(f'{key}={value}\n' for key, value in cfg_values.items()))
        os.environ.setdefault('TNCA_TLM_MEMORY_BYTES', str(a.memory_bytes))
        session = dict(profile=a.profile, backend='systemc-tlm-grid', config=str(cfg), binary=a.tlm_binary,
                       deadline_cycles=10 ** 11, host_timeout=86400)
        backend = 'systemc-tlm-grid'
    elif a.three_core:
        import link_budget_rtl
        args, _identity = link_budget_rtl.backend_args(a.memory_bytes, a.image, a.profile)
        session = dict(profile=a.profile, backend='fpga-multicore-sim', deadline_cycles=200_000_000_000,
                       **{key: value for key, value in args.items() if key != 'host_timeout'}, host_timeout=86400)
        backend = 'fpga-multicore-sim'
    else:
        device.prepare(a.profile, verbose=False)
        session = dict(profile=a.profile, deadline_cycles=50_000_000, host_timeout=86400)
        backend = 'sim-file'

    def program(b, target):
        GV.build_rms_norm(b, W, eps=a.eps)
        b.exit()
    art = aot.compile_aot(program, kernel_name='gemv_rms_norm', signature=dict(GV.NORM_SIGNATURE),
                          source_kind='tnca-ir', profile=a.profile, options={'opt_level': 2},
                          output=f'/tmp/gemv_rms_norm-{os.getpid()}.tnca')
    if a.keep:
        Path(a.keep).write_text(art.asm['asm'])
    started = time.time()
    with Session(**session) as s:
        def placed(nbytes, name):
            buf = s.allocate(nbytes + 256, name=name)
            return buf, -buf.addr % 64 + 64 + a.offset
        (x_buf, x_off), (w_buf, w_off) = placed(W * 2, 'x'), placed(W * 2, 'weight')
        out, out_off = placed(W * 2, 'out')
        maps = s.allocate(3 * 256, name='maps')
        s.upload(x_buf, x.astype('<u2').tobytes(), offset=x_off)
        s.upload(w_buf, weight.astype('<u2').tobytes(), offset=w_off)
        s.upload(out, np.full(W + 128, 0x7FC0, dtype='<u2').tobytes())
        s.upload(maps, b''.join(struct.pack('<Q', word) for m in GV.norm_maps(W) for word in m))
        mod = s.load(art.path)
        ev = s.submit(mod, dict(x=(x_buf, x_off), out=(out, out_off), w=(w_buf, w_off), maps=maps), grid=(1, 1, 1))
        s.wait(ev)
        raw = np.frombuffer(s.download(out, (W + 128) * 2), dtype='<u2')
        state, cycles = ev.state, ev.device_cycles
    first = out_off // 2
    got, want = raw[first:first + W], reference(x, weight, a.eps)
    steps = np.abs(ordered(got) - ordered(want))
    wf = from_bf16(want).astype(np.float64)
    record = dict(schema='tnca-gemv-norm-bench/1', evidence='model-prediction' if a.tlm_config else 'rtl-simulation',
                  board=False, width=W, eps=a.eps, scale=a.scale, profile=a.profile, backend=backend, state=str(state),
                  device_cycles=cycles, cycles_per_element=round(cycles / W, 3) if cycles else None,
                  differing=int((steps != 0).sum()), max_steps=int(steps.max()),
                  rel_l2=float(np.linalg.norm(from_bf16(got).astype(np.float64) - wf) / np.linalg.norm(wf)),
                  guard_intact=bool((raw[:first] == 0x7FC0).all() and (raw[first + W:] == 0x7FC0).all()),
                  offset=a.offset,
                  machine_words=len(art.asm['asm'].splitlines()) if a.keep else None,
                  wall_seconds=round(time.time() - started, 1))
    record['pass'] = bool(record['state'].endswith('SUCCEEDED') and record['max_steps'] <= 1 and record['guard_intact'])
    print(json.dumps(record))
    if a.out:
        with a.out.open('a') as f:
            f.write(json.dumps(record) + '\n')
    return 0 if record['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
