#!/usr/bin/env python3
"""A model's linear layer at one row of activations, as tnca_cc.gemv.build_linear emits it.

    gemv_linear_bench.py --kind fp8 --n 256 --k 256                 block-scaled FP8 layer, single-core RTL device
    gemv_linear_bench.py --kind bf16 --n 256 --k 64                 bfloat16 layer (the vocabulary projection)
    gemv_linear_bench.py --kind fp8 --n 1280 --k 256 --three-core --programs 3

The kernel takes bfloat16 activations at any address and launch arguments
(tnca_cc.gemv.LINEAR_SIGNATURE), as the model integration calls it. Checked in
two parts:

  quantisation  (fp8) the E4M3 codes and activation scales the kernel wrote to
                its staging area, read back, against x / max(max|x| / 448, 1e-12)
                in IEEE arithmetic: a code may differ by one step where the
                device's refined reciprocal lands on the other side of a
                rounding boundary, a scale by one unit in the last place.
  product       exact, bit for bit, from the codes and scales read back: the
                grouped sums of ISA sec 9C.4, two binary32 multiplies and one
                add per block, one rounding to bfloat16.

RTL simulation, never board.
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

import gemv_bench as G                                                    # noqa: E402


def to_bf16(values):
    """binary32 -> bfloat16 bit patterns, round to nearest even (finite values)."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


def from_bf16(codes):
    return (np.asarray(codes, dtype=np.uint32) << 16).view(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--kind', default='fp8', choices=('fp8', 'bf16'))
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--k', type=int, default=256)
    ap.add_argument('--programs', type=int, default=1)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--profile', default='core-r42-gemv')
    ap.add_argument('--three-core', action='store_true')
    ap.add_argument('--stream', action='store_true',
                    help='the weights on the matrix stream (profile core-r42-stream, image r42_stream_sim.tcl)')
    ap.add_argument('--outlets', type=int, default=1,
                    help='with --stream: a step\'s lines on one of this many memory outlets (StreamPlan)')
    ap.add_argument('--strides', help='with --stream: STEP,GROUP,ROW distances in bytes instead of the plan\'s layout '
                    '(the packed layout is groups*1024,1024,64); the programs take the steps in runs')
    ap.add_argument('--channel', type=int, default=-1,
                    help='with --strides: the HBM pseudo-channel of the first weight line (4 KiB page number mod 32)')
    ap.add_argument('--outstanding', type=int, help='reads in flight an outlet (the memory controls)')
    ap.add_argument('--ports', type=int, help='active memory outlets (1 or all)')
    ap.add_argument('--bench', action='append', default=[], metavar='NAME=VALUE',
                    help='with --three-core: a bench parameter over the image\'s (TB_AXI_GAP_X16=46)')
    ap.add_argument('--image', default=str(ROOT / 'tools/r42/images/r42_gemv_sim.tcl'))
    ap.add_argument('--memory-bytes', type=int, default=1 << 24)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--keep')
    a = ap.parse_args()

    from tnca import aot, device
    from tnca.runtime import Session
    from tnca_cc import gemv as GV

    n, k = a.n, a.k
    rng = np.random.default_rng(a.seed)
    scaled = a.kind == 'fp8'
    dtype = 'e4m3' if scaled else 'bf16'
    if a.stream:
        if a.profile == 'core-r42-gemv':
            a.profile = 'core-r42-stream'
        if a.image.endswith('r42_gemv_sim.tcl'):
            a.image = str(ROOT / 'tools/r42/images/r42_stream_sim.tcl')
    plan = GV.stream_plan(n, k, dtype, a.outlets) if a.stream else GV.GemvPlan(n, k, dtype, 1)
    if scaled:
        x = to_bf16(rng.standard_normal(k).astype(np.float32) * rng.uniform(0.05, 6.0, size=k).astype(np.float32))
        _, finite = G.e4m3_values()
        w = rng.choice(np.flatnonzero(finite).astype(np.uint8), size=n * k)
        sw = rng.uniform(0.001, 0.02, size=(n // 128, k // 128)).astype(np.float32)
    else:
        x = G.moderate_codes('bf16', rng, k).astype(np.uint16)
        w = G.moderate_codes('bf16', rng, n * k)
        sw = np.zeros((1, 1), dtype=np.float32)
    packed = (GV.pack_weights_stream if a.stream else GV.pack_weights)(w.tolist(), n, k, dtype)
    weight_bytes = len(packed)
    strides = None
    if a.strides:
        if not a.stream or a.outlets != 1:
            raise SystemExit('--strides is a layout of the stream, in place of --outlets')
        strides = [int(v) for v in a.strides.split(',')]
        rows = k // plan.group
        if len(strides) != 3 or any(v % GV.LINE for v in strides):
            raise SystemExit('--strides takes three distances in whole lines')
        at = (np.arange(plan.n_steps)[:, None, None] * strides[0] + np.arange(rows)[None, :, None] * strides[1]
              + np.arange(GV.ROWS)[None, None, :] * strides[2]) // GV.LINE
        if np.unique(at).size != at.size:
            raise SystemExit('the layout puts two lines at one address')
        image = np.zeros((int(at.max()) + 1, GV.LINE), dtype=np.uint8)
        image[at.reshape(-1)] = np.frombuffer(packed, dtype=np.uint8).reshape(-1, GV.LINE)
        packed = image.tobytes()
    elif a.stream:
        packed = GV.place_stream(packed, plan)

    if a.three_core:
        import link_budget_rtl
        args, _identity = link_budget_rtl.backend_args(a.memory_bytes, a.image, a.profile)
        for item in a.bench:
            name, value = item.split('=')
            if name not in link_budget_rtl.BENCH:
                raise SystemExit(f'{name} is not a bench parameter')
            args['rtl_params'][name] = int(value)
        session = dict(profile=a.profile, backend='fpga-multicore-sim', deadline_cycles=200_000_000_000,
                       **{key: value for key, value in args.items() if key != 'host_timeout'}, host_timeout=86400)
        if a.outstanding:
            session['outstanding'] = a.outstanding
        if a.ports:
            session['active_memory_ports'] = a.ports
    else:
        device.prepare(a.profile, verbose=False)
        session = dict(profile=a.profile, deadline_cycles=50_000_000, host_timeout=86400)

    started = time.time()
    with Session(**session) as s:
        rt = s.allocate(GV.RT_BYTES + 64, name='gemv runtime block')
        rt_off = -rt.addr % 64
        w_buf = s.allocate(len(packed) + 64 + (33 * 4096 if a.channel >= 0 else 0), name='W packed')
        w_off = -w_buf.addr % 64
        if a.channel >= 0:                                               # tnca_line_axi: page number mod 32
            first = -(w_buf.addr - 0x20000) % 4096
            w_off = first + ((a.channel - (w_buf.addr - 0x20000 + first) // 4096) % 32) * 4096
        w_map = s.allocate(256, name='W map')
        x_buf = s.allocate(k * 2 + 8 + 8, name='x')                      # deliberately not on a line
        x_off = 8 if (x_buf.addr + 8) % 64 else 16
        out = s.allocate((n + 16) * 2, name='y')
        sw_buf = s.allocate(max(sw.nbytes, 8), name='weight scales')

        def program(b, target):
            GV.build_linear(b, plan, programs=a.programs, scaled=scaled)
            b.exit()

        art = aot.compile_aot(program, kernel_name=f'gemv_linear_{a.kind}', signature=dict(GV.LINEAR_SIGNATURE),
                              source_kind='tnca-ir', profile=a.profile, options={'opt_level': 2},
                              output=f'/tmp/gemv-linear-{os.getpid()}.tnca')
        if a.keep:
            Path(a.keep).write_text(art.asm['asm'])
        mod = s.load(art.path)
        s.upload(rt, GV.runtime_block(rt.addr + rt_off), offset=rt_off)
        s.upload(w_buf, packed, offset=w_off)
        words = plan.w_map(w_buf.addr + w_off)
        if strides:
            words = GV.tensor_map(w_buf.addr + w_off, [plan.n_steps, k // plan.group, GV.ROWS, GV.LINE],
                                  strides + [1], [1, plan.groups, GV.ROWS, GV.LINE], 'bytes')
        s.upload(w_map, b''.join(struct.pack('<Q', v) for v in words))
        s.upload(x_buf, x.astype('<u2').tobytes(), offset=x_off)
        s.upload(out, struct.pack('<H', 0x7FC0) * (n + 16))
        s.upload(sw_buf, sw.tobytes())
        ev = s.submit(mod, dict(x=(x_buf, x_off), out=out, wmap=w_map, wscale=sw_buf, rt=(rt, rt_off)),
                      grid=(a.programs, 1, 1))
        s.wait(ev)
        raw = s.download(out, (n + 16) * 2)
        block = bytes(s.download(rt, GV.RT_BYTES + 64))[rt_off:]
        cycles, state = ev.device_cycles, ev.state

    got = np.frombuffer(raw[:n * 2], dtype=np.uint16)
    tail = np.frombuffer(raw[n * 2:], dtype=np.uint16)
    quant = None
    if scaled:
        kb = k // 128
        stages = [np.frombuffer(block[GV.RT_STAGE + p * GV.STAGE_BYTES:][:k], dtype=np.uint8)
                  for p in range(a.programs)]
        scales = [np.frombuffer(block[GV.RT_SCALES + p * GV.SCALE_BYTES:][:kb * 4], dtype=np.float32)
                  for p in range(a.programs)]
        xq, sx = stages[0], scales[0]
        same_programs = all((st == xq).all() for st in stages) and all((sc == sx).all() for sc in scales)
        # the IEEE quantisation, for comparison
        xf = from_bf16(x).astype(np.float64).reshape(kb, 128)
        s_ref = (np.abs(xf).max(axis=1).astype(np.float32) / np.float32(448.0)).astype(np.float32)
        table, finite = G.e4m3_values()
        q_ref = (xf.astype(np.float32) / np.maximum(s_ref, np.float32(1e-12))[:, None]).astype(np.float32)
        got_values = table[xq].reshape(kb, 128)
        codes = np.sort(table[finite])
        step_off = np.abs(np.searchsorted(codes, got_values) - np.searchsorted(codes, _nearest(codes, q_ref)))
        ulp = np.abs(sx.view(np.int32).astype(np.int64) - s_ref.view(np.int32).astype(np.int64))
        quant = dict(programs_agree=bool(same_programs), codes_exact=int((step_off == 0).sum()),
                     codes_one_step=int((step_off == 1).sum()), codes_further=int((step_off > 1).sum()),
                     scale_ulp_max=int(ulp.max()), finite=bool(finite[xq].all()))
        want = to_bf16(G.reference_scaled(xq, w, n, k, sx, sw))
    else:
        want = to_bf16(G.reference_exact('bf16', x, w, n, k).view(np.float32))
    equal = bool((got == want).all())
    record = dict(schema='tnca-gemv-linear-bench/1', evidence='rtl-simulation', board=False, kind=a.kind, n=n, k=k,
                  profile=a.profile, backend='fpga-multicore-sim' if a.three_core else 'sim-file',
                  programs=a.programs, outlets=a.outlets, strides=strides, channel=a.channel,
                  outstanding=a.outstanding, ports=a.ports, bench=a.bench, state=str(state), device_cycles=cycles,
                  weight_bytes=weight_bytes, placed_bytes=len(packed),
                  weight_bytes_per_cycle=round(weight_bytes / cycles, 3) if cycles else None,
                  product_bit_exact=equal, mismatches=int((got != want).sum()), quantisation=quant,
                  sentinel_intact=bool((tail == 0x7FC0).all()), machine_words=len(art.asm['hex'].splitlines()),
                  wall_seconds=round(time.time() - started, 1))
    print(json.dumps(record))
    if a.out:
        with a.out.open('a') as fh:
            fh.write(json.dumps(record) + '\n')
    if not equal:
        bad = np.flatnonzero(got != want)[:8]
        print('first mismatches (index, got, want):', [(int(i), hex(int(got[i])), hex(int(want[i]))) for i in bad])
    good = equal and record['sentinel_intact'] and str(state).endswith('SUCCEEDED')
    if quant is not None:
        good = good and quant['programs_agree'] and quant['finite'] and not quant['codes_further'] \
            and quant['scale_ulp_max'] <= 1
    return 0 if good else 1


def _nearest(codes, values):
    """Each value's nearest representable code value (ties to the lower index; used for a distance only)."""
    idx = np.clip(np.searchsorted(codes, values), 1, len(codes) - 1)
    lower, upper = codes[idx - 1], codes[idx]
    return np.where(np.abs(values - lower) <= np.abs(upper - values), lower, upper)


if __name__ == '__main__':
    sys.exit(main())
