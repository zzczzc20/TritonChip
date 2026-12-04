#!/usr/bin/env python3
"""y = W . x on the matrix unit with m.mmv.dp.async, against an exact reference.

    gemv_bench.py --n 256 --k 256                         single-core RTL device (profile core-r42-gemv)
    gemv_bench.py --n 2048 --k 2048 --three-core          the three-core board stand-in at the image geometry

E4M3 activations and E4M3 weights, binary32 result. The reference is exact:
an E4M3 x E4M3 product is a multiple of 2^-18, a group of four sums exactly in
binary64, and with an accumulator that starts at zero every partial sum is a
multiple of 2^-18 below 2^49, so binary64 holds C + group exactly and its
conversion to binary32 is the one round-to-nearest-even of ISA sec 9C.4. The
device result must equal it bit for bit.

Prints device cycles and weight bytes per cycle. RTL simulation, never board.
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
for p in (ROOT / 'tools/r41', ROOT / 'tools/model', ROOT / 'tools/asm', ROOT / 'compiler/python', ROOT / 'python'):
    sys.path.insert(0, str(p))


def e4m3_values():
    import fdp
    table = np.zeros(256)
    finite = np.zeros(256, dtype=bool)
    for code in range(256):
        kind, _sign, value = fdp.element('e4m3', code)
        if kind in ('zero', 'fin'):
            table[code] = float(value)
            finite[code] = True
    return table, finite


def reference(x_codes, w_codes, n, k):
    table, _ = e4m3_values()
    xv = table[x_codes].reshape(k // 4, 4)
    wv = table[w_codes].reshape(n, k // 4, 4)
    groups = (wv * xv[None, :, :]).sum(axis=2)               # exact: four multiples of 2^-18
    acc = np.zeros(n, dtype=np.float32)
    for s in range(k // 4):
        acc = (acc.astype(np.float64) + groups[:, s]).astype(np.float32)
    return acc


def reference_scaled(x_codes, w_codes, n, k, sx, sw):
    """The block-scaled layer: per 128-wide K block the exact accumulator, then two binary32 multiplies
    (activation scale, weight scale of the output's 128-block) and one binary32 add into the result."""
    table, _ = e4m3_values()
    xv = table[x_codes].reshape(k // 4, 4)
    wv = table[w_codes].reshape(n, k // 4, 4)
    groups = (wv * xv[None, :, :]).sum(axis=2)
    out = np.zeros(n, dtype=np.float32)
    rows = np.arange(n) // 128
    for kb in range(k // 128):
        acc = np.zeros(n, dtype=np.float32)
        for s in range(kb * 32, kb * 32 + 32):
            acc = (acc.astype(np.float64) + groups[:, s]).astype(np.float32)
        out = out + (acc * sx[kb]) * sw[rows, kb]
    return out


def reference_exact(dtype, x_codes, w_codes, n, k):
    """Any format, by the oracle of ISA sec 9C.4 (tools/model/fdp.py), one output at a time. Slow."""
    import fdp
    from fp32 import f2b
    out = np.zeros(n, dtype=np.uint32)
    xs = [int(v) for v in x_codes]
    for row in range(n):
        b = [int(w_codes[row * k + col]) for col in range(k)]          # K x 1, row-major
        out[row] = fdp.mma_dp_ref(dtype, dtype, xs, b, [f2b(0.0)], 1, 1, k)[0]
    return out


def moderate_codes(dtype, rng, count):
    """Finite elements of moderate magnitude (1/64 .. 64), as bit patterns."""
    import fdp
    from fractions import Fraction
    width = 16 if dtype in ('f16', 'bf16') else 8
    pool = [c for c in range(1 << width)
            if fdp.element(dtype, c)[0] == 'fin' and Fraction(1, 64) <= abs(fdp.element(dtype, c)[2]) <= 64]
    return rng.choice(np.array(pool, dtype=np.uint32), size=count)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--k', type=int, default=256)
    ap.add_argument('--groups', type=int, default=1, choices=(1, 2))
    ap.add_argument('--dtype', default='e4m3', choices=('e4m3', 'bf16', 'f16'),
                    help='x and W format; bf16/f16 use the slow exact oracle, so keep N x K small')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--profile', default='core-r42-gemv')
    ap.add_argument('--three-core', action='store_true', help='fpga-multicore-sim at the image geometry')
    ap.add_argument('--image', default=str(ROOT / 'tools/r42/images/r42_gemv_sim.tcl'))
    ap.add_argument('--memory-bytes', type=int, default=1 << 24)
    ap.add_argument('--tlm-config', help='run on the SystemC model instead (systemc-tlm-grid) with this configuration; '
                                         'the opcode needs mtx_mv=1')
    ap.add_argument('--tlm-binary', default=os.environ.get('TNCA_TLM_BINARY'))
    ap.add_argument('--tlm-all-counters', action='store_true', help='record every non-zero counter of the model')
    ap.add_argument('--tlm-set', action='append', default=[], metavar='KEY=VALUE',
                    help='override or add a configuration key of the model (a what-if)')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--keep', help='write the assembly here')
    ap.add_argument('--engtrace', help='write the engines\' issue/done trace of the launch here (three-core)')
    ap.add_argument('--scales', action='store_true',
                    help='the block-scaled FP8 linear layer: 128 x 128 weight scales, one activation scale per K block')
    ap.add_argument('--programs', type=int, default=1, help='grid programs on the x axis (one per core)')
    ap.add_argument('--serial', action='store_true', help='one command at a time, no software pipeline')
    ap.add_argument('--stream', action='store_true',
                    help='the streamed form (capability matrix_stream; profile core-r42-stream; a model what-if '
                         'until the RTL exists: the model needs dma_matrix_stream=1)')
    ap.add_argument('--overlap', action='store_true',
                    help='with --stream --scales: scale a block while the next command runs (needs acc_read_free=1)')
    ap.add_argument('--body', type=int, default=4, help='with --stream: commands per loop body')
    ap.add_argument('--ablate', action='append', default=[], choices=('load', 'mmv'),
                    help='leave a stage out to time the others (the result is then not checked)')
    a = ap.parse_args()

    from tnca import aot, device
    from tnca.runtime import Session
    from tnca_cc.gemv import GemvPlan, StreamPlan, build_gemv, build_gemv_stream, pack_weights, pack_weights_stream

    n, k = a.n, a.k
    rng = np.random.default_rng(a.seed)
    if a.dtype == 'e4m3':
        _, finite = e4m3_values()
        codes = np.flatnonzero(finite).astype(np.uint8)
        x = rng.choice(codes, size=k)
        w = rng.choice(codes, size=n * k)
        if a.scales:
            sx = rng.uniform(0.002, 0.05, size=k // 128).astype(np.float32)
            sw = rng.uniform(0.001, 0.02, size=(n // 128, k // 128)).astype(np.float32)
            want = reference_scaled(x, w, n, k, sx, sw).view(np.uint32)
        else:
            want = reference(x, w, n, k).view(np.uint32)
        x_bytes = bytes(x)
    else:
        x = moderate_codes(a.dtype, rng, k)
        w = moderate_codes(a.dtype, rng, n * k)
        want = reference_exact(a.dtype, x, w, n, k)
        x_bytes = x.astype('<u2').tobytes()

    if a.stream:
        if a.profile == 'core-r42-gemv':
            a.profile = 'core-r42-stream'
            if a.image.endswith('r42_gemv_sim.tcl'):
                a.image = str(ROOT / 'tools/r42/images/r42_stream_sim.tcl')
        plan = StreamPlan(n, k, a.dtype, block_k=128 if a.scales else None)
        packed = pack_weights_stream(w.tolist(), n, k, a.dtype)
    else:
        plan = GemvPlan(n, k, a.dtype, a.groups)
        packed = pack_weights(w.tolist(), n, k, a.dtype)

    if a.tlm_config:
        sys.path.insert(0, str(ROOT / 'tools/performance_harness/systemc'))
        import tlm_backend
        tlm_backend.register()
        values = dict(line.split('=', 1) for line in Path(a.tlm_config).read_text().split() if '=' in line)
        values.update(mtx_mv='1')
        values.update(dict(item.split('=', 1) for item in a.tlm_set))
        cfg = Path(f'/tmp/gemv-tlm-{os.getpid()}.cfg')
        cfg.write_text(''.join(f'{key}={value}\n' for key, value in values.items()))
        os.environ.setdefault('TNCA_TLM_MEMORY_BYTES', str(a.memory_bytes))
        session = dict(profile=a.profile, backend='systemc-tlm-grid', config=str(cfg), binary=a.tlm_binary,
                       deadline_cycles=10 ** 11, host_timeout=86400)
    elif a.three_core:
        import link_budget_rtl
        args, identity = link_budget_rtl.backend_args(a.memory_bytes, a.image, a.profile)
        session = dict(profile=a.profile, backend='fpga-multicore-sim', deadline_cycles=200_000_000_000,
                       **{key: value for key, value in args.items() if key != 'host_timeout'}, host_timeout=86400)
    else:
        device.prepare(a.profile, verbose=False)
        session = dict(profile=a.profile, deadline_cycles=50_000_000, host_timeout=86400)

    started = time.time()
    if a.engtrace and a.three_core:
        # the simulator starts when the session opens, so the plusarg goes in before that
        from tnca.backends import multicore_mmio_sim
        opened = multicore_mmio_sim.MulticoreMMIOLink.open

        def traced_open(link):
            link.plusargs = list(link.plusargs) + ['+engtrace']
            return opened(link)
        multicore_mmio_sim.MulticoreMMIOLink.open = traced_open
    with Session(**session) as s:
        x_map = s.allocate(256, name='x map')
        w_map = s.allocate(256, name='W map')
        # the line-wide transfer engine moves rows that start on a 64-byte line
        w_buf = s.allocate(len(packed) + 64, name='W packed')
        w_off = -w_buf.addr % 64
        x_raw = s.allocate(len(x_bytes) + 64, name='x')
        x_off = -x_raw.addr % 64
        out = s.allocate((n + 16) * 4, name='y')
        sx_buf = sw_buf = None
        if a.scales:
            sx_buf = s.allocate(sx.nbytes, name='activation scales')
            sw_buf = s.allocate(sw.nbytes, name='weight scales')

        def program(b, target):
            if a.stream:
                build_gemv_stream(b, plan, x_map_addr=x_map.addr, w_map_addr=w_map.addr, out_addr=out.addr,
                                  programs=a.programs, overlap=a.overlap, body=a.body,
                                  x_scale_addr=sx_buf.addr if a.scales else None,
                                  w_scale_addr=sw_buf.addr if a.scales else None)
            else:
                build_gemv(b, plan, x_map_addr=x_map.addr, w_map_addr=w_map.addr, out_addr=out.addr,
                           ablate=tuple(a.ablate), pipeline=not a.serial, programs=a.programs,
                           x_scale_addr=sx_buf.addr if a.scales else None,
                           w_scale_addr=sw_buf.addr if a.scales else None)
            b.exit()

        art = aot.compile_aot(program, kernel_name='gemv', signature={}, source_kind='tnca-ir', profile=a.profile,
                              options={'opt_level': 2}, output=f'/tmp/gemv-{os.getpid()}.tnca')
        if a.keep:
            Path(a.keep).write_text(art.asm['asm'])
        mod = s.load(art.path)
        s.upload(x_raw, x_bytes, offset=x_off)
        s.upload(w_buf, packed, offset=w_off)
        s.upload(x_map, b''.join(struct.pack('<Q', v) for v in plan.x_map(x_raw.addr + x_off)))
        s.upload(w_map, b''.join(struct.pack('<Q', v) for v in plan.w_map(w_buf.addr + w_off)))
        s.upload(out, struct.pack('<I', 0x7FC00000) * (n + 16))
        if a.scales:
            s.upload(sx_buf, sx.tobytes())
            s.upload(sw_buf, sw.tobytes())
        ev = s.submit(mod, {}, grid=(a.programs, 1, 1))
        s.wait(ev)
        raw = s.download(out, (n + 16) * 4)
        cycles = ev.device_cycles
        state = ev.state
        stage = None
        model_counters = None
        if a.tlm_config:
            snap = s.dev.counters_snapshot()
            keep = ('matrix_engine_busy_cycles', 'matrix_mv_commands', 'dma_line_reads', 'line_reads', 'line_buffers_peak',
                    'matrix_engine_wait_cycles', 'dependency_wait_cycles', 'matrix_stream_commands',
                    'matrix_stream_wait_cycles', 'stream_lines')
            model_counters = {key: value for key, value in sorted(snap.items())
                              if value and (a.tlm_all_counters or any(key.endswith(w) for w in keep))}
        log = getattr(getattr(getattr(s, 'dev', None), 'link', None), 'log', None)
        if a.three_core and log:
            runs = link_budget_rtl.launches(link_budget_rtl.stage_blocks(log))
            if runs:
                last = runs[-1]
                stage = dict(cycles=last['cycles'],
                             tiles={t: {key: v for key, v in row.items() if v} for t, row in last['tiles'].items()},
                             ports={q: {key: v for key, v in row.items() if v} for q, row in last['ports'].items()})
        if a.engtrace and log:
            Path(a.engtrace).write_text('\n'.join(l for l in Path(log).read_text().splitlines() if l.startswith('ENG ')) + '\n')
        addresses = dict(w=w_buf.addr + w_off, x=x_raw.addr + x_off, out=out.addr, w_allocated=w_buf.addr)

    got = np.frombuffer(raw[:n * 4], dtype=np.uint32)
    exp = want
    tail = np.frombuffer(raw[n * 4:], dtype=np.uint32)
    equal = bool((got == exp).all())
    words = len(art.asm['hex'].splitlines())
    record = dict(schema='tnca-gemv-bench/1', evidence='model-prediction' if a.tlm_config else 'rtl-simulation', board=False, n=n, k=k, dtype=a.dtype, groups=a.groups, scales=a.scales,
                  profile=a.profile, backend='systemc-tlm-grid' if a.tlm_config else 'fpga-multicore-sim' if a.three_core else 'sim-file',
                  tlm=dict(config=a.tlm_config, overrides=a.tlm_set, counters=model_counters) if a.tlm_config else None,
                  image=a.image if a.three_core else None, state=str(state), device_cycles=cycles,
                  weight_bytes=len(packed), weight_bytes_per_cycle=round(len(packed) / cycles, 3) if cycles else None,
                  ablate=a.ablate, pipeline=not a.serial, programs=a.programs, stream=a.stream, overlap=a.overlap, bit_exact=equal, mismatches=int((got != exp).sum()), sentinel_intact=bool((tail == 0x7FC00000).all()),
                  machine_words=words, plan=plan.describe(), addresses=addresses, stage=stage, wall_seconds=round(time.time() - started, 1))
    print(json.dumps(record))
    if a.out:
        with a.out.open('a') as fh:
            fh.write(json.dumps(record) + '\n')
    if not equal:
        bad = np.flatnonzero(got != exp)[:8]
        print('first mismatches (index, got, want):', [(int(i), hex(int(got[i])), hex(int(exp[i]))) for i in bad])
    return 0 if (equal or a.ablate) and record['sentinel_intact'] and str(state).endswith('SUCCEEDED') else 1


if __name__ == '__main__':
    sys.exit(main())
