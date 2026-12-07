#!/usr/bin/env python3
"""R42 tiny worker (domain: sim, single-core RTL stand-in): what a persistent (whole-row) reduction would save on a short row.

Two hand-written layer norms over rows of D elements (fp16 in, fp16 out, fp32 math) through the AOT path (tnca.aot + Session, profile
core-vrf-sync-v5-x8-g2c4-dp, default options), one program per launch, cycles summed over the programs (serial grid):
  ln_looped      three passes over the row in 16-lane loops (what Inductor's looped reduction generates today)
  ln_persistent  the row loaded once as one D-lane block (D/16 registers), mean, variance and the normalisation from registers
usage: persist_bench.py [D=64] [ROWS=4]
"""
import os, struct, sys, tempfile, math, random
import triton
import triton.language as tl
from tnca import aot
from tnca.runtime import Session

PROFILE = 'core-vrf-sync-v5-x8-g2c4-dp'

@triton.jit
def ln_looped(x_ptr, w_ptr, b_ptr, o_ptr, D: tl.constexpr, RB: tl.constexpr):
    row = tl.program_id(0)
    s = tl.zeros([RB], dtype=tl.float32)
    for off in range(0, D, RB):
        idx = off + tl.arange(0, RB)
        x = tl.load(x_ptr + row * D + idx).to(tl.float32)
        s += x
    mean = tl.sum(s, 0) / D
    v = tl.zeros([RB], dtype=tl.float32)
    for off in range(0, D, RB):
        idx = off + tl.arange(0, RB)
        x = tl.load(x_ptr + row * D + idx).to(tl.float32)
        d = x - mean
        v += d * d
    var = tl.sum(v, 0) / D
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    for off in range(0, D, RB):
        idx = off + tl.arange(0, RB)
        x = tl.load(x_ptr + row * D + idx).to(tl.float32)
        w = tl.load(w_ptr + idx).to(tl.float32)
        b = tl.load(b_ptr + idx).to(tl.float32)
        y = (x - mean) * rstd * w + b
        tl.store(o_ptr + row * D + idx, y.to(tl.float16))

@triton.jit
def ln_persistent(x_ptr, w_ptr, b_ptr, o_ptr, D: tl.constexpr, RB: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.arange(0, D)
    x = tl.load(x_ptr + row * D + idx).to(tl.float32)
    mean = tl.sum(x, 0) / D
    d = x - mean
    var = tl.sum(d * d, 0) / D
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    w = tl.load(w_ptr + idx).to(tl.float32)
    b = tl.load(b_ptr + idx).to(tl.float32)
    y = d * rstd * w + b
    tl.store(o_ptr + row * D + idx, y.to(tl.float16))

def half(v):
    return struct.unpack('<H', struct.pack('<e', v))[0]

def main():
    D = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    ROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    rng = random.Random(3)
    xs = [rng.uniform(-2, 2) for _ in range(ROWS * D)]
    ws = [rng.uniform(0.5, 1.5) for _ in range(D)]
    bs = [rng.uniform(-0.5, 0.5) for _ in range(D)]
    ref = []
    for r in range(ROWS):
        row = [struct.unpack('<e', struct.pack('<e', v))[0] for v in xs[r * D:(r + 1) * D]]
        m = sum(row) / D
        var = sum((v - m) ** 2 for v in row) / D
        rs = 1 / math.sqrt(var + 1e-5)
        ref += [(row[i] - m) * rs * ws[i] + bs[i] for i in range(D)]
    tmp = tempfile.mkdtemp(prefix='tiny-persist-')
    sig = {'x_ptr': '*fp16', 'w_ptr': '*fp16', 'b_ptr': '*fp16', 'o_ptr': '*fp16', 'D': 'constexpr', 'RB': 'constexpr'}
    with Session(profile=PROFILE) as s:
        x = s.allocate(ROWS * D * 2, name='x'); w = s.allocate(D * 2, name='w'); b = s.allocate(D * 2, name='b'); o = s.allocate(ROWS * D * 2, name='o')
        s.upload(x, struct.pack(f'<{ROWS * D}H', *[half(v) for v in xs]))
        s.upload(w, struct.pack(f'<{D}H', *[half(v) for v in ws])); s.upload(b, struct.pack(f'<{D}H', *[half(v) for v in bs]))
        for name, fn in (('ln_looped', ln_looped), ('ln_persistent', ln_persistent)):
            try:
                art = aot.compile_aot(fn, signature=sig, constexprs={'D': D, 'RB': 16}, profile=PROFILE, output=os.path.join(tmp, name + '.tnca'))
            except Exception as e:
                print(f'{name}: compile failed: {type(e).__name__}: {str(e)[:300]}')
                continue
            s.upload(o, b'\x00' * (ROWS * D * 2))
            mod = s.load(art.path)
            ev = s.submit(mod, {'x_ptr': x, 'w_ptr': w, 'b_ptr': b, 'o_ptr': o}, grid=(ROWS, 1, 1))
            s.wait(ev)
            raw = s.download(o, ROWS * D * 2)
            got = [struct.unpack('<e', raw[2 * i:2 * i + 2])[0] for i in range(ROWS * D)]
            err = max(abs(g - r) / (abs(r) + 1e-3) for g, r in zip(got, ref))
            print(f'{name}: D={D} rows={ROWS}  device cycles (sum over programs) {ev.device_cycles}  per program {ev.device_cycles / ROWS:.0f}  max rel err vs fp32 reference {err:.2e}')

if __name__ == '__main__':
    main()
