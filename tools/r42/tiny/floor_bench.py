#!/usr/bin/env python3
"""R42 tiny worker (domain: sim, single-core RTL stand-in): launch floor and per-program marginal cost.

Runs a ladder of micro-kernels through the AOT path (tnca.aot + Session, profile core-vrf-sync-v5-x8-g2c4-dp, default options) on the single-core
device and prints the device cycles of one launch (launch accept to core idle, the ArchBench ROI):
  k_empty   no memory access at all
  k_args    loads the three pointer arguments (what every kernel does first) and stores nothing
  k_ld1     one 64-byte vector load, result unused (dead-code eliminated?) -> kept alive by the store of k_cp1
  k_cp1     one vector load, one vector store
  k_cp2     two loads, two stores (independent)
  k_add     load, load, add, store
for grids 1, 3, 8 (a context is one program in flight, 4 contexts per core).
usage: floor_bench.py [--profile P] [--grids 1,3,8]    (environment: TNCA_DEVICE for the probed bench, TNCA_DEVICE_PLUSARGS)
"""
import os, struct, sys, tempfile, argparse
import triton
import triton.language as tl
from tnca import aot
from tnca.runtime import Session

BLOCK = 16

@triton.jit
def k_empty(x_ptr, y_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)

@triton.jit
def k_cp1(x_ptr, y_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x_ptr + offs)
    tl.store(y_ptr + offs, v)

@triton.jit
def k_cp2(x_ptr, y_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    o0 = pid * 2 * BLOCK + tl.arange(0, BLOCK)
    o1 = o0 + BLOCK
    a = tl.load(x_ptr + o0)
    b = tl.load(x_ptr + o1)
    tl.store(y_ptr + o0, a)
    tl.store(y_ptr + o1, b)

@triton.jit
def k_add(x_ptr, y_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x_ptr + offs)
    b = tl.load(y_ptr + offs)
    tl.store(y_ptr + offs, a + b)

KERNELS = [('k_empty', k_empty, 0), ('k_cp1', k_cp1, 1), ('k_cp2', k_cp2, 2), ('k_add', k_add, 1)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', default='core-vrf-sync-v5-x8-g2c4-dp')
    ap.add_argument('--grids', default='1,3,8')
    ap.add_argument('--repeat', type=int, default=2)
    args = ap.parse_args()
    grids = [int(g) for g in args.grids.split(',')]
    tmp = tempfile.mkdtemp(prefix='tiny-floor-')
    arts = {}
    for name, fn, _ in KERNELS:
        arts[name] = aot.compile_aot(fn, signature={'x_ptr': '*fp32', 'y_ptr': '*fp32', 'BLOCK': 'constexpr'},
                                     constexprs={'BLOCK': BLOCK}, profile=args.profile,
                                     output=os.path.join(tmp, name + '.tnca'))
        r = arts[name].report.get('resources', {})
        print(f"{name}: {r.get('instructions')} instructions")
    with Session(profile=args.profile) as s:
        n = 8 * 2 * BLOCK
        x = s.allocate(n * 4, name='x'); y = s.allocate(n * 4, name='y')
        s.upload(x, struct.pack(f'<{n}f', *[float(i) for i in range(n)]))
        s.upload(y, struct.pack(f'<{n}f', *[0.0] * n))
        print('%-8s ' % 'kernel' + ' '.join('grid%-5d' % g for g in grids))
        for name, fn, _ in KERNELS:
            mod = s.load(arts[name].path)
            row = []
            for g in grids:
                best = None
                for _ in range(args.repeat):
                    ev = s.submit(mod, {'x_ptr': x, 'y_ptr': y}, grid=(g, 1, 1))
                    s.wait(ev)
                    c = ev.device_cycles
                    best = c if best is None else min(best, c)
                row.append(best)
            print('%-8s ' % name + ' '.join('%-9s' % r for r in row))

if __name__ == '__main__':
    main()
