#!/usr/bin/env python3
"""R42 round 6 (fp8b): integer division / remainder lowering checked on the single-core RTL (domain: sim), through the AOT path
(tnca.aot + Session: dynamic arguments, one artifact, any values), against Python integer arithmetic.

usage: rem_probe.py [--profile P] [--only div|rem|trap]

  div   restoring-division start bit (TNCA_DIV_CLZ): vector `(a + lane * step) // d` and `% d` (u32 and i32), a scalar `a // d`, `a % d` (i32),
        for dividends with 0, 1, 14, 31, 32 significant bits and divisors from 1 to 2^31 - 1, plus a zero divisor (the old result: quotient all
        ones, remainder = dividend).
  rem   `(base + pid * 64 + arange(64)) % N` (four register chunks per program) with `base` and `N` specialised as multiples of 16
        (`tt.divisibility`, the way Triton's JIT does for a launch argument that is one): N from 16 to 4096 including N < 64, base from 0 to
        1e5, two programs; each element against Python's %.
  trap  the same kernel with base = -32 and with N = 0 must fault (TRAP_USER 0xA5A15), not read.
Prints one line per case and `ok` / `FAILED`.
"""
import argparse, os, struct, sys, tempfile
import triton
import triton.language as tl
from tnca import aot
from tnca.runtime import Session

BLOCK = 64


@triton.jit
def k_udiv(O, a, step, d, BLOCK: tl.constexpr):
    lane = tl.arange(0, 16).to(tl.uint32)
    x = a + lane * step
    tl.store(O + lane, x // d)
    tl.store(O + 16 + lane, x % d)


@triton.jit
def k_sdiv(O, a, step, d, BLOCK: tl.constexpr):
    lane = tl.arange(0, 16)
    x = a + lane * step
    tl.store(O + lane, x // d)
    tl.store(O + 16 + lane, x % d)
    tl.store(O + 32, a // d)
    tl.store(O + 33, a % d)


@triton.jit
def k_wrap(O, base, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(O + offs, (base + offs) % N)


def i32(x):
    x &= 0xffffffff
    return x - (1 << 32) if x & 0x80000000 else x


def tdiv(a, d):          # truncating, as arith.divsi / remsi
    q = abs(a) // abs(d)
    q = q if (a < 0) == (d < 0) else -q
    return q, a - q * d


def compile_with_divisibility(fn, sig, names, divisible, tmp, profile, options):
    if os.environ.get('TNCA_KERNEL_DUMP'):
        os.environ['TNCA_DUMP_DIR'] = os.path.join(os.environ.get('PROBE_DUMP', tmp), 'divisible')
    """compile_aot with `tt.divisibility = 16` on the named arguments (ASTSource gets attrs, as the JIT passes them)."""
    from triton.compiler import compiler as C
    orig = C.ASTSource.__init__
    attrs = {(fn.arg_names.index(n),): [['tt.divisibility', 16]] for n in divisible}

    def patched(self, fn_, signature, constexprs=None, attrs_=None):
        orig(self, fn_, signature, constexprs, attrs)
    C.ASTSource.__init__ = patched
    try:
        return aot.compile_aot(fn, signature=sig, constexprs={'BLOCK': BLOCK}, profile=profile, options=options,
                               output=os.path.join(tmp, names + '.tnca'))
    finally:
        C.ASTSource.__init__ = orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', default='core-vrf-sync-v5-x8-g2c4-dp')
    ap.add_argument('--only', default='')
    ap.add_argument('--quick', action='store_true', help='a smaller grid of N and base for the remainder probe')
    ap.add_argument('--index-opt', type=int, default=1, help='the importer option index_opt (default on: the ArchBench path)')
    ap.add_argument('--tiled-pointwise', type=int, default=0, help='0: a 64-wide block is lowered as register chunks (the extended lowering), as the Hub kernel\'s 128-wide index is')
    args = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix='fp8b-rem-')
    bad = 0
    sig_u = {'O': '*u32', 'a': 'u32', 'step': 'u32', 'd': 'u32', 'BLOCK': 'constexpr'}
    sig_s = {'O': '*i32', 'a': 'i32', 'step': 'i32', 'd': 'i32', 'BLOCK': 'constexpr'}
    sig_w = {'O': '*i32', 'base': 'i32', 'N': 'i32', 'BLOCK': 'constexpr'}
    opts = {'index_opt': args.index_opt, 'tiled_pointwise': args.tiled_pointwise}
    art_u = aot.compile_aot(k_udiv, signature=sig_u, constexprs={'BLOCK': BLOCK}, profile=args.profile, options=opts, output=os.path.join(tmp, 'u.tnca'))
    art_s = aot.compile_aot(k_sdiv, signature=sig_s, constexprs={'BLOCK': BLOCK}, profile=args.profile, options=opts, output=os.path.join(tmp, 's.tnca'))
    print('-- compiling wrap(divisible)', flush=True)
    art_w = compile_with_divisibility(k_wrap, sig_w, 'w', ('base', 'N'), tmp, args.profile, opts)
    print('-- compiling wrap(general)', flush=True)
    if os.environ.get('TNCA_KERNEL_DUMP'):
        os.environ['TNCA_DUMP_DIR'] = os.path.join(os.environ.get('PROBE_DUMP', tmp), 'general')
    art_c = aot.compile_aot(k_wrap, signature=sig_w, constexprs={'BLOCK': BLOCK}, profile=args.profile, options=opts, output=os.path.join(tmp, 'c.tnca'))
    for name, art in (('udiv', art_u), ('sdiv', art_s), ('wrap(divisible)', art_w), ('wrap(general)', art_c)):
        print(f"{name}: artifact {os.path.getsize(art.path)} bytes")
    with Session(profile=args.profile) as s:
        mu, ms, mw, mc = (s.load(a.path) for a in (art_u, art_s, art_w, art_c))
        o = s.allocate(4 * 256, name='o')

        def launch(mod, argd, grid=1):
            s.upload(o, struct.pack('<256I', *([0xdeadbeef] * 256)))
            ev = s.submit(mod, dict(argd, O=o), grid=(grid, 1, 1))
            s.wait(ev)
            return ev, list(struct.unpack('<256I', s.download(o, 4 * 256)))

        if args.only in ('', 'div'):
            dividends = [(0, 0), (5, 3), (12415, 1), (0xfffffff0, 1), (0x80000000, 12345), (1 << 20, 4097)]
            divisors = [1, 3, 12288, 0x7fffffff, 0x80000001]
            for a, step in dividends:
                for d in divisors:
                    ev, got = launch(mu, dict(a=a, step=step, d=d))
                    xs = [(a + l * step) & 0xffffffff for l in range(16)]
                    want = [x // d for x in xs] + [x % d for x in xs]
                    ok = got[:32] == want
                    bad += not ok
                    if not ok or d in (1, 12288):
                        print(f"udiv a={a:#x} step={step} d={d:#x}: {'ok' if ok else 'FAILED'}" + ('' if ok else f" got {got[:32]} want {want}"))
            for a, step in dividends:
                for d in (3, 12288, -3, 0x7fffffff):
                    a_s, st_s = i32(a), i32(step)
                    ev, got = launch(ms, dict(a=a_s, step=st_s, d=d))
                    xs = [i32(a_s + l * st_s) for l in range(16)]
                    qr = [tdiv(x, d) for x in xs]
                    want = [i32(q) & 0xffffffff for q, _ in qr] + [i32(r) & 0xffffffff for _, r in qr]
                    sq, sr = tdiv(a_s, d)
                    want += [i32(sq) & 0xffffffff, i32(sr) & 0xffffffff]
                    ok = got[:32] == want[:32] and got[32:34] == want[32:34]
                    bad += not ok
                    if not ok:
                        print(f"sdiv a={a_s} step={st_s} d={d}: FAILED got {got[:34]} want {want}")
            # a zero divisor: the restoring loop's old result (quotient all ones, remainder = dividend), kept
            for a in (0, 5, 0xfffffff0):
                ev, got = launch(mu, dict(a=a, step=1, d=0))
                xs = [(a + l) & 0xffffffff for l in range(16)]
                ok = got[:16] == [0xffffffff] * 16 and got[16:32] == xs
                bad += not ok
                print(f"udiv a={a:#x} d=0: {'ok' if ok else 'FAILED'}" + ('' if ok else f" got {got[:32]}"))
            print('div done')

        if args.only in ('', 'rem'):
            for N in ((16, 48, 112, 272) if args.quick else (16, 48, 64, 112, 192, 272, 4096)):
                for base in ((0, 16, 112, 99984) if args.quick else (0, 16, 112, 4096, 99984)):
                    for name, mod in (('divisible', mw), ('general', mc)):
                        ev, got = launch(mod, dict(base=base, N=N), grid=2)
                        want = [(base + i) % N for i in range(128)]
                        ok = got[:128] == want
                        bad += not ok
                        if not ok:
                            print(f"wrap {name} base={base} N={N}: FAILED got {got[:128]} want {want}")
            print('rem done')

        if args.only in ('', 'trap'):
            for base, N in ((-32, 64), (0, 0), (0x7ffffff0, 64), (-16, 16)):
                s.upload(o, struct.pack('<256I', *([0xdeadbeef] * 256)))
                ev = s.submit(mw, dict(O=o, base=base, N=N), grid=(1, 1, 1))
                try:
                    s.wait(ev)
                except Exception as e:                      # noqa: BLE001  a fault is reported by wait() or by the state
                    print('   wait raised', type(e).__name__, str(e)[:120])
                print(f"trap base={base} N={N}: state={ev.state} {str(getattr(ev, 'error', None) or '')[:160]}")
                bad += ev.state != 'FAILED'
            # the session is still usable and a valid launch still works
            ev, got = launch(mw, dict(base=16, N=48), grid=1)
            ok = got[:64] == [(16 + i) % 48 for i in range(64)]
            bad += not ok
            print('after the faults: a valid launch', 'ok' if ok else 'FAILED')
    print('ok' if not bad else f'FAILED {bad}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
