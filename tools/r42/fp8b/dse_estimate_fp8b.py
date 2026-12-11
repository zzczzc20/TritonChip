#!/usr/bin/env python3
"""Effect of the fp8b compiler changes on the 145 board points by the DSE rule (domain: MODEL applied to board cycles; not a measurement of the new code).

    dse_estimate_fp8b.py --board TGZ [TGZ ...] --base BASE.json --new NEW.json [--composite-kb 16] [--other-ratio 1.0]

BASE / NEW: collected TLM results (tools/r42/kfuse_speed_collect.py format, l2.cfg: link-2 engine, 135 MHz, 3 cores) of the unchanged and the changed tree on the
proxies op.fp8_linear/xl/fp8-m{16,1}-k{512,1024}-n1536. The kernel's time per program is c1 + Kb * c2 (Kb = K / 128 blocks: c1 = prologue, epilogue and the
fixed part of a stripe, c2 = one block of a stripe), fitted per tree from the two K of the proxy, separately for M >= 16 and M = 1; rho(Kb) = fit_base(Kb) /
fit_new(Kb). A launch of `w8a8_block_dynamic_fp8_matmul_kernel` of a point is scaled by 1 / rho(Kb of that point) (fp8_linear: K from the point id; the composites:
--composite-kb, the hidden size of their projections); every other launch keeps its board cycles. Geometric mean over the 145 points of the round-4 comparison, cycles."""
import argparse, json, math, re, sys, tarfile
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'fp8'))
from dse_estimate_fp8 import board_records, m_class      # noqa: E402


def fit(col, m, n=1536, ks=(512, 1024)):
    """(c1, c2) with cycles = c1 + Kb * c2 from the proxies of one M at the two K."""
    ys = [col[f'op.fp8_linear/xl/fp8-m{m}-k{k}-n{n}']['device_cycles'] for k in ks]
    xs = [k // 128 for k in ks]
    c2 = (ys[1] - ys[0]) / (xs[1] - xs[0])
    return ys[0] - xs[0] * c2, c2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--board', nargs='+', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--new', required=True)
    ap.add_argument('--m16', type=int, default=16, help='the M >= 16 proxy')
    ap.add_argument('--composite-kb', type=int, default=16)
    ap.add_argument('--other-ratio', type=float, default=1.0)
    ap.add_argument('--rho-aq', type=float, default=1.0, help='act-quant kernel ratio (unchanged by this worker)')
    a = ap.parse_args()
    cb, cn = (json.load(open(f))['points'] for f in (a.base, a.new))
    fits = {16: (fit(cb, a.m16), fit(cn, a.m16)), 1: (fit(cb, 1), fit(cn, 1))}
    for cls, (fb, fnw) in fits.items():
        print(f'M class {cls}: base c1 {fb[0]:.0f} c2 {fb[1]:.0f}   new c1 {fnw[0]:.0f} c2 {fnw[1]:.0f}   rho(Kb=16) {(fb[0] + 16 * fb[1]) / (fnw[0] + 16 * fnw[1]):.4f}  rho(Kb=48) {(fb[0] + 48 * fb[1]) / (fnw[0] + 48 * fnw[1]):.4f}')

    def rho(cls, kb):
        fb, fnw = fits[cls]
        return (fb[0] + kb * fb[1]) / (fnw[0] + kb * fnw[1])
    recs = board_records(a.board)
    rows = []
    for pid, r in sorted(recs.items()):
        base = r['timings']['device-cycles-serial-grid']['median']
        launches = (r.get('time') or {}).get('per_launch') or []
        total = sum(l['cycles'] for l in launches) or base
        mk = re.search(r'-k(\d+)', pid)
        kb = int(mk.group(1)) // 128 if (pid.startswith('op.fp8_linear/') and mk) else a.composite_kb
        new, fp8c = 0.0, 0.0
        for l in launches:
            k, c = l['kernel'], l['cycles']
            if k == 'w8a8_block_dynamic_fp8_matmul_kernel':
                new += c / rho(m_class(pid), kb); fp8c += c
            elif k == '_fp8_act_quant_kernel':
                new += c / a.rho_aq; fp8c += c
            else:
                new += c / a.other_ratio
        rows.append((pid, base, base * new / total, fp8c / total))
    chg = [x for x in rows if x[3] > 0]
    for p, b, n, sh in chg:
        print(f'{p:60s} board {b:>14d} predicted {n:>16.0f} x{b / n:6.3f}  (FP8 kernels {sh * 100:4.1f} % of the launches)')
    g = math.exp(sum(math.log(b / n) for _p, b, n, _s in rows) / len(rows))
    gf = math.exp(sum(math.log(b / n) for _p, b, n, _s in chg) / len(chg)) if chg else 1.0
    print(f'points {len(rows)}, with FP8 kernels {len(chg)} (geometric mean of those {gf:.4f}), geometric mean over the 145: {g:.4f}')


if __name__ == '__main__':
    main()
