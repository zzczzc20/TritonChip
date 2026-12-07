#!/usr/bin/env python3
"""Effect of the FP8 compiler changes on the 145 board points by the DSE rule (domain: MODEL applied to board cycles; not a measurement of the new code).

    dse_estimate_fp8.py --board TGZ [TGZ ...] --rho16 R --rho1 R --rho-aq R [--other-ratio R]

Every point's launches come from the round-4 board record (cycles per launch, 135 MHz, link-2 image). A launch of `w8a8_block_dynamic_fp8_matmul_kernel` is
scaled by 1 / rho16 (M >= 16: fp8_linear M >= 16 and the prefill composites) or 1 / rho1 (M = 1: fp8_linear m1 and the decode composites), a launch of
`_fp8_act_quant_kernel` by 1 / rho_aq; every other launch keeps its board cycles (--other-ratio, default 1.0, credits all other kernels with that ratio: the
changes of value numbering / loop hoisting / scheduler rung that touch them are NOT credited unless asked). rho = model cycles of the unchanged tree / model
cycles of the new tree, TLM `l2.cfg` (link-2 engine, 135 MHz, 3 cores) on proxies of the same kernels (tools/r42/fp8/points.py, cmp_col.py output).
The geometric mean is over the 145 points of the round-4 comparison, in cycles (the clock cancels)."""
import argparse, json, math, tarfile


def board_records(tgzs):
    out = {}
    for tgz in tgzs:
        with tarfile.open(tgz) as tf:
            for m in tf.getmembers():
                if m.name.endswith('formal.jsonl') and 'identity' not in m.name:
                    for line in tf.extractfile(m).read().decode().splitlines():
                        r = json.loads(line)
                        t = (r.get('timings') or {}).get('device-cycles-serial-grid') or {}
                        if t.get('median'):
                            out[r['point_id']] = r      # later archives (the repeat) win
    return out


def m_class(pid):
    """1 for the single-token (decode) points, 16 for the rest."""
    if pid.startswith('op.fp8_linear/'):
        return 1 if '-m1-' in pid else 16
    return 1 if 'decode' in pid else 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--board', nargs='+', required=True)
    ap.add_argument('--rho16', type=float, required=True)
    ap.add_argument('--rho1', type=float, required=True)
    ap.add_argument('--rho-aq', type=float, required=True)
    ap.add_argument('--other-ratio', type=float, default=1.0)
    a = ap.parse_args()
    recs = board_records(a.board)
    rows = []
    for pid, r in sorted(recs.items()):
        base = r['timings']['device-cycles-serial-grid']['median']
        launches = (r.get('time') or {}).get('per_launch') or []
        total = sum(l['cycles'] for l in launches) or base
        new, fp8c = 0.0, 0.0
        for l in launches:
            k, c = l['kernel'], l['cycles']
            if k == 'w8a8_block_dynamic_fp8_matmul_kernel':
                new += c / (a.rho16 if m_class(pid) == 16 else a.rho1); fp8c += c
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
