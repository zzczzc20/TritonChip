#!/usr/bin/env python3
"""Effect of the transposed-weight pre-copy on the 145 board points, by the DSE rule (domain: MODEL applied to board cycles; nothing here is a measurement of the new code).

    dse_estimate.py --board TGZ [TGZ ...] --audit-off DIR --audit-on DIR --ratios ratios.json [--copy-cpe C] [--ref-comparison combined.json]

For every point and every launch of its round-4 board record (cycles per launch, 135 MHz, link-2 image) the kernel of the launch is looked up in the
audit of the unchanged tree (`--audit-off`: kernels compiled with TNCA_GEMM_PREPACK=0, TTIR constants M, N, K and the B strides) and in the audit of the new tree
(`--audit-on`): a launch whose kernel the new tree replaces by a copy kernel plus an NN template is a changed GEMM. Its predicted cycles are

    board_cycles * rho(class) + copy_cycles          rho = (model cycles of the NN template) / (model cycles of the transposed-B template) at the
                                                     same M and K (N reduced, class in ratios.json), copy_cycles = N*K * copy_cpe

(the DSE rule `pred = board x m(candidate) / m(reference)` applied to the template; the copy term is the model's copy cost per weight element, or a multiple of
it). Launches that are not changed keep their board cycles. The geometric mean effect is computed over the 145 points of the round-4 comparison.
Everything that enters is read from files; the proxy ratios are results of tools/r42/nt/nt_tlm.sh runs (evidence/r42/nt/tlm/)."""
import argparse, json, math, re, sys, tarfile
from pathlib import Path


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


def kernels_of(audit_dir, pid):
    """{kernel name: (sha256 of its assembly, constants M N K stride_bk stride_bn of its TTIR)} of one audited point."""
    import hashlib
    d = Path(audit_dir) / pid.replace('/', '_')
    info = {}
    for ttir in d.glob('*/*.ttir'):
        if '.opt.' in ttir.name or '.inlined.' in ttir.name:
            continue
        name = ttir.name[:-len('.ttir')]
        asm = ttir.with_name(name + '.s')
        text = ttir.read_text()
        c = {k: int(v) for k, v in re.findall(r'%(M|N|K|stride_bk|stride_bn) = arith.constant (\d+) : i32', text)}
        info[name] = (hashlib.sha256(asm.read_bytes()).hexdigest() if asm.exists() else None, c)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--board', nargs='+', required=True)
    ap.add_argument('--audit-off', required=True)
    ap.add_argument('--audit-on', required=True)
    ap.add_argument('--ratios', required=True)
    ap.add_argument('--copy-cpe', type=float, required=True, help='copy cycles per weight element')
    ap.add_argument('--out')
    a = ap.parse_args()
    ratios = json.load(open(a.ratios))          # {"classes": [{"m":..,"k":..,"rho":..,"label":..}]}
    recs = board_records(a.board)
    rows = []
    for pid, r in sorted(recs.items()):
        base = (r['timings']['device-cycles-serial-grid']['median'])
        launches = (r.get('time') or {}).get('per_launch') or []
        off, on = kernels_of(a.audit_off, pid), kernels_of(a.audit_on, pid)
        on_shas = {v[0] for v in on.values()}
        changed = [n for n, v in off.items() if v[0] not in on_shas]
        if not changed:
            rows.append((pid, base, base, []))
            continue
        new, notes = 0.0, []
        for l in launches:
            n, cyc = l['kernel'], l['cycles']
            if n in changed:
                c = off[n][1]
                m, nn, k = c['M'], c['N'], c['K']
                cls = min(ratios['classes'], key=lambda x: (abs(math.log(x['k'] / k)), abs(math.log(x['m'] / m))))
                new += cyc * cls['rho'] + nn * k * a.copy_cpe
                notes.append(f"{n[:40]} M{m} N{nn} K{k} rho {cls['rho']:.3f} ({cls['label']})")
            else:
                new += cyc
        # launches the record lists are the whole point; scale to the recorded point total
        total = sum(l['cycles'] for l in launches) or base
        rows.append((pid, base, base * new / total, notes))
    chg = [(p, b, n, nt) for p, b, n, nt in rows if nt]
    for p, b, n, nt in chg:
        print(f'{p:62s} board {b:>13d}  predicted {n:>15.0f}  x{b / n:6.3f}')
        for t in nt[:3]:
            print('      ', t)
    g = math.exp(sum(math.log(b / n) for _p, b, n, _nt in rows) / len(rows))
    print(f'points {len(rows)}, changed {len(chg)}, geometric mean speedup of the 145 (cycles) {g:.4f}')


if __name__ == '__main__':
    main()
