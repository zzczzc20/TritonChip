#!/usr/bin/env python3
"""R42 tiny worker (domain: sim, single-core RTL stand-in): per-point cycle table, candidate against the unchanged head.

usage: cmp_table.py BASE.jsonl [BASE2.jsonl ...] -- CAND.jsonl [CAND2.jsonl ...] [--md OUT.md] [--json OUT.json]
Each side: the union of its files (last record of a point wins). Prints per point: head cycles, candidate cycles, ratio head/cand (>1 = faster), status,
max_rel_err of both (equal to all digits = bit-identical outputs for these checks), launches; geomean of ratios, points slower by more than 2 %.
"""
import json, math, sys

def load(files):
    d = {}
    for f in files:
        for l in open(f):
            l = l.strip()
            if l:
                r = json.loads(l); d[r['point_id']] = r
    return d

a = sys.argv[1:]
i = a.index('--')
base_f = [x for x in a[:i]]
rest = a[i + 1:]
md = rest[rest.index('--md') + 1] if '--md' in rest else None
js = rest[rest.index('--json') + 1] if '--json' in rest else None
cand_f = [x for x in rest if not x.startswith('--') and x not in (md, js)]
B, C = load(base_f), load(cand_f)
rows = []
for p in sorted(set(B) | set(C)):
    b, c = B.get(p), C.get(p)
    cb = b['time']['device'] if b and b.get('status') == 'pass' else None
    cc = c['time']['device'] if c and c.get('status') == 'pass' else None
    eb = (b or {}).get('correctness', {}).get('max_rel_err')
    ec = (c or {}).get('correctness', {}).get('max_rel_err')
    rows.append(dict(point=p, base=cb, cand=cc, ratio=(cb / cc if cb and cc else None), base_status=(b or {}).get('status'),
                     cand_status=(c or {}).get('status'), err_base=eb, err_cand=ec, err_equal=(eb == ec),
                     launches=(c or b or {}).get('time', {}).get('launches')))
ok = [r for r in rows if r['ratio']]
g = math.exp(sum(math.log(r['ratio']) for r in ok) / len(ok)) if ok else float('nan')
lines = ['| point | head cyc | cand cyc | head/cand | status head/cand | max_rel_err equal |', '|---|---|---|---|---|---|']
for r in rows:
    lines.append(f"| {r['point']} | {r['base']} | {r['cand']} | {('%.3f' % r['ratio']) if r['ratio'] else '-'} | {r['base_status']}/{r['cand_status']} | {r['err_equal']} |")
slower = [r['point'] for r in ok if r['ratio'] < 0.98]
lines.append('')
lines.append(f"points compared {len(ok)} of {len(rows)}; geomean head/cand {g:.4f}; slower by more than 2 %: {slower or 'none'}; "
             f"numerics differ (max_rel_err): {[r['point'] for r in rows if r['ratio'] and not r['err_equal']] or 'none'}")
print('\n'.join(lines))
if md:
    open(md, 'w').write('\n'.join(lines) + '\n')
if js:
    json.dump(dict(geomean=g, rows=rows), open(js, 'w'), indent=1)
