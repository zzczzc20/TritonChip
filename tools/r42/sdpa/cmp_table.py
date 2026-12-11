#!/usr/bin/env python3
"""cmp_table.py --base B.jsonl [B2.jsonl ...] --cand C.jsonl [...] [--out table.md] : per-point cycle table of two sets of ArchBench
records (the points they have in common), max_rel_err to all digits, status, geometric mean of base/cand, points slower than 2 %."""
import argparse, json, math, glob


def load(files):
    d = {}
    for pat in files:
        for f in glob.glob(pat) or [pat]:
            for l in open(f):
                l = l.strip()
                if l:
                    r = json.loads(l)
                    d[r['point_id']] = r
    return d


ap = argparse.ArgumentParser()
ap.add_argument('--base', nargs='+', required=True)
ap.add_argument('--cand', nargs='+', required=True)
ap.add_argument('--out')
a = ap.parse_args()
B, C = load(a.base), load(a.cand)
rows, lines = [], []
lines.append('| point | status base/cand | base cycles | cand cycles | base/cand | max_rel_err base | max_rel_err cand | tol |')
lines.append('|---|---|---|---|---|---|---|---|')
for p in sorted(set(B) & set(C)):
    b, c = B[p], C[p]
    cb, cc = (b.get('time') or {}).get('device'), (c.get('time') or {}).get('device')
    eb, ec = (b.get('correctness') or {}).get('max_rel_err'), (c.get('correctness') or {}).get('max_rel_err')
    tol = (c.get('correctness') or {}).get('tol')
    ratio = cb / cc if cb and cc else None
    if ratio:
        rows.append((p, ratio))
    lines.append('| %s | %s/%s | %s | %s | %s | %s | %s | %s |' % (p, b['status'], c['status'], cb, cc,
                 '%.3f' % ratio if ratio else '-', eb, ec, tol))
gm = math.exp(sum(math.log(r) for _, r in rows) / len(rows)) if rows else float('nan')
lines.append('')
lines.append('points compared %d; geomean base/cand %.4f; slower by more than 2 %%: %s' % (
    len(rows), gm, ', '.join('%s %.3f' % (p, r) for p, r in rows if r < 0.98) or 'none'))
out = '\n'.join(lines)
print(out)
if a.out:
    open(a.out, 'w').write(out + '\n')
