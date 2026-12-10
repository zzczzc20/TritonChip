#!/usr/bin/env python3
"""usage: sim_cmp.py BASEDIR MERGEDDIR   per-point table of two sim_points.sh output directories (one jsonl per point).
Columns: status, max_rel_err (all digits) and tolerance, device cycles, ratio base/merged (>1: merged faster), flags."""
import glob
import json
import os
import sys


def load(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, '*.jsonl'))):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                out[r['point_id']] = r
    return out


def cell(r):
    if r is None:
        return None
    t = r.get('time') or {}
    c = r.get('correctness') or {}
    return dict(status=r['status'], cycles=t.get('device'), err=c.get('max_rel_err'), tol=c.get('tol'),
                launches=t.get('launches'), problem=(r.get('problems') or [''])[0][:80])


b, m = load(sys.argv[1]), load(sys.argv[2])
print('| point | base status | merged status | base max_rel_err | merged max_rel_err | tol | base cycles | merged cycles | base/merged | flag |')
print('|---|---|---|---|---|---|---|---|---|---|')
for pid in sorted(set(b) | set(m)):
    cb, cm = cell(b.get(pid)), cell(m.get(pid))
    g = lambda c, k: '-' if c is None or c[k] is None else c[k]
    ratio, flag = '-', []
    if cb and cm and cb['cycles'] and cm['cycles']:
        ratio = f'{cb["cycles"] / cm["cycles"]:.4f}'
        if cm['cycles'] > cb['cycles'] * 1.02:
            flag.append('MERGED >2% SLOWER')
    for name, c in (('base', cb), ('merged', cm)):
        if c and c['status'] != 'pass':
            flag.append(f'{name} {c["status"]}: {c["problem"]}')
    if cb and cm and cb['err'] is not None and cm['err'] is not None and cb['err'] != cm['err']:
        flag.append('err differs')
    print(f'| {pid} | {g(cb, "status")} | {g(cm, "status")} | {g(cb, "err")} | {g(cm, "err")} | {g(cm, "tol")} | '
          f'{g(cb, "cycles")} | {g(cm, "cycles")} | {ratio} | {"; ".join(flag)} |')
