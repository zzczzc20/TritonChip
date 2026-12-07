#!/usr/bin/env python3
"""cmp_col.py BASE.json CAND.json [-v] : device-cycle ratio per point of two collected TLM (or sim) result files (tools/r42/kfuse_speed_collect.py format).
Domain of the numbers: whatever produced the files (SystemC/TLM model here); prints base, cand, base/cand and the geometric mean."""
import json, math, sys
a, b = (json.load(open(f))['points'] for f in sys.argv[1:3])
rows = []
for k in sorted(a):
    if k in b and a[k].get('device_cycles') and b[k].get('device_cycles'):
        ca, cb = a[k]['device_cycles'], b[k]['device_cycles']
        rows.append((k, ca, cb, ca / cb))
        print(f'{k:56s} {ca:>12d} {cb:>12d} {ca / cb:6.3f}  err {a[k].get("max_rel_err")} -> {b[k].get("max_rel_err")}')
        if '-v' in sys.argv:
            for c in ('matrix_engine_busy_cycles', 'dependency_wait_cycles', 'barrier_sleep_cycles', 'instructions', 'lsu_wait_cycles'):
                print(f'    {c:30s} {a[k]["counters_total"].get(c)} -> {b[k]["counters_total"].get(c)}')
if rows:
    print('geomean base/cand', math.exp(sum(math.log(r[3]) for r in rows) / len(rows)))
