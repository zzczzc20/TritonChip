#!/usr/bin/env python3
"""wall.py PERIOD LABEL=ENDPOINTS.csv [...] -- what is left of the wall in routed tile screens (tile_screen_ports.tcl endpoints.csv, 2.5 ns on every port):
(1) per unit (second path element under u_core, else first element) the endpoints listed / failing / with a path above 5.6 ns / above 5.9 ns and the worst slack, per run;
(2) for the LAST run the top families (start register group -> end register group, indices removed) by endpoints with a path above 5.6 ns: endpoints, worst slack, levels, logic/net share.
Domain: OOC routed tile screen at PERIOD ns with 2.5 ns port delays (the inputs' own runs)."""
import csv, re, sys, collections
per = float(sys.argv[1]); runs = [a.split('=', 1) for a in sys.argv[2:]]
def unit(pin):
    p = pin.split('/')
    if p[0] == 'u_core': return 'u_core/' + (p[1] if len(p) > 3 else '(core own)')
    return p[0] if len(p) > 2 else '(tile own)'
def norm(p): return re.sub(r'\[\d+\]', '[]', p)
data = {}
for name, f in runs:
    by = collections.defaultdict(list)
    for r in csv.DictReader(open(f)): by[unit(r['end'])].append(r)
    data[name] = by
units = sorted({u for by in data.values() for u in by}, key=lambda u: -sum(1 for by in [data[runs[-1][0]]] for r in by.get(u, []) if per - float(r['slack']) > 5.6))
print('| unit | ' + ' | '.join(f'{n}: failing / >5.6 / >5.9 / worst' for n, _ in runs) + ' |'); print('|---|' + '---|' * len(runs))
for u in units[:22]:
    cells = []
    for n, _ in runs:
        l = data[n].get(u, []); s = [float(r['slack']) for r in l]
        cells.append(f'{sum(1 for x in s if x < 0)} / {sum(1 for x in s if per - x > 5.6)} / {sum(1 for x in s if per - x > 5.9)} / {min(s):+.2f}' if s else '-')
    print(f'| {u} | ' + ' | '.join(cells) + ' |')
n, _ = runs[-1]; c = collections.defaultdict(lambda: [0, 9.0, 0, 0.0, 0.0])
for by in data[n].values():
    for r in by:
        s = float(r['slack'])
        if per - s <= 5.6: continue
        k = (norm(r['start'].rsplit('/', 1)[0])[-70:], norm(r['end'].rsplit('/', 1)[0])[-70:]); d = c[k]
        d[0] += 1; d[1] = min(d[1], s); d[2] = max(d[2], int(r['levels'])); d[3] += float(r['logic']); d[4] += float(r['net'])
print(f'\nTop families of {n}: endpoints with a path above 5.6 ns (slack < {per-5.6:+.1f})\n')
print('| endpoints | worst slack | levels | logic share | start | end |\n|--:|--:|--:|--:|---|---|')
for k, d in sorted(c.items(), key=lambda kv: -kv[1][0])[:30]:
    print(f'| {d[0]} | {d[1]:+.3f} | {d[2]} | {d[3]/(d[3]+d[4]):.0%} | {k[0]} | {k[1]} |')
