#!/usr/bin/env python3
"""arm_table.py PERIOD NAME=ENDPOINTS.csv ... -- failing endpoints per tile unit for several routed OOC tile screens side by side (tools/r42/area/tile_screen.tcl
endpoints.csv: every endpoint with slack below 1.5 ns). Per arm and unit: endpoints failing at PERIOD / with a path above 6.2 ns / above 6.67 ns
(path = PERIOD - slack). Markdown on stdout. Domain: OOC routed tile screens (x86 host), no shell, no other tile, no SLR crossing."""
import collections, csv, sys

def unit(pin):
    p = pin.split('/')
    if p[0] == 'u_core':
        return 'u_core/' + (p[1] if len(p) > 3 else '(core own)')
    return p[0] if len(p) > 2 else '(tile own)'

per = float(sys.argv[1])
arms = [a.split('=', 1) for a in sys.argv[2:]]
data = {}
for name, f in arms:
    d = collections.defaultdict(list)
    for r in csv.DictReader(open(f)):
        d[unit(r['end'])].append(float(r['slack']))
    data[name] = d
units = sorted({u for d in data.values() for u in d}, key=lambda u: -max(sum(1 for s in d.get(u, []) if s < 0) for d in data.values()))
print('| unit | ' + ' | '.join(n for n, _ in arms) + ' |')
print('|---|' + '--:|' * len(arms))
for u in units:
    cells = []
    for n, _ in arms:
        sl = data[n].get(u, [])
        f = sum(1 for s in sl if s < 0)
        a = sum(1 for s in sl if per - s > 6.2)
        b = sum(1 for s in sl if per - s > 6.67)
        w = min(sl) if sl else float('nan')
        cells.append(f'{f} / {a} / {b} (WNS {w:+.3f})' if sl else '-')
    print(f'| {u} | ' + ' | '.join(cells) + ' |')
tot = []
for n, _ in arms:
    allsl = [s for l in data[n].values() for s in l]
    tot.append(f'{sum(1 for s in allsl if s < 0)} / {sum(1 for s in allsl if per - s > 6.2)} / {sum(1 for s in allsl if per - s > 6.67)} (WNS {min(allsl):+.3f})')
print('| **tile** | ' + ' | '.join(tot) + ' |')
print('\nCells: failing at %.2f ns / path above 6.2 ns / path above 6.67 ns (worst slack).' % per)
