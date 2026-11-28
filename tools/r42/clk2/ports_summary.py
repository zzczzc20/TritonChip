#!/usr/bin/env python3
"""ports_summary.py DIR PERIOD -- summarise tile_ports.tcl output (DIR/to_ports.csv, DIR/from_ports.csv): arrival time at the tile outputs (output delay 0) per start unit and port
bus, and the latest-arriving inputs per port and end unit (input delay 0). Markdown on stdout. Domain: OOC routed tile checkpoint."""
import collections, csv, re, sys

d, per = sys.argv[1], float(sys.argv[2])

def unit(pin):
    p = pin.split('/')
    if p[0] == 'u_core':
        return 'u_core/' + (p[1] if len(p) > 3 else '(core own)')
    return p[0] if len(p) > 2 else '(tile own)'

def bus(p):
    return re.sub(r'\[\d+\]', '[]', p)

rows = list(csv.DictReader(open(f'{d}/to_ports.csv')))
g = collections.defaultdict(lambda: [0, 0.0, 99, 0])
for r in rows:
    a = per - float(r['slack'])
    k = (unit(r['start']), bus(r['end']))
    v = g[k]; v[0] += 1
    if a > v[1]:
        v[1] = a; v[3] = int(r['levels'] or 0)
print(f'Paths from a register to a tile output port ({len(rows)} outputs reached), arrival with output delay 0, grouped by start unit and port bus; arrival above 3 ns:\n')
print('| arrival (ns) | levels | bits | start unit | port |')
print('|--:|--:|--:|---|---|')
for (u, p), v in sorted(g.items(), key=lambda kv: -kv[1][1]):
    if v[1] > 3.0:
        print(f'| {v[1]:.2f} | {v[3]} | {v[0]} | {u} | {p} |')
rows = list(csv.DictReader(open(f'{d}/from_ports.csv')))
g = collections.defaultdict(lambda: [0, 99.0])
for r in rows:
    k = (bus(r['start']), unit(r['end']))
    v = g[k]; v[0] += 1; v[1] = min(v[1], float(r['slack']))
print(f'\nPaths from a tile input port to a register ({len(rows)} endpoints listed, the 50,000 worst), arrival with input delay 0 (latest 10 groups):\n')
print('| arrival (ns) | endpoints | port | end unit |')
print('|--:|--:|---|---|')
for (p, u), v in sorted(g.items(), key=lambda kv: kv[1][1])[:10]:
    print(f'| {per - v[1]:.2f} | {v[0]} | {p} | {u} |')
