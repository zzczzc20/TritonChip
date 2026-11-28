#!/usr/bin/env python3
"""port_screen_report.py ENDPOINTS.csv PERIOD -- report of a tile screen run with tools/r42/clk2/tile_screen_ports.tcl (delays on the tile ports): failing endpoints by kind
(register -> register, input port -> register, register -> output port, input -> output), the failing port groups and the largest failing register families. Markdown on stdout.
Domain: OOC routed tile screen with port delays (the delay values are in the run's name / report)."""
import collections, csv, re, sys

f, per = sys.argv[1], float(sys.argv[2])
rows = list(csv.DictReader(open(f)))

def isport(p):
    return '/' not in p.replace('[', '')

def unit(pin):
    p = pin.split('/')
    if p[0] == 'u_core':
        return 'u_core/' + (p[1] if len(p) > 3 else '(core own)')
    return p[0] if len(p) > 2 else '(port)'

def bus(p):
    return re.sub(r'\[\d+\]', '[]', p)

fail = [r for r in rows if float(r['slack']) < 0]
kind = collections.Counter(); kw = {}
for r in fail:
    k = ('port' if isport(r['start']) else 'reg') + ' -> ' + ('port' if isport(r['end']) else 'reg')
    kind[k] += 1; kw[k] = min(kw.get(k, 9), float(r['slack']))
print(f'{len(fail)} failing of {len(rows)} listed endpoints (slack < 1.5 ns) at {per} ns; worst {min(float(r["slack"]) for r in rows):+.3f} ns\n')
print('| kind | failing | worst slack |\n|---|--:|--:|')
for k, n in kind.most_common():
    print(f'| {k} | {n} | {kw[k]:+.3f} |')
g = collections.defaultdict(lambda: [0, 9.0])
for r in fail:
    a, b = isport(r['start']), isport(r['end'])
    if not (a or b):
        continue
    key = (bus(r['start']) if a else unit(r['start']), bus(r['end']) if b else unit(r['end']))
    v = g[key]; v[0] += 1; v[1] = min(v[1], float(r['slack']))
print('\nFailing port groups:\n\n| failing | worst slack | start | end |\n|--:|--:|---|---|')
for (a, b), v in sorted(g.items(), key=lambda kv: -kv[1][0])[:20]:
    print(f'| {v[0]} | {v[1]:+.3f} | {a} | {b} |')
c = collections.Counter(); w = {}
for r in fail:
    if isport(r['start']) or isport(r['end']):
        continue
    k = (bus(r['start'].rsplit('/', 1)[0])[-70:], bus(r['end'].rsplit('/', 1)[0])[-70:])
    c[k] += 1; w[k] = min(w.get(k, 9), float(r['slack']))
print('\nLargest failing register families:\n\n| failing | worst slack | start | end |\n|--:|--:|---|---|')
for k, n in c.most_common(16):
    print(f'| {n} | {w[k]:+.3f} | {k[0]} | {k[1]} |')
