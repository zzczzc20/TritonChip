#!/usr/bin/env python3
"""txf_cones.py ENDPOINTS.csv PERIOD [UNIT=u_core/u_txf] -- the routed tile screen's endpoint list (tile_screen_ports.tcl: slack below 1.5 ns, start, end, levels, delay, logic, net) reduced to the
families of one unit: for each (start register family -> end register family) the number of endpoints with a routed path above 0 / 5.0 / 5.2 / 5.6 ns of the period, the worst slack, the longest path
(PERIOD - slack), the maximum levels and the cell (logic) delay of the worst. Domain: OOC routed tile screen with port delays (the delays are in the run's name). Markdown on stdout."""
import collections, csv, re, sys
f, per = sys.argv[1], float(sys.argv[2])
unit = sys.argv[3] if len(sys.argv) > 3 else 'u_core/u_txf'
rows = list(csv.DictReader(open(f)))
def fam(p):
    p = re.sub(r'\[\d+\]', '[]', p)
    p = re.sub(r'_rep(__\d+)?', '', p)
    p = re.sub(r'_reg(__\d+)*(_\d+)*', '_reg', p)
    return p.split('/')[-2] if p.count('/') >= 1 else p
def inunit(p): return p.startswith(unit + '/')
sel = [r for r in rows if inunit(r['end'])]
print(f'{len(sel)} endpoints of {unit} with slack < 1.5 ns at {per} ns; worst slack {min(float(r["slack"]) for r in sel):+.3f}; longest routed path {max(per - float(r["slack"]) for r in sel):.2f} ns')
print(f'  failing (slack < 0): {sum(1 for r in sel if float(r["slack"]) < 0)}; path above 5.0 / 5.2 / 5.6 / 6.0 ns: ' + ' / '.join(str(sum(1 for r in sel if per - float(r['slack']) > t)) for t in (5.0, 5.2, 5.6, 6.0)))
d = collections.defaultdict(lambda: [0, 9.0, 0, 0.0, 0.0])
for r in sel:
    k = (fam(r['start']), fam(r['end']))
    e = d[k]; e[0] += 1
    s = float(r['slack'])
    if s < e[1]: e[1] = s; e[2] = int(r['levels']); e[3] = float(r['logic']); e[4] = float(r['net'])
print('\n| endpoints | worst slack | longest path | levels | cell delay | net | start -> end |\n|--:|--:|--:|--:|--:|--:|---|')
for k, e in sorted(d.items(), key=lambda kv: kv[1][1])[:30]:
    print(f'| {e[0]} | {e[1]:+.3f} | {per - e[1]:.2f} | {e[2]} | {e[3]:.2f} | {e[4]:.2f} | {k[0]} -> {k[1]} |')
