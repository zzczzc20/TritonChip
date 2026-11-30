#!/usr/bin/env python3
"""screen_compare.py PERIOD NAME=DIR [NAME=DIR ...] -- before / after table of routed tile screens made with tools/r42/clk2/tile_screen_ports.tcl (2.5 ns on every port): for each run (DIR holds
endpoints.csv, timing_routed.rpt, utilization_routed.rpt): WNS / TNS / failing endpoints from the timing summary, endpoints and failing endpoints of the listing (slack < 1.5 ns), the longest routed path
(PERIOD - worst slack) overall, for register -> register paths and for u_core/u_txf endpoints, the number of u_txf endpoints above 5.0 / 5.2 / 5.6 ns, and LUT / FF / DSP of the routed design.
Domain: OOC routed tile screen with port delays. Markdown on stdout."""
import csv, os, re, sys
per = float(sys.argv[1])
runs = [a.split('=', 1) for a in sys.argv[2:]]
def isport(p): return '/' not in p.replace('[', '')
def first(pat, text, grp=1, cast=float, default=None):
    m = re.search(pat, text, re.M)
    return cast(m.group(grp)) if m else default
cols = []
for name, d in runs:
    rows = list(csv.DictReader(open(os.path.join(d, 'endpoints.csv'))))
    t = open(os.path.join(d, 'timing_routed.rpt')).read()
    u = open(os.path.join(d, 'utilization_routed.rpt')).read()
    m = re.search(r'WNS\(ns\)\s+TNS\(ns\).*?\n\s*-+.*?\n\s*(-?[\d.]+)\s+(-?[\d.]+)\s+(\d+)\s+(\d+)', t, re.S)
    wns, tns, nfail, nend = (m.group(1), m.group(2), m.group(3), m.group(4)) if m else ('?', '?', '?', '?')
    sl = lambda r: float(r['slack'])
    rr = [r for r in rows if not isport(r['start']) and not isport(r['end'])]
    tx = [r for r in rows if r['end'].startswith('u_core/u_txf/')]
    lut = first(r'\|\s*CLB LUTs\*?\s*\|\s*(\d+)', u, cast=int); ff = first(r'\|\s*CLB Registers\s*\|\s*(\d+)', u, cast=int)
    dsp = first(r'\|\s*DSPs\s*\|\s*(\d+)', u, cast=int)
    cols.append((name, [
        ('WNS / TNS (ns)', f'{wns} / {tns}'), ('failing endpoints (summary)', f'{nfail} of {nend}'),
        ('listed endpoints (slack < 1.5) / failing', f'{len(rows)} / {sum(1 for r in rows if sl(r) < 0)}'),
        ('longest routed path, all (ns)', f'{per - min(sl(r) for r in rows):.2f}'),
        ('longest routed path, reg -> reg (ns)', f'{per - min(sl(r) for r in rr):.2f}'),
        ('u_txf endpoints listed / failing', f'{len(tx)} / {sum(1 for r in tx if sl(r) < 0)}'),
        ('u_txf longest path (ns)', f'{per - min(sl(r) for r in tx):.2f}' if tx else '-'),
        ('u_txf endpoints with a path above 5.0 / 5.2 / 5.6 ns', ' / '.join(str(sum(1 for r in tx if per - sl(r) > x)) for x in (5.0, 5.2, 5.6))),
        ('CLB LUT / CLB FF / DSP (routed)', f'{lut} / {ff} / {dsp}')]))
print('| quantity | ' + ' | '.join(c[0] for c in cols) + ' |')
print('|---|' + '---|' * len(cols))
for i in range(len(cols[0][1])):
    print(f'| {cols[0][1][i][0]} | ' + ' | '.join(c[1][i][1] for c in cols) + ' |')
