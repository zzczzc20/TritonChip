#!/usr/bin/env python3
"""families.py ENDPOINTS.csv PERIOD [PATTERN ...] -- family table of a tile screen (tile_screen_ports.tcl endpoints.csv: every endpoint with slack < 1.5 ns).
Prints the tile totals (listed endpoints, failing, worst slack, longest path = PERIOD - worst slack) and, for each PATTERN (regex on start or end pin), the families
(start register group -> end register group, indices removed): endpoints / failing / worst slack / most logic levels. Default patterns: the vector FPU cones of clk3v
(x1 first stage, converters, stages C+D and E, R-stage operand registers). Domain: OOC routed tile screen with 2.5 ns port delays (as the file's run)."""
import csv, collections, re, sys
f, per = sys.argv[1], float(sys.argv[2])
pats = sys.argv[3:] or [r'u_vfpu/g_fma\[\d+\]\.g_fx\.g_ok\.u_fma_x/g_c1\.q_reg', r'u_cvt/p0_|cvt_q_reg|dly_v_reg', r'g_c3\.q_reg', r'x_v[abc]_f_reg|of_d[012]_reg|ma_r|mb_r']
rows = list(csv.DictReader(open(f)))
slack = [float(r['slack']) for r in rows]
print(f'{len(rows)} listed endpoints (slack < 1.5 ns), {sum(1 for s in slack if s < 0)} failing, worst {min(slack):+.3f} ns, longest path {per - min(slack):.2f} ns at {per} ns\n')
def norm(p): return re.sub(r'\[\d+\]', '[]', re.sub(r'g_fma\[\d+\]', 'g_fma[]', p))
for pat in pats:
    c = collections.defaultdict(lambda: [0, 0, 9.0, 0])
    for r in rows:
        if re.search(pat, r['start']) or re.search(pat, r['end']):
            k = (norm(r['start'].rsplit('/', 1)[0])[-62:], norm(r['end'].rsplit('/', 1)[0])[-62:])
            s = float(r['slack']); d = c[k]
            d[0] += 1; d[1] += (s < 0); d[2] = min(d[2], s); d[3] = max(d[3], int(r['levels']))
    print(f'### pattern {pat}\n\n| endpoints | failing | worst slack | levels | start | end |\n|--:|--:|--:|--:|---|---|')
    for k, d in sorted(c.items(), key=lambda kv: kv[1][2])[:14]:
        print(f'| {d[0]} | {d[1]} | {d[2]:+.3f} | {d[3]} | {k[0]} | {k[1]} |')
    print()
