#!/usr/bin/env python3
"""cone_table.py PERIOD LABEL=ENDPOINTS.csv [LABEL=ENDPOINTS.csv ...] -- the clk3v cone table: for each cone of the vector FPU (and the R-stage registers in front of it) the listed
endpoints (slack < 1.5 ns), the failing ones, the worst slack and the longest path (PERIOD - worst slack) per screen. Markdown on stdout.
Cones (regex on start pin, end pin; first match wins):
  x1      end u_fma_x/g_c1.q_reg                      first FMA stage (multiplier, select, alignment)
  cvt0    end u_cvt/p0_                               converter stage 0
  cvt1    start u_cvt/p0_, end dly_v_reg / cvt_q_reg  converter stage 1
  cd      start g_c1.q_reg, end g_c3.q_reg            FMA stage C + D
  e       start g_c3.q_reg, end w_vdata_reg           FMA stage E and the writeback mux
  rstage  end x_v[abc]_f_reg|of_d[012]_reg|a_c|b_c|c_c|ma_r|mb_r|cvt_xl|cvt_ml|cvt_fl|x1 flag / control copies
  vfpu    any other endpoint inside u_vfpu
  tile    every listed endpoint
Domain: OOC routed tile screens with 2.5 ns port delays (the inputs' own runs)."""
import csv, re, sys
per = float(sys.argv[1])
runs = [a.split('=', 1) for a in sys.argv[2:]]
cones = [
    ('x1', lambda s, e: re.search(r'u_fma_x/g_c1\.q_reg', e)),
    ('cvt0', lambda s, e: re.search(r'u_cvt/p0_', e)),
    ('cvt1', lambda s, e: re.search(r'u_cvt/p0_', s) and re.search(r'dly_v_reg|cvt_q_reg', e)),
    ('cd', lambda s, e: re.search(r'g_c1\.q_reg', s) and re.search(r'g_c3\.q_reg', e)),
    ('e', lambda s, e: re.search(r'g_c3\.q_reg', s) and re.search(r'w_vdata_reg', e)),
    ('rstage', lambda s, e: re.search(r'(x_v[abc]_f_reg|of_d[012]_reg|u_ab/(a_c|b_c|c_c|ma_r|mb_r|a_e0_q|a_fz_q|a_ff_q|b_e0_q|b_fz_q|b_ff_q|c_e0_q|c_fz_q|c_ff_q|add_q|mul_q|sub_q|monly_q|kab_m_q)|cvt_xl_reg|cvt_ml_reg|cvt_fl_reg)', e)),
    ('vfpu', lambda s, e: 'u_vfpu' in e),
]
order = ['x1', 'cvt0', 'cvt1', 'cd', 'e', 'rstage', 'vfpu']
res = {}
for lab, f in runs:
    rows = list(csv.DictReader(open(f)))
    acc = {c: [0, 0, 9.0] for c in order + ['tile']}
    for r in rows:
        s = float(r['slack'])
        keys = ['tile']
        for c, m in cones:
            if m(r['start'], r['end']):
                keys.append(c); break
        for k in keys:
            a = acc[k]; a[0] += 1; a[1] += (s < 0); a[2] = min(a[2], s)
    res[lab] = acc
print('| cone | ' + ' | '.join(f'{lab}: listed / failing / worst (longest)' for lab, _ in runs) + ' |')
print('|---|' + '---|' * len(runs))
for c in order + ['tile']:
    cells = []
    for lab, _ in runs:
        a = res[lab][c]
        cells.append('-' if a[0] == 0 else f'{a[0]} / {a[1]} / {a[2]:+.3f} ({per - a[2]:.2f} ns)')
    print(f'| {c} | ' + ' | '.join(cells) + ' |')
