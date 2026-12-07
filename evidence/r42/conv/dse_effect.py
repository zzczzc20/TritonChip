#!/usr/bin/env python3
"""DSE-rule estimate of the 145-point geometric-mean effect of the conv lowering (domain: model).

    pred_board_cycles(point) = board_cycles(round 4) x m(candidate) / m(reference)       (m = TLM cycles, dse_base.cfg)
    geomean factor over the 145 points = exp( mean over the 8 touched points of ln(m_ref / m_cand) x 8 / 145 )

Reads TLM `col/*.json` (ref, cand) and the board per-point cycles (board_table.txt of this directory)."""
import json, math, re, sys
ref, cand = (json.load(open(f))['points'] for f in sys.argv[1:3])
board = {}
for line in open('board_table.txt'):
    m = re.match(r'(\S+)\s+total (\d+) cycles', line)
    if m:
        board[m.group(1)] = int(m.group(2))
rows, logs = [], []
for pid in sorted(ref):
    if pid not in cand or ref[pid]['status'] != 'pass' or cand[pid]['status'] != 'pass':
        print('MISSING', pid); continue
    r, c = ref[pid]['device_cycles'], cand[pid]['device_cycles']
    b = board[pid]
    pred = b * c / r
    rows.append((pid, b, r, c, r / c, pred, b / pred))
    logs.append(math.log(r / c))
print(f"{'point':50s} {'board':>12s} {'TLM ref':>12s} {'TLM cand':>12s} {'TLM ratio':>9s} {'pred board':>12s}")
for pid, b, r, c, q, pred, _ in rows:
    print(f"{pid:50s} {b:12d} {r:12d} {c:12d} {q:9.3f} {pred:12.0f}")
n = len(logs)
print(f"points {n}; geometric mean TLM ratio over them {math.exp(sum(logs)/n):.3f}; factor on the 145-point geomean {math.exp(sum(logs)/145):.4f}")
