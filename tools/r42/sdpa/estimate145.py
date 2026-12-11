#!/usr/bin/env python3
"""Derived estimate of the 145-point geometric mean from per-point gain factors (domain: derived / model, NOT a measurement).

    estimate145.py GAINS.json [--board-root DIR]

GAINS.json: {point_id: {"gain": cycles_old / cycles_new, "basis": "sim|TLM|derived: ..."}} for the points the change touches;
every other point has gain 1. The round-4 board device times (comparison_merged.json of ab-int4, comparison.json of xl-cand4)
give the 145 speed-ups against R41 (2.778x); the estimate multiplies each touched point's speed-up by its gain and prints the
new geometric mean and the factor exp(sum ln(gain) / 145)."""
import argparse, json, math, os

ap = argparse.ArgumentParser()
ap.add_argument('gains')
ap.add_argument('--board-root', default='/home/ubuntu/TritonChip/evidence/r42/board')
a = ap.parse_args()
gains = json.load(open(a.gains))
rows = {}
for f in ('ab-int4/comparison_merged.json', 'xl-cand4/comparison.json'):
    for r in json.load(open(os.path.join(a.board_root, f)))['rows']:
        rows[r['point']] = r['old_seconds'] / r['new_seconds']
assert len(rows) == 145, len(rows)
base = math.exp(sum(math.log(v) for v in rows.values()) / 145)
new = math.exp(sum(math.log(v * gains.get(p, {}).get('gain', 1.0)) for p, v in rows.items()) / 145)
unknown = [p for p in gains if p not in rows]
print('round-4 board geomean (device time, 145 points): %.4f' % base)
print('with the gains of %d points: %.4f   factor %.4f' % (sum(1 for p in gains if p in rows), new, new / base))
for p, g in sorted(gains.items(), key=lambda kv: -kv[1]['gain']):
    print('  %-62s gain %7.3f  speed-up %7.3f -> %7.3f  %s' % (p, g['gain'], rows.get(p, float('nan')),
          rows.get(p, float('nan')) * g['gain'], g.get('basis', '')))
if unknown:
    print('UNKNOWN POINTS', unknown)
