#!/usr/bin/env python3
"""R42 tiny worker (domain: board, round-4 records of ab-int4 and the R41 run-3 baseline records; no new measurement).

usage: records_table.py AB_FORMAL.jsonl B41_FORMAL.jsonl OUT_JSON [OUT_MD]
 AB_FORMAL   = <extract of evidence/r42/board/ab-int4/records.tgz>/queue/ab-int4/original/formal.jsonl
 B41_FORMAL  = <extract of evidence/r41/hbm_bw/g4/run3/board/original113_records.tgz>/r3-s2-original-suite/original/formal.jsonl
Per tiny point: launches, per-launch cycles, grids, eta, bound term, R42 and R41 cycles, the cycles ratio, the device-time ratio
(R41 100 MHz, R42 135 MHz), the share of the launch floor (smallest launch in the 145-point records) and the host-gap share
(device-graph-makespan against serial-grid, where recorded).
"""
import json, math, statistics as st, sys

def load(p):
    return {json.loads(l)['point_id']: json.loads(l) for l in open(p)}

def geo(xs):
    xs = list(xs)
    return math.exp(sum(map(math.log, xs)) / len(xs))

ab, b41 = load(sys.argv[1]), load(sys.argv[2])
CLK_A, CLK_B = 135e6, 100e6
allmin = min(x['cycles'] for d in ab.values() for x in d['time'].get('per_launch', []))
rows = []
for pid, d in ab.items():
    if d['tier'] != 'tiny':
        continue
    e = b41[pid]
    ta, tb = d['time'], e['time']
    pla, plb = ta['per_launch'], tb['per_launch']
    cyc = [x['cycles'] for x in pla]
    mk = (d.get('timings', {}).get('device-graph-makespan') or {}).get('median')
    rows.append(dict(
        point=pid, family=d['family'], launches=ta['launches'], r42_cycles=ta['device'], r41_cycles=tb['device'],
        cycles_ratio=tb['device'] / ta['device'], time_ratio=(tb['device'] / CLK_B) / (ta['device'] / CLK_A),
        eta=d.get('eta'), bound_value=d['bound']['value'], bound_binding=d['bound']['binding'],
        bound_terms=d['bound']['terms'],
        floor_share=ta['launches'] * allmin / ta['device'],
        min_launch=min(cyc), max_launch=max(cyc), med_launch=st.median(cyc),
        r42_launches=[(x['kernel'], x['grid'], x['cycles']) for x in pla],
        r41_launches=[(x['kernel'], x['grid'], x['cycles']) for x in plb],
        makespan=mk, makespan_over_serial=(mk / ta['device']) if mk else None))
rows.sort(key=lambda r: r['r42_cycles'])
out = dict(domain='board, round-4 records (ab-int4) vs R41 run-3 records; device-cycles-serial-grid medians; R42 135 MHz, R41 100 MHz',
           smallest_launch_cycles_in_ab_int4=allmin, points=len(rows),
           geo_cycles_ratio=geo(r['cycles_ratio'] for r in rows), geo_time_ratio=geo(r['time_ratio'] for r in rows),
           median_r42_cycles=st.median(r['r42_cycles'] for r in rows), rows=rows)
json.dump(out, open(sys.argv[3], 'w'), indent=1)
if len(sys.argv) > 4:
    with open(sys.argv[4], 'w') as f:
        f.write(f"| point | launches | R42 cyc | R41 cyc | cyc ratio | time ratio | bound (term) | eta | min..max launch | floor share | makespan/serial |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['point']} | {r['launches']} | {r['r42_cycles']} | {r['r41_cycles']} | {r['cycles_ratio']:.2f} | {r['time_ratio']:.2f} | "
                    f"{r['bound_value']:.0f} ({r['bound_binding']}) | {r['eta']:.3f} | {r['min_launch']}..{r['max_launch']} | {r['floor_share']:.2f} | "
                    f"{(r['makespan_over_serial'] or 0):.1f} |\n")
        f.write(f"\ngeomean cycles ratio {out['geo_cycles_ratio']:.3f}, geomean device-time ratio {out['geo_time_ratio']:.3f}, median R42 cycles {out['median_r42_cycles']:.0f}, "
                f"smallest launch in the 113 points {allmin} cycles\n")
print(f"{len(rows)} tiny points, geo cycles ratio {out['geo_cycles_ratio']:.3f}, time ratio {out['geo_time_ratio']:.3f}, floor {allmin}")
