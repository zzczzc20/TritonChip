#!/usr/bin/env python3
"""tlm_table.py BASE.json[.gz] CAND.json[.gz] ... -- geometric-mean ratio of device_cycles (candidate / base) of TLM collections (kfuse_speed_tlm_run.py output:
'points' -> device_cycles) over the points all of them completed. Domain: SystemC/TLM model, tiny27 point list."""
import gzip, json, math, sys

def load(f):
    return json.load(gzip.open(f) if f.endswith('.gz') else open(f))['points']

def cyc(p):
    return p.get('device_cycles') if p.get('status') == 'pass' else None

base = load(sys.argv[1])
print(f'{"config":40s} {"points":>6s} {"cycles ratio (geomean, cand/base)":>34s} {"sum ratio":>10s}')
for f in sys.argv[2:]:
    c = load(f)
    r = [(cyc(c[k]) / cyc(base[k]), cyc(base[k]), cyc(c[k])) for k in base if k in c and cyc(base[k]) and cyc(c[k])]
    g = math.exp(sum(math.log(x[0]) for x in r) / len(r))
    print(f'{f.split("/")[-1]:40s} {len(r):6d} {g:34.4f} {sum(x[2] for x in r) / sum(x[1] for x in r):10.4f}')
