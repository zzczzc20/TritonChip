#!/usr/bin/env python3
"""tlm_tab.py RUNSDIR... : per point cycles, MAC/cycle, NUCA hits/merges/misses/evictions (sum of homes), dma words, core stall counters (TLM model)."""
import json, glob, sys, os
rows = []
for rd in sys.argv[1:]:
    res = json.load(open(os.path.join(rd, '../results.json'))) if os.path.exists(os.path.join(rd, '../results.json')) else None
    for d in sorted(glob.glob(os.path.join(rd, '*'))):
        rec = os.path.join(d, 'record.json')
        if not os.path.exists(rec): continue
        r = json.load(open(rec))
        dem = r.get('demand') or {}
        macs = dem.get('macs') or dem.get('macs_fp8') or 0
        t = r.get('time') or {}
        cyc = (t.get('per_launch') or [{}])
        cyc_tot = t.get('device')
        cs = glob.glob(os.path.join(d, 'model/*/counters.json'))
        c = json.load(open(cs[0])) if cs else {}
        def s(pfx, sfx):
            return sum(v for k, v in c.items() if k.startswith(pfx) and k.endswith(sfx))
        hits, merges, miss, ev = s('home_', '_hits'), s('home_', '_merges'), s('home_', '_misses'), s('home_', '_evictions')
        rows.append((r['point_id'], cyc_tot, macs, hits, merges, miss, ev,
                     s('core_', '_dma_read_words'), s('core_', '_dma_admission_wait_cycles'), s('core_', '_dma_commands_issued')))
print(f'{"point":58s} {"cycles":>10s} {"MAC/c":>6s} {"hits":>9s} {"merges":>9s} {"miss":>9s} {"evict":>9s} {"dmaW":>9s} {"admwait":>10s} {"dmacmd":>8s} {"B/MAC":>7s}')
for p, cy, macs, h, m, mi, ev, w, aw, nc in rows:
    rate = macs / cy if cy else 0
    print(f'{p:58s} {cy or 0:>10d} {rate:6.2f} {h:>9d} {m:>9d} {mi:>9d} {ev:>9d} {w:>9d} {aw:>10d} {nc:>8d} {mi*64/macs if macs else 0:7.3f}')
