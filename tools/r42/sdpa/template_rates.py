#!/usr/bin/env python3
"""MAC per board cycle of the attention GEMM templates of op.attention_prefill (round-4 records): the QK^T and PV templates compute the full
s x s score matrix (the mask is applied afterwards), so MACs = b h s s d per product. Usage: template_rates.py formal.jsonl [...]"""
import json, sys, re
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l)
        if not r['point_id'].startswith('op.attention_prefill'):
            continue
        p = r['params'] if 'params' in r else None
        m = re.search(r'b(\d+)-h(\d+)(?:-kv(\d+))?-s(\d+)-d(\d+)', r['point_id'])
        b, h, kv, s, d = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4)), int(m.group(5))
        macs = b * h * s * s * d
        tems = [x for x in r['time']['per_launch'] if '_tem_' in x['kernel']]
        print(r['point_id'])
        for x in tems:
            print('   %-95s grid %-14s %12d cycles  %6.2f MAC/cycle' % (x['kernel'][:95], 'x'.join(map(str, x['grid'])), x['cycles'], macs / x['cycles']))
