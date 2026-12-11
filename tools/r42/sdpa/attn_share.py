#!/usr/bin/env python3
"""Share of the board cycles of every attention-bearing point that sits in kernels derived from scaled_dot_product_attention
(kernel names containing `scaled_dot_product_flash_attention`), round-4 records. Usage: attn_share.py formal.jsonl [...]"""
import json, sys
rows = []
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l)
        pl = r['time']['per_launch']
        tot = sum(x['cycles'] for x in pl)
        att = sum(x['cycles'] for x in pl if 'scaled_dot_product_flash_attention' in x['kernel'])
        if att:
            rows.append((r['point_id'], tot, att))
for pid, tot, att in rows:
    print('%-62s total %14d attention %14d  %5.1f %%' % (pid, tot, att, 100.0 * att / tot))
print(len(rows), 'points')
