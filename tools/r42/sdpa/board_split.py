#!/usr/bin/env python3
"""Per-kernel cycle split of the attention-bearing points, from round-4 board records (domain: board,
device-cycles-serial-grid per launch, R42 135 MHz). Usage: board_split.py formal.jsonl [formal.jsonl ...]"""
import json, sys, re, collections

def klass(name):
    n = name
    if '_tem_' in n:
        return 'gemm'
    if 'flash_attention_for_cpu' in n:
        if 'split_transpose' in n or 'clone' in n or 'view' in n or 'permute' in n:
            return 'sdpa-copy'
        return 'sdpa-poi'
    if n.startswith('triton_red') or n.startswith('triton_per'):
        return 'reduction'
    if 'w8a8' in n or 'fp8' in n:
        return 'fp8'
    return 'other-poi'

def main(files):
    rows = []
    for f in files:
        for l in open(f):
            r = json.loads(l)
            ks = r.get('kernels') or []
            if not any('attention' in k for k in ks) and 'attention' not in r['point_id']:
                continue
            pl = r['time']['per_launch']
            tot = sum(x['cycles'] for x in pl)
            cls = collections.Counter()
            for x in pl:
                cls[klass(x['kernel'])] += x['cycles']
            rows.append((r['point_id'], r['status'], r['time']['device'], tot, cls, pl, r['demand'], r['bound'], r.get('eta')))
    for pid, st, dev, tot, cls, pl, dem, b, eta in rows:
        print('## %s  status=%s device=%d sum_launch=%d macs=%d bound=%s eta=%.3f' % (pid, st, dev, tot, dem['macs'], b['binding'], eta or 0))
        print('   classes: ' + ', '.join('%s %d (%.0f%%)' % (k, v, 100.0 * v / tot) for k, v in cls.most_common()))
        for x in pl:
            print('   %-90s grid=%-14s cyc=%8d %5.1f%%' % (x['kernel'][:90], 'x'.join(map(str, x['grid'])), x['cycles'], 100.0 * x['cycles'] / tot))
if __name__ == '__main__':
    main(sys.argv[1:])
