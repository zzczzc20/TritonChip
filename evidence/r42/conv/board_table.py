#!/usr/bin/env python3
"""Board round-4 per-launch cycle table of the conv2d and resnet_block points (domain: board, 3 cores,
device-cycles-serial-grid, link-2 image 135 MHz). Reads the records of ab-int4 read-only; prints markdown."""
import tarfile, json, sys
REC = '/home/ubuntu/TritonChip/evidence/r42/board/ab-int4/records.tgz'
t = tarfile.open(REC)
rows = []
for n in sorted(t.getnames()):
    if '/runs/' not in n or not n.endswith('-q.jsonl'):
        continue
    if not ('op.conv2d__' in n or 'model.resnet_block__' in n):
        continue
    for l in t.extractfile(n).read().decode().splitlines():
        r = json.loads(l)
        if r.get('status') != 'pass':
            continue
        tm = r['time']
        macs = r['demand']['macs']
        tot = tm['device']
        print(f"\n{r['point_id']}  total {tot} cycles  macs {macs}  MAC/cycle {macs/tot:.2f}  eta {r['eta']:.3f}")
        for pl in tm['per_launch']:
            print(f"    {pl['kernel']:80s} grid {str(pl['grid']):18s} {pl['cycles']:>12d}  {100*pl['cycles']/tot:5.1f}%")
