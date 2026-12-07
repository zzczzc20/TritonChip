#!/usr/bin/env python3
"""MAC per board cycle of the GEMM-template launches of the round-4 records (domain: board, device-cycles-serial-grid, 3 cores, link-2 image 135 MHz).

usage: board_rates.py RECORDS.tgz [RECORDS.tgz ...]   (reads queue/*/*/formal.jsonl inside)
Prints, per point, `demand.macs` (macs_fp8 for fp8) over the point's cycles, and for model.mlp and op.linear/op.matmul the per-launch rate
(shapes from the point id). Computed from the records only; nothing is typed in."""
import io, json, re, sys, tarfile
rows = []
for tgz in sys.argv[1:]:
    with tarfile.open(tgz) as tf:
        for m in tf.getmembers():
            if m.name.endswith('formal.jsonl') and 'identity' not in m.name:
                for line in tf.extractfile(m).read().decode().splitlines():
                    rows.append((tgz.split('/')[-2], json.loads(line)))
fam = ('op.matmul/', 'op.linear/', 'model.mlp/', 'op.fp8_linear/', 'op.bmm/')
for src, r in sorted(rows, key=lambda x: x[1]['point_id']):
    pid = r['point_id']
    t = (r.get('timings') or {}).get('device-cycles-serial-grid') or {}
    cyc = t.get('median')
    d = r.get('demand') or {}
    macs = d.get('macs') or d.get('macs_fp8') or 0
    if not cyc or not any(pid.startswith(f) for f in fam) or 'fp32' in pid:
        continue
    kern = [(p['kernel'], p['grid'][0], p['cycles']) for p in (r.get('time') or {}).get('per_launch', [])]
    line = f'{pid:60s} {cyc:>13d} {macs / cyc:7.2f} MAC/cycle  {src}'
    m = re.search(r't(\d+)-d(\d+)', pid)
    if m and len(kern) == 2:
        T, D = int(m.group(1)), int(m.group(2))
        for (M, N, K), (name, g, c) in zip(((T, 4 * D, D), (T, D, 4 * D)), kern):
            line += f'\n    {name:38s} M{M} N{N} K{K} stride {2 * K} B  {c:>12d} cycles {M * N * K / c:7.2f} MAC/cycle'
    print(line)
