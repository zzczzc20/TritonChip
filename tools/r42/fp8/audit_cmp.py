#!/usr/bin/env python3
"""audit_cmp.py BASE.sha256[.gz] NEW.sha256 [--ids ids145.txt] : kernels of the new tree whose assembly differs from the unchanged tree's, per point (domain: static).

Both files are `sha256sum` lists over ./<point dir>/<kernel>/<kernel>.s (tools/r42/fp8/audit.sh; the base is evidence/r42/nt/audit_pp_off.sha256.gz, the audit of the
unchanged R42 software by worker nt). Kernels are matched by name inside a point; a kernel present on one side only is listed as such."""
import gzip, sys, collections
def load(p):
    op = gzip.open if p.endswith('.gz') else open
    d = collections.defaultdict(dict)
    for line in op(p, 'rt'):
        sha, path = line.split(None, 1)
        parts = path.strip().split('/')
        if len(parts) >= 4 and parts[-1].endswith('.s'):
            d[parts[1]][parts[-2]] = sha
    return d
base, new = load(sys.argv[1]), load(sys.argv[2])
same = chg = 0
fam = collections.Counter(); famall = collections.Counter()
for pt in sorted(new):
    f = pt.split('_')[0] + '.' + pt.split('_')[1] if '_' in pt else pt
    famall[f] += 1
    b = base.get(pt)
    if b is None:
        print('NOBASE', pt); continue
    diff = [k for k in new[pt] if b.get(k) != new[pt][k]]
    only_b = [k for k in b if k not in new[pt]]
    if diff or only_b:
        chg += 1; fam[f] += 1
        print('CHANGED', pt, f'kernels {len(new[pt])}: changed {len(diff)}' + (f', base-only {len(only_b)}' if only_b else ''))
    else:
        same += 1
print(f'points identical {same}, changed {chg}')
for f in sorted(famall):
    print(f'  {f:40s} changed {fam[f]:3d} of {famall[f]:3d}')
