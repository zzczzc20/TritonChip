#!/usr/bin/env python3
"""audit_cmp.py AUDIT_ROOT : per point, the kernels of arm pp_off whose assembly (sha256) is absent from arm pp_on, with the TTIR constants M N K and B strides."""
import hashlib, re, sys
from pathlib import Path
root = Path(sys.argv[1])
def kernels(d):
    out = {}
    for ttir in d.glob('*/*.ttir'):
        if '.opt.' in ttir.name or '.inlined.' in ttir.name: continue
        name = ttir.name[:-5]; asm = ttir.with_name(name + '.s')
        text = ttir.read_text()
        c = dict(re.findall(r'%(M|N|K|stride_bk|stride_bn) = arith.constant (\d+) : i32', text))
        out[name] = (hashlib.sha256(asm.read_bytes()).hexdigest() if asm.exists() else None, c)
    return out
n_same = n_chg = n_miss = 0
for d in sorted((root / 'pp_off').iterdir()):
    on = root / 'pp_on' / d.name
    if not on.exists(): n_miss += 1; continue
    a, b = kernels(d), kernels(on)
    if not a or not b: n_miss += 1; print('NOKERNELS', d.name, len(a), len(b)); continue
    shas = {v[0] for v in b.values()}
    chg = {n: v for n, v in a.items() if v[0] not in shas}
    extra = {n for n, v in b.items() if v[0] not in {x[0] for x in a.values()}}
    if chg or extra:
        n_chg += 1
        print('CHANGED', d.name, f'(off kernels {len(a)}, on kernels {len(b)})')
        for n, v in chg.items(): print('   off-only', n[:70], v[1])
        for n in sorted(extra): print('   on-only ', n[:70])
    else:
        n_same += 1
print('points identical', n_same, 'changed', n_chg, 'unmatched/incomplete', n_miss)
