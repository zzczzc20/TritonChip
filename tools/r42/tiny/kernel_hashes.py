#!/usr/bin/env python3
"""R42 tiny worker: which points have different compiled code?

usage: kernel_hashes.py PD_BASE PD_CAND [--json OUT]   (directories written by tiny_dump_points.sh)
Per point, the sha256 of every kernel's .hex (the machine code) in the base and the candidate dump. The single-core stand-in is
deterministic, so a point whose kernels have identical code has identical cycles and needs no new simulator run; the table says which
points a candidate changes and by how many instruction words (hex size / 8).
"""
import glob, hashlib, json, os, sys

def table(root):
    out = {}
    for pt in sorted(os.listdir(root)):
        d = os.path.join(root, pt)
        if not os.path.isdir(d) or pt.startswith('cache_'):
            continue
        ks = {}
        for hx in sorted(glob.glob(os.path.join(d, '*', '*.hex'))):
            data = open(hx, 'rb').read()
            ks[os.path.basename(os.path.dirname(hx))] = (hashlib.sha256(data).hexdigest()[:16], len(data.split()))
        out[pt] = ks
    return out

def main():
    a, b = table(sys.argv[1]), table(sys.argv[2])
    rows = []
    for pt in sorted(a):
        ka, kb = a[pt], b.get(pt, {})
        same = ka == kb
        wa = sum(v[1] for v in ka.values()); wb = sum(v[1] for v in kb.values())
        nd = sum(1 for k in ka if k in kb and ka[k] != kb[k])
        rows.append(dict(point=pt, same=same, kernels=len(ka), kernels_changed=nd, words_base=wa, words_cand=wb))
        print(f"{'SAME ' if same else 'DIFF '} {pt:55s} kernels {len(ka):3d} changed {nd:3d}  words {wa:6d} -> {wb:6d}")
    print(f"{sum(1 for r in rows if r['same'])} of {len(rows)} points have identical code")
    if '--json' in sys.argv:
        json.dump(rows, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)

main()
