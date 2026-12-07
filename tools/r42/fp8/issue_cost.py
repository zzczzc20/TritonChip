#!/usr/bin/env python3
"""issue_cost.py KERNEL.s [--loop LABEL] : static issue-cycle estimate of a K loop under the TLM's issue model (vector instruction = 2 issue cycles
except shuffles/extract/insert = 1, scalar / control = 1), split by phase as tools/r42/fp8/census.py does. Domain: static, TLM issue model (not RTL)."""
import sys, collections, re
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import importlib.util
spec = importlib.util.spec_from_file_location('census', __file__.rsplit('/', 1)[0] + '/census.py')
src = open(__file__.rsplit('/', 1)[0] + '/census.py').read().replace('\nmain()\n', '\n')
ns = {}
exec(compile(src, 'census', 'exec'), ns)
a = sys.argv[1:]
loop = 'for_26'
if '--loop' in a:
    i = a.index('--loop'); loop = a[i + 1]; del a[i:i + 2]
insts, labels, words = ns['parse'](a[0])
lo = labels[loop]
hi = next(i for i, (mn, s) in enumerate(insts) if i > lo and mn.startswith('br') and s.replace(',', ' ').split()[-1] == loop)
def cost(mn):
    if mn in ('v.extract', 'v.insert') or mn.startswith('v.shuffle') or mn.startswith('v.rotate'):
        return 1, 'vec1'
    if mn.startswith(('v.', 'vf.', 'a.v')):
        return 2, 'vec'
    return 1, 'other'
tb = next(i for i in range(lo, hi + 1) if insts[i][0] == 't.ld.async.b.t')
ar = next(i for i in range(lo, hi + 1) if insts[i][0] == 'a.vread')
tot = collections.Counter(); n = collections.Counter()
for i in range(lo, hi + 1):
    c, k = cost(insts[i][0])
    p = 'A' if i < tb else ('B/M' if i < ar else 'C')
    tot[p] += c; n[(p, k)] += 1
print('issue cycles by phase:', dict(tot), 'total', sum(tot.values()))
print('instructions by class (phase, class):', dict(n))
