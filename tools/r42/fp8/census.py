#!/usr/bin/env python3
"""Instruction census of the K loop of a compiled kernel, by phase and mnemonic, plus cycles per phase from an issue-probe trace.

usage: census.py KERNEL.s [PROBE.iprobe] [--loop LABEL]

Phases are anchored on instructions, not on source lines (the importer emits no line map):
  A    loop head up to the first transposed byte transfer (t.ld.async.b.t): A tile absmax, per-row scale, reciprocal, weight-scale gather
  B/M  first t.ld.async.b.t up to the first a.vread: A re-load + quotient + E4M3 cast + byte stores (staging), B transfers, the MMA commands and their waits
  C    first a.vread to the loop end: dot result read, row/column scaling, accumulate, write back
With a probe trace (tools/r42/fp8sw/issue_probe.v) the cycles between the first issue of a loop trip and the next trip are split
by phase the same way (cycles between consecutive issues are charged to the later instruction)."""
import re, sys, collections

def parse(path):
    insts, labels, words = [], {}, []
    for raw in open(path):
        s = raw.split('//')[0].strip()
        if not s:
            continue
        m = re.match(r'^([A-Za-z_][\w.]*):(.*)$', s)
        if m:
            labels[m.group(1)] = len(insts)
            s = m.group(2).strip()
            if not s:
                continue
        mn = s.split()[0]
        if mn.startswith('@'):
            mn = s.split()[1]
        words.extend([len(insts)] * (4 if mn == '.li' else 1))
        insts.append((mn, s))
    return insts, labels, words

def main():
    a = sys.argv[1:]
    loop = 'for_26'
    if '--loop' in a:
        i = a.index('--loop'); loop = a[i + 1]; del a[i:i + 2]
    asm = a[0]; probe = a[1] if len(a) > 1 else None
    insts, labels, words = parse(asm)
    lo = labels[loop]
    hi = next(i for i, (mn, s) in enumerate(insts) if i > lo and mn.startswith('br') and s.replace(',', ' ').split()[-1] == loop)
    # the loop ends where it jumps back to its head; the exit test is at the head
    body = list(range(lo, hi + 1))
    first_tb = next(i for i in body if insts[i][0] == 't.ld.async.b.t')
    first_ar = next(i for i in body if insts[i][0] == 'a.vread')
    phase = lambda i: 'A' if i < first_tb else ('B/M' if i < first_ar else 'C')
    mix = collections.defaultdict(collections.Counter)
    for i in body:
        mix[phase(i)][insts[i][0]] += 1
    tot = collections.Counter()
    for p in ('A', 'B/M', 'C'):
        n = sum(mix[p].values())
        print(f'phase {p}: {n} instructions; ' + ', '.join(f'{k} {v}' for k, v in mix[p].most_common(10)))
        tot.update(mix[p])
    print(f'loop {loop}: {len(body)} instructions; ' + ', '.join(f'{k} {v}' for k, v in tot.most_common(16)))
    if probe:
        ev = []
        for line in open(probe):
            if line.startswith('I '):
                _, c, ctx, pc = line.split()
                w = int(pc, 16) // 8
                ev.append((int(c), words[w] if w < len(words) else None))
        trips, cur = [], None
        for c, k in ev:
            if k == lo:
                cur = []; trips.append(cur)
            if cur is not None and k is not None:
                cur.append((c, k))
        for ti, t in enumerate(trips[:-1] if len(trips) > 1 else trips):
            cyc = collections.Counter(); wait_mn = collections.Counter()
            for (c, k), (c2, k2) in zip(t, t[1:]):
                if lo <= k2 <= hi:
                    cyc[phase(k2)] += c2 - c
                    wait_mn[insts[k2][0]] += c2 - c - 1
            print(f'trip {ti}: ' + f'{t[-1][0] - t[0][0]} cycles; ' + ', '.join(f'{p} {cyc[p]}' for p in ('A', 'B/M', 'C'))
                  + '; stall cycles by mnemonic: ' + ', '.join(f'{k} {v}' for k, v in wait_mn.most_common(8)))

main()
