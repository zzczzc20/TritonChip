#!/usr/bin/env python3
"""Cycles per code region of a kernel from an issue-probe trace (domain: single-core RTL simulation, one program).

usage: region_cost.py KERNEL.s PROBE.iprobe [--trip-label for_26]

Regions are the stretches of the program between labels of the same family (sdiv_N / idiv_N loops, the K loop, ...): every
issue is charged the cycles since the previous issue of the context (the wait of the instruction in R). Prints the cycles and
issue count of: prologue (before the K loop's first trip), each division loop (all its trips), the straight code between
them, the K loop (all trips), the epilogue (after the last K trip). The K loop is the label given by --trip-label (default:
the first `for_` label); `endfor_` marks its exit.
"""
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
    loop = None
    if '--trip-label' in a:
        i = a.index('--trip-label'); loop = a[i + 1]; del a[i:i + 2]
    insts, labels, words = parse(a[0])
    if loop is None:
        loop = next(l for l in sorted(labels, key=labels.get) if l.startswith('for_'))
    lo = labels[loop]
    end = next((labels[l] for l in labels if l.startswith('endfor_') and labels[l] > lo), len(insts))
    # region of each instruction index
    names = sorted((i, n) for n, i in labels.items())
    region = []
    cur = 'start'
    nl = 0
    byidx = collections.defaultdict(list)
    for i, n in names:
        byidx[i].append(n)
    for i in range(len(insts)):
        for n in byidx.get(i, []):
            fam = re.sub(r'_\d+$', '', n)
            if fam in ('sdiv', 'idiv'):
                cur = n
            elif fam in ('sdiv_done',):
                cur = 'after_' + n
            elif n == loop:
                cur = 'KLOOP'
            elif n.startswith('endfor_'):
                cur = 'epilogue:' + n
            elif fam.startswith('x8dot'):
                cur = 'KLOOP'
        region.append(cur)
    ev = []
    for line in open(a[1]):
        if line.startswith('I '):
            _, c, ctx, pc = line.split()
            w = int(pc, 16) // 8
            ev.append((int(c), words[w] if w < len(words) else None))
    cyc, cnt = collections.Counter(), collections.Counter()
    first = ev[0][0]
    for (c, k), (c2, k2) in zip(ev, ev[1:]):
        if k2 is None:
            continue
        r = region[k2]
        cyc[r] += c2 - c
        cnt[r] += 1
    total = ev[-1][0] - first
    order = []
    for r in region:
        if r not in order:
            order.append(r)
    print(f'program: {total} cycles from first to last issue, {len(ev)} issues')
    pro = 0
    for r in order:
        print(f'  {r:28s} {cyc[r]:8d} cycles {cnt[r]:7d} issues')
    kl = cyc['KLOOP']
    pre = sum(cyc[r] for r in order[:order.index('KLOOP')])
    print(f'before K loop (incl. its division loops): {pre} cycles; K loop {kl}; after: {total - pre - kl}')

main()
