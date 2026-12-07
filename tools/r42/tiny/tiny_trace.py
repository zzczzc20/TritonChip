#!/usr/bin/env python3
"""R42 tiny worker (domain: sim, single-core RTL stand-in): per-instruction cycle attribution of one launch.

usage: tiny_trace.py PROBE.txt LISTING.lst [--launch N] [--top K] [--timeline]
  PROBE.txt  written by tools/r42/tiny/tiny_probe.v (+tprobe=<file>); one L..E block per launch
  LISTING    tools/asm/tnca_asm.py --lst of the kernel's .s (address, word, text; labels in the symbols section)
Output: launch length, issue / hold / bubble cycles, holds by reason, then the instructions in program order with their execution count,
first issue cycle, the hold cycles charged to them (the instruction waiting in R) by reason, and per label region the same sums.
A hold is charged to the instruction that is waiting, i.e. to the consumer of the latency, not the producer.
"""
import re, sys, collections

REASON = {1: 'hazard', 2: 'lsu', 3: 'fpu', 4: 'mtx', 5: 'txf', 6: 'fence', 7: 'arrive', 8: 'rsv', 9: 'wb', 10: 'vrf', 11: 'vrfwb'}

def read_listing(path):
    ins, syms = {}, {}
    sym = False
    for line in open(path):
        line = line.rstrip('\n')
        if line.startswith('// symbols'):
            sym = True
            continue
        if sym:
            m = re.match(r'\s*([0-9a-fA-F]+)\s+(\S+)', line) or re.match(r'\s*(\S+)\s+([0-9a-fA-F]+)\s*$', line)
            if m:
                a, b = m.groups()
                try:
                    syms[int(a, 16)] = b
                except ValueError:
                    try:
                        syms[int(b, 16)] = a
                    except ValueError:
                        pass
            continue
        m = re.match(r'([0-9a-f]{8})\s+([0-9a-f]{16})\s+(.*)', line)
        if m:
            ins[int(m.group(1), 16)] = m.group(3).strip()
    return ins, syms

def read_probe(path):
    launches, cur = [], None
    for line in open(path):
        p = line.split()
        if not p:
            continue
        if p[0] == 'L':
            cur = dict(start=int(p[1]), ev=[], end=None)
        elif p[0] == 'E' and cur is not None:
            cur['end'] = int(p[1]); launches.append(cur); cur = None
        elif cur is not None:
            cur['ev'].append(p)
    return launches

def main():
    a = sys.argv[1:]
    probe, lst = a[0], a[1]
    n = int(a[a.index('--launch') + 1]) if '--launch' in a else 0
    top = int(a[a.index('--top') + 1]) if '--top' in a else 40
    ins, syms = read_listing(lst)
    L = read_probe(probe)
    if not L:
        print('no launch in probe file'); return
    l = L[n]
    ev = l['ev']
    base = min(int(e[3], 16) for e in ev if e[0] in 'IS')
    print(f"launches in file {len(L)}; launch {n}: running cycles {l['end'] - l['start']}  (code base pc {base:#x})")
    c = collections.Counter(e[0] for e in ev)
    hold = collections.Counter(REASON.get(int(e[4]), '?') for e in ev if e[0] == 'S')
    print(f"issued {c['I']}  held {c['S']}  context-switch {c['G']}  bubble {c['B']}   holds by reason: " + ', '.join(f'{k} {v}' for k, v in hold.most_common()))
    per = collections.OrderedDict()
    for e in ev:
        if e[0] in 'IS':
            pc = int(e[3], 16) - base
            d = per.setdefault(pc, dict(n=0, first=int(e[1]) - l['start'], hold=collections.Counter(), ctx=set()))
            d['ctx'].add(e[2])
            if e[0] == 'I':
                d['n'] += 1
            else:
                d['hold'][REASON.get(int(e[4]), '?')] += 1
    labels = sorted(syms.items())
    def region(pc):
        r = '(start)'
        for a_, nm in labels:
            if a_ <= pc: r = nm
        return r
    reg = collections.OrderedDict()
    print(f"\n{'pc':>6} {'n':>4} {'first':>6} {'hold':>5}  reasons / text")
    rows = sorted(per.items())
    for pc, d in rows:
        h = sum(d['hold'].values())
        r = reg.setdefault(region(pc), [0, 0, 0])
        r[0] += d['n']; r[1] += h; r[2] += 1
        if '--timeline' in a or h >= 8 or '--all' in a:
            print(f"{pc:6x} {d['n']:4d} {d['first']:6d} {h:5d}  " + (', '.join(f'{k}:{v}' for k, v in d['hold'].most_common()) + '  ' if h else '') + ins.get(pc, '?'))
    print("\nper label region (issues = dynamic instructions, holds = cycles the region's instructions waited in R, static = instructions)")
    for k, (i, h, s) in reg.items():
        print(f"  {k:28s} static {s:4d} issues {i:5d} holds {h:5d}")

if __name__ == '__main__':
    main()
