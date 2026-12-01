import csv, re, sys, collections
src = sys.argv[1]
KC = 'clk_kernel_00_unbuffered_net'
BINS = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5]
def fam(pin, depth):
    parts = pin.split('/')
    cell = parts[:-1]                      # drop the pin name
    cell = cell[:depth]
    return re.sub(r'\[\d+\]', '[*]', '/'.join(cell))
def short(f):
    return f.replace('level0_i/ulp/my_rm/inst/', '~/').replace('level0_i/ulp/', 'ulp/')
def num(v):
    try: return float(v)
    except: return 0.0
rows = []
with open(src) as fh:
    rd = csv.reader(fh)
    hdr = next(rd)
    for r in rd:
        if len(r) < 10: continue
        try: sl = float(r[0])
        except: continue
        rows.append((sl, num(r[1]), num(r[2]), num(r[3]), num(r[4]), int(num(r[5])), r[6], r[7], r[8], r[9]))
print('paths read', len(rows))
kern = [x for x in rows if x[6] == KC and x[7] == KC]
cross = [x for x in rows if not (x[6] == KC and x[7] == KC)]
print('kernel->kernel', len(kern), ' other clock pairs', len(cross))
cc = collections.Counter((x[6][:40], x[7][:40]) for x in cross)
print('other clock pairs (top):'); [print('  ', k, v) for k, v in cc.most_common(8)]
print()
# how many endpoints fail if the period shrinks by d: slack < d  (setup paths in the kernel domain scale with the period)
print('kernel-domain endpoints failing at period 7.4074 - d:')
for d in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5]:
    n = sum(1 for x in kern if x[0] < d)
    print('  period %.2f ns (%.0f MHz): %d endpoints' % (7.4074 - d, 1000.0/(7.4074-d), n))
print()
def table(keyf, title, minbin=1.5, top=28):
    d = collections.defaultdict(lambda: [0]*len(BINS) + [9.0, 0.0, 0.0, 0])
    for x in kern:
        k = keyf(x)
        e = d[k]
        for i, b in enumerate(BINS):
            if x[0] < b: e[i] += 1
        e[len(BINS)] = min(e[len(BINS)], x[0])
        e[len(BINS)+1] = max(e[len(BINS)+1], x[2])
        e[len(BINS)+2] = max(e[len(BINS)+2], x[4])  # worst net delay
        e[len(BINS)+3] = max(e[len(BINS)+3], x[5])
    ranked = sorted(d.items(), key=lambda kv: (-kv[1][3], kv[1][len(BINS)]))   # by count below 1.5 ns
    print(title)
    print('  %-86s %5s %5s %5s %5s %6s %5s %6s %6s %4s' % ('family', '<.25', '<.5', '<1.0', '<1.5', 'worst', '<2.0', 'dpdMax', 'netMax', 'lvl'))
    for k, e in ranked[:top]:
        print('  %-86s %5d %5d %5d %5d %6.3f %5d %6.2f %6.2f %4d' % (short(k)[:86], e[0], e[1], e[2], e[3], e[len(BINS)], e[4], e[len(BINS)+1], e[len(BINS)+2], e[len(BINS)+3]))
    print()
table(lambda x: 'S ' + fam(x[8], 8) + '  ->  E ' + fam(x[9], 8), 'by start -> end hierarchy (depth 8)')
table(lambda x: 'E ' + fam(x[9], 9), 'by endpoint hierarchy (depth 9)')
table(lambda x: 'S ' + fam(x[8], 9), 'by startpoint hierarchy (depth 9)')
# tile vs crossing
def tile_of(p):
    m = re.search(r'g_tile\[(\d+)\]', p); return m.group(1) if m else None
def klass(x):
    s, e = x[8], x[9]
    ts, te = tile_of(s), tile_of(e)
    if 'u_mesh' in s or 'u_mesh' in e: return 'mesh/router/link'
    if ts is not None and te is not None and ts != te: return 'tile->other tile'
    if ts is not None and te is not None: return 'inside tile %s' % 'N'
    if ts is not None or te is not None: return 'tile <-> non-tile'
    return 'non-tile (shell/NI/system)'
cl = collections.defaultdict(lambda: [0, 0, 0, 0, 9.0])
for x in kern:
    k = klass(x); e = cl[k]
    for i, th in enumerate([0.5, 1.0, 1.5]):
        if x[0] < th: e[i] += 1
    e[3] += 1; e[4] = min(e[4], x[0])
print('classes of kernel endpoints with slack < 2.5 ns:')
print('  %-32s %6s %6s %6s %7s %7s' % ('class', '<0.5', '<1.0', '<1.5', 'all', 'worst'))
for k, e in sorted(cl.items(), key=lambda kv: kv[1][4]):
    print('  %-32s %6d %6d %6d %7d %7.3f' % (k, e[0], e[1], e[2], e[3], e[4]))
print()
print('20 worst kernel paths:')
for x in sorted(kern)[:20]:
    print('  slack %.3f dpd %.2f logic %.2f net %.2f lvl %d  %s -> %s' % (x[0], x[2], x[3], x[4], x[5], short(x[8])[-70:], short(x[9])[-70:]))
