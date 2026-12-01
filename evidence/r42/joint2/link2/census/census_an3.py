import csv, re, sys, collections
KC='clk_kernel_00_unbuffered_net'
def num(v):
    try: return float(v)
    except: return 0.0
rows=[]
with open(sys.argv[1]) as fh:
    rd=csv.reader(fh); next(rd)
    for r in rd:
        if len(r)<10 or r[6]!=KC or r[7]!=KC: continue
        rows.append((num(r[0]),num(r[2]),num(r[3]),num(r[4]),int(num(r[5])),r[8],r[9]))
print('kernel paths', len(rows))
# logic (cell) delay distribution: placement cannot remove it
for th in (2.0,2.5,3.0,3.5,4.0,4.5,5.0):
    print('  endpoints with cell delay >= %.1f ns: %d' % (th, sum(1 for r in rows if r[2]>=th)))
def blk(p):
    f=p.split('/')
    for i,x in enumerate(f):
        if x.startswith('g_tile['): return '/'.join(re.sub(r'\[\d+\]','[*]',y) for y in f[i+1:i+4][:-1] if y) or 'tile-top'
    return 'outside:'+re.sub(r'\[\d+\]','[*]','/'.join(f[-5:-1]))
for netper in (0.12, 0.20):
    print('\nestimated floor = cell delay + (levels+1)*%.2f ns net, endpoints above a period P:' % netper)
    for P in (6.0, 6.5, 7.0, 7.5):
        print('  P=%.1f ns (%3.0f MHz): %d' % (P, 1000/P, sum(1 for r in rows if r[2]+(r[4]+1)*netper > P-0.15)))
    d=collections.defaultdict(lambda:[0,0,0.0])
    for r in rows:
        f=r[2]+(r[4]+1)*netper
        if f>6.5-0.15:
            e=d[blk(r[6])]; e[0]+=1; e[1]=max(e[1],r[4]); e[2]=max(e[2],f)
    print('  families with estimated floor > 6.5 ns (150 MHz):')
    for k,e in sorted(d.items(), key=lambda kv:-kv[1][0])[:22]:
        print('    %-66s n=%5d maxlvl=%2d maxfloor=%.2f' % (k[:66],e[0],e[1],e[2]))
print('\n20 paths with the largest cell delay:')
for r in sorted(rows,key=lambda r:-r[2])[:20]:
    print('  cell %.2f net %.2f lvl %2d slack %.3f  %s -> %s' % (r[2],r[3],r[4],r[0],r[5][-58:],r[6][-58:]))
