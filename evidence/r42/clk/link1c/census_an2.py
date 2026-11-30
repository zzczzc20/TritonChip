import csv, re, sys, collections
KC='clk_kernel_00_unbuffered_net'
def num(v):
    try: return float(v)
    except: return 0.0
rows=[]
with open(sys.argv[1]) as fh:
    rd=csv.reader(fh); next(rd)
    for r in rd:
        if len(r)<10: continue
        if r[6]!=KC or r[7]!=KC: continue
        rows.append((num(r[0]),num(r[2]),num(r[3]),num(r[4]),int(num(r[5])),r[8],r[9]))
allk=[r for r in rows]
print('kernel paths', len(allk), 'max slack captured %.3f' % max(r[0] for r in allk))
def fam(p,depth=None,drop=1):
    parts=p.split('/')[:-drop]
    if depth: parts=parts[:depth]
    return re.sub(r'\[\d+\]','[*]','/'.join(parts))
def isreset(r):
    s=r[5].lower(); e=r[6].lower()
    return ('reset_sync' in s or 'rst' in s or e.endswith('/r') or e.endswith('/ce') and r[4]<=1)
for lim in (1.0, 1.5):
    sel=[r for r in allk if r[0]<lim]
    rs=[r for r in sel if r[4]<=1 and ('reset' in r[5] or 'rst' in r[5])]
    lg=[r for r in sel if r[4]>=3]
    lo=[r for r in sel if r[4]<=2 and r not in rs]
    print('\nslack < %.1f: %d endpoints; reset-rooted (<=1 level) %d; >=3 logic levels %d; 0-2 levels non-reset %d' % (lim,len(sel),len(rs),len(lg),len(lo)))
# levels histogram of <1.0
h=collections.Counter(min(r[4],25) for r in allk if r[0]<1.0)
print('\nlogic levels of kernel endpoints with slack < 1.0:', dict(sorted(h.items())))
# logic-limited families (levels>=3, slack<1.0) inside the tile and elsewhere; endpoint block 2 levels below g_tile.u_tile
def blk(p):
    f=p.split('/')
    for i,x in enumerate(f):
        if x.startswith('g_tile[') : return '/'.join(re.sub(r'\[\d+\]','[*]',y) for y in f[i+1:i+4][:-1] if y) or 'tile-top'
    return 'outside-tile:'+re.sub(r'\[\d+\]','[*]','/'.join(f[-5:-1]))
for lim in (1.0,1.5):
  d=collections.defaultdict(lambda:[0,9.0,0,0.0])
  for r in allk:
    if r[0]<lim and r[4]>=3:
        k=blk(r[6]); e=d[k]; e[0]+=1; e[1]=min(e[1],r[0]); e[2]=max(e[2],r[4]); e[3]=max(e[3],r[1])
  print('\nlogic-limited (>=3 levels) endpoints by endpoint block, slack < %.1f' % lim)
  for k,e in sorted(d.items(), key=lambda kv:-kv[1][0])[:30]:
      print('  %-70s n=%6d worst=%.3f maxlvl=%2d maxdpd=%.2f' % (k[:70],e[0],e[1],e[2],e[3]))
# reset-class: start families and how many endpoints
d=collections.Counter()
for r in allk:
    if r[0]<1.5 and r[4]<=1: d[fam(r[5],drop=1)[-80:]]+=1
print('\n<=1-level endpoints with slack<1.5 by startpoint cell:'); [print('  %6d %s' % (v,k)) for k,v in d.most_common(12)]
# 30 worst logic-limited paths
print('\n25 worst paths with >= 4 logic levels:')
for r in sorted([r for r in allk if r[4]>=4])[:25]:
    print('  slack %.3f lvl %2d dpd %.2f logic %.2f net %.2f  %s -> %s' % (r[0],r[4],r[1],r[2],r[3],r[5][-62:],r[6][-62:]))
