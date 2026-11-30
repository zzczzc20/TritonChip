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
def norm(p):
    p=re.sub(r'\[\d+\]','[*]',p); p=re.sub(r'_rep__\d+|_rep$','_rep',p)
    i=p.find('u_core/'); 
    return p[i:] if i>=0 else p[-90:]
for blk in ('u_core/u_vfpu','u_core/u_txf'):
    d=collections.defaultdict(lambda:[0,0.0,0,9.0,0.0])
    for r in rows:
        if blk in r[6] and r[2]+(r[4]+1)*0.2>6.35:
            k=norm(r[5])+'  ->  '+norm(r[6])
            e=d[k]; e[0]+=1; e[1]=max(e[1],r[2]); e[2]=max(e[2],r[4]); e[3]=min(e[3],r[0]); e[4]=max(e[4],r[2]+(r[4]+1)*0.2)
    print('==', blk, ' families with estimated floor > 6.5 ns')
    for k,e in sorted(d.items(), key=lambda kv:-kv[1][0])[:14]:
        print('  n=%5d cell<=%.2f lvl<=%2d slack>=%.2f floor<=%.2f  %s' % (e[0],e[1],e[2],e[3],e[4],k[:175]))
