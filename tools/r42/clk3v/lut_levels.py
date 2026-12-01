#!/usr/bin/env python3
"""lut_levels.py NETLIST.json [REGEX_START REGEX_END ...] -- longest LUT / carry depth between registers of a yosys netlist (synth_xilinx -family xcup, write_json).
A LUTn, CARRY4/CARRY8, DSP48E2 or MUXF7/8 cell counts one level; flip-flops and module ports are the boundaries. Prints the distribution of the depth over all
register D inputs and module outputs, and the worst endpoints. Domain: yosys technology mapping (no placement, no timing): a depth proxy only."""
import json, re, sys, collections
nl = json.load(open(sys.argv[1]))
top = [m for m in nl['modules'].values() if 'top' in m['attributes'] or True][0]
for name, m in nl['modules'].items():
    if m['attributes'].get('top'): top = m
cells = top['cells']; ports = top['ports']
LEVEL_TYPES = re.compile(r'^(LUT[1-6]|CARRY[48]|DSP48E[12]|MUXF[789]|\$lut)$')
FF = re.compile(r'^(FD[CPRS]?E?|FDRE|FDSE|FDCE|FDPE|\$_?DFF.*|RAM.*|SRL.*)$')
# map net bit -> driving cell and port
drv = {}
for cn, c in cells.items():
    pd = c.get('port_directions', {})
    for pn, bits in c['connections'].items():
        if pd.get(pn) == 'output':
            for b in bits:
                if isinstance(b, int): drv[b] = (cn, pn)
isff = {cn: bool(FF.match(c['type'])) for cn, c in cells.items()}
memo = {}
sys.setrecursionlimit(100000)
def depth(bit):
    if not isinstance(bit, int): return 0
    if bit in memo: return memo[bit]
    d = drv.get(bit)
    if d is None: memo[bit] = 0; return 0
    cn, pn = d; c = cells[cn]
    if isff[cn]: memo[bit] = 0; return 0
    inp = 0
    pd = c.get('port_directions', {})
    for qn, bits in c['connections'].items():
        if pd.get(qn) == 'input':
            for b in bits:
                inp = max(inp, depth(b))
    r = inp + (1 if LEVEL_TYPES.match(c['type']) else 0)
    memo[bit] = r; return r
res = []
for cn, c in cells.items():
    if isff[cn]:
        pd = c.get('port_directions', {})
        dm = 0
        for qn, bits in c['connections'].items():
            if pd.get(qn) == 'input' and qn in ('D', 'R', 'CE', 'S', 'C') and qn != 'C':
                for b in bits: dm = max(dm, depth(b))
        res.append((dm, cn))
for pn, p in ports.items():
    if p['direction'] == 'output':
        for b in p['bits']: res.append((depth(b), 'port:' + pn))
res.sort(reverse=True)
hist = collections.Counter(d for d, _ in res)
print('endpoints', len(res), 'max depth', res[0][0])
print('depth histogram (top):', sorted(hist.items(), reverse=True)[:12])
grp = collections.defaultdict(int)
for d, n in res:
    k = re.sub(r'\[\d+\]', '[]', n); k = re.sub(r'\d+', '#', k)[:60]
    grp[k] = max(grp[k], d)
for k, d in sorted(grp.items(), key=lambda kv: -kv[1])[:int(sys.argv[2]) if len(sys.argv) > 2 else 15]:
    print(f'  {d:3d}  {k}')
