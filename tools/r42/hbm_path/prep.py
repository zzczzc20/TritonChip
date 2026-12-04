"""Build the simulation sources of the linked HBM subsystem (ulp_hmss_0_0) from the link's own netlists.

    prep.py HMSS_DIR OUT_DIR

HMSS_DIR is .../bd/ulp/ip/ulp_hmss_0_0 of a link. The top netlist there holds the hierarchy with empty stand-ins
for the sub-blocks (HBM core, SmartConnects, register slices, ...); the stand-ins are dropped and the references
renamed to the sub-blocks' own functional netlists. Also writes tb_ports.vh: the instance of ulp_hmss_0_0 for
tb_hmss.sv (inputs the bench does not drive are tied to 0).
"""
import re
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
top = (src / 'ulp_hmss_0_0_sim_netlist.v').read_text()
subs = sorted(src.glob('bd_0/ip/ip_*/*_sim_netlist.v'))
names = [p.name[:-len('_sim_netlist.v')] for p in subs]
kept, dropped = [], []
for m in re.finditer(r'(?ms)^(?:\(\*[^\n]*\*\)\s*\n)*module\s+(\w+).*?^endmodule\n', top):
    name = m.group(1)
    if name == 'glbl' or any(name == 'ulp_hmss_0_0_' + n for n in names):
        dropped.append(name)
    else:
        kept.append(m.group(0))
text = '`timescale 1 ps / 1 ps\n' + '\n'.join(kept)
for n in names:
    text = re.sub(r'\bulp_hmss_0_0_' + n + r'\b', n, text)
(out / 'hmss_top.v').write_text(text)
(out / 'files.f').write_text('\n'.join(['hmss_top.v'] + [str(p) for p in subs]) + '\n')

DRIVEN = re.compile(r'^(hbm_aclk|hbm_aresetn|hbm_ref_clk|hbm_mc_init_seq_complete|ctrl_aclk|ctrl_aresetn|aclk|aclk1|'
                    r'aresetn|aresetn1|S0[123]_AXI_(ar\w+|r\w+))$')
conns = []
stub = (src / 'ulp_hmss_0_0_stub.v').read_text()
for m in re.finditer(r'^\s*(input|output)\s*(\[\d+:\d+\])?\s*(\w+);', stub, re.M):
    direction, _width, name = m.groups()
    if DRIVEN.match(name):
        conns.append(f' .{name}({name})')
    elif direction == 'input':
        conns.append(f" .{name}('0)")
    else:
        conns.append(f' .{name}()')
(out / 'tb_ports.vh').write_text('ulp_hmss_0_0 dut(\n' + ',\n'.join(conns) + ');\n')
print('kept', len(kept), 'modules; dropped', len(dropped), '; sub-netlists', len(subs))
