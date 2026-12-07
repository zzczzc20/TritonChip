#!/usr/bin/env python3
"""Per-family table of the pre-copy's effect (static identity from the audit, board cycles of round 4, labelled estimates).

usage: family_table.py AUDIT_CMP.txt BOARD.tgz [BOARD.tgz ...] DSE_MODEL.txt DSE_BOARD.txt
 AUDIT_CMP.txt  output of audit_cmp.py (CHANGED / points identical lines)
 DSE_MODEL.txt, DSE_BOARD.txt  outputs of dse_estimate.py with the l2-model ratios and with the board-rate ratios (copy 1.3 cycles per weight element)
Prints, for the families op.matmul, op.linear, model.mlp, op.fp8_linear, model.gpt2_block, model.llama_prefill, one row per point: assembly of every dumped kernel identical or
changed, the round-4 board cycles, and for changed points the two estimates. Nothing is typed in."""
import json, re, sys, tarfile
audit, *rest = sys.argv[1:]
dse_board, dse_model = rest[-1], rest[-2]
tgzs = rest[:-2]
changed = {l.split()[1] for l in open(audit) if l.startswith('CHANGED')}
nokernels = {l.split()[1] for l in open(audit) if l.startswith('NOKERNELS')}
def est(path):
    out = {}
    for l in open(path):
        m = re.match(r'(\S+)\s+board\s+(\d+)\s+predicted\s+(\d+)\s+x\s*([\d.]+)', l)
        if m: out[m.group(1)] = (int(m.group(2)), int(m.group(3)), float(m.group(4)))
    return out
em, eb = est(dse_model), est(dse_board)
board = {}
for tgz in tgzs:
    with tarfile.open(tgz) as tf:
        for m in tf.getmembers():
            if m.name.endswith('formal.jsonl') and 'identity' not in m.name:
                for line in tf.extractfile(m).read().decode().splitlines():
                    r = json.loads(line)
                    t = (r.get('timings') or {}).get('device-cycles-serial-grid') or {}
                    if t.get('median'): board[r['point_id']] = (t['median'], (r.get('demand') or {}).get('macs') or (r.get('demand') or {}).get('macs_fp8') or 0)
fams = ('op.matmul/', 'op.linear/', 'model.mlp/', 'op.fp8_linear/', 'model.gpt2_block/', 'model.llama_prefill/')
print(f'{"point":62s} {"board cycles":>14s} {"MAC/c":>6s}  {"kernels vs R42 head":22s} {"model x":>8s} {"board-rate x":>12s}')
for pid in sorted(board):
    if not pid.startswith(fams) or 'fp32' in pid: continue
    key = pid.replace('/', '_')
    cyc, macs = board[pid]
    status = 'CHANGED (pre-copy)' if key in changed else ('not dumped (hub kernel)' if key in nokernels else 'assembly identical')
    a = f'{em[pid][2]:.3f}' if pid in em else ''
    b = f'{eb[pid][2]:.3f}' if pid in eb else ''
    print(f'{pid:62s} {cyc:>14d} {macs / cyc:6.1f}  {status:22s} {a:>8s} {b:>12s}')
