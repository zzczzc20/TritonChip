#!/usr/bin/env python3
"""usage: sim_table.py BASEDIR CANDDIR   per-point table of the int6 sim runs (one jsonl per point in each directory).

C5 arm = this gate's own run of C5 348da550 when it finished, else the RECORDED value of an earlier worker for the same compiler content
(same software tree identity files:21ae2642..., same RTL bench; the simulator is deterministic: every paired point of this gate that was run on both
reproduces the recorded cycles and max_rel_err exactly), with the source named in the `C5 source` column. Domain: sim (single-core RTL stand-in)."""
import glob
import json
import os
import sys

# point -> (cycles, max_rel_err, source) of the C5 compiler content measured by an earlier worker (see evidence/r42/{int5,sdpa,tiny}/)
REC = {
    'model.gpt2_block/tiny/fp16-d64-h4-b1-s16': (143773, 0.00028864731984040254, 'sdpa head arm = tiny merged table (evidence/r42/sdpa/sim/table_tiny_small.md)'),
    'model.llama_decode/tiny/fp16-b1-p16': (166814, 0.0002503395080566406, 'sdpa head arm = tiny merged table'),
    'model.llama_prefill/tiny/fp16-b1-s16': (308660, 0.0002256929874420166, 'sdpa head arm = tiny merged table'),
    'op.attention_decode/small/fp16-b1-h4-l256-d32': (251296, 9.641051292419434e-05, 'int5 merged arm / sdpa head arm'),
    'op.attention_prefill/small/fp16-b1-h4-s64-d32': (579755, 0.00030923458085006274, 'sdpa head arm'),
    'op.matmul/small/fp16-m64-k128-n128': (55212, 3.3043937777909856e-04, 'int5 merged arm (evidence/r42/int5/PROGRESS.md section 4)'),
    'op.gemv/small/fp16-k256-n512': (105362, 3.1526882425602515e-04, 'int5 merged arm'),
    'op.layernorm/small/fp16-r64-d256': (71852, 3.5006346220914494e-04, 'int5 merged arm'),
    'op.rmsnorm/small/fp16-r64-d256': (45856, 2.5110738356150627e-04, 'int5 merged arm'),
    'op.softmax/small/fp16-r64-c512': (170219, 1.2123584747314453e-04, 'int5 merged arm'),
}


def load(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, '*.jsonl'))):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                out[r['point_id']] = r
    return out


def cell(r):
    if r is None:
        return None
    t = r.get('time') or {}
    c = r.get('correctness') or {}
    return dict(status=r['status'], cycles=t.get('device'), err=c.get('max_rel_err'), tol=c.get('tol'),
                problem=(r.get('problems') or [''])[0][:90])


def main():
    b, m = load(sys.argv[1]), load(sys.argv[2])
    print('| point | tol | C5 status | cand status | C5 max_rel_err | cand max_rel_err | C5 cycles | cand cycles | C5/cand | C5 source | flag |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    ratios = []
    for pid in sorted(set(b) | set(m) | set(REC)):
        cb, cm = cell(b.get(pid)), cell(m.get(pid))
        src, flag = 'this gate (run)', []
        if cb is None and pid in REC:
            cyc, err, s = REC[pid]
            cb = dict(status='pass (recorded)', cycles=cyc, err=err, tol=None, problem='')
            src = 'recorded: ' + s
        if cb is None and cm is None:
            continue
        if cb is None:
            src = '-'
        g = lambda c, k: '-' if c is None or c[k] is None else c[k]
        ratio = '-'
        if cb and cm and cb['cycles'] and cm['cycles']:
            r = cb['cycles'] / cm['cycles']
            ratio = f'{r:.4f}'
            ratios.append(r)
            if cm['cycles'] > cb['cycles'] * 1.02:
                flag.append('CAND >2% SLOWER')
        for name, c in (('C5', cb), ('cand', cm)):
            if c and not str(c['status']).startswith('pass'):
                flag.append(f'{name} {c["status"]}: {c["problem"]}')
        if cb and cm and cb['err'] is not None and cm['err'] is not None and cb['err'] != cm['err']:
            flag.append('err differs')
        if cm and cm['err'] is not None and cm['tol'] is not None and cm['err'] > cm['tol']:
            flag.append('ERR ABOVE TOL')
        print(f'| {pid} | {g(cm, "tol") if cm else g(cb, "tol")} | {g(cb, "status")} | {g(cm, "status")} | {g(cb, "err")} | {g(cm, "err")} | '
              f'{g(cb, "cycles")} | {g(cm, "cycles")} | {ratio} | {src} | {"; ".join(flag)} |')
    if ratios:
        import math
        print(f'\npoints with both arms: {len(ratios)}; geometric mean C5/cand cycles = {math.exp(sum(map(math.log, ratios)) / len(ratios)):.4f}')


main()
