#!/usr/bin/env python3
"""R42 round 5 integration gate (worker int5): compile-only audit of the 145 board points in the board's native path.

    audit145.py run --source-root TREE --ids IDS --label L --out DIR [--jobs 2] [--heavy-jobs 1] [--set K=V ...]
    audit145.py compare --control DIR/report.json --candidate DIR/report.json --out audit.json --table audit.md

IDS: lines `point_id point_sha256` (point_sha256 from the board records, so the definition is the one the board ran).

Method = tools/performance_harness/default_change_audit.py (its `child` is used unchanged): one fresh process and private
caches per point; torch.compile(fullgraph=True) of the ArchBench point with the module and inputs on the `tnca` PyTorch
device (TNCA_TORCH_DEVICE=native) over the host-memory stand-in session of tools/r40/v3_compile_preflight.py (a 64 GiB
bump heap: the heap limit of the single-core simulator, which makes `archbench.run --compile-only` report
capacity-exceeded for 68 of the 145 points, does not exist here, as on the board where the weights live in HBM); every
launch is skipped (TNCA_LAUNCH=skip), no device session is opened. What differs from default_change_audit.py: the
environment is the board's (the registered knobs of ab-int4 / xl-cand4 and no R40 compile knobs: every compiler knob at
its default), and the point list is the 145 board points. Domain: compile-only (static). Not measured: numerics,
execution, performance.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve()
TOOLS = HERE.parents[2]
sys.path.insert(0, str(TOOLS/'performance_harness'))
sys.path.insert(0, str(TOOLS/'r40'))
import default_change_audit as D  # noqa: E402

# The board's environment (registration of ab-int4 / xl-cand4: knobs TNCA_ACTIVE_CORES=3, TNCA_TORCH_DEVICE=native,
# TNCA_TRANSFER_POLICY=resident; backend fpga-u280-multicore; profile core-vrf-sync-v5-x8-g2c4-dp; opt level 2 is
# archbench.run's default). Compile-only additions: TNCA_LAUNCH=skip and the kernel dump.
BOARD = dict(TNCA_ACTIVE_CORES='3', TNCA_TORCH_DEVICE='native', TNCA_TRANSFER_POLICY='resident',
             TNCA_BACKEND='fpga-u280-multicore', TNCA_PROFILE='core-vrf-sync-v5-x8-g2c4-dp', TNCA_OPT_LEVEL='2',
             TNCA_TRITON='1', TNCA_LAUNCH='skip', TNCA_KERNEL_DUMP='1', CUDA_VISIBLE_DEVICES='',
             PYTHONDONTWRITEBYTECODE='1')
THREADS = dict(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')


def run(a):
    root = a.source_root.resolve()
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=a.resume)
    sys.path[:0] = [str(root)]
    from archbench.provenance import software_tree
    tree = software_tree(root, refresh=True)
    points = [l.split() for l in Path(a.ids).read_text().splitlines() if l.strip()]
    extra = dict(kv.split('=', 1) for kv in a.set or [])
    report = dict(schema='tnca-r42-int5-audit/1', status='running', label=a.label, software_tree=tree,
                  source_root=str(root), host=os.uname().nodename, board_env=BOARD, extra_env=extra,
                  method='compile-only (static); native tnca device over a host-memory stand-in session; fresh '
                         'process and private caches per point; every launch skipped; no device session',
                  started=time.strftime('%Y-%m-%dT%H:%M:%S%z'), points={})
    lock = threading.Lock()
    heavy_lock = threading.Semaphore(a.heavy_jobs)
    if a.resume and (a.out/'report.json').is_file():
        old = json.loads((a.out/'report.json').read_text())
        report['points'] = {p: r for p, r in old['points'].items() if r.get('status') in ('pass', 'fail')
                            and old.get('software_tree') == tree}

    def save():
        with lock:
            tmp = a.out/'report.tmp'
            tmp.write_text(json.dumps(report, indent=1, default=str)+'\n')
            tmp.replace(a.out/'report.json')

    def one(pid, sha):
        if pid in report['points']:
            return
        heavy = D.heavy(pid) or '/xl/' in pid
        if heavy:
            heavy_lock.acquire()
        try:
            run_dir = a.out/'runs'/pid.replace('/', '__')
            subprocess.run(['rm', '-rf', str(run_dir)])
            run_dir.mkdir(parents=True)
            for d in ('triton_cache', 'triton_home', 'inductor_cache', 'tmp', 'dump'):
                (run_dir/d).mkdir()
            env = {k: v for k, v in os.environ.items() if not k.startswith(('TNCA_', 'TRITON_', 'TORCHINDUCTOR_'))}
            env.update(BOARD, **THREADS, **extra)
            if a.torch_extensions_dir:      # own build of the device extension per tree: two trees must not share one
                env['TORCH_EXTENSIONS_DIR'] = str(a.torch_extensions_dir)
            env.update(PYTHONPATH=os.pathsep.join(str(x) for x in (root, root/'python', root/'compiler/python',
                                                                   root/'tools/asm')),
                       TRITON_CACHE_DIR=str(run_dir/'triton_cache'), TRITON_HOME=str(run_dir/'triton_home'),
                       TORCHINDUCTOR_CACHE_DIR=str(run_dir/'inductor_cache'), TMPDIR=str(run_dir/'tmp'),
                       TNCA_COMPILE_CACHE_DIR=str(run_dir/'inductor_cache'), TNCA_DUMP_DIR=str(run_dir/'dump'))
            cmd = [sys.executable, '-u', str(TOOLS/'performance_harness'/'default_change_audit.py'), 'child',
                   '--source-root', str(root), '--software-tree', tree, '--point', pid, '--point-sha256', sha,
                   '--run-dir', str(run_dir)]
            started = time.monotonic()
            with open(run_dir/'child.log', 'w') as fh:
                try:
                    code = subprocess.run(['nice', '-n', '19', *cmd], cwd=run_dir, env=env, stdout=fh,
                                          stderr=subprocess.STDOUT, timeout=a.timeout).returncode
                except subprocess.TimeoutExpired:
                    code = 'timeout'
            try:
                res = json.loads((run_dir/'result.json').read_text())
            except Exception:                                    # noqa: BLE001
                res = dict(status='fail', error='child left no result')
            if code == 'timeout' or res.get('status') == 'incomplete' or (code != 0 and res.get('status') == 'pass'):
                tail = (run_dir/'child.log').read_text(errors='replace')[-2000:]
                res.update(status='fail', error=res.get('error') or f'child exit {code}: {tail}')
            for d in ('triton_cache', 'inductor_cache', 'triton_home', 'tmp'):
                subprocess.run(['rm', '-rf', str(run_dir/d)])
            res['process_wall_seconds'] = round(time.monotonic()-started, 1)
            with lock:
                report['points'][pid] = res
            save()
            print(f'{time.strftime("%H:%M:%S")} {res["status"]:4s} {res["process_wall_seconds"]:7.1f}s {pid}'
                  + ('' if res['status'] == 'pass' else f'\n    {str(res.get("error"))[:300]}'), flush=True)
        finally:
            if heavy:
                heavy_lock.release()

    save()
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for f in [ex.submit(one, pid, sha) for pid, sha in points]:
            f.result()
    report['software_tree_after'] = software_tree(root, refresh=True)
    report['status'] = 'complete' if report['software_tree_after'] == tree else 'tree-changed'
    report['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    report['summary'] = dict(points=len(report['points']),
                             passed=sum(r['status'] == 'pass' for r in report['points'].values()))
    save()
    print(json.dumps(report['summary']))
    return 0


def compare(a):
    control = json.loads(a.control.read_text())
    cand = json.loads(a.candidate.read_text())
    control['_dir'], cand['_dir'] = str(a.control.parent), str(a.candidate.parent)
    rows = D.compare_points(control, cand)
    out_rows = {}
    for pid, r in rows.items():
        c, n = control['points'][pid], cand['points'][pid]
        if r['status'] == 'not-compared':
            out_rows[pid] = r
            continue
        cl, nl = c['launches'], n['launches']
        kc = {}
        for l in cl:
            kc[l['kernel']] = kc.get(l['kernel'], 0)+1
        r = dict(r)
        r.update(control_launches=len(cl), candidate_launches=len(nl), control_kernels=len(c['kernels']),
                 candidate_kernels=len(n['kernels']),
                 text_changed_kernels=sum(1 for k in r['changed_kernels'] if 'code text' in k['change']
                                          or 'only in' in k['change']),
                 structure_changed_kernels=sum(1 for k in r['changed_kernels'] if 'launch structure' in k['change']),
                 launch_count_changed=len(cl) != len(nl))
        out_rows[pid] = r
    ch = sorted(p for p, r in out_rows.items() if r['status'] == 'changed')
    lc = sorted(p for p, r in out_rows.items() if r.get('launch_count_changed'))
    nc = sorted(p for p, r in out_rows.items() if r['status'] == 'not-compared')
    summary = dict(points=len(out_rows), unchanged=sum(r['status'] == 'unchanged' for r in out_rows.values()),
                   changed=len(ch), launch_count_changed=len(lc), not_compared=len(nc),
                   control_failed=sorted(p for p, r in control['points'].items() if r['status'] != 'pass'),
                   candidate_failed=sorted(p for p, r in cand['points'].items() if r['status'] != 'pass'))
    a.out.write_text(json.dumps(dict(control=dict(label=control['label'], software_tree=control['software_tree']),
                                     candidate=dict(label=cand['label'], software_tree=cand['software_tree']),
                                     summary=summary, points=out_rows), indent=1)+'\n')
    lines = ['| point | status | kernels (ctl/new) | launches (ctl/new) | changed kernels (text/structure) |',
             '|---|---|---|---|---|']
    for pid in sorted(out_rows):
        r = out_rows[pid]
        if r['status'] == 'not-compared':
            lines.append(f'| {pid} | NOT COMPARED (control {r["control"]}, candidate {r["candidate"]}) | | | |')
            continue
        lines.append(f'| {pid} | {r["status"]} | {r["control_kernels"]}/{r["candidate_kernels"]} | '
                     f'{r["control_launches"]}/{r["candidate_launches"]}'
                     f'{" (launch count changed)" if r["launch_count_changed"] else ""} | '
                     f'{r["text_changed_kernels"]}/{r["structure_changed_kernels"]} |')
    a.table.write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--source-root', type=Path, required=True)
    r.add_argument('--ids', required=True)
    r.add_argument('--label', required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--jobs', type=int, default=1)
    r.add_argument('--heavy-jobs', type=int, default=1)
    r.add_argument('--timeout', type=float, default=14400)
    r.add_argument('--resume', action='store_true')
    r.add_argument('--torch-extensions-dir', type=Path)
    r.add_argument('--set', action='append', help='extra env K=V (an ablation knob)')
    m = sub.add_parser('compare')
    m.add_argument('--control', type=Path, required=True)
    m.add_argument('--candidate', type=Path, required=True)
    m.add_argument('--out', type=Path, required=True)
    m.add_argument('--table', type=Path, required=True)
    a = ap.parse_args()
    return dict(run=run, compare=compare)[a.cmd](a)


if __name__ == '__main__':
    raise SystemExit(main())
