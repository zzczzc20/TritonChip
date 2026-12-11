#!/usr/bin/env python3
"""int6 gate: summary of two audit145.py reports (control = C5, candidate = merged) and of audit145.py's compare output.

usage: audit_summary.py CTL_REPORT CAND_REPORT COMPARE_JSON OUT_PREFIX
Writes OUT_PREFIX_points.md (per point: status, launches, kernels, text bytes, changed / unchanged, flags) and prints the totals:
points passing per tree, changed / unchanged / launch-count-changed points, summed unique-kernel text bytes (per family and total), and the
counts of kernels carrying a `*fallback*` or `*refused*` decision in each tree (per key, total and per-point differences).
Domain: compile-only / static. Reads reports only; runs nothing."""
import collections
import json
import sys


def load(p):
    return json.load(open(p))


def kfl(p):
    """per-kernel decision keys containing fallback / refused with a truthy value"""
    out = collections.Counter()
    for name, k in p.get('kernels', {}).items():
        for key, v in (k.get('decisions') or {}).items():
            if ('fallback' in key or 'refused' in key) and v:
                out[key] += 1
    return out


def family(pid):
    return pid.split('/')[0]


def main():
    ctl, cand, cmp_ = load(sys.argv[1]), load(sys.argv[2]), load(sys.argv[3])
    pre = sys.argv[4]
    P, C, M = ctl['points'], cand['points'], cmp_['points']
    ids = sorted(set(P) | set(C))
    tot = collections.Counter()
    fam = collections.defaultdict(lambda: [0, 0])
    keys_c, keys_n = collections.Counter(), collections.Counter()
    diff_rows = []
    lines = ['| point | status ctl/cand | launches ctl/cand | kernels ctl/cand | text bytes ctl/cand | change | decision-key count diffs (ctl -> cand) |',
             '|---|---|---|---|---|---|---|']
    launch_changed = []
    for pid in ids:
        p, c = P.get(pid), C.get(pid)
        if not p or not c:
            lines.append(f'| {pid} | {p and p["status"]} / {c and c["status"]} | | | | NOT COMPARED | |')
            continue
        bp = sum(k['text_bytes'] for k in p['kernels'].values()) if p['status'] == 'pass' else 0
        bc = sum(k['text_bytes'] for k in c['kernels'].values()) if c['status'] == 'pass' else 0
        fam[family(pid)][0] += bp
        fam[family(pid)][1] += bc
        tot['bytes_ctl'] += bp
        tot['bytes_cand'] += bc
        tot['pass_ctl'] += p['status'] == 'pass'
        tot['pass_cand'] += c['status'] == 'pass'
        kp, kc = kfl(p), kfl(c)
        keys_c.update(kp)
        keys_n.update(kc)
        d = {k: (kp.get(k, 0), kc.get(k, 0)) for k in set(kp) | set(kc) if kp.get(k, 0) != kc.get(k, 0)}
        m = M.get(pid, {})
        ch = m.get('status', '?')
        lc = len(p.get('launches', [])) != len(c.get('launches', []))
        if lc:
            launch_changed.append((pid, len(p['launches']), len(c['launches'])))
        if d:
            diff_rows.append((pid, d))
        lines.append(f'| {pid} | {p["status"]}/{c["status"]} | {len(p.get("launches", []))}/{len(c.get("launches", []))}'
                     f'{" (changed)" if lc else ""} | {len(p.get("kernels", {}))}/{len(c.get("kernels", {}))} | {bp}/{bc} | {ch} | '
                     f'{"; ".join(f"{k} {a}->{b}" for k, (a, b) in sorted(d.items()))} |')
    open(pre + '_points.md', 'w').write('\n'.join(lines) + '\n')
    s = cmp_['summary']
    print('points:', len(ids), 'pass ctl', tot['pass_ctl'], 'pass cand', tot['pass_cand'])
    print('compare summary:', json.dumps({k: v for k, v in s.items() if k not in ('control_failed', 'candidate_failed')}),
          'control_failed', s['control_failed'], 'candidate_failed', s['candidate_failed'])
    print('summed text bytes ctl', tot['bytes_ctl'], 'cand', tot['bytes_cand'],
          '%+.2f %%' % (100 * (tot['bytes_cand'] / tot['bytes_ctl'] - 1)) if tot['bytes_ctl'] else '')
    print('per family (ctl -> cand bytes, %):')
    for f, (a, b) in sorted(fam.items()):
        print('  %-22s %9d -> %9d  %+6.1f %%' % (f, a, b, 100 * (b / a - 1) if a else 0))
    print('launch-count changed points:', len(launch_changed))
    for x in launch_changed:
        print('  %s %d -> %d' % x)
    print('kernels carrying a fallback / refused decision, summed over the points: ctl vs cand')
    for k in sorted(set(keys_c) | set(keys_n)):
        print('  %-34s %4d -> %4d' % (k, keys_c.get(k, 0), keys_n.get(k, 0)))
    print('points whose counts differ:', len(diff_rows))
    for pid, d in diff_rows:
        print('  %s %s' % (pid, '; '.join(f'{k} {a}->{b}' for k, (a, b) in sorted(d.items()))))


if __name__ == '__main__':
    main()
