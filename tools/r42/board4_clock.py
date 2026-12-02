#!/usr/bin/env python3
"""R42 board4: pre-load clock-qualification evidence of the link-2 image, derived from raw files.

    board4_clock.py cdc-draft   --cdc cdc.rpt --reviewed RUN3_REVIEW.json --image X.xclbin --out cdc_review.draft.json
    board4_clock.py cdc-confirm --draft cdc_review.draft.json --by "WHO, WHEN, WHY" --out cdc_review.json
    board4_clock.py image-source --commit C --rtl-commit R --image X.xclbin --info xclbinutil_info_full.txt
                                 --x86-list LIST --tarball-sha SHA --out image_source.json

`cdc-draft` compares the Critical CDC findings of the new routed report with the individually reviewed list of an
earlier image (rule, source, destination) and writes a DRAFT: status `draft-needs-confirmation`, no disposition. Any
finding that is new, or absent, is listed under `new_findings` / `absent_findings` and makes the draft unconfirmable.
It never writes an accepted disposition.

`cdc-confirm` is the one step that turns a draft into the review file tnca.operating_clock.validate_candidate_cdc
reads. It exists for the lead (or the author) to run: it requires `--by` (who confirms and why, free text), refuses a
draft with any new or absent finding, and carries the earlier review's disposition and review text of every finding
over verbatim (`carried_over_from` names the file and its sha256). The worker that produced the draft does not run it.

`image-source` records what ties the xclbin to the frozen source (the build ledger): the commit, the sha256 of every
file of the build source tree on the build host against the same commit in git, the v++ command line stored inside the
xclbin, the image parameter file. It does not reproduce the build.
"""
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'tnca-candidate-cdc-review/1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def critical_endpoints(text):
    """(rule, source, destination) of every Critical row, exactly as operating_clock.validate_candidate_cdc reads them."""
    rows = []
    for line in text.splitlines():
        match = re.match(r'\s*\d+\s+(CDC-\d+)\s+Critical\s', line)
        if match:
            fields = line.split()
            rows.append((match.group(1), fields[-2], fields[-1]))
    return rows


def cdc_draft(cdc, reviewed, image):
    actual = critical_endpoints(Path(cdc).read_text())
    if not actual or len(actual) != len(set(actual)):
        raise ValueError('critical CDC endpoints are absent or duplicated')
    earlier = json.loads(Path(reviewed).read_text())
    if earlier.get('schema') != SCHEMA or earlier.get('status') != 'pass':
        raise ValueError('the reference review is not a passing candidate CDC review')
    rows = {(r['rule'], r['source'], r['destination']): r for r in earlier['reviewed_critical']}
    if len(rows) != len(earlier['reviewed_critical']):
        raise ValueError('the reference review has duplicate endpoints')
    current = set(actual)
    findings = []
    for key in actual:
        ref = rows.get(key)
        findings.append(dict(rule=key[0], source=key[1], destination=key[2], severity='Critical',
                             disposition=None, review=None,
                             reference_disposition=ref and ref['disposition'], reference_review=ref and ref['review']))
    new = sorted(current - set(rows))
    absent = sorted(set(rows) - current)
    return dict(schema=SCHEMA, kind='cdc-review', status='draft-needs-confirmation', image_sha256=sha(image),
                cdc_report_sha256=sha(cdc), raw_critical=len(actual),
                reference=dict(file=str(Path(reviewed)), sha256=sha(reviewed), image_sha256=earlier['image_sha256'],
                               cdc_report_sha256=earlier['cdc_report_sha256'], raw_critical=earlier['raw_critical'],
                               qualification=earlier.get('qualification'), review_scope=earlier.get('review_scope')),
                identical_to_reference=not new and not absent,
                new_findings=[dict(rule=r, source=s, destination=d) for r, s, d in new],
                absent_findings=[dict(rule=r, source=s, destination=d) for r, s, d in absent],
                reviewed_critical=findings,
                note='a draft: no disposition is written here. cdc-confirm (run by the lead or the author) carries the reference '
                     'dispositions over only when the endpoint sets are identical')


def cdc_confirm(draft_path, by, out):
    draft = json.loads(Path(draft_path).read_text())
    if draft.get('status') != 'draft-needs-confirmation' or draft.get('schema') != SCHEMA:
        raise ValueError('not an unconfirmed CDC review draft')
    if not by or not by.strip():
        raise ValueError('--by is required: who confirms, and why')
    if draft['new_findings'] or draft['absent_findings'] or not draft['identical_to_reference']:
        raise ValueError(f'{len(draft["new_findings"])} new and {len(draft["absent_findings"])} absent findings: each needs an '
                         'individual review by the lead or the author; nothing is carried over')
    rows = []
    for row in draft['reviewed_critical']:
        if not row['reference_disposition'] or not row['reference_review']:
            raise ValueError('a finding has no reference disposition and review text to carry over')
        rows.append(dict(rule=row['rule'], source=row['source'], destination=row['destination'], severity='Critical',
                         disposition=row['reference_disposition'], review=row['reference_review']))
    ref = draft['reference']
    return dict(schema=SCHEMA, kind='cdc-review', status='pass',
                qualification='accepted-for-conditional-operation-with-scoped-platform-findings-carried-over',
                image_sha256=draft['image_sha256'], cdc_report_sha256=draft['cdc_report_sha256'],
                raw_critical=draft['raw_critical'],
                review_scope='Unmodified vendor platform only; the critical (rule, source, destination) set is identical to the '
                             'individually reviewed set of the reference image; raw severity retained.',
                carried_over_from=dict(file=ref['file'], sha256=ref['sha256'], image_sha256=ref['image_sha256'],
                                       cdc_report_sha256=ref['cdc_report_sha256']),
                confirmed_by=by.strip(), draft_sha256=sha(draft_path), reviewed_critical=rows)


def image_source(commit, rtl_commit, image, info, x86_list, tarball_sha):
    """Compare the build host's source listing (sha256sum lines; the first line is the tarball) with git."""
    full = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', commit + '^{commit}'], capture_output=True, text=True,
                          check=True).stdout.strip()
    rtl_full = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', rtl_commit + '^{commit}'], capture_output=True,
                              text=True, check=True).stdout.strip()
    lines = Path(x86_list).read_text().splitlines()
    first, rest = lines[0].split(), lines[1:]
    if first[0] != tarball_sha:
        raise ValueError('build-host tarball sha256 differs from the recorded one')
    host = {}
    for line in rest:
        digest, path = line.split(None, 1)
        host[path.strip()] = digest
    dirs = sorted({p.split('/')[0] if not p.startswith(('flow/', 'evidence/')) else '/'.join(p.split('/')[:3]) for p in host})
    with tempfile.TemporaryDirectory(prefix='board4src_') as tmp:
        archive = subprocess.Popen(['git', '-C', str(ROOT), 'archive', full, '--', 'rtl', 'flow/fpga', 'fpga',
                                    'evidence/r42/clk/images'], stdout=subprocess.PIPE)
        subprocess.run(['tar', 'xf', '-', '-C', tmp], stdin=archive.stdout, check=True)
        if archive.wait():
            raise ValueError('git archive failed')
        git = {str(p.relative_to(tmp)): sha(p) for p in Path(tmp).rglob('*') if p.is_file()}
    mismatched = sorted(p for p in set(host) | set(git) if host.get(p) != git.get(p))
    text = Path(info).read_text()
    cmd = re.search(r'Command Line:\s*(v\+\+ .*)', text)
    uuid = re.search(r'UUID \(xclbin\):\s*(\S+)', text)
    params = 'evidence/r42/clk/images/clk_joint_J1_lf_fwd.tcl'
    return dict(schema='tnca-r42-image-source/1', image_sha256=sha(image), image_uuid=uuid.group(1).lower() if uuid else None,
                software_commit=full, rtl_commit=rtl_full, image_parameters=params, image_parameters_sha256=host.get(params),
                build_host_tarball_sha256=first[0], compared_files=len(set(host) | set(git)), mismatched_files=mismatched,
                compared_trees=['rtl', 'flow/fpga', 'fpga', 'evidence/r42/clk/images'],
                vpp_command_line=cmd.group(1).strip() if cmd else None, info_sha256=sha(info),
                scope='ledger: the sha256 of every file of rtl/, flow/fpga/, fpga/ and the image parameter directory of the build '
                      'host tree used by the link equals the same file of the commit in git, and the xclbin carries the v++ command '
                      'line that names that tree; it does not reproduce the Vivado build')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('cdc-draft')
    d.add_argument('--cdc', type=Path, required=True)
    d.add_argument('--reviewed', type=Path, required=True)
    d.add_argument('--image', type=Path, required=True)
    d.add_argument('--out', type=Path, required=True)
    c = sub.add_parser('cdc-confirm')
    c.add_argument('--draft', type=Path, required=True)
    c.add_argument('--by', required=True)
    c.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('image-source')
    for name in ('commit', 'rtl-commit', 'tarball-sha'):
        s.add_argument('--' + name, required=True)
    for name in ('image', 'info', 'x86-list', 'out'):
        s.add_argument('--' + name, type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == 'cdc-draft':
        result = cdc_draft(a.cdc, a.reviewed, a.image)
    elif a.cmd == 'cdc-confirm':
        result = cdc_confirm(a.draft, a.by, a.out)
    else:
        result = image_source(a.commit, a.rtl_commit, a.image, a.info, a.x86_list, a.tarball_sha)
    with a.out.open('x') as f:
        f.write(json.dumps(result, indent=1) + '\n')
    print(a.cmd, 'written', a.out)


if __name__ == '__main__':
    main()
