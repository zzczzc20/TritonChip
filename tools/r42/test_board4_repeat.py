#!/usr/bin/env python3
"""Tests of the one-point repeat of the original suite (board4 follow-up): `board_ab.py register --suite original --only POINT
--of NAME` and `board_compare.py --new-repeat`. Light and local (no torch, no board, no Vivado).

    python3 -m unittest tools/r42/test_board4_repeat.py        (from the repository root)

The repeat archives of these tests are SYNTHETIC: a record of another point is cloned and relabelled in a temporary directory,
with a cycle count chosen by the test. Nothing here is a measurement, and no test writes into evidence/.
"""
import argparse
import copy
import io
import json
import os
import math
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import board_ab                                                      # noqa: E402
import test_board4 as tb                                             # noqa: E402

ROOT = tb.ROOT
BOARD = ROOT/'evidence/r42/board'
MISSING = 'op.matmul/large/fp16-m2048-k2048-n2048'
CLONE_OF = 'op.matmul/large/fp32-m2048-k2048-n2048'
MAIN = BOARD/'ab-int4/records.tgz'
MAIN_REL = 'evidence/r42/board/ab-int4/records.tgz'      # relative, as the stored comparison names it
HAVE = all(p.is_file() for p in (MAIN, BOARD/'ab-int4/comparison.json', BOARD/'xl-cand3/stop2_records.tgz',
                                 BOARD/'b41-run3-base/records.tgz'))
C4 = 'd91b692f8e7542cae3b26c6385f3985145844f2c'
GUARD = '01a2b256870c086ecf510546270bc53b4158d8cf'


def run_tool(script, *args):
    return subprocess.run([sys.executable, str(ROOT/'tools/r42'/script), *args], capture_output=True, text=True, cwd=ROOT)


def members(path):
    with tarfile.open(path) as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}


def write_archive(path, files):
    with tarfile.open(path, 'w:gz') as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def original(files, suffix):
    names = [n for n in files if n.endswith('/original/' + suffix)]
    assert len(names) == 1, names
    return names[0]


def old_sha():
    """point_sha256 of MISSING on the old side (the run-3 records)."""
    files = members(ROOT/'evidence/r41/hbm_bw/g4/run3/board/original113_records.tgz')
    for r in map(json.loads, files[original(files, 'formal.jsonl')].decode().splitlines()):
        if r['point_id'] == MISSING:
            return r['point_sha256'], r
    raise AssertionError('missing point not in the run-3 records')


def make_repeat(dst, *, point=MISSING, cycles=3_000_000_000, clone_of=CLONE_OF, qid='ab-int4r', batch_edit=None,
                record_edit=None, status_pass=True, registered_extra=()):
    """A SYNTHETIC repeat archive of one point: the record of `clone_of` of the main run, relabelled as `point`."""
    files = members(MAIN)
    main_formal = [json.loads(l) for l in files[original(files, 'formal.jsonl')].decode().splitlines() if l.strip()]
    main_batch = json.loads(files[original(files, 'batch.json')])
    record = copy.deepcopy(next(r for r in main_formal if r['point_id'] == clone_of))
    sha, old_record = old_sha()
    record.update(point_id=point, point_sha256=sha, family=old_record['family'], tier=old_record['tier'])
    t = record['timings']['device-cycles-serial-grid']
    t.update(samples=[cycles], median=cycles, p95=cycles)
    if not status_pass:
        record['status'] = 'numeric-error'
    if record_edit:
        record_edit(record)
    batch = copy.deepcopy(main_batch)
    batch.update(configurations=1 + len(registered_extra), formal={point: ['synthetic']}, samples={point: {}},
                 failed_configurations=[], missing_formal=[], status='complete')
    for extra in registered_extra:
        batch['formal'][extra] = []
    if batch_edit:
        batch_edit(batch)
    base = f'queue/{qid}/original/'
    write_archive(dst, {base + 'batch.json': json.dumps(batch).encode(), base + 'formal.jsonl': (json.dumps(record) + '\n').encode()})


def rewrite_main(dst, edit):
    files = members(MAIN)
    name = original(files, 'batch.json')
    batch = json.loads(files[name])
    edit(batch)
    files[name] = json.dumps(batch).encode()
    write_archive(dst, files)


def compare(tmp, *extra, cross=True, new=MAIN_REL):
    out = Path(tmp)/'out.json'
    args = (['--cross-image'] if cross else []) + ['--new', str(new), '--out', str(out), *extra]
    result = run_tool('board_compare.py', *args)
    return result, (json.loads(out.read_text()) if out.is_file() else None)


# --------------------------------------------------------------------------------------------------- comparison

@unittest.skipUnless(HAVE, 'round-4 record archives not present')
class NewRepeat(unittest.TestCase):
    def test_existing_ab_int4_comparison_reproduces(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, got = compare(tmp)
            self.assertEqual(result.returncode, 0, result.stderr)
            stored = json.loads((BOARD/'ab-int4/comparison.json').read_text())
            self.assertEqual(got['old']['path'], str(ROOT/'evidence/r41/hbm_bw/g4/run3/board/original113_records.tgz'))
            got['old']['path'] = stored['old']['path']                  # the stored file names the lead checkout's path
            self.assertEqual(got, stored)
            self.assertEqual((got['points_compared'], round(got['geomean_new_over_old'], 4), len(got['problems'])), (112, 0.3404, 1))
            self.assertEqual(got['problems'], [dict(point=MISSING, problem='no formal record in new')])
            self.assertTrue(got['scope'].startswith('INCOMPLETE'))
            self.assertNotIn('repeats', got['new'])

    def test_synthetic_repeat_completes_the_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            make_repeat(tmp/'rep.tgz', cycles=3_000_000_000)
            result, merged = compare(tmp, '--new-repeat', str(tmp/'rep.tgz'))
            self.assertEqual(result.returncode, 0, result.stderr)
            _, base = compare(tmp)
            self.assertEqual((merged['points_compared'], merged['problems']), (113, []))
            self.assertEqual(merged['scope'], 'complete: all 113 points pass on both sides; 1 of them from a repeat registration '
                                              '(labelled in new.repeats)')
            self.assertEqual(merged['new']['repeats'][0]['points_taken'], [MISSING])
            self.assertEqual(merged['new']['repeats'][0]['queue_id'], 'ab-int4r')
            self.assertEqual(merged['new']['replaced_failures'][MISSING]['listed_failed_or_missing'], True)
            self.assertEqual(merged['new']['batch_status'], 'failed-preserved')      # the main run's own status stays visible
            labelled = [r for r in merged['rows'] if 'new_from_repeat' in r]
            self.assertEqual([r['point'] for r in labelled], [MISSING])
            row = labelled[0]
            old_cycles = row['old_cycles']
            self.assertEqual(row['new_cycles'], 3_000_000_000)
            self.assertEqual(row['new_over_old'], (3_000_000_000/135_000_000)/(old_cycles/100_000_000))
            # every other row is the main run's row, unchanged
            by_point = {r['point']: r for r in merged['rows']}
            for r in base['rows']:
                self.assertEqual(by_point[r['point']], r)
            self.assertEqual(len(merged['rows']), len(base['rows']) + 1)
            expected = math.exp(sum(math.log(r['new_over_old']) for r in merged['rows'])/113)
            self.assertAlmostEqual(merged['geomean_new_over_old'], expected, places=12)

    def test_merged_output_feeds_board_compare_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            make_repeat(tmp/'rep.tgz')
            result, merged = compare(tmp, '--new-repeat', str(tmp/'rep.tgz'))
            self.assertEqual(result.returncode, 0, result.stderr)
            (tmp/'orig.json').write_text(json.dumps(merged))
            tb.retag(BOARD/'xl-cand3/stop2_records.tgz', tmp/'xnew.tgz', 135_000_000, tb.LINK2_SHA)
            tb.retag(BOARD/'xl-cand3r/records.tgz', tmp/'xrep.tgz', 135_000_000, tb.LINK2_SHA)
            x = run_tool('board_compare_xl.py', '--cross-image', '--old', 'evidence/r42/board/xl-base/records.tgz', '--new',
                         str(tmp/'xnew.tgz'), '--new-repeat', str(tmp/'xrep.tgz'), '--out', str(tmp/'x.json'))
            self.assertEqual(x.returncode, 0, x.stderr)
            r = run_tool('board_compare_all.py', '--orig', str(tmp/'orig.json'), '--xl', str(tmp/'x.json'), '--out', str(tmp/'c.json'))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn('NOT CERTIFIED', r.stderr)
            combined = json.loads((tmp/'c.json').read_text())
            self.assertEqual(combined['points'], 113 + 32)
            self.assertIn('device time', combined['domain'])
            # the unmerged (incomplete) comparison is flagged by the same tool
            _, base = compare(tmp)
            (tmp/'orig_base.json').write_text(json.dumps(base))
            r = run_tool('board_compare_all.py', '--orig', str(tmp/'orig_base.json'), '--xl', str(tmp/'x.json'))
            self.assertIn('NOT CERTIFIED', r.stderr)

    def test_repeat_in_default_mode_needs_the_same_clock(self):
        """--new-repeat also works in default (same-clock) mode: the round-3 records with a synthetic repeat of one point."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            files = members(BOARD/'ab-int3/records.tgz')
            formal = original(files, 'formal.jsonl')
            lines = files[formal].decode().splitlines()
            victim = next(json.loads(l) for l in lines if json.loads(l)['family'] == 'add')['point_id']
            kept = [l for l in lines if json.loads(l)['point_id'] != victim]
            files[formal] = ('\n'.join(kept) + '\n').encode()
            name = original(files, 'batch.json')
            batch = json.loads(files[name])
            batch.update(failed_configurations=[victim], missing_formal=[victim], status='failed-preserved')
            files[name] = json.dumps(batch).encode()
            write_archive(tmp/'main.tgz', files)
            # the repeat: the removed record itself, in an archive of its own
            record = next(l for l in lines if json.loads(l)['point_id'] == victim)
            rb = copy.deepcopy(json.loads(files[name]))
            rb.update(configurations=1, formal={victim: ['x']}, samples={}, failed_configurations=[], missing_formal=[], status='complete')
            write_archive(tmp/'rep.tgz', {'queue/ab-int3r/original/batch.json': json.dumps(rb).encode(),
                                          'queue/ab-int3r/original/formal.jsonl': (record + '\n').encode()})
            r = run_tool('board_compare.py', '--old', 'evidence/r42/board/b41-run3-base/records.tgz', '--new', str(tmp/'main.tgz'),
                         '--new-repeat', str(tmp/'rep.tgz'), '--out', str(tmp/'o.json'))
            self.assertEqual(r.returncode, 0, r.stderr)
            merged = json.loads((tmp/'o.json').read_text())
            stored = json.loads((BOARD/'ab-int3/comparison.json').read_text())
            self.assertTrue(merged['scope'].startswith('complete'))
            by_point = {r['point']: r for r in merged['rows']}
            for row in stored['rows']:
                expected = dict(row)
                if row['point'] == victim:
                    expected['new_from_repeat'] = 'ab-int3r'
                self.assertEqual(by_point[row['point']], expected)
            self.assertAlmostEqual(merged['geomean_new_over_old'], stored['geomean_new_over_old'], places=12)

    def refused(self, tmp, why, *extra, new=MAIN, cross=True):
        result, got = compare(tmp, *extra, new=new, cross=cross)
        self.assertNotEqual(result.returncode, 0, why)
        self.assertIsNone(got, why)
        return result.stderr + result.stdout

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            main_ok = next(json.loads(l)['point_id'] for l in members(MAIN)[original(members(MAIN), 'formal.jsonl')].decode().splitlines()
                           if l.strip())
            cases = []

            def repeat(label, message, **kw):
                dst = tmp/(label.replace(' ', '_') + '.tgz')
                make_repeat(dst, **kw)
                cases.append((label, dst, message))

            repeat('point that passes in main', 'already has a passing', point=main_ok, clone_of=main_ok)
            repeat('configuration main does not have', 'does not have', registered_extra=('op.add/tiny/not-a-point',))
            repeat('other image', 'must share image', batch_edit=lambda b: b['board'].update(image_sha256='0'*64))
            repeat('other clock', 'must share image', batch_edit=lambda b: b['board'].update(clock_hz=100_000_000))
            repeat('other clock evidence', 'must share image', batch_edit=lambda b: b['board'].update(clock_evidence_sha256='1'*64))
            repeat('other software tree', 'must share image', batch_edit=lambda b: b.update(software_tree='files:' + '2'*64))
            repeat('other backend arguments', 'must share image', batch_edit=lambda b: b['board']['backend_args'].update(core_count=1))
            repeat('other knobs', 'other knobs', record_edit=lambda r: r['platform']['knobs'].update(TNCA_ACTIVE_CORES='1'))
            for label, dst, message in cases:
                with self.subTest(label):
                    text = self.refused(tmp, label, '--new-repeat', str(dst))
                    self.assertIn(message, text)
            with self.subTest('point neither failed nor missing in main'):
                make_repeat(tmp/'plain.tgz')
                rewrite_main(tmp/'main_listed_nothing.tgz', lambda b: b.update(failed_configurations=[], missing_formal=[]))
                self.assertIn('neither failed nor missing', self.refused(tmp, 'x', '--new-repeat', str(tmp/'plain.tgz'),
                                                                         new=tmp/'main_listed_nothing.tgz'))
            with self.subTest('the same point from two repeats'):
                make_repeat(tmp/'a.tgz', qid='ab-int4r')
                make_repeat(tmp/'b.tgz', qid='ab-int4s')
                self.assertIn('also taken', self.refused(tmp, 'x', '--new-repeat', str(tmp/'a.tgz'), '--new-repeat', str(tmp/'b.tgz')))
            with self.subTest('the main archive given as its own repeat'):
                self.assertIn('already has a passing', self.refused(tmp, 'x', '--new-repeat', str(MAIN)))

    def test_a_failing_or_redefined_repeat_record_is_kept_as_a_problem(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            make_repeat(tmp/'fail.tgz', status_pass=False)
            result, got = compare(tmp, '--new-repeat', str(tmp/'fail.tgz'))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(got['scope'].startswith('INCOMPLETE'))
            self.assertEqual(got['problems'], [dict(point=MISSING, problem='not a passing record in new')])
            self.assertEqual(got['points_compared'], 112)
            self.assertEqual(got['new']['repeats'][0]['points_taken'], [MISSING])
            make_repeat(tmp/'redef.tgz', record_edit=lambda r: r.update(point_sha256='3'*64))
            result, got = compare(tmp, '--new-repeat', str(tmp/'redef.tgz'))
            self.assertEqual(got['problems'], [dict(point=MISSING, problem='point definition differs')])

    def test_without_the_flag_a_repeat_changes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, got = compare(tmp)
            self.assertEqual((got['points_compared'], len(got['problems'])), (112, 1))
            self.assertNotIn('new_from_repeat', json.dumps(got))


# --------------------------------------------------------------------------------------------------- registration

@unittest.skipUnless(tb.have_commit('44070eb0') and tb.have_commit(C4) and tb.have_commit(GUARD), 'round-4 commits not available')
class OriginalSubsetRegistration(unittest.TestCase):
    NAME = 'ab-int4r'

    def register(self, tmp, only=(MISSING,), of='ab-int4', name=None, commit=C4):
        with patch('sys.stdout', new=io.StringIO()):
            board_ab.register(argparse.Namespace(name=name or self.NAME, commit=commit, src_dir='src_int4', knob=[], suite='original',
                                                 only=list(only), of=of, image='r42-link2', derived_from='44070eb0',
                                                 guard_commit=GUARD, spec_root=Path(tmp)))
        return Path(tmp)/(name or self.NAME)

    def load(self, path):
        return json.loads(Path(path).read_text())

    def test_committed_link2_registrations_regenerate_byte_for_byte(self):
        for name, suite in (('ab-int4', 'original'), ('xl-cand4', 'xl')):
            stored = ROOT/'spec/r42/board'/name
            if not stored.is_dir():
                self.skipTest(f'{stored} not present')
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                q = self.load(stored/'queue.json')
                r = q['registration']
                with patch.object(board_ab, 'utc', lambda: r['registered_utc']), patch('sys.stdout', new=io.StringIO()):
                    board_ab.register(argparse.Namespace(
                        name=name, commit=r['software']['commit'], src_dir='src_int4', knob=[], suite=suite, only=[], of=None,
                        image='r42-link2', derived_from=r['software']['derived_from']['commit'], guard_commit=r['guard']['commit'],
                        spec_root=Path(tmp)))
                for f in sorted(os.listdir(stored)):
                    self.assertEqual((Path(tmp)/name/f).read_bytes(), (stored/f).read_bytes(), f)

    def test_subset_differs_from_the_full_registration_only_where_intended(self):
        full = ROOT/'spec/r42/board/ab-int4'
        if not full.is_dir():
            self.skipTest('ab-int4 not present')
        with tempfile.TemporaryDirectory() as tmp:
            out = self.register(tmp)
            for fname_full, fname_sub in (('ab-int4.json', 'ab-int4r.json'), ('ab-int4-identity.json', 'ab-int4r-identity.json')):
                a = self.load(full/fname_full)
                b = json.loads((out/fname_sub).read_text().replace('ab-int4r', 'ab-int4'))
                for doc in (a, b):
                    for key in ('hypothesis',):
                        doc.pop(key)
                    for key in ('registered_utc', 'changes_against_run3', 'subset'):
                        doc['registration'].pop(key, None)
                self.assertEqual(a.pop('board_batches', None) is None, b.pop('board_batches', None) is None)
                self.assertEqual(a, b, fname_sub)
            full_manifest, sub_manifest = self.load(full/'ab-int4.json'), self.load(out/'ab-int4r.json')
            expand = full_manifest['board_batches']['original']['expand']
            config = sub_manifest['board_batches']['original']['configurations']
            self.assertEqual(sub_manifest['board_batches']['original'].keys(), {'sampling', 'configurations'})
            self.assertEqual(sub_manifest['board_batches']['original']['sampling'], 'device-rule')
            self.assertEqual(len(config), 1)
            self.assertEqual({json.dumps(e['knobs'], sort_keys=True) for e in expand}, {json.dumps(config[0]['knobs'], sort_keys=True)})
            suite = json.loads(git('show', f'{C4}:spec/r40/suites/large.json').stdout)
            self.assertEqual(config[0], dict(id=MISSING, point=MISSING, knobs=config[0]['knobs'],
                                             point_sha256=next(p['sha256'] for p in suite['points'] if p['id'] == MISSING)))
            self.assertEqual(sub_manifest['suites'], full_manifest['suites'])          # every frozen suite file stays registered
            queue_full, queue_sub = self.load(full/'queue.json'), self.load(out/'queue.json')
            self.assertEqual(queue_sub['checks'][-1], dict(manifest='suite', path='original/batch.json', field=['configurations'], equals=1))
            self.assertEqual(queue_sub['checks'][:-1], queue_full['checks'][:-1])
            for key in ('harness', 'image', 'python', 'budget_seconds'):
                self.assertEqual(queue_sub[key], queue_full[key], key)
            self.assertEqual(queue_sub['registration']['software'], queue_full['registration']['software'])
            self.assertEqual(queue_sub['registration']['guard'], queue_full['registration']['guard'])
            self.assertEqual(queue_sub['registration']['subset']['of'], 'ab-int4')
            self.assertNotIn('files', queue_sub)                                        # no runner file: board_batch.py unchanged
            self.assertIn('1 original ArchBench point', sub_manifest['hypothesis'])
            self.assertNotIn('113 original', sub_manifest['hypothesis'])

    def test_refusals_at_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            for only, of, message in ((('op.add/tiny/not-a-point',), 'ab-int4', 'not in the registered original suite'),
                                      ((MISSING, MISSING), 'ab-int4', 'not in the registered original suite')):
                with self.subTest(only), self.assertRaises(SystemExit) as error:
                    self.register(tmp, only=only, of=of)
                self.assertIn(message, str(error.exception))
            with self.assertRaises(SystemExit) as error:
                self.register(tmp, of=None)
            self.assertIn('--only needs --of', str(error.exception))
            self.assertFalse((Path(tmp)/self.NAME).exists())

    def test_board_batch_accepts_the_subset_and_still_checks_definitions(self):
        tb.isolate_imports(self)
        sys.path.insert(0, str(ROOT/'tools/performance_harness'))
        import board_batch
        with tempfile.TemporaryDirectory() as tmp:
            out = self.register(tmp)
            manifest = out/'ab-int4r.json'
            reg = board_batch.load(manifest, 'original', ROOT, Path(tmp)/'o', 'python')
            self.assertEqual(reg['order'], [MISSING])
            self.assertEqual(board_batch.schedule(reg), [(MISSING, 'q', 0, 1)])
            self.assertNotIn('coverage', reg['batch'])
            # the point definition is still compared with the frozen suite files
            spec = self.load(manifest)
            spec['board_batches']['original']['configurations'][0]['point_sha256'] = '4'*64
            bad = Path(tmp)/'bad.json'
            bad.write_text(json.dumps(spec))
            with self.assertRaisesRegex(board_batch.Refused, 'definition sha256'):
                board_batch.load(bad, 'original', ROOT, Path(tmp)/'o', 'python')
            # an unknown point is refused, a suite file whose hash changed is refused
            spec = self.load(manifest)
            spec['board_batches']['original']['configurations'][0].update(id='op.add/tiny/x', point='op.add/tiny/x')
            bad.write_text(json.dumps(spec))
            with self.assertRaises(board_batch.Refused):
                board_batch.load(bad, 'original', ROOT, Path(tmp)/'o', 'python')
            spec = self.load(manifest)
            spec['suites'][0]['sha256'] = '5'*64
            bad.write_text(json.dumps(spec))
            with self.assertRaisesRegex(board_batch.Refused, 'frozen suite changed'):
                board_batch.load(bad, 'original', ROOT, Path(tmp)/'o', 'python')
            # the coverage check is what a subset skips: with `coverage` re-added the one-point batch is refused
            spec = self.load(manifest)
            spec['board_batches']['original']['coverage'] = dict(
                suite='spec/r40/suites/hbm.json', sha256='7cebc8d2c6e6cab8a688418ce16e36785cd603385bff1e6028a0657c89120dfd')
            bad.write_text(json.dumps(spec))
            with self.assertRaisesRegex(board_batch.Refused, 'does not cover'):
                board_batch.load(bad, 'original', ROOT, Path(tmp)/'o', 'python')
            # the full registration still loads with its 113 points and its coverage
            full = ROOT/'spec/r42/board/ab-int4/ab-int4.json'
            if full.is_file():
                reg = board_batch.load(full, 'original', ROOT, Path(tmp)/'o', 'python')
                self.assertEqual((len(reg['order']), 'coverage' in reg['batch']), (113, True))


def git(*args):
    return tb.git(*args)


XCLBIN = tb.XCLBIN


@unittest.skipUnless(XCLBIN and Path(XCLBIN).is_file() and tb.sha(XCLBIN) == tb.LINK2_SHA and tb.have_commit(C4) and tb.have_commit(GUARD),
                     'needs R42_LINK2_XCLBIN and the round-4 commits')
class SubsetCheckOnly(tb.Link2CheckOnly):
    """`run --check-only` of the subset registration on the fake host of Link2CheckOnly (the guard queue's own manifest check)."""

    def test_subset_registration_check_only(self):
        with patch('sys.stdout', new=io.StringIO()):
            board_ab.register(argparse.Namespace(name='t-r', commit=self.c4, src_dir='src_int4', knob=[], suite='original',
                                                 only=[MISSING], of='ab-int4', image='r42-link2', derived_from='44070eb0',
                                                 guard_commit=self.guard, spec_root=self.reg.parent))
        self.reg = self.reg.parent/'t-r'
        result = self.check_only()
        self.assertEqual((result['status'], result['card_access']), ('prepared-only', False))
        self.assertEqual(json.loads((self.reg/'queue.json').read_text())['checks'][-1]['equals'], 1)


# the inherited tests of Link2CheckOnly are run by its own class; do not repeat them here
for _name in [n for n in dir(tb.Link2CheckOnly) if n.startswith('test_') and n != 'test_subset_registration_check_only']:
    setattr(SubsetCheckOnly, _name, None)


if __name__ == '__main__':
    unittest.main()
