#!/usr/bin/env python3
"""Tests of the R42 board4 changes (light, local: no torch, no board, no Vivado).

    python3 -m unittest tools/r42/test_board4.py        (from the repository root)

* the run-3 path is unchanged: the registrations ab-int3, xl-cand3 and xl-cand3r regenerate byte for byte; the three
  comparison tools reproduce the stored round-3 numbers (2.032x over 145 points, 113: 2.123x, xl 1.741x);
  python/tnca/operating_clock.py gives the same verdict and the same message as the file of 44070eb0 on mutated run-3 style
  evidence;
* the link-2 entry is exact: its clock evidence validates only at 135 MHz and only for the link-2 sha256, and an
  exception (negative setup slack or another HBM clock) is refused without an author exception;
* the cross-image comparison shows the factor 1.35 exactly when the round-3 records are taken as the "new" side with 135 MHz.

The capture files and the fake sysfs of these tests are SYNTHETIC and exist only in temporary directories; no real capture
is ever produced or stored by a test.
"""
import argparse
import copy
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/r42'))
import board_ab                                                  # noqa: E402
import board4_clock                                              # noqa: E402

LINK2_SHA = '7c1481687d2a82c0d4da41619270e62539e980369a0a98c5ce33220f8d0fbff0'
LINK2_UUID = 'a87b5665-18d9-44ba-a18f-ffe04363ff7a'
E = ROOT/'evidence/r42/board4/link2'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True)


def have_commit(commit):
    return git('cat-file', '-e', commit + '^{commit}').returncode == 0


def isolate_imports(case):
    """board_ab loads the guard tree's modules by plain names (auto, clock_qualify, tnca, ...) from a temporary tree: forget
    them afterwards so that the next test does not see a deleted tree."""
    path, modules = sys.path[:], set(sys.modules)

    def restore():
        sys.path[:] = path
        for name in set(sys.modules) - modules:
            del sys.modules[name]
    case.addCleanup(restore)


def unpack_reports(dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in ('timing.rpt', 'cdc.rpt', 'bus_skew.rpt'):
        (dest/name).write_bytes(gzip.decompress((E/'reports'/(name + '.gz')).read_bytes()))
    for name in ('route_status.rpt', 'actual_cores.rpt', 'failing_setup_all_groups.tsv'):
        shutil.copy(E/'reports'/name, dest/name)
    return dest


# -------------------------------------------------------------------------------------- operating clock evidence

class Link2Clock(unittest.TestCase):
    def build(self, root, hz=135_000_000, qualification='r42-link2-135mhz', image_sha=LINK2_SHA, samples_mhz=None,
              review_edit=None):
        """Real link-2 raw reports and clock review; the CDC review is the unit-test confirmation of the draft; the board
        capture is SYNTHETIC (test only)."""
        root = Path(root)
        reports = unpack_reports(root/'reports')
        review = json.loads((E/'clock_review.json').read_text())
        if review_edit:
            review_edit(review)
        (root/'clock_review.json').write_text(json.dumps(review))
        draft = json.loads((E/'cdc_review.draft.json').read_text())
        draft['reference']['file'] = str(ROOT/draft['reference']['file'])
        (root/'draft.json').write_text(json.dumps(draft))
        (root/'cdc_review.json').write_text(json.dumps(board4_clock.cdc_confirm(root/'draft.json', 'unit test', None)))
        mhz = hz//1_000_000
        capture = dict(schema='tnca-loaded-clock-capture/1', synthetic_test_only=True, image_sha256=image_sha,
                       loaded_xclbin_uuid=LINK2_UUID, clock_hz=hz,
                       counter_samples=[dict(raw='', frequencies_mhz=samples_mhz or [mhz, 500, 450, 0])]*3)
        (root/'board_clock_after_load.json').write_text(json.dumps(capture))
        names = dict(timing='timing.rpt', route='route_status.rpt', cdc='cdc.rpt', placement='actual_cores.rpt',
                     bus_skew='bus_skew.rpt', failing_setup='failing_setup_all_groups.tsv')
        files = {k: dict(path=str(reports/v), sha256=sha(reports/v)) for k, v in names.items()}
        for k, v in (('board_clock', 'board_clock_after_load.json'), ('clock_review', 'clock_review.json'),
                     ('cdc_review', 'cdc_review.json')):
            files[k] = dict(path=str(root/v), sha256=sha(root/v))
        d, k = review['original_design_timing'], review['kernel_timing']
        data = dict(schema='tnca-qualified-operating-clock/1', image_sha256=image_sha, qualification=qualification,
                    clock_hz=hz, clock_source='measured-board-counter', physical_core_slrs={'0': 0, '1': 1, '2': 2},
                    setup_scope='full-design', setup_wns_ns=d['wns'], hold_whs_ns=d['whs'],
                    pulse_width_wpws_ns=review['pulse_width_timing']['wpws'], route_legal=True, cdc_review='passed',
                    clock_capture=capture, evidence_files=files)
        path = root/'qualified_clock.json'
        path.write_text(json.dumps(data))
        return path, data

    def clock(self):
        return load(ROOT/'python/tnca/operating_clock.py', '_oc_new')

    def test_link2_evidence_qualifies_135_mhz_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = self.build(tmp)
            got = self.clock().qualified_clock(path, LINK2_SHA)
            self.assertEqual(got['clock_hz'], 135_000_000)
            self.assertEqual(got['clock_qualification'], 'r42-link2-135mhz')

    def test_link2_refusals(self):
        oc = self.clock()
        cases = [
            ('wrong image', dict(), LINK2_SHA[:-1] + 'f', 'another image'),
            ('capture at 100 MHz', dict(hz=135_000_000, samples_mhz=[100, 500, 450, 0]), LINK2_SHA, 'board counter capture differs'),
            ('clock evidence at 100 MHz', dict(hz=100_000_000), LINK2_SHA, 'exactly 135000000'),
            ('image bound qualification of another sha', dict(image_sha='a'*64), 'a'*64, 'registered for another image'),
            ('run-3 qualification name at 135 MHz', dict(qualification='r41-corrected-candidate-100mhz'), LINK2_SHA, '<=100 MHz'),
            ('unknown name', dict(qualification='r42-link2-136mhz', hz=136_000_000), LINK2_SHA, 'explicit conditional clock review'),
        ]
        for label, kwargs, image, message in cases:
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                path, _ = self.build(tmp, **kwargs)
                with self.assertRaisesRegex(ValueError, message):
                    oc.qualified_clock(path, image)

    def test_no_exception_without_an_author_decision(self):
        oc = self.clock()
        for label, edit in (('negative full-design setup slack', lambda r: r['original_design_timing'].update(wns=-0.01, setup_failing=1)),
                            ('another HBM clock', lambda r: r['clocks_mhz'].update(hbm_aclk=441)),
                            ('DATA_CLK 100 in the review', lambda r: r['clocks_mhz'].update(DATA_CLK=100)),
                            ('kernel setup slack negative', lambda r: r['kernel_timing'].update(wns=-0.001))):
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                path, _ = self.build(tmp, review_edit=edit)
                with self.assertRaises(ValueError):
                    oc.qualified_clock(path, LINK2_SHA)

    def test_table_has_no_wildcard(self):
        oc = self.clock()
        entry = oc.QUALIFICATIONS['r42-link2-135mhz']
        self.assertEqual((entry['image_sha256'], entry['exact_hz'], entry['max_hz']), (LINK2_SHA, 135_000_000, 135_000_000))
        self.assertEqual(sorted(oc.QUALIFICATIONS), ['conditional-r40v2-20261018', 'r41-corrected-candidate-100mhz',
                                                       'r41-run2-100mhz-hbm441', 'r41s2-run1-100mhz', 'r42-link2-135mhz'])
        self.assertEqual(oc.CANDIDATE_QUALIFICATIONS, ('r41-corrected-candidate-100mhz', 'r42-link2-135mhz'))


@unittest.skipUnless(have_commit('44070eb0'), 'commit 44070eb0 not available')
class Run3Unchanged(unittest.TestCase):
    """The new python/tnca/operating_clock.py gives the verdict and the message of the 44070eb0 file on run-3 style evidence."""

    def old_module(self, tmp):
        path = Path(tmp)/'operating_clock_44070eb0.py'
        path.write_text(git('show', '44070eb0:python/tnca/operating_clock.py').stdout)
        return load(path, '_oc_old')

    def evidence(self, root, mutate=None):
        root = Path(root)
        image_sha, uid = 'a'*64, '11111111-2222-3333-4444-555555555555'
        names = ('timing', 'route', 'cdc', 'board_clock', 'placement', 'clock_review', 'cdc_review', 'bus_skew', 'failing_setup')
        paths = {n: root/(n + '.json') for n in names}
        for name in ('timing', 'route', 'bus_skew', 'failing_setup'):
            paths[name].write_text(name)
        paths['cdc'].write_text(' 1 CDC-10 Critical combinational 2 False Path source/C dest/D\n')
        paths['placement'].write_text(''.join(f'core {i} actual_slrs {{SLR{i}}} expected SLR{i} pass 1\n' for i in range(3)) + 'failing_cores {}\n')
        capture = dict(image_sha256=image_sha, loaded_xclbin_uuid=uid, clock_hz=100_000_000,
                       counter_samples=[{'frequencies_mhz': [100]}]*3)
        cdc = dict(schema='tnca-candidate-cdc-review/1', kind='cdc-review', status='pass', image_sha256=image_sha,
                   cdc_report_sha256=sha(paths['cdc']),
                   reviewed_critical=[dict(rule='CDC-10', source='source/C', destination='dest/D',
                                           disposition='accepted-platform-scoped', review='reviewed')])
        review = dict(schema='tnca-candidate-clock-review/1', kind='clock-review', status='pass', image_sha256=image_sha,
                      image_uuid=uid, clocks_mhz={'DATA_CLK': 100, 'hbm_aclk': 450},
                      original_design_timing=dict(wns=0.02, whs=0.001, setup_failing=0, hold_failing=0),
                      kernel_timing=dict(wns=0.04, whs=0.001, setup_failing=0, hold_failing=0),
                      pulse_width_timing=dict(wpws=0.0, tpws_failing=0),
                      route=dict(routable=1, fully_routed=1, errors=0, unrouted=0),
                      report_sha256={raw: sha(paths[name]) for name, raw in (('timing', 'timing.rpt'), ('route', 'route_status.rpt'),
                                                                              ('bus_skew', 'bus_skew.rpt'), ('failing_setup', 'failing_setup_all_groups.tsv'))})
        data = dict(schema='tnca-qualified-operating-clock/1', image_sha256=image_sha, qualification='r41-corrected-candidate-100mhz',
                    clock_hz=100_000_000, setup_scope='full-design', setup_wns_ns=0.02, hold_whs_ns=0.001, pulse_width_wpws_ns=0.0,
                    route_legal=True, cdc_review='passed', physical_core_slrs={'0': 0, '1': 1, '2': 2},
                    clock_source='measured-board-counter')
        if mutate:
            mutate(data, review, cdc, capture, paths)
        paths['board_clock'].write_text(json.dumps(capture))
        paths['cdc_review'].write_text(json.dumps(cdc))
        paths['clock_review'].write_text(json.dumps(review))
        data['evidence_files'] = {n: dict(path=str(p), sha256=sha(p)) for n, p in paths.items()}
        out = root/'qualified.json'
        out.write_text(json.dumps(data))
        return out, image_sha

    def verdict(self, module, root, mutate):
        path, image_sha = self.evidence(root, mutate)
        try:
            return ('ok', module.qualified_clock(path, image_sha)['clock_hz'])
        except Exception as error:                              # noqa: BLE001
            return (type(error).__name__, str(error))

    def test_same_verdicts_on_mutations(self):
        mutations = {
            'none': None,
            'capture 135 MHz': lambda d, r, c, cap, p: cap.update(clock_hz=135_000_000),
            'samples 135': lambda d, r, c, cap, p: cap.update(counter_samples=[{'frequencies_mhz': [135]}]*3),
            'sample 99': lambda d, r, c, cap, p: cap['counter_samples'][1].update(frequencies_mhz=[99]),
            'two samples': lambda d, r, c, cap, p: cap.update(counter_samples=cap['counter_samples'][:2]),
            'DATA_CLK 135': lambda d, r, c, cap, p: r['clocks_mhz'].update(DATA_CLK=135),
            'DATA_CLK 90': lambda d, r, c, cap, p: r['clocks_mhz'].update(DATA_CLK=90),
            'hbm 433 no waiver': lambda d, r, c, cap, p: r['clocks_mhz'].update(hbm_aclk=433),
            'design wns negative': lambda d, r, c, cap, p: r['original_design_timing'].update(wns=-0.1),
            'kernel wns negative': lambda d, r, c, cap, p: r['kernel_timing'].update(wns=-0.1),
            'hold negative': lambda d, r, c, cap, p: r['original_design_timing'].update(whs=-0.1),
            'pulse width negative': lambda d, r, c, cap, p: r['pulse_width_timing'].update(wpws=-0.1),
            'route errors': lambda d, r, c, cap, p: r['route'].update(errors=1),
            'wrong uuid in capture': lambda d, r, c, cap, p: cap.update(loaded_xclbin_uuid='x'),
            'wrong image in capture': lambda d, r, c, cap, p: cap.update(image_sha256='b'*64),
            'cdc endpoint changed': lambda d, r, c, cap, p: c['reviewed_critical'][0].update(destination='other/D'),
            'cdc disposition': lambda d, r, c, cap, p: c['reviewed_critical'][0].update(disposition='open'),
            'hz 90 MHz': lambda d, r, c, cap, p: d.update(clock_hz=90_000_000),
            'hz 101 MHz': lambda d, r, c, cap, p: d.update(clock_hz=101_000_000),
            'setup scope kernel': lambda d, r, c, cap, p: d.update(setup_scope='kernel-clock'),
            'slrs': lambda d, r, c, cap, p: d.update(physical_core_slrs={'0': 0, '1': 0, '2': 2}),
            'placement failing': lambda d, r, c, cap, p: p['placement'].write_text('failing_cores {1}\n'),
        }
        with tempfile.TemporaryDirectory() as tmp:
            old, new = self.old_module(tmp), load(ROOT/'python/tnca/operating_clock.py', '_oc_new2')
            for label, mutate in mutations.items():
                with self.subTest(label), tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
                    self.assertEqual(self.verdict(new, a, mutate), self.verdict(old, b, mutate))
            with tempfile.TemporaryDirectory() as a:
                self.assertEqual(self.verdict(new, a, None), ('ok', 100_000_000))

    def test_old_and_new_tables_agree_on_the_old_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = self.old_module(tmp), load(ROOT/'python/tnca/operating_clock.py', '_oc_new3')
            for name, rule in old.QUALIFICATIONS.items():
                self.assertEqual(new.QUALIFICATIONS[name], rule)
            self.assertEqual(old.RUN2_RAW, new.RUN2_RAW)


# --------------------------------------------------------------------------------------------------- registration

@unittest.skipUnless(have_commit('44070eb0'), 'commit 44070eb0 not available')
class Registration(unittest.TestCase):
    def regenerate(self, name, only=None, of=None):
        stored = ROOT/'spec/r42/board'/name
        if not stored.is_dir():
            self.skipTest(f'{stored} not present')
        queue = json.loads((stored/'queue.json').read_text())
        r = queue['registration']
        stamp = r['registered_utc']
        with tempfile.TemporaryDirectory() as tmp, patch.object(board_ab, 'utc', lambda: stamp), \
                patch('sys.stdout', new=io.StringIO()):
            a = argparse.Namespace(name=name, commit=r['software']['commit'], src_dir=r['software']['host_dir'].split('/r42/')[1],
                                   knob=[f'{k}={v}' for k, v in r['extra_knobs'].items()],
                                   suite=r['suite']['name'] if 'suite' in r else 'original', only=only or [], of=of,
                                   image='r41-run3', derived_from=None, guard_commit=None, spec_root=Path(tmp))
            board_ab.register(a)
            for f in sorted(os.listdir(stored)):
                self.assertEqual((Path(tmp)/name/f).read_bytes(), (stored/f).read_bytes(), f'{name}/{f}')
            self.assertEqual(sorted(os.listdir(stored)), sorted(os.listdir(Path(tmp)/name)))

    def test_default_registrations_regenerate_byte_for_byte(self):
        for name in ('b41-run3-base', 'ab-int3', 'xl-cand3'):
            with self.subTest(name):
                self.regenerate(name)

    def test_one_point_repeat_regenerates(self):
        stored = ROOT/'spec/r42/board/xl-cand3r/queue.json'
        if not stored.is_file():
            self.skipTest('xl-cand3r not present')
        ids = list(json.loads(stored.read_text())['registration']['suite']['timeouts_seconds'])
        self.regenerate('xl-cand3r', only=ids, of='xl-cand3')

    def link2_args(self, tmp, commit, derived, name='t-int4', suite='original'):
        return argparse.Namespace(name=name, commit=commit, src_dir='src_int4', knob=[], suite=suite, only=[], of=None,
                                  image='r42-link2', derived_from=derived, guard_commit='HEAD', spec_root=Path(tmp))

    def test_link2_registration_needs_a_measured_tree_that_knows_the_image(self):
        with tempfile.TemporaryDirectory() as tmp, patch('sys.stdout', new=io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                board_ab.register(self.link2_args(tmp, '44070eb0', '44070eb0'))
            self.assertIn('must carry', str(error.exception))
            with self.assertRaises(SystemExit) as error:
                board_ab.register(self.link2_args(tmp, 'HEAD', '44070eb0'))
            self.assertIn('admits exactly', str(error.exception))
            with self.assertRaises(SystemExit) as error:
                a = self.link2_args(tmp, 'HEAD', None)
                board_ab.register(a)
            self.assertIn('--derived-from', str(error.exception))

    @unittest.skipUnless(git('rev-parse', '--verify', '-q', 'R42-board4-sw').returncode == 0, 'branch R42-board4-sw not present')
    def test_link2_registration_content(self):
        for suite in ('original', 'xl'):
            with self.subTest(suite), tempfile.TemporaryDirectory() as tmp, patch('sys.stdout', new=io.StringIO()):
                board_ab.register(self.link2_args(tmp, 'R42-board4-sw', '44070eb0', suite=suite))
                out = Path(tmp)/'t-int4'
                queue = json.loads((out/'queue.json').read_text())
                self.assertEqual(queue['image']['sha256'], LINK2_SHA)
                self.assertEqual(queue['image']['uuid'], LINK2_UUID)
                self.assertEqual(queue['image']['clock_mhz'], 135)
                self.assertEqual(queue['harness']['host_dir'], '{home}/r42/src_guard4')
                self.assertEqual(sorted(queue['harness']['files']), sorted(board_ab.GUARD_FILES))
                reg = queue['registration']
                self.assertEqual(reg['software']['derived_from']['changed_files'], ['python/tnca/operating_clock.py'])
                self.assertEqual(reg['software']['derived_from']['commit'], git('rev-parse', '44070eb0').stdout.strip())
                for kind in ('identity', 'suite'):
                    text = (out/queue['manifests'][kind]['file']).read_text()
                    spec = json.loads(text)
                    text = json.dumps({k: v for k, v in spec.items() if k != 'registration'})   # provenance block names run 3
                    for needle in ('r41run3', '791b8af2', 'ea1fa1af', '8afe58d9', '"clock_hz": 100000000', 'spec/r41/run3'):
                        self.assertNotIn(needle, text, needle)
                    self.assertEqual(spec['board']['clock_hz'], 135_000_000)
                    self.assertEqual(spec['board']['image_sha256'], LINK2_SHA)
                    self.assertEqual(spec['board']['memory_map']['source_sha256'], sha(ROOT/'evidence/r42/board4/link2/xclbin_hbm_map.json'))
                    self.assertIn('device time', spec['hypothesis'])
                    clock = [s for s in spec['steps'] if s['id'] == 'clock']
                    if kind == 'identity':
                        self.assertEqual(clock[0]['argv'][clock[0]['argv'].index('--clock-hz') + 1], '135000000')
                        self.assertIn('/r42/src_guard4/tools/performance_harness/clock_qualify.py', clock[0]['argv'][1])
                    else:
                        self.assertEqual(clock, [])

    def test_image_table_is_explicit(self):
        self.assertEqual(board_ab.image_spec(dict(sha256=board_ab.RUN3['sha'], uuid=board_ab.RUN3['uuid']))['name'], 'r41-run3')
        self.assertEqual(board_ab.image_spec(dict(sha256=LINK2_SHA, uuid=LINK2_UUID))['name'], 'r42-link2')
        for image in (dict(sha256=LINK2_SHA, uuid=board_ab.RUN3['uuid']), dict(sha256='0'*64, uuid=LINK2_UUID),
                      dict(sha256=board_ab.RUN3['sha'], uuid=LINK2_UUID)):
            with self.assertRaises(ValueError):
                board_ab.image_spec(image)
        self.assertEqual(sorted(board_ab.IMAGES), ['r41-run3', 'r42-link2'])
        self.assertEqual((board_ab.IMAGE_SHA, board_ab.IMAGE_UUID), (board_ab.RUN3['sha'], board_ab.RUN3['uuid']))


# ------------------------------------------------------------------------- pre-load review and the post-load capture

XCLBIN = os.environ.get('R42_LINK2_XCLBIN')


@unittest.skipUnless(XCLBIN and Path(XCLBIN).is_file() and sha(XCLBIN) == LINK2_SHA,
                     'set R42_LINK2_XCLBIN to a local copy of the link-2 xclbin to run the end-to-end review test')
class Link2ReviewEndToEnd(unittest.TestCase):
    """The pre-load static review (all from raw files) and the post-load capture + assembly, with a fake xclbinutil that
    prints the real `xclbinutil --info` output saved in the repository, and a SYNTHETIC sysfs."""

    def setUp(self):
        isolate_imports(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tmp = Path(self.tmp.name)
        self.home = tmp/'home'
        self.dir = self.home/'r42/link2'
        self.dir.mkdir(parents=True)
        unpack_reports(self.dir/'reports')
        for name in ('clock_review.json', 'xclbin_hbm_map.json', 'image_source.json'):
            shutil.copy(E/name, self.dir/name)
        draft = json.loads((E/'cdc_review.draft.json').read_text())
        draft['reference']['file'] = str(ROOT/draft['reference']['file'])
        (tmp/'draft.json').write_text(json.dumps(draft))
        (self.dir/'cdc_review.json').write_text(json.dumps(board4_clock.cdc_confirm(tmp/'draft.json', 'unit test', None)))
        self.bin = tmp/'bin'
        self.bin.mkdir()
        shim = self.bin/'xclbinutil'
        shim.write_text(f'#!/bin/sh\ncat {E}/xclbinutil_info_full.txt\n')
        shim.chmod(shim.stat().st_mode | stat.S_IEXEC)
        self.env = dict(PATH=str(self.bin))
        self.spec = dict(board_ab.IMAGES['r42-link2'], dir=str(self.dir))
        self.map_sha = sha(E/'xclbin_hbm_map.json')

    def test_static_review_passes_and_detects_changes(self):
        got = board_ab.static_clock_review(self.spec, ROOT, ROOT, self.home, Path(XCLBIN), self.env, self.map_sha)
        self.assertEqual(got['critical_cdc'], 56)
        self.assertEqual(got['core_slrs'], {'0': 0, '1': 1, '2': 2})
        self.assertEqual((got['setup_wns_ns'], got['kernel_wns_ns']), (0.016, 0.053))
        with self.assertRaisesRegex(ValueError, 'HBM map differs'):
            board_ab.static_clock_review(self.spec, ROOT, ROOT, self.home, Path(XCLBIN), self.env, '0'*64)
        (self.dir/'reports/cdc.rpt').write_text((self.dir/'reports/cdc.rpt').read_text().replace('CDC-13  Critical', 'CDC-13  Warning ', 1))
        with self.assertRaises(ValueError):
            board_ab.static_clock_review(self.spec, ROOT, ROOT, self.home, Path(XCLBIN), self.env, self.map_sha)

    def fake_sysfs(self, mhz, uuid=LINK2_UUID):
        sysfs = Path(self.tmp.name)/f'sysfs{mhz}'
        (sysfs/'0000:04:00.1').mkdir(parents=True, exist_ok=True)
        (sysfs/'0000:04:00.1/xclbinuuid').write_text(uuid.replace('-', '') + '\n')
        counter = sysfs/'0000:04:00.0/clock_freq_counter.m.1'
        counter.mkdir(parents=True, exist_ok=True)
        (counter/'clock_counter_freqs').write_text(f'{mhz}\n500\n450\n0\n')
        return sysfs

    def state(self):
        return dict(spec=self.spec, harness=ROOT, root=ROOT, image=Path(XCLBIN))

    def test_capture_and_assembly_only_at_135_mhz(self):
        events = []
        with patch.object(board_ab.time, 'sleep', lambda s: None):
            with self.assertRaisesRegex(ValueError, 'not 135 MHz'):
                board_ab.qualify_after_load(self.state(), None, lambda kind, **kw: events.append(kind), self.fake_sysfs(100), self.home, self.env)
            self.assertFalse((self.dir/'qualified_clock.json').exists())
            board_ab.qualify_after_load(self.state(), None, lambda kind, **kw: events.append(kind), self.fake_sysfs(135), self.home, self.env)
        self.assertEqual(events, ['clock-qualified', 'clock-evidence-read'])
        self.assertTrue((self.dir/'qualified_clock.json').is_file())
        # a second call re-reads the evidence and never rewrites it
        before = sha(self.dir/'qualified_clock.json')
        events.clear()
        board_ab.qualify_after_load(self.state(), None, lambda kind, **kw: events.append(kind), self.fake_sysfs(135), self.home, self.env)
        self.assertEqual((events, sha(self.dir/'qualified_clock.json')), (['clock-evidence-read'], before))


@unittest.skipUnless(XCLBIN and Path(XCLBIN).is_file() and sha(XCLBIN) == LINK2_SHA
                     and git('rev-parse', '--verify', '-q', 'R42-board4-sw').returncode == 0,
                     'needs R42_LINK2_XCLBIN and the branch R42-board4-sw')
class Link2CheckOnly(unittest.TestCase):
    """`board_ab.py run --check-only` of a link-2 registration on a fake host home: the registered manifests, the staged measured
    tree (C4) and guard tree, the image, the approval record (a TEST-ONLY file), the static clock review, and the guard queue's
    own manifest check (acceptance_queue.py --check-only, which admits the image and clock). Nothing touches a card."""

    DIRS = ('archbench', 'python', 'compiler', 'tools/asm', 'spec', 'rtl', 'tb/device', 'tools/performance_harness',
            'tools/r41', 'tools/tritonchip_fpga_harness', 'flow/fpga')

    def stage(self, commit, dest):
        dest.mkdir(parents=True)
        archive = subprocess.Popen(['git', '-C', str(ROOT), 'archive', commit, '--', *self.DIRS], stdout=subprocess.PIPE)
        subprocess.run(['tar', 'xf', '-', '-C', str(dest)], stdin=archive.stdout, check=True)
        self.assertEqual(archive.wait(), 0)

    def setUp(self):
        isolate_imports(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tmp = Path(self.tmp.name)
        self.home = tmp/'home'
        link2 = self.home/'r42/link2'
        link2.mkdir(parents=True)
        unpack_reports(link2/'reports')
        for name in ('clock_review.json', 'xclbin_hbm_map.json', 'image_source.json'):
            shutil.copy(E/name, link2/name)
        draft = json.loads((E/'cdc_review.draft.json').read_text())
        draft['reference']['file'] = str(ROOT/draft['reference']['file'])
        (tmp/'draft.json').write_text(json.dumps(draft))
        (link2/'cdc_review.json').write_text(json.dumps(board4_clock.cdc_confirm(tmp/'draft.json', 'unit test', None)))
        os.symlink(XCLBIN, link2/'tnca_u280.xclbin')
        self.approval = link2/'author_approval.json'
        self.approval.write_text(json.dumps(dict(status='accepted', image_sha256=LINK2_SHA, image_uuid=LINK2_UUID,
                                                 author_decision='TEST ONLY: a unit-test file, not an author decision')))
        self.c4 = git('rev-parse', 'R42-board4-sw').stdout.strip()
        self.guard = git('rev-parse', 'HEAD').stdout.strip()
        self.stage(self.c4, self.home/'r42/src_int4')
        self.stage(self.guard, self.home/'r42/src_guard4')
        (self.home/'tc_env/torchenv/bin').mkdir(parents=True)
        os.symlink(sys.executable, self.home/'tc_env/torchenv/bin/python')
        bin_dir = tmp/'bin'
        bin_dir.mkdir()
        shim = bin_dir/'xclbinutil'
        shim.write_text(f'#!/bin/sh\ncat {E}/xclbinutil_info_full.txt\n')
        shim.chmod(shim.stat().st_mode | stat.S_IEXEC)
        self.env = dict(os.environ, PATH=str(bin_dir) + ':' + os.environ['PATH'])
        reg_root = tmp/'registrations'
        with patch('sys.stdout', new=io.StringIO()):
            board_ab.register(argparse.Namespace(name='t-int4', commit=self.c4, src_dir='src_int4', knob=[], suite='original', only=[],
                                                 of=None, image='r42-link2', derived_from='44070eb0', guard_commit=self.guard,
                                                 spec_root=reg_root))
        self.reg = reg_root/'t-int4'
        original = board_ab.load_module

        def load_module(path, name):
            module = original(path, name)
            if name.startswith('_r42_auto'):
                module.board_environment = lambda: self.env
            return module
        for patcher in (patch.object(board_ab, 'load_module', load_module),
                        patch.object(board_ab.Path, 'home', classmethod(lambda cls: self.home))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def check_only(self):
        buffer = io.StringIO()
        with patch('sys.stdout', new=buffer):
            board_ab.run(argparse.Namespace(reg=self.reg, out=Path(self.tmp.name)/'out', check_only=True))
        return json.loads(buffer.getvalue())

    def test_prepared_only_and_deferred_preflight(self):
        result = self.check_only()
        self.assertEqual((result['status'], result['card_access']), ('prepared-only', False))
        self.assertIn('deferred', result['preflight'])
        self.assertEqual(result['static_clock']['critical_cdc'], 56)
        events = [json.loads(l) for l in (Path(self.tmp.name)/'out/events.jsonl').read_text().splitlines()]
        self.assertEqual([e['kind'] for e in events], ['verified', 'queue-check-only'])
        self.assertEqual(events[1]['returncode'], 0)
        self.assertEqual(json.loads(events[1]['stdout'])['status'], 'prepared-only')

    def test_xl_registration_check_only(self):
        with patch('sys.stdout', new=io.StringIO()):
            board_ab.register(argparse.Namespace(name='t-xl4', commit=self.c4, src_dir='src_int4', knob=[], suite='xl', only=[], of=None,
                                                 image='r42-link2', derived_from='44070eb0', guard_commit=self.guard,
                                                 spec_root=self.reg.parent))
        self.reg = self.reg.parent/'t-xl4'
        result = self.check_only()
        self.assertEqual((result['status'], result['card_access']), ('prepared-only', False))
        queue = json.loads((self.reg/'queue.json').read_text())
        self.assertEqual(queue['suite_batch'], 'xl')
        self.assertEqual(queue['checks'][-1]['equals'], 32)

    def test_refusals_before_any_card_access(self):
        self.approval.write_text(json.dumps(dict(status='pending', image_sha256=LINK2_SHA, image_uuid=LINK2_UUID, author_decision=None)))
        with self.assertRaisesRegex(ValueError, 'approval record'):
            self.check_only()
        self.approval.write_text(json.dumps(dict(status='accepted', image_sha256=LINK2_SHA, image_uuid=LINK2_UUID,
                                                 author_decision='TEST ONLY')))
        self.check_only()
        guard_file = self.home/'r42/src_guard4/tools/r41/run2_board/auto.py'
        guard_file.write_text(guard_file.read_text() + '\n# changed\n')
        with self.assertRaisesRegex(ValueError, 'staged guard file'):
            self.check_only()

    def test_wrong_measured_tree_is_refused(self):
        operating_clock = self.home/'r42/src_int4/python/tnca/operating_clock.py'
        operating_clock.write_text(git('show', '44070eb0:python/tnca/operating_clock.py').stdout)
        with self.assertRaisesRegex(ValueError, 'staged software tree'):
            self.check_only()


# ------------------------------------------------------------------------------------------------ comparison tools

BOARD = ROOT/'evidence/r42/board'
HAVE_RECORDS = all((BOARD/p).is_file() for p in ('b41-run3-base/records.tgz', 'ab-int3/records.tgz', 'xl-base/records.tgz',
                                                 'xl-cand3/stop2_records.tgz', 'xl-cand3r/records.tgz',
                                                 'ab-int3/comparison.json', 'xl-cand3/comparison.json', 'combined_round3.json'))


def run_tool(script, *args):
    result = subprocess.run([sys.executable, str(ROOT/'tools/r42'/script), *args], capture_output=True, text=True, cwd=ROOT)
    return result


def retag(src, dst, hz, image_sha):
    """A copy of a records archive whose batch board and formal records carry another image and clock (cycles unchanged)."""
    with tarfile.open(src) as tin, tarfile.open(dst, 'w:gz') as tout:
        for member in tin.getmembers():
            data = tin.extractfile(member).read() if member.isfile() else None
            if data is not None and member.name.endswith('batch.json'):
                d = json.loads(data)
                d['board'].update(clock_hz=hz, image_sha256=image_sha)
                data = json.dumps(d).encode()
            elif data is not None and member.name.endswith('state.json'):
                d = json.loads(data)
                for key, value in (('clock_hz', hz), ('image_sha256', image_sha)):
                    if key in d:
                        d[key] = value
                data = json.dumps(d).encode()
            elif data is not None and member.name.endswith('formal.jsonl'):
                lines = []
                for line in data.decode().splitlines():
                    if line.strip():
                        r = json.loads(line)
                        r['timings']['device-cycles-serial-grid']['clock_hz'] = hz
                        r['platform']['image_sha256'] = image_sha
                        line = json.dumps(r)
                    lines.append(line)
                data = ('\n'.join(lines) + '\n').encode()
            info = tarfile.TarInfo(member.name)
            info.mode, info.mtime, info.type = member.mode, member.mtime, member.type
            if data is not None:
                info.size = len(data)
                tout.addfile(info, io.BytesIO(data))
            else:
                tout.addfile(info)


@unittest.skipUnless(HAVE_RECORDS, 'round-3 record archives not present')
class Comparison(unittest.TestCase):
    def test_default_mode_reproduces_round_3_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            r = run_tool('board_compare.py', '--old', 'evidence/r42/board/b41-run3-base/records.tgz', '--new',
                         'evidence/r42/board/ab-int3/records.tgz', '--out', str(tmp/'o.json'))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual((tmp/'o.json').read_bytes(), (BOARD/'ab-int3/comparison.json').read_bytes())
            r = run_tool('board_compare_xl.py', '--old', 'evidence/r42/board/xl-base/records.tgz', '--new',
                         'evidence/r42/board/xl-cand3/stop2_records.tgz', '--new-repeat', 'evidence/r42/board/xl-cand3r/records.tgz',
                         '--out', str(tmp/'x.json'))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual((tmp/'x.json').read_bytes(), (BOARD/'xl-cand3/comparison.json').read_bytes())
            r = run_tool('board_compare_all.py', '--orig', 'evidence/r42/board/ab-int3/comparison.json', '--xl',
                         'evidence/r42/board/xl-cand3/comparison.json', '--out', str(tmp/'c.json'))
            self.assertEqual(r.returncode, 0, r.stderr)
            combined = json.loads((tmp/'c.json').read_text())
            self.assertEqual((tmp/'c.json').read_bytes(), (BOARD/'combined_round3.json').read_bytes())
            self.assertEqual((round(combined['speedup_geomean'], 3), round(combined['speedup_geomean_113'], 3),
                              round(combined['speedup_geomean_xl'], 3), combined['points']), (2.032, 2.123, 1.741, 145))

    def test_different_clocks_are_refused_without_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            retag(BOARD/'ab-int3/records.tgz', tmp/'new.tgz', 135_000_000, LINK2_SHA)
            r = run_tool('board_compare.py', '--old', 'evidence/r42/board/b41-run3-base/records.tgz', '--new', str(tmp/'new.tgz'))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('different clocks', r.stderr + r.stdout)
            retag(BOARD/'xl-cand3/stop2_records.tgz', tmp/'xnew.tgz', 135_000_000, LINK2_SHA)
            r = run_tool('board_compare_xl.py', '--old', 'evidence/r42/board/xl-base/records.tgz', '--new', str(tmp/'xnew.tgz'))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('different image or clock', r.stderr + r.stdout)

    def test_cross_image_shows_the_clock_ratio_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # the round-3 records as the "new" side on another image at 135 MHz: the same cycles, so every point's device
            # time shrinks by exactly 100/135 and the speed-up is exactly 1.35
            retag(BOARD/'ab-int3/records.tgz', tmp/'new.tgz', 135_000_000, LINK2_SHA)
            r = run_tool('board_compare.py', '--cross-image', '--old', 'evidence/r42/board/ab-int3/records.tgz', '--new',
                         str(tmp/'new.tgz'), '--out', str(tmp/'o.json'))
            self.assertEqual(r.returncode, 0, r.stderr)
            d = json.loads((tmp/'o.json').read_text())
            self.assertEqual(d['points_compared'], 113)
            self.assertEqual((d['old_clock_hz'], d['new_clock_hz']), (100_000_000, 135_000_000))
            for row in d['rows']:
                self.assertEqual(row['old_cycles'], row['new_cycles'])
                self.assertAlmostEqual(row['old_seconds']/row['new_seconds'], 1.35, places=12)
                self.assertAlmostEqual(row['new_over_old'], 1/1.35, places=12)
            self.assertAlmostEqual(d['speedup_geomean_old_over_new'], 1.35, places=12)
            self.assertAlmostEqual(d['old_total_seconds']/d['new_total_seconds'], 1.35, places=12)
            # the xl tier
            retag(BOARD/'xl-cand3/stop2_records.tgz', tmp/'xnew.tgz', 135_000_000, LINK2_SHA)
            r = run_tool('board_compare_xl.py', '--cross-image', '--old', 'evidence/r42/board/xl-cand3/stop2_records.tgz', '--new',
                         str(tmp/'xnew.tgz'), '--out', str(tmp/'x.json'))
            self.assertEqual(r.returncode, 0, r.stderr)
            x = json.loads((tmp/'x.json').read_text())
            self.assertGreater(x['points_compared'], 0)
            for row in x['rows']:
                self.assertAlmostEqual(row['old_seconds']/row['new_seconds'], 1.35, places=12)
            self.assertAlmostEqual(x['speedup_old_over_new'], 1.35, places=12)
            # the combination of two cross-image comparisons is also exact; a mixed pair is refused
            r = run_tool('board_compare_all.py', '--orig', str(tmp/'o.json'), '--xl', str(tmp/'x.json'), '--out', str(tmp/'c.json'))
            self.assertEqual(r.returncode, 0, r.stderr)
            c = json.loads((tmp/'c.json').read_text())
            self.assertAlmostEqual(c['speedup_geomean'], 1.35, places=12)
            self.assertIn('device time', c['domain'])
            r = run_tool('board_compare_all.py', '--orig', str(tmp/'o.json'), '--xl', 'evidence/r42/board/xl-cand3/comparison.json')
            self.assertNotEqual(r.returncode, 0)

    def test_cross_image_with_a_real_clock_change_and_cycle_change(self):
        """Device time, not cycles, decides: twice the cycles at 135 MHz against 100 MHz is a device-time ratio of 2 x 100/135."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            retag(BOARD/'ab-int3/records.tgz', tmp/'new.tgz', 135_000_000, LINK2_SHA)
            with tarfile.open(tmp/'new.tgz') as tin, tarfile.open(tmp/'new2.tgz', 'w:gz') as tout:
                for member in tin.getmembers():
                    data = tin.extractfile(member).read() if member.isfile() else None
                    if data is not None and member.name.endswith('formal.jsonl'):
                        lines = []
                        for line in data.decode().splitlines():
                            r = json.loads(line)
                            t = r['timings']['device-cycles-serial-grid']
                            t['median'] = t['median']*2
                            t['samples'] = [s*2 for s in t['samples']]
                            lines.append(json.dumps(r))
                        data = ('\n'.join(lines) + '\n').encode()
                        member.size = len(data)
                    if data is None:
                        tout.addfile(member)
                    else:
                        tout.addfile(member, io.BytesIO(data))
            r = run_tool('board_compare.py', '--cross-image', '--old', 'evidence/r42/board/ab-int3/records.tgz', '--new',
                         str(tmp/'new2.tgz'), '--out', str(tmp/'o.json'))
            self.assertEqual(r.returncode, 0, r.stderr)
            d = json.loads((tmp/'o.json').read_text())
            for row in d['rows']:
                self.assertAlmostEqual(row['new_cycles']/row['old_cycles'], 2.0, places=12)
                self.assertAlmostEqual(row['new_over_old'], 2*100/135, places=12)

    def test_cross_image_refuses_the_same_image(self):
        r = run_tool('board_compare.py', '--cross-image', '--old', 'evidence/r42/board/b41-run3-base/records.tgz', '--new',
                     'evidence/r42/board/ab-int3/records.tgz')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('same image', r.stderr + r.stdout)


# ---------------------------------------------------------------------------------------------- CDC draft / confirm

class CdcReview(unittest.TestCase):
    def test_draft_has_no_disposition_and_confirm_requires_identity(self):
        draft = json.loads((E/'cdc_review.draft.json').read_text())
        self.assertEqual(draft['status'], 'draft-needs-confirmation')
        self.assertTrue(draft['identical_to_reference'])
        self.assertEqual((draft['new_findings'], draft['absent_findings']), ([], []))
        self.assertTrue(all(r['disposition'] is None and r['review'] is None for r in draft['reviewed_critical']))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'d.json'
            d = copy.deepcopy(draft)
            d['reference']['file'] = str(ROOT/d['reference']['file'])
            d['new_findings'] = [dict(rule='CDC-1', source='a', destination='b')]
            path.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError, 'individual review'):
                board4_clock.cdc_confirm(path, 'someone', None)
            d['new_findings'] = []
            path.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError, '--by'):
                board4_clock.cdc_confirm(path, ' ', None)

    def test_the_raw_report_endpoints_equal_the_run3_reviewed_list(self):
        text = gzip.decompress((E/'reports/cdc.rpt.gz').read_bytes()).decode()
        rows = board4_clock.critical_endpoints(text)
        review = json.loads((ROOT/'evidence/r41/hbm_bw/g4/run3/route_prepackage/candidate_cdc_review.json').read_text())
        self.assertEqual(set(rows), {(r['rule'], r['source'], r['destination']) for r in review['reviewed_critical']})
        self.assertEqual((len(rows), len(set(rows))), (56, 56))


if __name__ == '__main__':
    unittest.main()
