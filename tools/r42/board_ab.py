#!/usr/bin/env python3
"""R42 board A/B: register and queue the 113 original ArchBench points (or the 32 xl points) on an admitted image: the R41
run-3 image (default) or the R42 link-2 image (`register --image r42-link2`, table IMAGES below).

Local (lead machine; seconds, no torch, no board):

    board_ab.py register --name NAME --commit COMMIT --src-dir DIR [--suite original|xl] [--knob TNCA_X=V ...]

writes spec/r42/board/NAME/{NAME-identity.json, NAME.json, queue.json}: the run-3 registrations
(evidence/r42/board/run3_registration/, fetched from the FPGA host, sha256 equal to the manifest hashes in the
run-3 records) with only the fields listed in CHANGES below changed. COMMIT names the measured software; its
software-tree identity (archbench/provenance.py of that commit) is computed from git and registered, and DIR is
the directory under ~/r42 on the FPGA host that holds `git archive COMMIT` (without evidence/).

`--suite xl` registers the points of archbench/suites/xl.json of COMMIT instead of the 113 original points (section
"xl suite" below): the same image, board block, knobs, sampling rule and identity manifest; the suite manifest has one
batch `xl` whose configurations are listed from the frozen suite, run through tools/r42/xl_board_batch.py (a registered,
hashed copy of it lives in the registration directory) so that every point has its own registered process timeout.

FPGA host (run from the staged registration directory ~/r42/reg/NAME, detached):

    board_ab.py run --reg ~/r42/reg/NAME --out ~/r42/q/NAME [--check-only]

1. verifies the registration, the staged software tree identity, the image file and the author's approval record;
2. `acceptance_queue.py --check-only` and `preflight_board_manifest.py` (no card access); `--check-only` stops here;
3. when the card does not hold the registered image: waits with the R41 queue's own idle tracker
   (tools/r41/run2_board/auto.py: 15 consecutive idle minutes, same image and exec count, 5 s poll), takes the
   shared board lease, and loads the image with flow/fpga/program.sh --check, then --go (stdout in OUT/program.log).
   It never retries a load, never resets, and stops on any change;
4. runs tools/performance_harness/launches/acceptance_queue.py on the two manifests (identity first). That queue
   waits again for 15 idle minutes on the registered image, checks image and clock around every step, and never
   programs the card.

The guard code (auto.py, acceptance_queue.py, program.sh) is always taken from the registered HARNESS tree
(~/r42/src_base, unchanged main, for the run-3 image; ~/r42/src_guard4 for the link-2 image, whose guard file hashes are registered
and checked); the measured software tree supplies experiment.py, board_batch.py, ArchBench, the compiler and the runtime, as in
run 3. For an image whose clock evidence needs the board counter (link 2) the runner assembles it right after the load
(qualify_after_load) and runs the registration preflight after that.
"""
import argparse
import copy
import datetime
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent

# ---- the admitted images ------------------------------------------------------------------------------------
# An explicit table, one entry per image the card may be loaded with by this runner; nothing is matched by pattern
# or range. A registration names its image by `register --image NAME` (default r41-run3: the behaviour and the
# bytes of every R42 registration made before this table existed); `run` finds the entry by the registered sha256
# and uuid and refuses anything else. An entry binds the sha256, the xclbin UUID, the one frequency the board
# counter must show, the author's approval record, the HBM map and the guard tree the runner takes its checks from.
RUN3 = dict(
    name='r41-run3', title='R41 run-3', policy='run-3 image',
    sha='791b8af28f2583e4b29cd4bb191d44e8692bed41b7132c493d86818cb0c7ee09',
    uuid='ea1fa1af-cf1a-fda3-a5d2-e4b88a63abe3',
    image='{home}/r41run3/tnca_u280.xclbin',
    approval='{home}/r41run3/author_approval.json',
    hbm_map='{home}/r41run3/xclbin_hbm_map.json',
    clock_mhz=100, harness_dir='src_base',
    capture_after_load=False)
# R42 link 2: the three-core joint image (R42 174b18c1, RTL a0f3dd9e, evidence/r42/joint2/link2), routed for
# 135 MHz. Its qualified clock evidence cannot exist before the load (the board counter capture is part of it), so
# the runner assembles it right after the load from the pre-load reviews and the capture
# (`capture_after_load`), re-reads it through tnca.operating_clock.qualified_clock of the guard tree and of the
# measured tree, and only then runs the preflight and the queue. The files below `dir` are staged by the lead
# (tools/r42/board4_stage.sh); the author's approval record is filled by the lead with the author's own words.
LINK2_DIR = '{home}/r42/link2'
LINK2 = dict(
    name='r42-link2', title='R42 link-2', policy='R42 link-2 image',
    sha='7c1481687d2a82c0d4da41619270e62539e980369a0a98c5ce33220f8d0fbff0',
    uuid='a87b5665-18d9-44ba-a18f-ffe04363ff7a',
    image=LINK2_DIR + '/tnca_u280.xclbin',
    approval=LINK2_DIR + '/author_approval.json',
    hbm_map=LINK2_DIR + '/xclbin_hbm_map.json',
    hbm_map_repo='evidence/r42/board4/link2/xclbin_hbm_map.json',
    clock_evidence=LINK2_DIR + '/qualified_clock.json',
    clock_mhz=135, harness_dir='src_guard4',
    capture_after_load=True, qualification='r42-link2-135mhz', dir=LINK2_DIR,
    source_record=LINK2_DIR + '/image_source.json',
    image_source=dict(commit='174b18c1', rtl_commit='a0f3dd9e', branch='R42',
                      record=LINK2_DIR + '/image_source.json',
                      parameters='evidence/r42/clk/images/clk_joint_J1_lf_fwd.tcl',
                      run='evidence/r42/joint2/link2/ (link.stdout, xclbin_info.txt) and doc/r42_plan.md 2026-12-02'),
    # the measured tree is the registered software commit; it must differ from the tree of the round-3 software only
    # by the file that holds the operating-clock qualification, which every measured process imports from its own tree
    tree_delta=['python/tnca/operating_clock.py'])
IMAGES = {i['name']: i for i in (RUN3, LINK2)}
DEFAULT_IMAGE = RUN3['name']
# Aliases of the run-3 entry (the names this module used before the table).
IMAGE_SHA, IMAGE_UUID, IMAGE, APPROVAL, HBM_MAP = (RUN3[k] for k in ('sha', 'uuid', 'image', 'approval', 'hbm_map'))
HARNESS_DIR = RUN3['harness_dir']
PYTHON = '{home}/tc_env/torchenv/bin/python'
DEVICE = '0000:04:00.1'
# The guard code a non-default image's run takes from the guard tree. The tree identity (TREE_DIRS) does not cover tools/ or
# flow/, so the sha256 of each of these files is registered and checked on the host as well.
GUARD_FILES = (
    'tools/r41/run2_board/auto.py', 'tools/r41/run2_board/candidate_clock.py', 'tools/r41/run2_board/candidate_identity.py',
    'tools/r41/run2_board/candidate_map.py', 'tools/r41/run2_board/stage.py', 'tools/r41/run2_postlink/check_run2.py',
    'tools/performance_harness/launches/acceptance_queue.py', 'tools/performance_harness/experiment.py',
    'tools/performance_harness/preflight_board_manifest.py', 'tools/performance_harness/clock_qualify.py',
    'tools/tritonchip_fpga_harness/board_lease.py', 'flow/fpga/program.sh', 'flow/fpga/boards.sh',
    'python/tnca/operating_clock.py', 'python/tnca/backends/u50.py')
R3 = 'evidence/r42/board/run3_registration'
R3_SHA = {'r3-s2-original-suite.json': '1696ea1b9ce6d00d3c6a39a96477c46f6a5773dad22d8c49c1b65e46c35a4d77',
          'r3-s2-identity.json': '1c15dbbc8563e0f1922634e791db3a6d6c41f81966a421efd4d639ccf649e7aa'}
RUN3_KNOBS = {'TNCA_ACTIVE_CORES': '3', 'TNCA_TORCH_DEVICE': 'native', 'TNCA_TRANSFER_POLICY': 'resident'}
TREE_DIRS = ('archbench', 'python', 'compiler', 'tools/asm', 'spec', 'rtl', 'tb/device')
CHANGES = [
    'id, hypothesis, competing_explanations, expected_*: R42 wording',
    'registration: R42 block (software commit, tree identity, knobs); the run-3 block is kept as derived_from',
    'steps[].argv --manifest and sources: the manifest is read from {home}/r42/reg/NAME/ (outside the measured '
    'tree, so the tree stays byte-equal to its commit) instead of spec/r41/run3/board/',
    'board.memory_map.source and sources: {home}/r41run3/xclbin_hbm_map.json (same file, same sha256) instead of '
    'spec/r41/run3/xclbin_hbm_map.json, which is not in the repository',
    'estimates: removed (only --dry-run reads them; evidence/ is not staged)',
    'identity manifest: the `source` step (review of the frozen RTL image source archive, an R41 delivery check) '
    'and its two tool sources are removed; the clock verification and the three identity points are unchanged',
    'board.load_policy: R42 wording',
    'optional --knob entries are added to every configuration (none for the baseline)',
]

# ---- xl suite (R42 plan section 4, archbench/suites/xl.json) -------------------------------------------------
XL_SUITE = 'archbench/suites/xl.json'
XL_WRAPPER = 'xl_board_batch.py'
XL_BATCH = 'xl'
XL_TIMEOUT_FACTOR = 4          # per-point process timeout = 4 x the point's pessimistic estimate in xl.json ...
XL_TIMEOUT_FLOOR = 1200        # ... but at least 20 minutes (seconds)
XL_CAP_SECONDS = 300           # a qualification process above this wall time is the formal record (1 sample)
XL_CHANGES = [
    'board_batches: the batch `xl` lists the points of archbench/suites/xl.json in file order (coverage-checked against '
    'the same file) instead of the 113 original points; the suite file sha256 is registered in `suites`',
    'steps[0]: id `xl`, run through the registered copy of tools/r42/xl_board_batch.py (a subclass of board_batch.Batch) '
    'instead of board_batch.py directly; outputs under {out}/xl',
    'configurations[].timeout_seconds: per-point process timeout, max(%d s, %d x the point estimate.seconds_pessimistic of '
    'xl.json, the larger of the two planning estimates there: the nominal one assumes an FP8 efficiency that no board run '
    'has confirmed); the run-3 value was the plan budget (28800 s) for every point' % (XL_TIMEOUT_FLOOR, XL_TIMEOUT_FACTOR),
    'sampling: the device rule is unchanged (a qualification record, then 3 timed samples in a new process for points at '
    '<= 1 s device time); in addition a point whose qualification process took more than %d s of wall time keeps the '
    'qualification record as its only formal record' % XL_CAP_SECONDS,
    'hypothesis / expected_*: xl wording',
]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def tree_identity(root):
    """archbench.provenance.software_tree of ROOT, by ROOT's own definition."""
    spec = importlib.util.spec_from_file_location('_r42_provenance', Path(root)/'archbench/provenance.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.software_tree(Path(root), refresh=True)


# ---------------------------------------------------------------------------------------------- register (local)

def commit_tree_identity(repo, commit):
    with tempfile.TemporaryDirectory(prefix='r42tree_') as tmp:
        archive = subprocess.Popen(['git', '-C', str(repo), 'archive', commit, '--', *TREE_DIRS],
                                   stdout=subprocess.PIPE)
        subprocess.run(['tar', 'xf', '-', '-C', tmp], stdin=archive.stdout, check=True)
        if archive.wait():
            raise SystemExit('git archive failed')
        return tree_identity(tmp)


def subset_subject(subset, kind):
    """Subject of the hypothesis of a one-point repeat of the original suite."""
    ids = [p['id'] for p in subset['points']]
    if kind == 'identity':
        return f'three identity points (before the repeat of {len(ids)} original ArchBench point{"s" if len(ids) != 1 else ""}'
    return f'{len(ids)} original ArchBench point{"s" if len(ids) != 1 else ""} {ids} (a repeat that completes {subset["of"]}'


WORDING = 'round4'      # set by register(): 'round4' (the registered round-4 wording, byte-identical) or 'round5'


def link2_wording_round5(name, kind, suite, subset=None):
    """Hypothesis and expectations of a round-5 link-2 registration: new software tree, same image as round 4."""
    subject = subset_subject(subset, kind) if subset else {
        ('original', 'identity'): 'three identity points (before the 113 original ArchBench points',
        ('original', 'suite'): '113 original ArchBench points (full suite',
        ('xl', 'identity'): 'three identity points (before the xl suite',
        ('xl', 'suite'): '32 xl ArchBench points, 18 of them FP8 matrix multiplications (full suite'}[suite, kind]
    return dict(
        hypothesis=(f'R42 {name}: the round-5 software tree (default knobs, profile core-vrf-sync-v5-x8-g2c4-dp: the round-3 tree '
                    'plus the round-5 compiler and lowering levers: weight pre-copy for transposed-weight fp16 GEMMs, descriptor '
                    'implicit-GEMM convolution, FP8 W8A8 kernel pipelining and scheduling, constant lowering, constant-divisor '
                    'reciprocal, persistent short-row reductions) on the R42 link-2 image at its qualified 135 MHz, the image of '
                    f'round 4: the {subject}) pass their numerical and structural checks, the serial-grid cycles of the points '
                    'whose generated code is unchanged equal their round-4 cycles within the run-to-run spread, the cycles of the '
                    'changed points are lower where the levers apply, and the 145-point device-time geometric mean against the R41 '
                    'run-3 image exceeds the round-4 value of 2.778x.'),
        competing_explanations=[
            'the simulator and model gains do not carry to the board: board per-program latency is 0.7-1.6x the single-core '
            'stand-in on the same kernels, and the load/store unit and memory time bound several families (elementwise, gemv, decode)',
            'the weight pre-copy (one more launch at op.linear large/hbm/xl, more at model.mlp, gpt2_block and llama_prefill) costs more '
            'on the board than the model\'s 0.65-1.3 cycles per weight element and cancels the transposed-weight gain',
            'a compile or numerics difference on the board host (x86_64, python 3.10.12) that the audit of the merged tree on thor '
            '(aarch64, python 3.12, host-memory stand-in allocator) could not see; a workload fails, falls back, times out, or is omitted '
            'from its registered checks',
            'the card is shared: its identity, clock or load changes during the run'],
        expected_counter_changes=[
            'cycles change on 140 of the 145 points (compile-only audit of the merged tree: kernel text changed) and not on op.add '
            'hbm/large/medium/small and op.copy hbm, whose generated code is identical to round 4',
            'launch count changes at 15 points: one less at the 4 conv2d and 4 resnet_block points (convolution template), one more '
            'at op.linear large/hbm/xl (weight pre-copy), model.mlp large 2 to 4, model.gpt2_block large 13 to 17, model.llama_prefill '
            'hbm 78 to 94 and large 306 to 418',
            'derived from simulator and model figures, not measured: conv2d and resnet_block 1.8-2.8x fewer cycles, FP8 matrix '
            'multiplication (M >= 16) about 1.5x, llama_prefill tiny 1.5x, softmax / rmsnorm / layernorm tiny 1.1-1.4x; about 10-15 % '
            'on the 145-point geometric mean over round 4; known slower cases in the simulator: op.silu and op.swiglu tiny by about 5 %',
            'no host fallback and no upload/download inside resident calls'],
        expected_observations=[
            'every registered configuration completes with its numerical and structural checks passing',
            'the experiment records the observed image, clock (counter capture after the load), software tree and raw results'])


def link2_wording_round6(name, kind, suite, subset=None):
    """Hypothesis and expectations of a round-6 link-2 registration: the round-5 tree plus the fp8b and sdpa levers, same image."""
    w = link2_wording_round5(name, kind, suite, subset)
    subject = subset_subject(subset, kind) if subset else {
        ('original', 'identity'): 'three identity points (before the 113 original ArchBench points',
        ('original', 'suite'): '113 original ArchBench points (full suite',
        ('xl', 'identity'): 'three identity points (before the xl suite',
        ('xl', 'suite'): '32 xl ArchBench points, 18 of them FP8 matrix multiplications (full suite'}[suite, kind]
    w['hypothesis'] = (
        f'R42 {name}: the round-6 software tree (default knobs, profile core-vrf-sync-v5-x8-g2c4-dp: the round-5 tree, i.e. the '
        'round-3 tree plus weight pre-copy for transposed-weight fp16 GEMMs, descriptor implicit-GEMM convolution, FP8 W8A8 kernel '
        'pipelining and scheduling, constant lowering, constant-divisor reciprocal and persistent short-row reductions, plus the '
        'round-6 levers: divisibility-based remainder lowering and clz division start in the FP8 kernel, and attention with fp16/bf16 '
        'matrix-engine operands and binary32 accumulation and softmax) on the R42 link-2 image at its qualified 135 MHz, the image '
        f'of rounds 4 and 5: the {subject}) pass their numerical and structural checks within the frozen tolerances, the serial-grid '
        'cycles of the points whose generated code is unchanged equal their earlier cycles within the run-to-run spread, the cycles of '
        'the changed points are lower where the levers apply (FP8 matrix multiplications, attention-bearing points), and the '
        '145-point device-time geometric mean against the R41 run-3 image exceeds the round-4 value of 2.778x (and the round-5 value '
        'where round 5 has been measured).')
    w['competing_explanations'] = w['competing_explanations'] + [
        'the fp16 attention operands change numerics beyond the frozen tolerance on a board-sized shape, or the attention levers gain '
        'less on the large, hbm and xl shapes than the model extrapolation (only the tiny and small tiers are simulator-backed); the xl '
        'decode points pass K/V already repeated, which the grouped-attention lowering does not cover',
        'a new TRAP_USER guard (0xA5A15, divisible remainder) fires on a launch grid the audit did not reach']
    w['expected_counter_changes'] = [
        'cycles change on the FP8 matrix-multiplication points (prologue and fallback-arm removal, derived from simulator and model '
        'figures: 1.2-1.35x on the FP8 kernels) and on the attention-bearing points (13 op.attention_* and 19 model points: derived '
        'prefill 2.6-6x, decode 1.1-2x, gpt2_block / llama_prefill 1.3-1.5x at tiny); the GEMM and attention templates grow by about '
        '112-120 bytes (clz setup)',
        'points whose generated code is identical to the round-5 tree have unchanged cycles within the run-to-run spread',
        'known simulator cases below 1.0: model.llama_decode tiny about 1.5 % slower',
        'no host fallback and no upload/download inside resident calls']
    return w


def link2_wording(name, kind, suite, subset=None):
    """Hypothesis and expectations of a link-2 registration (the run-3 wording above is not true for it)."""
    subject = subset_subject(subset, kind) if subset else {
        ('original', 'identity'): 'three identity points (before the 113 original ArchBench points',
        ('original', 'suite'): '113 original ArchBench points (full suite',
        ('xl', 'identity'): 'three identity points (before the xl suite',
        ('xl', 'suite'): '32 xl ArchBench points, 18 of them FP8 matrix multiplications (full suite'}[suite, kind]
    if WORDING == 'round5':
        return link2_wording_round5(name, kind, suite, subset)
    if WORDING == 'round6':
        return link2_wording_round6(name, kind, suite, subset)
    return dict(
        hypothesis=(f'R42 {name}: the same compiled code as the round-3 candidate (profile core-vrf-sync-v5-x8-g2c4-dp, default '
                    f'knobs) on the R42 link-2 image at its qualified 135 MHz: the {subject}) pass their numerical and '
                    'structural checks, and the device time of every point (serial-grid cycles / 135 MHz) is below its device '
                    'time on the R41 run-3 image at 100 MHz, i.e. the ratio new / old of device times is below 1 per point.'),
        competing_explanations=[
            'memory time is fixed in nanoseconds (HBM, DMA), so a point dominated by memory time gains less than the clock ratio 1.35',
            'clock-domain effects of the second reset tier (CLKFIX2 bit 29) or of the unreset payload registers (bit 30) '
            'change cycle counts or numerics at this image',
            'a workload fails, falls back, times out, or is omitted from its registered checks',
            'the card is shared: its identity, clock or load changes during the run'],
        expected_counter_changes=[
            'cycles per launch are not expected to equal the run-3 image cycles: the image differs in hardware (clock, reset tiers, '
            'line-engine and forwarding parameters)',
            'the ratio of device times (cycles / clock_hz) against the same software on the run-3 image is below 1 per point; '
            'the registered comparison is made in device time, never in cycles across the two clocks',
            'no host fallback and no upload/download inside resident calls'],
        expected_observations=[
            'every registered configuration completes with its numerical and structural checks passing',
            'the experiment records the observed image, clock (counter capture after the load), software tree and raw results'])


def retarget(spec, img, kind):
    """Bind a derived run-3 manifest to another admitted image: board identity, clock evidence, HBM map, image source."""
    board = spec['board']
    board['image'] = img['image']
    board['image_sha256'] = img['sha']
    board['image_uuid'] = img['uuid']
    board['clock_evidence'] = img['clock_evidence']
    board['clock_hz'] = img['clock_mhz'] * 1_000_000
    board['backend_args']['xclbin'] = img['image']
    board['memory_map']['source_sha256'] = img['hbm_map_sha256']
    board['image_source'] = dict(img['image_source'])
    old_record = '{home}/r41run3/source_review.json'
    if sum(s == old_record for s in spec['sources']) != 1:
        raise SystemExit('unexpected run-3 manifest sources')
    spec['sources'] = [img['source_record'] if s == old_record else s for s in spec['sources']]
    for step in spec['steps']:
        if step['id'] == 'clock':
            script = '{home}/r42/%s/tools/performance_harness/clock_qualify.py' % img['harness_dir']
            step['argv'] = ['{python}', script, 'verify', '--evidence', img['clock_evidence'], '--image', img['image'],
                            '--uuid', img['uuid'], '--clock-hz', str(board['clock_hz']), '--out', '{out}/clock.json']
            spec['sources'].append(script)


def derive(old, name, kind, knobs, registration, suite='original', xl=None, img=RUN3, subset=None):
    spec = copy.deepcopy(old)
    old_manifest = f'spec/r41/run3/board/{old["id"]}.json'
    new_manifest = f'{{home}}/r42/reg/{name}/{name}{"-identity" if kind == "identity" else ""}.json'
    spec['id'] = name + ('-identity' if kind == 'identity' else '')
    subject = subset_subject(subset, kind) if subset else {
        ('original', 'identity'): '113 original ArchBench points (three identity points first',
        ('original', 'suite'): '113 original ArchBench points (full suite',
        ('xl', 'identity'): 'three run-3 identity points (before the xl suite',
        ('xl', 'suite'): '32 xl ArchBench points, 18 of them FP8 matrix multiplications (full suite'}[suite, kind]
    spec['hypothesis'] = (f'R42 {name}: the {subject}) pass their '
                          f'numerical and structural checks on the {img["title"]} image with the registered software '
                          f'tree, and give its serial-grid device cycles at {img["clock_mhz"]} MHz.')
    spec['competing_explanations'] = [
        'the software tree differs from run 3 (compiler, runtime, harness) and changes cycles or numerics',
        'a workload fails, falls back, times out, or is omitted from its registered checks',
        'the card identity or clock changes during the run (shared card)']
    spec['expected_counter_changes'] = [
        'baseline tree (main 4b61abd8): serial-grid cycles equal to the run-3 records within run-to-run noise',
        'candidate tree: cycles change only where the candidate changes generated code or the runtime',
        'no host fallback and no upload/download inside resident calls']
    if suite == 'xl':
        spec['expected_counter_changes'] = [
            'no board record of an xl point exists before this run: the baseline arm (main 4b61abd8 plus the archbench '
            'additions of R42-xl) is the first measurement of every point',
            'candidate arm: cycles change only where the candidate changes generated code or the runtime',
            'no host fallback and no upload/download inside resident calls']
    spec['expected_observations'] = [
        'every registered configuration completes with its numerical and structural checks passing',
        'the experiment records the observed image, clock, software tree and raw results']
    if img['name'] != RUN3['name']:
        spec.update(link2_wording(name, kind, suite, subset))
    spec['board']['memory_map']['source'] = img['hbm_map']
    spec['board']['load_policy'] = (f'approved {img["policy"]}; loaded only by tools/r42/board_ab.py after 15 consecutive '
                                    'idle minutes through program.sh --check/--go; every FPGA step checks identity')
    spec['sources'] = [img['hbm_map'] if s == 'spec/r41/run3/xclbin_hbm_map.json' else
                       new_manifest if s == old_manifest else s for s in spec['sources']
                       if s not in ('tools/r41/run2_board/source_review.py',
                                    'tools/r41/run2_board/candidate_source.py')]
    spec.pop('estimates', None)
    steps = []
    for step in spec['steps']:
        if step['id'] == 'source':
            continue
        step['argv'] = [new_manifest if a == old_manifest else a for a in step['argv']]
        steps.append(step)
    spec['steps'] = steps
    for batch in spec['board_batches'].values():
        for row in (batch.get('expand') or []) + (batch.get('configurations') or []):
            if row['knobs'] != RUN3_KNOBS:
                raise SystemExit('run-3 registration has unexpected knobs')
            row['knobs'] = dict(row['knobs'], **knobs)
    if img['name'] != RUN3['name']:
        retarget(spec, img, kind)
    if suite == 'xl' and kind == 'suite':
        xl_manifest(spec, name, new_manifest, knobs, xl)
    if subset and kind == 'suite':
        original_subset_manifest(spec, subset, knobs)
    text = json.dumps({k: v for k, v in spec.items() if k != 'registration'})
    if 'spec/r41/run3' in text or 'candidate_source' in text:
        raise SystemExit('a run-3 path survived the derivation')
    if img['name'] != RUN3['name'] and ('r41run3' in text or '791b8af2' in text or '8afe58d9' in text):
        raise SystemExit('a run-3 image path or hash survived the derivation')
    spec['registration'] = dict(registration, derived_from=f'{R3}/{old["id"]}.json',
                                derived_from_sha256=R3_SHA[old['id']+'.json'],
                                run3_registration=old['registration'])
    return spec


def original_subset(repo, commit, only):
    """The registered original-suite points named by --only, read from the frozen suite files of COMMIT (each file's sha256
    must be the one registered in the run-3 manifest). Order: the registered batch order."""
    base = json.loads((repo/R3/'r3-s2-original-suite.json').read_text())
    points = {}
    for expansion in base['board_batches']['original']['expand']:
        if expansion.get('prefix'):
            raise SystemExit('unexpected prefix in the registered expansion')
        text = subprocess.run(['git', '-C', str(repo), 'show', f'{commit}:{expansion["suite"]}'], capture_output=True,
                              check=True).stdout
        if hashlib.sha256(text).hexdigest() != expansion['sha256']:
            raise SystemExit(f'{expansion["suite"]} of {commit} is not the registered frozen suite file')
        for point in json.loads(text)['points']:
            if point['id'] in points:
                raise SystemExit(f'point {point["id"]} is defined twice in the registered expansion')
            points[point['id']] = dict(id=point['id'], sha256=point['sha256'], suite=expansion['suite'],
                                       suite_sha256=expansion['sha256'])
    unknown = sorted(set(only) - set(points))
    if unknown or len(set(only)) != len(only):
        raise SystemExit(f'--only names points that are not in the registered original suite (or twice): {unknown or only}')
    return [points[i] for i in points if i in set(only)]


def original_subset_manifest(spec, subset, knobs):
    """The derived suite manifest of the original suite reduced to the subset's points: the batch lists them as explicit
    configurations (same knobs, same device-rule sampling, same steps and process timeout) and carries no `coverage`, the only
    check a subset skips; board_batch.py still compares every point definition sha256 with the frozen suite files in `suites`."""
    batch = spec['board_batches']
    if list(batch) != ['original'] or batch['original'].get('sampling') != 'device-rule' or 'configurations' in batch['original']:
        raise SystemExit('unexpected run-3 suite manifest')
    batch['original'] = dict(sampling='device-rule', configurations=[
        dict(id=p['id'], point=p['id'], point_sha256=p['sha256'], knobs=dict(RUN3_KNOBS, **knobs)) for p in subset['points']])


def xl_timeout(point):
    return max(XL_TIMEOUT_FLOOR, math.ceil(XL_TIMEOUT_FACTOR*point['estimate']['seconds_pessimistic']))


def xl_manifest(spec, name, manifest, knobs, xl):
    """Turn the derived run-3 suite manifest into the xl one: batch, coverage, suites, step, sources."""
    if len(spec['steps']) != 1 or spec['steps'][0]['id'] != 'original':
        raise SystemExit('unexpected run-3 suite manifest')
    configs = [dict(id=p['id'], point=p['id'], point_sha256=p['sha256'], knobs=dict(RUN3_KNOBS, **knobs),
                    timeout_seconds=xl_timeout(p)) for p in xl['points']]
    spec['suites'] = [dict(path=XL_SUITE, sha256=xl['file_sha256'])]
    batch = dict(sampling='device-rule', configurations=configs)
    if not xl.get('subset_of'):
        batch['coverage'] = dict(suite=XL_SUITE, sha256=xl['file_sha256'])
    spec['board_batches'] = {XL_BATCH: batch}
    wrapper = f'{{home}}/r42/reg/{name}/{XL_WRAPPER}'
    step = spec['steps'][0]
    step['id'] = XL_BATCH
    step['argv'] = ['{python}', wrapper, '--manifest', manifest, '--batch', XL_BATCH, '--root', '{root}',
                    '--out', '{out}/' + XL_BATCH, '--python', '{python}']
    step['outputs'] = ['{out}/%s/batch.json' % XL_BATCH, '{out}/%s/formal.jsonl' % XL_BATCH]
    spec['sources'] = [s for s in spec['sources'] if s != 'spec/r40/suites'] + [wrapper]


def git_out(repo, *args):
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def bind_image(repo, img):
    """The table entry of a non-default image with what only the repository can say: the HBM map sha256 (the map
    must equal the run-3 map in everything but its image_sha256 field, because the registered memory window and
    allocation are the run-3 ones) and the full commit hashes of the image source."""
    if img['name'] == RUN3['name']:
        return img
    new = json.loads((repo/img['hbm_map_repo']).read_text())
    old = json.loads((repo/R3/'xclbin_hbm_map.json').read_text())
    if new['image_sha256'] != img['sha'] or any(new[k] != old[k] for k in ('groups', 'allocation_8gib', 'scope')):
        raise SystemExit(f'{img["hbm_map_repo"]} is not the {img["title"]} image\'s map, or differs from the run-3 map '
                         'beyond image_sha256: the registered memory window would have to be re-derived')
    source = dict(img['image_source'])
    for key in ('commit', 'rtl_commit'):
        source[key] = git_out(repo, 'rev-parse', source[key] + '^{commit}')
    return dict(img, hbm_map_sha256=sha(repo/img['hbm_map_repo']), image_source=source)


def image_registration(repo, a, img, commit, registration):
    """Registration fields of a non-default image: the image identity, the measured tree's delta against the software
    it derives from, the guard tree. Returns the harness note of queue.json."""
    if not a.derived_from or not a.guard_commit:
        raise SystemExit(f'image {img["name"]} needs --derived-from COMMIT (the software commit the measured tree derives from) '
                         'and --guard-commit COMMIT (the commit staged as the guard tree)')
    base = git_out(repo, 'rev-parse', a.derived_from + '^{commit}')
    guard = git_out(repo, 'rev-parse', a.guard_commit + '^{commit}')
    if base == commit:
        raise SystemExit(f'the measured commit is the commit it derives from ({base}): the measured tree must carry the '
                         f'{img["title"]} qualification, i.e. differ in {img["tree_delta"]}')
    changed = git_out(repo, 'diff', '--name-only', base, commit).splitlines()
    if changed != img['tree_delta']:
        raise SystemExit(f'measured commit {commit} differs from {base} in {changed}; the {img["title"]} image admits exactly {img["tree_delta"]}')
    module = git_out(repo, 'show', f'{commit}:python/tnca/operating_clock.py')
    if f"'{img['qualification']}'" not in module or img['sha'] not in module:
        raise SystemExit(f'python/tnca/operating_clock.py of {commit} does not know the {img["title"]} image: the measured '
                         'process would refuse its clock evidence')
    registration['image'] = dict(registration['image'], name=img['name'], clock_mhz=img['clock_mhz'], qualification=img['qualification'],
                                 clock_evidence=img['clock_evidence'], hbm_map_sha256=img['hbm_map_sha256'],
                                 source=img['image_source'])
    registration['software']['derived_from'] = dict(
        commit=base, software_tree=commit_tree_identity(repo, base), changed_files=changed,
        reason='the measured process imports tnca.operating_clock from its own tree (archbench/platforms/tnca.py), and the '
               'commit it derives from qualifies only 100 MHz images; everything else (compiler, archbench, spec, rtl, runtime) '
               'is byte-identical, so the compiled code is the same')
    guard_files = {path: hashlib.sha256(subprocess.run(['git', '-C', str(repo), 'show', f'{guard}:{path}'], capture_output=True,
                                                       check=True).stdout).hexdigest() for path in GUARD_FILES}
    registration['guard'] = dict(commit=guard, host_dir='{home}/r42/' + img['harness_dir'],
                                 software_tree=commit_tree_identity(repo, guard), files=guard_files,
                                 note='guard code (auto.py, acceptance_queue.py, clock_qualify.py, candidate_*, board_ab.py) is taken '
                                      'from this tree, not from the measured one')
    # the run-3 wording of two entries is not true for another image: replaced, not kept
    kept = [c for c in CHANGES if not c.startswith(('board.memory_map.source and sources', 'identity manifest:'))]
    registration['changes_against_run3'] = kept + [
        'board.memory_map.source and sources: the staged map of the new image (same MEM_TOPOLOGY bytes and connectivity groups as the '
        'run-3 map; only its image_sha256 field, hence its file sha256, differs) instead of the run-3 file',
        'identity manifest: the `source` step (review of the frozen RTL image source archive, an R41 delivery check) and its two tool '
        'sources are removed (the build-ledger record image_source.json replaces it as a hashed source); the three identity points '
        'are unchanged; the clock step reads the new image\'s evidence',
        f'image: {img["title"]} image {img["sha"]} (UUID {img["uuid"]}) at {img["clock_mhz"]} MHz instead of the run-3 image: '
        'board.image / image_sha256 / image_uuid / clock_evidence / clock_hz / backend_args.xclbin / memory_map.source_sha256 / '
        'image_source / sources, and the identity manifest\'s clock step (clock_qualify.py of the guard tree with --clock-hz)',
        f'software: the measured tree is {commit}, derived from {base} by {changed} only, because the operating-clock module '
        'is imported from the measured tree; compiler, archbench, spec, rtl and runtime are byte-identical',
        (f'hypothesis, competing_explanations, expected_*: {WORDING}-link-2 wording (new software tree on the round-4 image; '
         'device-time comparison against the run-3 image and cycle comparison against the earlier rounds)' if WORDING in ('round5', 'round6') else
         'hypothesis, competing_explanations, expected_*: link-2 wording (device-time comparison against the same software on the run-3 image)'),
        'clock evidence: assembled by the runner right after the load from the pre-load reviews and the board counter capture '
        '(the capture cannot exist earlier); the registration preflight therefore runs after the load, before the queue']
    registration['boundary'] = (f'ArchBench protocol 2, device-cycles-serial-grid at the qualified {img["clock_mhz"]} MHz; '
                                'comparisons across images are made in device time (cycles / clock_hz)')
    return f'guard tree: R42-board4 commit {guard} (tree identity registered)'


def register(a):
    repo = HERE.parents[1]
    global WORDING
    WORDING = getattr(a, 'wording', 'round4')
    name = a.name
    if not name.replace('-', '').replace('_', '').isalnum():
        raise SystemExit('NAME must be a simple name')
    knobs = dict(k.split('=', 1) for k in a.knob)
    if any(not k.startswith('TNCA_') for k in knobs):
        raise SystemExit('knobs are TNCA_* variables')
    commit = subprocess.run(['git', '-C', str(repo), 'rev-parse', a.commit + '^{commit}'], capture_output=True,
                            text=True, check=True).stdout.strip()
    img = bind_image(repo, IMAGES[a.image])
    out = (a.spec_root or repo/'spec/r42/board')/name
    if out.exists():
        raise SystemExit(f'{out} exists: a registration is never rewritten; choose a new NAME')
    for f, digest in R3_SHA.items():
        if sha(repo/R3/f) != digest:
            raise SystemExit('run-3 registration copy changed: ' + f)
    xl = None
    if a.only and not a.of:
        raise SystemExit('--only needs --of NAME')
    subset = None
    if a.suite == 'original' and a.only:
        subset = dict(of=a.of, points=original_subset(repo, commit, a.only))
    if a.suite == 'xl':
        text = subprocess.run(['git', '-C', str(repo), 'show', f'{commit}:{XL_SUITE}'], capture_output=True,
                              check=True).stdout
        xl = json.loads(text)
        xl['file_sha256'] = hashlib.sha256(text).hexdigest()
        if xl.get('tier') != 'xl' or not xl['points'] or len({p['id'] for p in xl['points']}) != len(xl['points']):
            raise SystemExit(f'{XL_SUITE} of {commit} is not a frozen xl suite')
        if any(p.get('estimate', {}).get('seconds_pessimistic') is None for p in xl['points']):
            raise SystemExit('every xl point needs estimate.seconds_pessimistic (the registered process timeout derives from it)')
        if a.only:
            ids = {p['id'] for p in xl['points']}
            if any(i not in ids for i in a.only):
                raise SystemExit('--only names a point that is not in ' + XL_SUITE)
            xl['subset_of'] = a.of
            xl['points'] = [p for p in xl['points'] if p['id'] in set(a.only)]
    registration = dict(status='registered-not-run', registered_utc=utc(), round='R42', name=name,
                        software=dict(commit=commit, host_dir='{home}/r42/' + a.src_dir,
                                      software_tree=commit_tree_identity(repo, commit),
                                      staging=f"git archive {commit} -- . ':!evidence' ':!e7c' | tar x"),
                        knobs=dict(RUN3_KNOBS, **knobs), extra_knobs=knobs,
                        image=dict(sha256=img['sha'], uuid=img['uuid']),
                        generator='tools/r42/board_ab.py register', changes_against_run3=CHANGES,
                        sampling='unchanged: spec/r41/stage1/plan.json measurement.long_device_tasks (qualification '
                                 'record 0 warm-up + 1 timed call; a point at <= 1 s device time then gets a formal '
                                 'record of 3 timed calls in a new process, else the qualification record is formal)',
                        boundary='unchanged: ArchBench protocol 2, device-cycles-serial-grid at the qualified '
                                 f'{img["clock_mhz"]} MHz')
    harness_note = 'unchanged main 4b61abd8 tree'
    if img['name'] != RUN3['name']:
        harness_note = image_registration(repo, a, img, commit, registration)
    if xl is not None:
        registration['changes_against_run3'] = registration['changes_against_run3'] + XL_CHANGES + ([
            f"board_batches.xl: only the point(s) {[p['id'] for p in xl['points']]} (a repeat that completes {xl['subset_of']}: "
            "their only attempt there ended without any measurement because another user loaded a different image); "
            "`coverage` is omitted for this subset (board_batch.py checks full coverage of the suite file only when it is given); "
            "the suite file and every point definition sha256 are still registered and checked"] if xl.get('subset_of') else [])
        registration['suite'] = dict(
            name='xl', file=XL_SUITE, file_sha256=xl['file_sha256'], suite_sha256_field=xl['sha256'],
            points=len(xl['points']), fp8_matmul_points=xl.get('fp8_matmul_points'), max_live_bytes=xl.get('max_live_bytes'),
            memory_cap_bytes=xl.get('memory_cap_bytes'), plan='doc/r42_plan.md section 4',
            tolerances='the frozen per-point tolerances of the suite file; none changed',
            timeout_rule=f'max({XL_TIMEOUT_FLOOR} s, {XL_TIMEOUT_FACTOR} x estimate.seconds_pessimistic of the point in the suite file)',
            timeouts_seconds={p['id']: xl_timeout(p) for p in xl['points']},
            sampling_cap=f'a qualification process above {XL_CAP_SECONDS} s of wall time is the formal record (1 sample)',
            memory_map=dict(window_bytes=8 << 30, note=(
                'unchanged run-3 map' if img['name'] == RUN3['name'] else
                'the link-2 map, identical to the run-3 map except its image_sha256 field (same MEM_TOPOLOGY bytes, same '
                'connectivity groups)') + ' (explicit 8 GiB HBM_STRIPED allocation, '
                'MBG[0:31]); the run-3 heap capacity is 8 GiB - 4 KiB, above the 3 GiB live cap of the xl '
                'points (tools/r42/xl_memory_check.py reads it from the run-3 records)'))
        registration['sampling'] = (registration['sampling'] + '; xl: additionally the qualification record is the only '
                                    f'formal record when its process took more than {XL_CAP_SECONDS} s of wall time')
    if subset:
        ids = [p['id'] for p in subset['points']]
        registration['changes_against_run3'] = registration['changes_against_run3'] + [
            f"board_batches.original: only the point(s) {ids} as explicit configurations (a repeat that completes {subset['of']}: "
            "their only attempt there ended without any measurement because another user loaded a different image); the knobs, the "
            "device-rule sampling, the step and the process timeout are those of the full suite; `coverage` is omitted for this subset "
            "(board_batch.py checks full coverage of the suite file only when it is given); the frozen suite files (`suites`) and every "
            "point definition sha256 are still registered and checked",
            f"hypothesis: the subset wording (the point(s) {ids} only)"]
        registration['subset'] = dict(
            of=subset['of'], suite='original', points=ids, point_sha256={p['id']: p['sha256'] for p in subset['points']},
            source_suite_files={p['id']: dict(path=p['suite'], sha256=p['suite_sha256']) for p in subset['points']},
            coverage='omitted for the subset', runner='board_batch.py of the measured tree, unchanged (no wrapper: the full-suite '
            'process timeout applies, as in the run this repeat completes)')
    out.mkdir(parents=True)
    manifests = {}
    for kind, source in (('identity', 'r3-s2-identity.json'), ('suite', 'r3-s2-original-suite.json')):
        spec = derive(json.loads((repo/R3/source).read_text()), name, kind, knobs, registration, a.suite, xl, img, subset)
        path = out/(spec['id'] + '.json')
        path.write_text(json.dumps(spec, indent=1) + '\n')
        manifests[kind] = dict(file=path.name, id=spec['id'], sha256=sha(path))
    queue = dict(schema='tnca-r42-board-ab/1', name=name, registration=registration, manifests=manifests,
                 harness=dict(host_dir='{home}/r42/' + img['harness_dir'], commit_note=harness_note),
                 image=dict(path=img['image'], sha256=img['sha'], uuid=img['uuid'], approval=img['approval'],
                            clock_mhz=img['clock_mhz'], device=DEVICE),
                 python=PYTHON, budget_seconds=10800,
                 checks=[dict(manifest='identity', path='identity/batch.json', field=['status'], equals='complete'),
                         dict(manifest='identity', path='identity/batch.json', field=['configurations'], equals=3),
                         dict(manifest='identity', path='clock.json', field=['status'], equals='pass'),
                         dict(manifest='suite', path='original/batch.json', field=['configurations'], equals=113)])
    if xl is not None:
        shutil.copyfile(HERE/XL_WRAPPER, out/XL_WRAPPER)
        queue['suite_batch'] = XL_BATCH
        queue['files'] = {XL_WRAPPER: sha(out/XL_WRAPPER)}
        queue['checks'][-1] = dict(manifest='suite', path=f'{XL_BATCH}/batch.json', field=['configurations'],
                                   equals=len(xl['points']))
    if subset:
        queue['checks'][-1] = dict(manifest='suite', path='original/batch.json', field=['configurations'],
                                   equals=len(subset['points']))
    if img['name'] != RUN3['name']:
        queue['harness']['software_tree'] = registration['guard']['software_tree']
        queue['harness']['files'] = registration['guard']['files']
    (out/'queue.json').write_text(json.dumps(queue, indent=1) + '\n')
    print(json.dumps(dict(registered=str(out), software_tree=registration['software']['software_tree'],
                          commit=commit, manifests=manifests), indent=1))


# ------------------------------------------------------------------------------------------------ run (FPGA host)

def load_module(path, name):
    sys.path.insert(0, str(Path(path).parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def image_spec(image):
    """The IMAGES entry of a registered image; anything else is refused (no pattern, no range)."""
    for spec in IMAGES.values():
        if (image['sha256'], image['uuid']) == (spec['sha'], spec['uuid']):
            return spec
    raise ValueError('only an image of the admitted table IMAGES (run-3 or R42 link-2) is admitted')


def static_clock_review(spec, harness, root, home, image_path, env, board_map_sha256):
    """Pre-load checks of a capture-after-load image, all from raw files: the clock review equals a fresh review of the
    raw reports and the xclbin metadata; the CDC review covers exactly the critical endpoints of the raw CDC report; the
    three cores sit in their SLRs; the HBM map equals the xclbin's; the measured tree knows the qualification. Nothing
    here opens the card. A failure stops the run before any load."""
    base = Path(spec['dir'].replace('{home}', str(home)))
    reports = base/'reports'
    for needed in ('clock_review.json', 'cdc_review.json', 'xclbin_hbm_map.json', 'image_source.json',
                   'reports/timing.rpt', 'reports/route_status.rpt', 'reports/bus_skew.rpt', 'reports/cdc.rpt',
                   'reports/actual_cores.rpt', 'reports/failing_setup_all_groups.tsv'):
        if not (base/needed).is_file():
            raise ValueError('link-2 evidence file missing: ' + str(base/needed))
    xclbinutil = shutil.which('xclbinutil', path=env.get('PATH', ''))
    if xclbinutil is None:
        raise ValueError('xclbinutil not found in the board environment')
    candidate_clock = load_module(harness/'tools/r41/run2_board/candidate_clock.py', '_r42_candidate_clock')
    candidate_map = load_module(harness/'tools/r41/run2_board/candidate_map.py', '_r42_candidate_map')
    guard_clock = load_module(harness/'python/tnca/operating_clock.py', '_r42_clock_guard')
    measured_clock = load_module(root/'python/tnca/operating_clock.py', '_r42_clock_measured')
    hz = spec['clock_mhz']*1_000_000
    static = candidate_clock.review(image_path, reports, xclbinutil, None, spec['clock_mhz'])
    if static['image_uuid'] != spec['uuid'] or json.loads((base/'clock_review.json').read_text()) != static:
        raise ValueError('clock_review.json differs from a fresh review of the raw reports and the xclbin metadata')
    guard_clock.validate_candidate_cdc(base/'cdc_review.json', reports/'cdc.rpt', spec['sha'])
    slrs = candidate_clock.clock_qualify.actual_cores((reports/'actual_cores.rpt').read_text())
    if slrs != {'0': 0, '1': 1, '2': 2}:
        raise ValueError('physical core placement is not the three-SLR layout')
    mapping = candidate_map.read_map(image_path)
    if json.loads((base/'xclbin_hbm_map.json').read_text()) != mapping or sha(base/'xclbin_hbm_map.json') != board_map_sha256:
        raise ValueError('staged HBM map differs from the xclbin or from the registered map hash')
    for module, label in ((guard_clock, 'guard'), (measured_clock, 'measured')):
        rule = module.QUALIFICATIONS.get(spec['qualification'])
        if (rule is None or rule.get('image_sha256') != spec['sha'] or rule.get('exact_hz') != hz or rule.get('max_hz') != hz
                or spec['qualification'] not in getattr(module, 'CANDIDATE_QUALIFICATIONS', ())):
            raise ValueError(f'operating_clock of the {label} tree does not qualify exactly this image at {hz} Hz')
    return dict(clock_review_sha256=sha(base/'clock_review.json'), cdc_review_sha256=sha(base/'cdc_review.json'),
                hbm_map_sha256=sha(base/'xclbin_hbm_map.json'), core_slrs=slrs,
                setup_wns_ns=static['original_design_timing']['wns'], kernel_wns_ns=static['kernel_timing']['wns'],
                critical_cdc=len(json.loads((base/'cdc_review.json').read_text())['reviewed_critical']))


def verify(reg_dir, home):
    queue = json.loads((reg_dir/'queue.json').read_text())
    if queue.get('schema') != 'tnca-r42-board-ab/1' or queue['name'] != reg_dir.name:
        raise ValueError('not an R42 board A/B registration')
    expand = lambda s: Path(s.replace('{home}', str(home)))
    manifests = {}
    for kind in ('identity', 'suite'):
        row = queue['manifests'][kind]
        path = reg_dir/row['file']
        if sha(path) != row['sha256'] or json.loads(path.read_text())['id'] != row['id']:
            raise ValueError('registered manifest missing or changed: ' + str(path))
        manifests[kind] = path
    for file, digest in (queue.get('files') or {}).items():
        if sha(reg_dir/file) != digest:
            raise ValueError('registered file missing or changed: ' + file)
    image = queue['image']
    spec = image_spec(image)
    if (image['path'], image['approval'], image['clock_mhz']) != (spec['image'], spec['approval'], spec['clock_mhz']):
        raise ValueError('registered image path, approval record or clock differ from the admitted table entry')
    image_path = expand(image['path'])
    if sha(image_path) != spec['sha']:
        raise ValueError(f'image file is not the approved {spec["policy"]}')
    approval = json.loads(expand(image['approval']).read_text())
    if (approval.get('status') != 'accepted' or approval.get('image_sha256') != spec['sha']
            or approval.get('image_uuid') != spec['uuid'] or not approval.get('author_decision')):
        raise ValueError('the author approval record does not cover this image')
    root = expand(queue['registration']['software']['host_dir'])
    harness = expand(queue['harness']['host_dir'])
    if queue['harness']['host_dir'] != '{home}/r42/' + spec['harness_dir']:
        raise ValueError('registered guard tree is not the admitted one for this image')
    observed = tree_identity(root)
    if observed != queue['registration']['software']['software_tree']:
        raise ValueError(f'staged software tree {observed} is not the registered tree')
    harness_tree = tree_identity(harness)
    if queue['harness'].get('software_tree') not in (None, harness_tree):
        raise ValueError(f'staged guard tree {harness_tree} is not the registered guard tree')
    for item, digest in (queue['harness'].get('files') or {}).items():
        if item not in GUARD_FILES or not (harness/item).is_file() or sha(harness/item) != digest:
            raise ValueError('staged guard file is not the registered one: ' + item)
    needed = ['tools/r41/run2_board/auto.py', 'tools/performance_harness/launches/acceptance_queue.py',
              'tools/performance_harness/preflight_board_manifest.py', 'flow/fpga/program.sh']
    if spec['capture_after_load']:
        needed += ['tools/performance_harness/clock_qualify.py', 'tools/r41/run2_board/candidate_clock.py',
                   'tools/r41/run2_board/candidate_identity.py', 'tools/r41/run2_board/candidate_map.py',
                   'python/tnca/operating_clock.py']
    for item in needed:
        if not (harness/item).is_file():
            raise ValueError('harness tree lacks ' + item)
    state = dict(queue=queue, manifests=manifests, image=image_path, root=root, harness=harness,
                 python=expand(queue['python']), approval=expand(image['approval']), spec=spec,
                 identity=dict(software_tree=observed, harness_tree=harness_tree,
                               image_sha256=spec['sha'], approval_sha256=sha(expand(image['approval'])),
                               runner_sha256=sha(Path(__file__).resolve())))
    if spec['capture_after_load']:
        auto = load_module(harness/'tools/r41/run2_board/auto.py', '_r42_auto_static')
        suite = json.loads(manifests['suite'].read_text())
        state['static_clock'] = static_clock_review(spec, harness, root, home, image_path, auto.board_environment(),
                                                    suite['board']['memory_map']['source_sha256'])
        state['identity']['static_clock'] = state['static_clock']
    return state


def qualify_after_load(state, out, record, sysfs, home, env):
    """Capture the loaded image's clock counter and assemble the qualified clock evidence the manifests name, then re-read
    it through the operating-clock module of the measured tree (the check every measured record makes). Existing evidence is
    never overwritten: it is re-read only."""
    spec, harness, root = state['spec'], state['harness'], state['root']
    base = Path(spec['dir'].replace('{home}', str(home)))
    qualified, capture = base/'qualified_clock.json', base/'board_clock_after_load.json'
    hz = spec['clock_mhz']*1_000_000
    if qualified.exists() != capture.exists():
        raise ValueError('clock evidence is half present (qualified_clock.json / board_clock_after_load.json); preserve and inspect it')
    if not qualified.exists():
        identity = load_module(harness/'tools/r41/run2_board/candidate_identity.py', '_r42_candidate_identity')
        identity.qualify(state['image'], base/'reports', base/'clock_review.json', base/'cdc_review.json', capture, qualified,
                         sysfs, shutil.which('xclbinutil', path=env['PATH']), qualification=spec['qualification'], clock_hz=hz)
        record('clock-qualified', evidence_sha256=sha(qualified), capture_sha256=sha(capture))
    measured = load_module(root/'python/tnca/operating_clock.py', '_r42_clock_measured_q')
    got = measured.qualified_clock(qualified, spec['sha'])
    if got['clock_hz'] != hz or got['clock_qualification'] != spec['qualification']:
        raise ValueError('measured tree re-reads the clock evidence differently')
    record('clock-evidence-read', clock_hz=got['clock_hz'], qualification=got['clock_qualification'],
           evidence_sha256=got['operating_clock_evidence_sha256'])


def guarded_load(state, out, record, env, auto, lease_path, sysfs, poll=5):
    """Load the registered image, only after the R41 idle rule; never retried."""
    spec = state['spec']
    tracker = auto.IdleTracker(max_gap=max(15, poll*2.5))
    last_logged = 0
    with lease_path.open('a') as lease:
        while True:
            try:
                row = auto.probe(sysfs)
            except (OSError, ValueError) as error:
                # As auto.py: an unreadable card is not idle; start the interval again.
                tracker = auto.IdleTracker(max_gap=max(15, poll*2.5))
                record('probe-error', error=str(error))
                time.sleep(poll)
                continue
            if row['uuid'] == spec['uuid']:
                record('already-loaded', **row)
                return False
            ready = tracker.observe(time.monotonic(), row)
            if time.monotonic() - last_logged >= 60 or not auto.idle(row):
                record('idle-probe', idle_seconds=(None if tracker.start is None else round(tracker.last - tracker.start)),
                       **row)
                last_logged = time.monotonic()
            if ready and auto.claim_idle_lease(tracker, lease, lambda: auto.probe(sysfs)):
                break
            time.sleep(poll)
        try:
            record('idle-rule-met', idle_seconds=round(tracker.last - tracker.start), identity=list(tracker.identity))
            previous = state['image'].parent/'program.log'
            if previous.is_file():
                (out/'program.log.previous_load').write_bytes(previous.read_bytes())
            for mode in ('--check', '--go'):
                if sha(state['image']) != spec['sha'] or sha(state['approval']) != state['identity']['approval_sha256']:
                    raise RuntimeError('image or approval changed before programming')
                now = auto.probe(sysfs)
                if not auto.idle(now) or (now['uuid'], now['total execs']) != tracker.identity:
                    raise RuntimeError('card changed or became busy before programming')
                record('program', mode=mode, previous=now['uuid'])
                with (out/'program.log').open('a') as f:
                    subprocess.run(['bash', str(state['harness']/'flow/fpga/program.sh'), mode, str(state['image'])],
                                   stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
            row = auto.probe(sysfs)
            mhz = auto.clock_mhz(sysfs)
            record('loaded', clock_mhz=mhz, **row)
            if row['uuid'] != spec['uuid'] or mhz != spec['clock_mhz']:
                raise RuntimeError('loaded image UUID or clock differs; stopping')
            if previous.is_file():
                (out/'program.log.loader').write_bytes(previous.read_bytes())
            return True
        finally:
            fcntl.flock(lease, fcntl.LOCK_UN)


def run(a):
    home = Path.home()
    reg_dir, out = a.reg.resolve(), a.out.resolve()
    state = verify(reg_dir, home)
    queue = state['queue']
    harness, root, python = state['harness'], state['root'], state['python']
    deferred = state['spec']['capture_after_load']       # the clock evidence needs the counter after the load
    out.mkdir(parents=True, exist_ok=True)
    log = (out/'events.jsonl').open('a', buffering=1)

    def record(kind, **kw):
        log.write(json.dumps(dict(utc=utc(), kind=kind, **kw)) + '\n')

    record('verified', check_only=a.check_only, **state['identity'])
    base = [str(python), str(harness/'tools/performance_harness/launches/acceptance_queue.py'), '--root', str(root),
            '--out', str(out/'queue'), '--python', str(python), '--budget-seconds', str(queue['budget_seconds'])]
    for kind in ('identity', 'suite'):
        base += ['--manifest', str(state['manifests'][kind])]
    check = subprocess.run(base + ['--check-only'], cwd=root, capture_output=True, text=True)
    record('queue-check-only', returncode=check.returncode, stdout=check.stdout.strip(), stderr=check.stderr.strip()[-2000:])
    if check.returncode or json.loads(check.stdout).get('status') != 'prepared-only':
        raise SystemExit('acceptance_queue --check-only failed')

    def preflight():
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        pre = subprocess.run([str(python), str(harness/'tools/performance_harness/preflight_board_manifest.py'),
                              '--root', str(root), '--manifest', str(state['manifests']['suite']),
                              '--out', str(out/('preflight_' + stamp))], cwd=root, capture_output=True, text=True,
                             env=dict(os.environ, PYTHONPATH=str(root)))
        record('preflight', returncode=pre.returncode, stdout=pre.stdout.strip()[-1000:], stderr=pre.stderr.strip()[-2000:])
        if pre.returncode:
            raise SystemExit('preflight_board_manifest failed')

    if not deferred:
        preflight()
    if a.check_only:
        print(json.dumps(dict(status='prepared-only', card_access=False,
                              preflight='deferred until after the load: it reads the qualified clock evidence, which needs '
                                        'the board counter capture' if deferred else 'done', **state['identity']), indent=1))
        return
    with (out/'runner.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            auto = load_module(harness/'tools/r41/run2_board/auto.py', '_r42_auto')
            lease_mod = load_module(harness/'tools/tritonchip_fpga_harness/board_lease.py', '_r42_lease')
            env = auto.board_environment()
            sysfs = Path('/sys/bus/pci/devices')
            guarded_load(state, out, record, env, auto, lease_mod.lease_path(DEVICE), sysfs)
            if deferred:
                qualify_after_load(state, out, record, sysfs, home, env)
                preflight()
            record('queue-start', command=base)
            with (out/'queue.log').open('a') as f:
                result = subprocess.run(base, cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT)
            record('queue-end', returncode=result.returncode)
            if result.returncode:
                raise RuntimeError('acceptance queue stopped; evidence preserved under ' + str(out/'queue'))
            failed = []
            for c in queue['checks']:
                value = json.loads((out/'queue'/queue['manifests'][c['manifest']]['id']/c['path']).read_text())
                for key in c['field']:
                    value = value[key]
                if value != c['equals']:
                    failed.append(dict(c, observed=value))
            suite = json.loads((out/'queue'/queue['manifests']['suite']['id']/(queue.get('suite_batch', 'original') + '/batch.json')).read_text())
            record('completed', failed_checks=failed, suite_status=suite['status'],
                   failed_configurations=suite['failed_configurations'], missing_formal=suite['missing_formal'])
        except BaseException as error:
            record('stopped', error=f'{type(error).__name__}: {error}')
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('register')
    r.add_argument('--name', required=True)
    r.add_argument('--commit', required=True)
    r.add_argument('--src-dir', required=True, help='directory name under ~/r42 on the FPGA host')
    r.add_argument('--knob', action='append', default=[], help='TNCA_NAME=VALUE added to every configuration')
    r.add_argument('--suite', choices=('original', 'xl'), default='original',
                   help='the 113 original points (default) or the points of archbench/suites/xl.json of COMMIT')
    r.add_argument('--only', action='append', default=[],
                   help='register just this point id (repeatable; the xl suite or the original suite). A repeat of points whose only attempt '
                        'in an earlier registration (--of NAME) ended without a measurement because the card changed hands')
    r.add_argument('--of', default=None, help='with --only: the earlier registration NAME this repeat completes')
    r.add_argument('--image', choices=sorted(IMAGES), default=DEFAULT_IMAGE,
                   help='the admitted image (table IMAGES; default r41-run3: unchanged behaviour). A non-default image needs '
                        '--derived-from and --guard-commit')
    r.add_argument('--derived-from', default=None,
                   help='non-default image: the software commit the measured COMMIT derives from; the two may differ only in the '
                        "image's tree_delta (the operating-clock module the measured process imports)")
    r.add_argument('--wording', choices=('round4', 'round5', 'round6'), default='round4',
                   help='non-default image: the hypothesis wording (round4 = the registered round-4 text, the default; '
                        'round5 / round6 = new software tree on the same image)')
    r.add_argument('--guard-commit', default=None,
                   help='non-default image: the commit staged as the guard tree (its tree identity is registered and checked)')
    r.add_argument('--spec-root', type=Path, default=None, help=argparse.SUPPRESS)
    q = sub.add_parser('run')
    q.add_argument('--reg', type=Path, required=True)
    q.add_argument('--out', type=Path, required=True)
    q.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    register(a) if a.cmd == 'register' else run(a)


if __name__ == '__main__':
    main()
