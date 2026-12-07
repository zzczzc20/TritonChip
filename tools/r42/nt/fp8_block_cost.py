#!/usr/bin/env python3
"""Cost of one 128-wide K block of the Hub FP8 matmul kernel, from the fp8sw study's records (domain: single-core RTL with zero-latency memory + static census + board).

usage: fp8_block_cost.py FP8SW_EVIDENCE_DIR BOARD_RECORDS.tgz
Reads evidence/r42/fp8sw/rtl/{cand,base}_m16-k{256,512}.jsonl (device cycles of the single-core RTL at K = 256 and 512, N = 128, M = 16: the difference of
the two is two K blocks) and the static census of the candidate kernel (census_cand_m16.txt: instructions per block, MMA commands per block), and the
board's op.fp8_linear M >= 16 rates (macs_fp8 / device-cycles-serial-grid median, 3 cores). Prints cycles per block, MAC per cycle per core, the instruction mix and
the ratio of the board rate to the zero-latency single-core rate."""
import json, re, sys, tarfile
from pathlib import Path
ev = Path(sys.argv[1])
def cycles(name):
    for l in open(ev / 'rtl' / name):
        r = json.loads(l)
        return r['time']['device']
BLOCK_MACS = 16 * 128 * 128
for arm in ('base', 'cand'):
    c256, c512 = cycles(f'{arm}_m16-k256.jsonl'), cycles(f'{arm}_m16-k512.jsonl')
    per = (c512 - c256) / 2
    print(f'{arm}: single-core RTL (zero-latency memory) M16 N128: K256 {c256}, K512 {c512} cycles -> {per:.0f} cycles per 128-K block = {BLOCK_MACS / per:.2f} MAC/cycle/core')
census = (ev / 'asm' / 'census_cand_m16.txt').read_text()
print(census.strip())
m = re.search(r'(\d+) instructions/iteration', census)
mma = re.search(r"'m.mma.dp.async.k32.e4m3': (\d+)", census)
ins, nmma = int(m.group(1)), int(mma.group(1))
print(f'per block: {ins} instructions, {nmma} MMA k32 e4m3 commands of 16x16x32 = {nmma * 16 * 16 * 32} MAC; matrix-engine time at the roofline peak of 64 MAC/cycle/core: {nmma * 16 * 16 * 32 / 64:.0f} cycles')
cand = (cycles('cand_m16-k512.jsonl') - cycles('cand_m16-k256.jsonl')) / 2
rates = []
with tarfile.open(sys.argv[2]) as tf:
    for mem in tf.getmembers():
        if mem.name.endswith('formal.jsonl') and 'identity' not in mem.name:
            for line in tf.extractfile(mem).read().decode().splitlines():
                r = json.loads(line)
                pid = r['point_id']
                if pid.startswith('op.fp8_linear/') and '-m1-' not in pid:
                    c = r['timings']['device-cycles-serial-grid']['median']
                    d = r['demand']
                    rates.append((pid, d['macs_fp8'] / c))
for pid, rate in sorted(rates):
    print(f'board {pid:48s} {rate:6.2f} MAC/cycle on 3 cores = {rate / 3:5.2f} per core; {rate / 3 / (BLOCK_MACS / cand):5.2f} of the zero-latency single-core rate')
