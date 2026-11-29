#!/usr/bin/env python3
"""tlm_mkcfg_union.py BASE.cfg OUTDIR -- TLM configurations of the union candidate (R42-clk bits + R42-clk2 bits) in the model's keys. Domain: SystemC/TLM model.

Cycle keys (base values in dse_base.cfg; the mapping is the one agreed with the R42-clk worker, see evidence/r42/clk2/net_union.md):
  CLKFIX2 bits 0-2 matrix                     mtx_complete_cycles +4
  CLKFIX2 bit 7  SFU operand select           sfu_latency +1
  CLKFIX2 bit 12 transfer request register    dma_setup_cycles +2
  CLKFIX2 bits 10, 13 (MMIO writes)           0 (not in the model)
  CLKFIX  bit 0  PICK_REG                     lsu_complete_cycles +1, load_latency +1 (lever lsu1)
  CLKFIX  bit 4  S2SPLIT                      tl_slice_hit_latency +1, tl_slice_to_outlet_cycles +1
  CLKFIX  bit 10 RQ_BYPASS (credit)           the same two keys -1 on uncontended requests: "N" = no credit, "C" = full credit
  CLKFIX  bit 12 AXI_REQREG                   tl_slice_to_outlet_cycles +1
  CLKFIX  bit 7  IDLE_REG                     launch_cycles +1
  CLKFIX  bit 13 IDLE_SRC                     launch_cycles +2
  full set (bits 14, 15, 18 on top):          lsu_setup_cycles +1 (bit 14, word-path upper bound), launch_cycles +1 (bit 15), tl_slice_to_outlet_cycles +1 (bit 18)
Clock rows (as tools/r42/shrink/tlm/mkcfg.py): HBM round trip and the fitted outlet-return cycles fixed in ns, everything else in cycles.
Writes OUTDIR/dse_<tag>.cfg and OUTDIR/levers_union.json (tag -> keys, cores, description)."""
import json
import sys
from pathlib import Path

base = dict(l.split('=', 1) for l in Path(sys.argv[1]).read_text().split())
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
I = lambda k: int(base[k])


def cand(credit, full):
    kv = dict(mtx_complete_cycles=I('mtx_complete_cycles') + 4, sfu_latency=I('sfu_latency') + 1, dma_setup_cycles=I('dma_setup_cycles') + 2,
              lsu_complete_cycles=I('lsu_complete_cycles') + 1, load_latency=I('load_latency') + 1)
    hit = 1 - (1 if credit else 0)
    to_out = 1 + 1 - (1 if credit else 0)
    launch = 1 + 2
    if full:
        kv['lsu_setup_cycles'] = I('lsu_setup_cycles') + 1
        launch += 1
        to_out += 1
    kv['tl_slice_hit_latency'] = I('tl_slice_hit_latency') + hit
    kv['tl_slice_to_outlet_cycles'] = I('tl_slice_to_outlet_cycles') + to_out
    kv['launch_cycles'] = I('launch_cycles') + launch
    return kv


def clock(mhz):
    r = mhz / 100.0
    return dict(clock_hz=int(mhz * 1e6), hbm_latency_cycles=max(1, round(23 * r)), tl_hbm_write_latency_cycles=max(1, round(23 * r)),
                tl_outlet_to_slice_cycles=5 + round(8 * r))


specs = {}
for tag, credit, full in (('zN', False, False), ('zC', True, False), ('zF', False, True)):
    specs[f'{tag}100'] = (cand(credit, full), 100.0, f'cand_Z at 100 MHz, RQ_BYPASS credit {"full" if credit else "none"}{", bits 14/15/18 too" if full else ""}')
for mhz, name in ((125, '125'), (117.65, '118'), (111.11, '111')):
    for tag, credit in (('zN', False), ('zC', True)):
        kv = cand(credit, False); kv.update(clock(mhz))
        specs[f'{tag}{name}'] = (kv, mhz, f'cand_Z at {mhz} MHz (period {1000 / mhz:.2f} ns), RQ_BYPASS credit {"full" if credit else "none"}')
# the final candidate (CLKFIX 1048575: all R42-clk bits 0-19, CLKFIX2 16327): the "full set" of cand() at the three clocks, with and without the RQ_BYPASS credit
for mhz, name in ((125, '125'), (117.65, '118'), (111.11, '111')):
    for tag, credit in (('zFN', False), ('zFC', True)):
        kv = cand(credit, True); kv.update(clock(mhz))
        specs[f'{tag}{name}'] = (kv, mhz, f'final candidate (all bits) at {mhz} MHz (period {1000 / mhz:.2f} ns), RQ_BYPASS credit {"full" if credit else "none"}')
specs['zFC100'] = (cand(True, True), 100.0, 'final candidate (all bits) at 100 MHz, full RQ_BYPASS credit')
for mhz, name in ((125, '125'), (117.65, '118'), (111.11, '111')):
    kv = clock(mhz)
    specs[f'ctl{name}'] = (kv, mhz, f'control cycles at {mhz} MHz (hypothetical: no fixes)')
# single-bit (or single-key-group) costs at 100 MHz, for the cost-per-ns ranking
singles = {
    'bPICK': (dict(lsu_complete_cycles=I('lsu_complete_cycles') + 1, load_latency=I('load_latency') + 1), 'CLKFIX 0 PICK_REG'),
    'bS2': (dict(tl_slice_hit_latency=I('tl_slice_hit_latency') + 1, tl_slice_to_outlet_cycles=I('tl_slice_to_outlet_cycles') + 1), 'CLKFIX 4 S2SPLIT (no RQ_BYPASS credit)'),
    'bMX': (dict(mtx_complete_cycles=I('mtx_complete_cycles') + 4), 'CLKFIX2 0-2 matrix'),
    'bSFU': (dict(sfu_latency=I('sfu_latency') + 1), 'CLKFIX2 7 SFU'),
    'bDMA': (dict(dma_setup_cycles=I('dma_setup_cycles') + 2), 'CLKFIX2 12 transfer request register'),
    'bAXI': (dict(tl_slice_to_outlet_cycles=I('tl_slice_to_outlet_cycles') + 1), 'CLKFIX 12 AXI_REQREG (and, as the same key, 18 MEMREG)'),
    'bLAUNCH': (dict(launch_cycles=I('launch_cycles') + 4), 'CLKFIX 7 + 13 + 15 (launch +1, +2, +1)'),
    'bOREG': (dict(lsu_setup_cycles=I('lsu_setup_cycles') + 1), 'CLKFIX 14 MEM_OREG (upper bound)'),
    'bFP': (dict(vector_fp_latency=I('vector_fp_latency') + 3, convert_latency=I('convert_latency') + 3, fp_compare_latency=I('fp_compare_latency') + 3), 'CLKFIX2 3-5 FP latency +3 (arm A only)'),
}
for tag, (kv, desc) in singles.items():
    specs[tag] = (kv, 100.0, desc)
summ = {}
for tag, (kv, mhz, desc) in specs.items():
    cfg = dict(base); cfg.update({k: str(v) for k, v in kv.items()})
    (out / f'dse_{tag}.cfg').write_text(''.join(f'{k}={v}\n' for k, v in cfg.items()))
    summ[tag] = dict(keys={k: str(v) for k, v in kv.items()}, cores=3, desc=desc)
    print(tag, {k: v for k, v in kv.items() if k not in ('clock_hz',)})
(out / 'levers_union.json').write_text(json.dumps(summ, indent=1))
