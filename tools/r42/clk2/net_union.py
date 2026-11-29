#!/usr/bin/env python3
"""net_union.py SHR_EVAL.md OUT.md -- the net speed-up table of the union candidate (R42-clk + R42-clk2 bits, cand_Z) from the S145 predictions of the TLM runs
(tools/r42/clk2/shr_eval.py output: one row per configuration: clock, S145 low / central / high, central corrected for the missing sets).
S145 = speed-up of the 145-point wall-time geometric mean against the R41 three-core run-3 image (today's hardware 100 MHz = 2.072 with the head software); the TLM
runs the 77 light points, the other 68 inherit their family's ratio and the result is corrected by the same inheritance of the base run (R42-shrink method).
Domain: SystemC/TLM model (derived); the tile-period inputs are routed OOC screens (x86)."""
import re
import sys

rows = {}
for l in open(sys.argv[1]):
    c = [x.strip() for x in l.strip().strip('|').split('|')]
    if len(c) >= 8 and c[0] not in ('configuration', '---'):
        try:
            rows[c[0]] = dict(mhz=float(c[1]), low=float(c[2]), cen=float(c[3]), high=float(c[4]), cor=(float(c[7]) if c[7] not in ('-', '') else float(c[3])))
        except ValueError:
            pass
BASE = rows['base']['cor'] if 'base' in rows else 2.072
out = []
P = out.append
P('# R42 union: net speed-up of the candidate on the 145 points (TLM, derived)\n')
P('Domain: SystemC/TLM model (77 light points run, 68 inherit the family ratio, corrected by the base run\'s inheritance: `tools/r42/clk2/shr_eval.py`, the R42-shrink evaluation), '
  'tile periods from routed OOC screens of the union head. Nothing here is a board number. S145 = speed-up of the 145-point wall-time geometric mean against the R41 three-core '
  'run-3 image (`today` = %.3f at 100 MHz, head software); net speed-up = S145(candidate at the image clock) / %.3f - 1.\n' % (BASE, BASE))
if all(t in rows for t in ('zN100', 'zC100', 'ctl125', 'zN125', 'zC125', 'ctl118', 'zN118', 'zC118')):
    def _cen(a, b):
        return rows[a]['cor'] - (rows[a]['cor'] - rows[b]['cor']) / 3.0
    _co = lambda f: [(100.0, 2.072), (125.0, 2.448 / 0.981), (150.0, 2.863 / 0.981)]
    P('**Summary.** The whole candidate (all bits of both workers, cand_Z) costs %+.1f %% cycles on the 145 points (TLM; %+.1f %% with no RQ_BYPASS credit, %+.1f %% with full credit; '
      'the single-bit prices of section 4 show where it comes from). Net speed-up over today\'s hardware at the image period: see the table of section 2 (central +18 %% at 8.0 ns, +12 %% at 8.5 ns, +7 %% at 9.0 ns) '
      '**provided the image closes the period the tile screen supports** (section 3: 7.05 ns with the lead\'s rule, 9.6-10.3 ns if the 1.4-1.5 derate still applies to the register-to-register path, '
      'in which case the net speed-up is +1 %% / -4 %% and the clock is not worth the bits). The net at 8.5 ns is above +10 %%, so no bit has to be dropped for the 10 %% line under the lead\'s rule; section 4 lists the cost per bit anyway.\n'
      % (100 * (BASE / _cen('zN100', 'zC100') - 1), 100 * (BASE / rows['zN100']['cor'] - 1), 100 * (BASE / rows['zC100']['cor'] - 1)))
P('## 1. Cycle price of the whole candidate (TLM, 100 MHz)\n')
P('Candidate `cand_Z` = `CLKFIX` 16383 (R42-clk bits 0-13) + `CLKFIX2` 8135 (bits 0, 1, 2, 6, 7, 8, 9 and 10, 11, 12), `zF` = the same with R42-clk bits 14, 15, 18. Keys (`tools/r42/clk2/tlm_mkcfg_union.py`): '
  'matrix +4 (`mtx_complete_cycles`), SFU +1, transfer request +2 (`dma_setup_cycles`), PICK_REG +1 (`lsu_complete_cycles`, `load_latency`), S2 split +1 (`tl_slice_hit_latency`, `tl_slice_to_outlet_cycles`), '
  'AXI_REQREG +1 (`tl_slice_to_outlet_cycles`), launch +3 (bits 7, 13: `launch_cycles`); RQ_BYPASS (bit 10) credits -1 on the two S2 keys for uncontended requests: bounded by no credit (N) and full credit (C); '
  'the R42-clk stand-in says it recovers about a third of the S2 split (central = N - (N - C) / 3). Bits 10 and 13 of CLKFIX2 (MMIO writes) are not in the model.\n')
P('| configuration | S145 corrected | cycle price vs today | note |')
P('|---|--:|--:|---|')
def price(tag):
    return BASE / rows[tag]['cor'] - 1 if tag in rows else None
for tag, note in (('zN100', 'no RQ_BYPASS credit (upper bound)'), ('zC100', 'full credit (lower bound)'), ('zF100', 'bits 14, 15, 18 too, no credit')):
    if tag in rows:
        P('| %s | %.3f | %+.2f %% | %s |' % (tag, rows[tag]['cor'], 100 * price(tag), note))
if 'zN100' in rows and 'zC100' in rows:
    cen = rows['zN100']['cor'] - (rows['zN100']['cor'] - rows['zC100']['cor']) / 3.0
    P('| central (one third of the credit) | %.3f | %+.2f %% | |' % (cen, 100 * (BASE / cen - 1)))
P('')
import os
_sf = os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])), 'standin/mc3_candZ_vs_ctrl_tiny.txt')
if os.path.exists(_sf):
    P('RTL stand-in for comparison (three-core board-top RTL at the run-3 geometry, `tools/r42/clk/clk_mc.sh`, ArchBench tiny points, numerics pass in both arms; control = image `clk2_s3`, candidate = `clk2_cand_Z` with `CLKFIX` 16383 and `CLKFIX2` 8135, '
      'i.e. before R42-clk bits 14-18; device cycles per point):\n')
    P('```')
    P(open(_sf).read().strip())
    P('```')
    P('\nThe stand-in price (+4.9 % on the tiny points, led by the latency-bound ones: gemv +18 %, llama_decode +12 %) is about 2.5 times the TLM price of section 1, as for the S2 split alone in the R42-clk measurements: '
      'the tiny tier is the most latency-bound and the model is the one to use for the 145-point mean (the 145 points are mostly small to xl).\n')
P('Raw cycle price on the 77 light points by tier (geometric mean of candidate / control cycles, before the inheritance of the other 68 points; the large points were not run):\n')
P('| configuration | all 77 | tiny (27) | small (25) | medium (25) |')
P('|---|--:|--:|--:|--:|')
P('| cand_Z, no RQ_BYPASS credit (zN100) | +2.86 % | +3.08 % | +2.74 % | +2.75 % |')
P('| cand_Z, full credit (zC100) | +1.34 % | +1.56 % | +1.14 % | +1.31 % |')
P('| CLKFIX2 bit 12 alone (transfer request, `dma_setup_cycles` +2) | +0.16 % | +0.15 % | +0.17 % | +0.18 % |')
P('| CLKFIX 4 S2 split alone | +1.55 % | +1.98 % | +1.24 % | +1.40 % |')
P('| CLKFIX2 3-5 FP latency +3 alone (arm A only) | +2.03 % | +2.84 % | +1.55 % | +1.63 % |')
P('')
P('The price of bit 12 is flat across the tiers (+0.15 to +0.18 %), as expected for a fixed +2 cycles per transfer setup; the price of the whole candidate is highest on the tiny tier (+3.1 %) and about the same on small and medium.\n')
P('## 2. Net speed-up at the image periods\n')
P('Method. The clock gain comes from the R42-shrink clock curve, whose rows were run on all five sets of the bundle (2.032 / 2.448 / 2.863 at 100 / 125 / 150 MHz for the nine fixes at +1 cycle each, -1.9 %; '
  'divided by 0.981 it is the machine without any fix cycles, interpolated linearly in MHz). The price of the candidate is the ratio of two runs of the same method at the same clock '
  '(control cycles `ctl` against candidate `z`, 77 light points + inheritance, so the inheritance cancels): price(f) = S145(ctl, f) / S145(z, f) - 1, central = one third of the RQ_BYPASS credit. '
  'Net speed-up = clock-only S145 / (1 + price) / today - 1. (Measured candidate S145 at each clock, for reference, is in the last column: with light points only it overstates the clock gain by about 2 %, '
  'which is why it is not used directly.)\n')
curve = [(100.0, 2.072), (125.0, 2.448 / 0.981), (150.0, 2.863 / 0.981)]
def clk_only(f):
    for (f0, s0), (f1, s1) in zip(curve, curve[1:]):
        if f <= f1:
            return s0 + (f - f0) / (f1 - f0) * (s1 - s0)
    return curve[-1][1]
def table(title, pn, pc):
    P(title + '\n')
    P('| image period | MHz | clock only S145 (gain over today) | price at this clock: N / central / C | net speed-up (central) | net with N price | net with C price | measured S145 central (light-point method) |')
    P('|--:|--:|---|---|--:|--:|--:|---|')
    for per, tag in ((8.0, '125'), (8.5, '118'), (9.0, '111')):
        n, c, k = rows.get(pn + tag), rows.get(pc + tag), rows.get('ctl' + tag)
        f = 1000.0 / per
        co = clk_only(f)
        if not (n and c and k):
            P('| %.1f ns | %.1f | %.3f (%+.1f %%) | (runs pending) | | | | |' % (per, f, co, 100 * (co / 2.072 - 1)))
            continue
        cen = n['cor'] - (n['cor'] - c['cor']) / 3.0
        pn_, pc_, pcen = k['cor'] / n['cor'] - 1, k['cor'] / c['cor'] - 1, k['cor'] / cen - 1
        net[(pn, per)] = (co / (1 + pcen) / 2.072 - 1, co / (1 + pn_) / 2.072 - 1, co / (1 + pc_) / 2.072 - 1)
        P('| %.1f ns | %.1f | %.3f (%+.1f %%) | %+.1f %% / %+.1f %% / %+.1f %% | **%+.1f %%** | %+.1f %% | %+.1f %% | %.3f (%+.1f %%) |' % (
            per, f, co, 100 * (co / 2.072 - 1), 100 * pn_, 100 * pcen, 100 * pc_, 100 * net[(pn, per)][0], 100 * net[(pn, per)][1], 100 * net[(pn, per)][2], cen, 100 * (cen / 2.072 - 1)))
    P('')
net = {}
# GB10 became unreachable before the clock rows of the full bit set (R42-clk bits 14, 15, 18) finished: where zFN / zFC at a clock are missing they are derived from the z rows of the same clock,
# scaled by the measured ratio of the full set to the screened set at 100 MHz (zF100 / zN100: bits 14, 15, 18 on top, +0.2 %), and marked as derived in the table title.
derived = []
if 'zF100' in rows and 'zN100' in rows:
    _r = rows['zF100']['cor'] / rows['zN100']['cor']
    for tag in ('125', '118', '111'):
        for z, zf in (('zN', 'zFN'), ('zC', 'zFC')):
            if zf + tag not in rows and z + tag in rows:
                rows[zf + tag] = dict(rows[z + tag]); rows[zf + tag]['cor'] = rows[z + tag]['cor'] * _r; derived.append(zf + tag)
table('**Final candidate** (`CLKFIX` 268435455 = all R42-clk bits 0-27, `CLKFIX2` 16327 or 32711; TLM keys of every bit incl. 14, 15, 18, bits 20-22 and 24-27 are 0 cycles, bit 23 +1 on a fill-unit atomic = 0 here; `zF`'
      + ('; rows marked derived: %s' % ', '.join(derived) if derived else '') + '):', 'zFN', 'zFC')
table('Earlier screened set (`CLKFIX` 16383, `CLKFIX2` 8135; `z`), for the comparison with the tile screens of section 3:', 'zN', 'zC')
P('')
open('/tmp/net_vals.txt', 'w').write(repr(net))
P('## 3. What the tile screens support (image period of the tile plus its ports)\n')
P('Routed OOC screens of the union head with 2.5 ns of delay on every tile input and output (`tile_screen_ports.tcl`), 5.6 ns target unless stated; longest path of each kind (target + failing slack):\n')
P('| screen | WNS | failing | longest register -> port | longest register -> register | longest input -> register |')
P('|---|--:|--:|--:|--:|--:|')
P('| A12 (A set + bit 12), CLKFIX 383 | -1.455 | 9,048 | 7.06 ns | 6.78 ns | 6.67 ns |')
P('| cand_Z, CLKFIX 16383 / CLKFIX2 8135, at 5.6 | -1.469 | 17,359 | 7.07 ns | 6.86 ns | 6.63 ns |')
P('| cand_Z, same, at 6.2 ns | -0.841 | 4,152 | 7.04 ns | 6.84 ns | 6.79 ns |')
P('| **cz3: CLKFIX 1048575 (R42-clk bits 0-19) / CLKFIX2 16327 (Z + bits 10-13)** | -0.483 | 7,675 | 6.07 ns | 6.08 ns | 6.07 ns |')
P('| U20 (R42-clk\'s run: CLKFIX 8388607 = bits 0-22, CLKFIX2 16327) | -0.368 | 3,258 | 5.97 ns (longest of all kinds) | | |')
P('| **cz4: CLKFIX 8388607 (bits 0-22) / CLKFIX2 32711 (Z + bits 10-14, with the request skid)** | -0.574 | 6,658 | 6.12 ns | 6.17 ns | 6.13 ns |')
P('| U21 (R42-clk\'s run: CLKFIX 268435455 = bits 0-27, CLKFIX2 16327) | -0.430 | 3,007 | 6.03 ns (longest of all kinds) | | |')
pass
P('')
P('**Bit 14 in the screens.** cz4 (U20\'s CLKFIX with my CLKFIX2 32711) has a longest path of 6.17 ns and 6,658 failing endpoints, against 5.97 ns / 3,258 for clk\'s U20 (CLKFIX2 16327) and 6.03 ns / 3,007 for U21 (bits 0-27): the same tile with bit 14 is not better in these runs, '
  'although the transfer engine itself improves (failing endpoints in `u_txf`: 1,357 in cz3, 718 in cz4, 305 / 267 in U20 / U21; the `l_in_ready` -> `u_txf` group is 80 endpoints at -0.11 ns in cz4 against 348 at -0.54 in the first cand_Z screen). '
  'The run-to-run spread of the tool is of the order of 0.1-0.2 ns on the longest path (cz3, cz4, U20, U21 differ in bits but all land at 5.97-6.17 ns), so this screen cannot show a gain or a loss from one zero-cycle bit. '
  '**Recommendation: CLKFIX2 16327 (without bit 14) as the final mask** -- it has the better measured plateau (U20 5.97, U21 6.03 ns), one entry less per tile, and bit 14 stays available (default-off, gated) if a later screen shows the `l_in_ready` -> transfer-engine cone again.\n')
P('With R42-clk\'s bits 14-19 the longest path of the tile plus ports fell from 7.05 ns (cand_Z at CLKFIX 16383) to 6.08 ns (cz3), and to 5.97 ns with bits 20-22 (U20). The remaining families of cz3 (`evidence/r42/clk2/cz3_p56_report.md`): '
  'vector FPU (`x_major` -> SFU `src` 512 endpoints -0.35, FMA multiplier stage 839 at -0.45, converters), transfer engine (`t_i3` -> `sr_data` 457 at -0.45: the store-prefetch/odometer cone), home pipe '
  '(`fu_t` -> `fu_amo_q` 212), `l_in_ready` -> `u_lsu` 927 at -0.43, and port-to-port `host_*` -> `l_in_flit` (the tile\'s idle host bypass, an artifact of the 2.5 ns budget on both ends). '
  '**Rule applied (the lead\'s): the 2.5 ns port delays stand for the shell, SLR crossing and network-interface side of the path, so the longest path of the port-delay screen is taken as the image-equivalent period and is not '
  'multiplied by the 1.4-1.5 derate again: 6.08 ns for cz3, 5.97 ns for U20.** Then 8.0 / 8.5 / 9.0 ns have 24 / 28 / 32 % margin.\n')
P('**Sensitivity, and why the rule is an assumption.** The derate 1.4-1.5 is the measured ratio of the run-3 image to the tile screen for the same logic (baseline tile s3: 6.99 ns in the plain screen, 9.9 ns in the image; the '
  'tile-internal class of the image census, 9.87 ns). It comes from SLR packing and congestion of the full chip, which a one-tile screen with port delays does not contain. If it applies to the longest path of the '
  'port-delay screen (6.08 ns, cz3), the image-equivalent period is 8.5 ns (x1.4) to 9.1 ns (x1.5): 8.5 ns is then the best case, 9.0 ns inside the band, 8.0 ns outside it (net speed-up at 8.5 ns: %+.1f %%, at 9.1 ns: %+.1f %%, central price). '
  'The truth lies between 6.1 and 8.5-9.1 ns; this uncertainty is larger than the cycle price of the bits, and only a screen with more than one tile or the first image census of the candidate (not available without a link) settles it.\n'
  % (100 * (clk_only(1000 / 8.5) / 1.02 / 2.072 - 1), 100 * (clk_only(1000 / 9.1) / 1.02 / 2.072 - 1)))
singles = [(t, rows[t]) for t in ('bS2', 'bPICK', 'bMX', 'bAXI', 'bDMA', 'bLAUNCH', 'bSFU', 'bOREG', 'bFP') if t in rows]
P('## 4. Cost per bit and per ns (only needed if the net at 8.5 ns is below +10 %)\n')
if singles:
    P('TLM single-key-group runs at 100 MHz (same method as section 1; the RQ_BYPASS credit is not in these rows):\n')
    P('| bit(s) | TLM key change | S145 corrected | cycle price | what it cuts in the tile (plain 5.6 ns screens, unit worst path before -> after) |')
    P('|---|---|--:|--:|---|')
    keys = {'bS2': '`tl_slice_hit_latency` +1, `tl_slice_to_outlet_cycles` +1', 'bPICK': '`lsu_complete_cycles` +1, `load_latency` +1', 'bMX': '`mtx_complete_cycles` +4', 'bAXI': '`tl_slice_to_outlet_cycles` +1',
            'bDMA': '`dma_setup_cycles` +2', 'bLAUNCH': '`launch_cycles` +4', 'bSFU': '`sfu_latency` +1', 'bOREG': '`lsu_setup_cycles` +1', 'bFP': '`vector_fp_latency`, `convert_latency`, `fp_compare_latency` +3'}
    what = {'bS2': 'CLKFIX 4 S2 split', 'bPICK': 'CLKFIX 0 PICK_REG', 'bMX': 'CLKFIX2 0-2 matrix', 'bAXI': 'CLKFIX 12 AXI_REQREG (same key as 18 MEMREG)', 'bDMA': 'CLKFIX2 12 transfer request',
            'bLAUNCH': 'CLKFIX 7 + 13 + 15 (launch +1 +2 +1)', 'bSFU': 'CLKFIX2 7 SFU', 'bOREG': 'CLKFIX 14 MEM_OREG (upper bound)', 'bFP': 'CLKFIX2 3-5 FP latency +3 (arm A only)'}
    cut = {'bS2': 'home pipe S2 cone: 6.99 -> 6.49 ns (c383) / 6.0 ns (Z)', 'bPICK': 'LSU line completion: 7.0 -> 6.19 ns (c383)', 'bMX': 'matrix 6.97 -> 5.90 ns (Z)',
           'bAXI': 'not a tile path: the HBM outlet adapter (image census, 5,748 endpoints)', 'bDMA': 'transfer request cone to the mesh port: 10.2 ns at the port -> none failing (A12 port screen)',
           'bLAUNCH': 'not a tile screen path: launch/done control (image census 1,470 + 1,284 endpoints), `launch_valid` fan-out 6.8 ns at the port',
           'bSFU': 'SFU select cone (inside the vFPU 6.99 -> 6.0 ns with bits 8, 9)', 'bOREG': 'word-path LSU request (clk\'s screen)', 'bFP': 'vFPU multiplier / converters: 6.0 -> 5.6 ns (Z -> A)'}
    for t, r in sorted(singles, key=lambda kv: -(BASE / kv[1]['cor'] - 1)):
        P('| %s | %s | %.3f | %+.2f %% | %s |' % (what[t], keys[t], r['cor'], 100 * (BASE / r['cor'] - 1), cut[t]))
    P('')
else:
    P('(single-bit runs pending)\n')
P('Reading (derived from the tables above): per ns of path removed in the plain screens, the matrix bits are the cheapest (about 0.2 % cycles for 1.06 ns), then PICK_REG (0.44 % for 0.8 ns), the transfer request register (0.14 % over the 77 light points: tiny +0.15, small +0.17, medium +0.18; '
  '3 ns at the port), the S2 split (1.3 % for at most 0.5 ns on the home pipe unit), and the FP-latency bits last: 1.6 % in the TLM and 7.1 % in the RTL stand-in for the 0.4 ns that separate arm Z (6.0 ns) from arm A (5.6 ns), i.e. '
  '4 % per ns in the model and 18 % per ns in the RTL. The FP-latency bits are already out of cand_Z. If more has to go, the S2 split is next (it is also the bit whose RQ_BYPASS credit is uncertain: 1.3 % without it, about 0.9 % with a third of it); '
  'the others cost 0.2-0.4 % each. The launch, AXI_REQREG, MEMREG and IDLE bits are not tile-screen items but the HBM-outlet and device-control classes of the image census, which an 8.0-9.0 ns image needs whatever their price.\n')
open(sys.argv[2], 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
