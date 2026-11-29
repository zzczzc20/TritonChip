# R42 clk2: clock-pipelining fixes for the matrix engine, vector FPU, transfer engine, TMU and mesh (worker `clk2`, branch `R42-clk2`, union `R42-union`)

Domains used in every number: **sim** = iverilog on GB10 (`make core-run2`, ArchBench on the single-core RTL profile `core-r42-clk2c`, tiny tier, 27 points), **OOC** = Vivado 2023.2 out-of-context synthesis, place and route on the x86 host (xcu280; the tile screens pin one `tnca_tile` to SLR0 with no shell, no other tile, no SLR crossing and **no constraint on the tile's ports**), **TLM** = the SystemC model (tiny27 point list), **image census** = the area worker's routed run-3 image endpoint list (10 ns), **derived** = arithmetic on recorded figures. No link, no card, no board number anywhere in this file; the link clock is an input (`TNCA_KERNEL_MHZ`, 125 for 8.0 ns).

## 0. Results

1. **Final candidate and recommendation.** `CLKFIX` 268435455 (all R42-clk bits 0-27) with **`CLKFIX2` 16327** = bits 0, 1, 2, 6, 7, 8, 9 (the zero-FP-latency set Z, which the lead chose for the first image) plus the image-level bits 10, 11, 12, 13. Bit 14 (request skid, 32711) is built and gated but not recommended (section 2). The FP-latency bits 3-5 (arm A) are out: +7.6 % cycles in the RTL stand-in for 0.4 ns.
2. **Tile at 5.6 ns, OOC routed, plain screen:** arm A (`CLKFIX` 383 + `CLKFIX2` 255) closes (WNS +0.001, 0 of 207,513 failing); arm Z (383 + 967) misses by 0.405 ns (4,257 failing) with every path under 6.2 ns; baseline -1.392 ns / 31,203 failing.
3. **Tile at 5.6 ns with 2.5 ns delay on every port** (the screen that also times the paths past the tile boundary): longest path 7.07 ns (cand_Z, CLKFIX 16383) -> **6.08 ns** (cz3, R42-clk bits 0-19) -> 5.97 ns (R42-clk's U20, bits 0-22) -> **6.03 ns (U21 = the final mask, bits 0-27)**. With the lead's rule (this path as the image-equivalent period, no further derate) 8.0 / 8.5 / 9.0 ns have 24 / 28 / 32 % margin; if the 1.4-1.5 derate still applies it is 8.5-9.1 ns.
4. **Cycle price of the whole candidate (TLM, 145 points = 77 run + 68 inherited):** +2.0 % central (+2.4 % without the RQ_BYPASS credit, +1.1 % with all of it); three-core RTL stand-in, 12 tiny points: +4.9 %. **Net speed-up over today's hardware: +17.8 % at 8.0 ns, +12.0 % at 8.5 ns, +6.7 % at 9.0 ns** (`net_union.md`; the clock rows of the full bit set are derived from the screened set after GB10 became unreachable).
5. **The "mesh router cone" of the image census was the transfer engine:** of the 2,583 non-reset image endpoints ending in `u_mesh`, 1,648 start in `u_txf` (`t_unit`, `t_ps`), 839 in the HBM outlet adapters, 96 in the router. Fixed by bit 12 (request register stage, +1 cycle of request latency: +0.14 % TLM, flat over the tiers); the router restructure (bit 11, zero cycles) and the TMU input registers (bit 10) are built and gated but were not what the 2,583 needed.
6. **Gates (sim):** default-off identity of the union head against the base: 88 / 88 (`core-run2`) and 136 / 136 (`core-r42`) programs cycle-identical; the candidates pass every program (`CLKFIX2` 32711: 88 + 136, 16327: 88, A set: 88); 2x2 top programs identical at every top-level bit; router miter 1.07 M transfers equal; TMU bench with a late-ready driver (bit 13) passes and fails without its guard (`evidence/r42/clk2/gates/`). DCO bench (real TMU writes): see section 5
7. **What is still open:** the derate (section 3 of `net_union.md`: 6.0 ns at the tile is 6.0-9.1 ns at the image depending on a rule nobody can measure without a link), the vector FPU multiplier stage (about 1,200 endpoints at -0.45 ns in the tile plateau, the Z residual), the transfer engine's store-prefetch / odometer cone (designed, not built), and everything outside the tile that the image census lists (reset tree, outlet adapters, device control: R42-clk).

## 1. What exists (all behind `CLKFIX2`, default 0 = the shipped RTL cycle for cycle)

`CLKFIX2` is threaded through shell, axi, fpga, hbm_xo, top, tile and core (and the benches, Make variable `R42_CLKFIX2`, python `TNCA_RTL_PARAMS=CLKFIX2=<n>`, profile entries `core-r42-clk2c` (control, FMA_IMPL 465) and `core-r42-clk2` (255), image arms `tools/r42/clk2_images.py`).

| bit | unit | change | cycles (sim unless noted) |
|---|---|---|---|
| 0 | matrix | MAC operands registered once more before the lane (`tnca_matrix` OPREG); the command payload registers copy their inputs while the engine is idle (CAPFREE) | +1 per command |
| 1 | matrix | MAC lane cuts inside S1 (S1A / S1B, new XLS stage functions) and after S2 (`MAC_CUTS` bits 6 and 1) | +2 per command (TLM: +1.4 % for the S2 split on tiny) |
| 2 | matrix | lane results registered before the accumulator file's write port (WREG), valid-bit enables decoded a cycle early (`tnca_acc_rf` WPRE) | +1 per command |
| 3 | vector FPU | FMA cut behind the multiplier (`tnca_fmax_fma` CUTS) | +1 FP latency |
| 4 | vector FPU | FMA cut behind the adders | +1 FP latency |
| 5 | vector FPU | register behind the FMA result (FOREG); with 3 and 4 also the pipelined float-to-float converter and the two-stage int<->binary32 converter (CVTP); FP latency 2 -> 5 | +1 FP latency |
| 6 | transfer engine | whole-box-in-tensor test registered, last-unit flags registered, store-prefetch request no longer behind the odometer (`TCHK_REG`) | 0 (+1 on a faulting transfer) |
| 7 | vector FPU | SFU operand select registered (`tnca_sfu` XREG) | +1 per SFU pass |
| 8 | vector FPU | multiplier takes the operand registers as they are; add/sub/reduction products from `tnca_fmax_unitp` (UNITP) | 0 (verified identical on core-run2) |
| 9 | vector FPU | converters in two stages straight from the instruction's operands (CVT2, FP latency 2 only) | 0 (verified identical) |
| 10 | TMU (`tnca_top`) | per-slice input registers in front of the write arbiter (`tnca_tmu` IN_REG): the slice-to-capture-register path loses its LUT levels and the enable fan-in | +0.5 cycle per MMIO register write (tb_tmu_inreg: 300 writes per slice 1331 -> 1485 cycles, REGISTER_WRITES 1: 1885 -> 1983) |
| 11 | mesh (`tnca_top`) | `tnca_router_fast`: route stored with the flit on the link ports, one-hot round-robin arbiter, AND-OR output mux, registered occupancy flags | 0 (router miter, mesh trace hashes, 2x2 top benches identical) |
| 12 | transfer engine | register stage at the memory request port (`tnca_tensor` TREQ_REG): valid, address, enables, data, tag; accepts when empty or leaving; the word lane shift (512 lanes by address bits [5:3]) sits behind the stage (v2) | +1 cycle of request latency per request chain; +32 on a word-path TensorMap load (unaligned descriptor), +2..3 on a line-aligned one |

| 13 | TMU (`tnca_tmu`, `tnca_tile`) | `RDY_LATE`: the home slice sees the TMU's write ready through one register inside the tile, so its stall/enable fan-out starts from a flop; the TMU ignores a slice's valid in the cycle after its ready | +0.8 cycle per MMIO register write (bench); `tb_tmu_inreg` LATE=1 passes, fails without the guard (stat_reg 109 against 75) |
| 14 | transfer engine | `TREQ2`: the request stage has a skid entry, so the walk's ready is a register and the port's ready no longer reaches its enables (needs bit 12) | 0 over bit 12 (`core-run2` 88/88, two out-of-order runs -7 / +27 cycles); not recommended, section 2 |

`tnca_mesh` also carries `RST_LOC` (R42-clk's per-router reset copy; same interface as its RSTTREE hunk, taken from clk's specification) and explicit tie-offs of the two unused edge inputs (they were undriven; an X-pessimistic FIFO poisoned the whole mesh in simulation).

Not built, with the evidence why: **barrier** (the unit screen alone is WNS +1.88 ns; the tile's 1,469 failing barrier endpoints all start at `u_srf/valid_reg` through the token compare in core control: clk's bit 8); **generic reset-tree replication** (clk's RSTTREE).

## 2. Tile screens at 5.6 ns (OOC, routed): failing endpoints per unit / with a path above 6.2 ns / above 6.67 ns

| unit | s3 | T1_127 | c383 | A_255 | Z_967 |
|---|--:|--:|--:|--:|--:|
| g_home_pipe.u_home_pipe | 7190 / 3715 / 572 (WNS -1.387) | 7480 / 3708 / 473 (WNS -1.300) | 1291 / 282 / 0 (WNS -0.893) | 0 / 0 / 0 (WNS +0.001) | 852 / 0 / 0 (WNS -0.404) |
| u_core/u_mtx | 4342 / 1476 / 326 (WNS -1.367) | 738 / 44 / 0 (WNS -0.880) | 2586 / 599 / 0 (WNS -0.889) | 0 / 0 / 0 (WNS +0.063) | 14 / 0 / 0 (WNS -0.303) |
| u_core/(core own) | 4311 / 1279 / 201 (WNS -1.389) | 2453 / 687 / 32 (WNS -1.226) | 1313 / 75 / 0 (WNS -0.883) | 0 / 0 / 0 (WNS +0.016) | 579 / 0 / 0 (WNS -0.395) |
| u_core/u_txf | 3318 / 731 / 119 (WNS -1.353) | 4155 / 531 / 2 (WNS -1.095) | 3335 / 107 / 0 (WNS -0.861) | 0 / 0 / 0 (WNS +0.015) | 993 / 0 / 0 (WNS -0.393) |
| u_core/g_vrf_banked.u_vrf | 4060 / 1105 / 83 (WNS -1.329) | 344 / 96 / 0 (WNS -1.015) | 330 / 84 / 0 (WNS -0.890) | 0 / 0 / 0 (WNS +0.075) | 248 / 0 / 0 (WNS -0.385) |
| u_core/g_lsu_hybrid.u_lsu | 3305 / 843 / 469 (WNS -1.392) | 710 / 566 / 432 (WNS -1.312) | 137 / 0 / 0 (WNS -0.588) | 0 / 0 / 0 (WNS +0.050) | 171 / 0 / 0 (WNS -0.392) |
| u_core/u_vfpu | 1976 / 1505 / 551 (WNS -1.390) | 963 / 122 / 0 (WNS -0.880) | 1671 / 606 / 0 (WNS -0.894) | 0 / 0 / 0 (WNS +0.021) | 1309 / 0 / 0 (WNS -0.405) |
| u_core/u_bar | 1469 / 688 / 65 (WNS -1.333) | 895 / 101 / 0 (WNS -0.914) | 193 / 0 / 0 (WNS -0.375) | 0 / 0 / 0 (WNS +0.295) | 50 / 0 / 0 (WNS -0.405) |
| u_core/u_valu | 573 / 307 / 103 (WNS -1.298) | 198 / 34 / 0 (WNS -1.013) | 110 / 0 / 0 (WNS -0.376) | 0 / 0 / 0 (WNS +0.066) | 41 / 0 / 0 (WNS -0.204) |
| u_core/u_mul | 479 / 0 / 0 (WNS -0.405) | 0 / 0 / 0 (WNS +0.300) | 0 / 0 / 0 (WNS +0.061) | 0 / 0 / 0 (WNS +0.660) | 0 / 0 / 0 (WNS +0.463) |
| u_core/u_srf | 176 / 80 / 8 (WNS -1.092) | 0 / 0 / 0 (WNS +0.594) | 0 / 0 / 0 (WNS +0.453) | 0 / 0 / 0 (WNS +0.379) | 0 / 0 / 0 (WNS +0.007) |
| g_host_mux.u_host | 4 / 4 / 0 (WNS -0.991) | 4 / 0 / 0 (WNS -0.401) | 4 / 3 / 0 (WNS -0.652) | 0 / 0 / 0 (WNS +0.684) | 0 / 0 / 0 (WNS +0.159) |
| u_core/u_prf | 0 / 0 / 0 (WNS +0.022) | 0 / 0 / 0 (WNS +0.178) | 0 / 0 / 0 (WNS +0.996) | 0 / 0 / 0 (WNS +1.498) | - |
| **tile** | 31203 / 11733 / 2497 (WNS -1.392) | 17940 / 5889 / 939 (WNS -1.312) | 10970 / 1756 / 0 (WNS -0.894) | 0 / 0 / 0 (WNS +0.001) | 4257 / 0 / 0 (WNS -0.405) |

Cells: failing at 5.60 ns / path above 6.2 ns / path above 6.67 ns (worst slack).

Reading: clk's bits alone (c383) already bring the whole tile under 6.67 ns (0 endpoints above it; the c383 tile closes at about 6.5 ns), and they leave 1,756 endpoints above 6.2 ns, in the vector FPU 606, matrix 599, home pipe 282, transfer engine 107 (the ones clk2's bits fix). Z (zero-cycle clk2 bits) removes all of those: 0 above 6.2 ns, so **6.2 ns needs only zero-cycle bits 6, 8, 9 plus the matrix bits 0-2** (Z contains bit 7 too, +1 per SFU pass, and the matrix bits cost +1.1 % in total); **only 5.6 ns needs the FP-latency bits 3-5**: what Z still fails is `x_va_f/x_vb_f -> g_fx.u_fma_x/g_c1` (the multiplier stage, 916 endpoints, 17 levels, -0.405 ns) and `g_fcvt -> dly_v` (the converters, 23 levels, -0.40 ns), `evidence/r42/clk2/u2_report_p56.md`.

Per bit, what the tile screens show (before = baseline s3 / after = arm; unit failing at 5.6 / above 6.2 ns):

| bit(s) | unit | tile evidence | needed for 6.2 ns | needed for 5.6 ns |
|---|---|---|---|---|
| 0, 1, 2 | matrix | s3 4,342 / 1,476 -> T1 738 / 44, Z 14 / 0, A 0 / 0 | yes (c383 alone leaves 599 above 6.2) | yes |
| 6 | transfer engine | s3 3,318 / 731 -> c383 3,335 / 107 -> Z 993 / 0, A 0 / 0 | yes | yes |
| 8, 9 | vector FPU | in Z: multiplier operand mux and converters; T1 (no 8, 9) vFPU 963 / 122, Z 1,309 / 0 | yes | not alone (Z fails 5.6 in the same unit) |
| 3, 4, 5 | vector FPU | A (with, no 8/9) vFPU 0 / 0 at 5.6; Z (without) 1,309 failing at 5.6, 0 above 6.2 | no | yes (+7.1 % cycles) |
| 7 | vector FPU | SFU select cone gone in T1/A/Z | small | small (+1 cycle per SFU pass, about 0.1 %) |

(The arms combine bits, so the per-bit rows are attributions by unit and family from these arms, not single-bit screens.)

### Port-delay screens (`tile_screen_ports.tcl`: 2.5 ns on every tile input and output, 5.6 ns, routed)

The plain tile screen leaves the ports unconstrained, so a path that continues past the tile boundary is neither timed nor optimised (the transfer-engine cone arrived at a tile port at 10.2 ns in the arm-A checkpoint, `ports_u1/summary.md`). Longest path of each screen (target + failing slack; all kinds of path unless stated):

| screen | mask (`CLKFIX` / `CLKFIX2`) | WNS | failing | longest path |
|---|---|--:|--:|--:|
| A12 | 383 / 4351 (A + bit 12) | -1.455 | 9,048 | 7.06 ns (register -> port) |
| cand_Z at 5.6 / at 6.2 | 16383 / 8135 | -1.469 / -0.841 | 17,359 / 4,152 | 7.07 / 7.04 ns |
| cz3 | 1048575 / 16327 | -0.483 | 7,675 | 6.08 ns |
| U20 (R42-clk) | 8388607 / 16327 | -0.368 | 3,258 | 5.97 ns |
| cz4 | 8388607 / 32711 | -0.574 | 6,658 | 6.17 ns |
| U21 (R42-clk), **the final mask** | 268435455 / 16327 | -0.430 | 3,007 | 6.03 ns |

Reports: `u12p_report_p56.md`, `cz2_p56_report.md`, `cz2_p62_report.md`, `cz3_p56_report.md`, `cz4_p56_report.md`; the longest path fell from 7.07 to about 6.0 ns with R42-clk's bits 14-27 (their cones: the LSU request port, the launch fan-out, the home pipe's memory request, the reset tree). **Bit 14** (cz4): the transfer engine's failing endpoints halve against cz3 (1,357 -> 718) and its `l_in_ready` group shrinks to 80 endpoints at -0.11 ns, but the longest path of the tile (6.17 ns) is not better than U20 / U21 (5.97 / 6.03 ns, bit 14 not in them); the spread of the tool is 0.1-0.2 ns, so the screen shows neither gain nor loss. **CLKFIX2 16327 is recommended** (measured plateau, one entry less per tile); bit 14 stays available. What is left at the plateau and is mine: the vector FPU multiplier stage (`x_vb_f` / `x_va_f` -> `g_c1.q`, about 750-1,200 endpoints at -0.45 ns, the Z residual), the converters, the transfer engine's `t_unit` -> `vw_data` / `t_mp` -> DSP (about 270-300 endpoints), and `t_i3` -> `sr_data`, the store-prefetch cone.

## 3. Cycle price against the TLM key, and what the clock buys

sim, single-core RTL profile, 27 tiny ArchBench points, geomean ratio of device cycles (candidate / control):

| arm (`TNCA_RTL_PARAMS=CLKFIX2=<n>`, control = 0) | bits | cycles cand/ctrl, geomean (sum ratio) | slower than 2 % | TLM tiny27 (cand/base) |
|---|---|---|--:|---|
| 56 | 3, 4, 5 (FP latency 2 -> 5, with CVTP) | 1.071 (1.049) | 17 / 27 | `c2fp` +2.8 % |
| 127 | 0-6 | 1.073 (1.055) | 17 / 27 | `c2` +3.2 %; matrix bits `c2mx` +0.28 % |
| 255 = arm A | 0-7 | 1.076 (1.057) | 17 / 27 | |
| 967 = arm Z | 0, 1, 2, 6, 7, 8, 9 | 1.011 (1.016) | 4 / 27 | |
| 4096 | 12 | pending | | `t4` (transfer setup +2): +0.15 % (+0.26 %) |
| 7 | 0, 1, 2 | pending (stand-in arm running) | | |
| `NOC_LINK_STAGES` 3 (fallback, not used) | | not run on RTL | | `n4` (mesh hop +1): **+3.6 % (+4.3 %)**; `n2` (-1): -3.6 % geomean (-4.2 % sum): one link stage less is worth more than any bit here in the model, but halves the elastic buffering and the SLR-crossing slack |

(ratios in the first three data rows are 1/ (control / candidate) of `r42_cmp.py` S_geo 0.9337, 0.9316, 0.9290, 0.9894 and sum-ratio 0.9529, 0.9482, 0.9466, 0.9846; per-point lists in `evidence/r42/clk2/standin/`.) The softmax, mlp, argmax, layernorm and silu points are the slow ones in arm A (+16-29 %, SFU passes behind FP latency 5); in arm Z the largest are mlp +8.5 %, silu +4.3 %, gpt2_block +4.0 %. Control = the same RTL at `CLKFIX2` 0; the TLM key of the lead ("+1 cycle for each of the nine families = -1.9 %") describes zero-latency-like cuts, not FP latency 5.

Derived wall-time (image period = tile period x 1.4-1.5, the area worker's derate; the run-3 image is 10 ns): A: 5.6 x 1.45 = 8.1 ns x 1.076 cycles = 8.7 ns-equivalent (-13 %); Z: about 6.0 ns tile (WNS -0.405) x 1.45 = 8.7 ns x 1.011 = 8.8 ns-equivalent (-12 %). The two are equal within the derate band: **the FP-latency bits buy the clock (5.6 vs 6.0 ns) and take it back in cycles**; the zero-cycle set Z is the one that does not depend on the TLM-vs-RTL gap.

**Whole candidate, 145 points** (`net_union.md`): TLM, 77 light points run and 68 inherited by family, keys per bit as agreed with R42-clk (matrix +4, SFU +1, transfer setup +2, PICK_REG +1, S2 split +1 / +1 with RQ_BYPASS credits it back for uncontended requests, AXI_REQREG +1, launch +3 .. +4, MEM_OREG +1 upper bound; bits 16, 17, 19-22, 24-27 are 0, bit 23 only on an atomic): **+2.0 % central, +2.4 % without credit, +1.1 % with all of it, +2.6 % with the bits 14, 15, 18 of R42-clk added without credit**; by tier +3.1 / +2.7 / +2.8 % (tiny / small / medium); the price is the same at 111, 118 and 125 MHz. Per bit (single-key runs): FP latency +1.62 %, S2 split +1.32 %, PICK_REG +0.44 %, matrix +0.19 %, AXI_REQREG +0.19 %, transfer request +0.14 %, MEM_OREG +0.14 %, launch bits +0.10 %, SFU +0.10 %. Net speed-up (central): **+17.8 % at 8.0 ns, +12.0 % at 8.5 ns, +6.7 % at 9.0 ns**; at 8.5 ns it is above the +10 % line, so no bit has to go for it; ranked by cost per ns, the FP-latency bits (already out) are far the most expensive, the S2 split is next. Three-core RTL stand-in (12 tiny points, CLKFIX 16383 / CLKFIX2 8135, before R42-clk bits 14+): +4.9 %.

## 4. Image-level items (census of the run-3 image, 10 ns; what is mine)

The lead's list had two items for me from the image-level census (`evidence/r42/clk/IMAGE_CENSUS.md`, 8.0 ns = slack < 2.0 ns in the 10 ns run-3 image): the TMU's non-reset cone (192-260 endpoints) and the mesh router cone (2,581 non-reset endpoints, 16 levels). Re-reading the area worker's endpoint list (`~/r42_area_out/dcp_run3/endpoints.csv`, every endpoint with slack < 2.0 ns, reset starts excluded) gives the start points:

| group (end in `u_mesh`) | endpoints | start | levels | avg path (logic / net) | worst slack | whose |
|---|--:|---|--:|--:|--:|---|
| 1 | 1,445 | `g_tile[].u_core/u_txf/t_unit_reg` | 14-19 | 8.0 ns (1.56 / 6.44) | +0.71 | **mine** (transfer engine request) |
| 2 | 203 | `u_txf/t_ps_reg` | 14-19 | 8.1 ns (1.44 / 6.64) | +1.14 | **mine** |
| 3 | 839 | `g_outlet[].adapter/active_reg` | 8 | 8.4 ns (0.84 / 7.52) | +0.71 | clk (adapter / dispatch cone) |
| 4 | 96 | router input FIFO `rptr_reg` | 5 | 7.8 ns (0.76 / 7.03) | +1.75 | router (bit 11) |

All the 16-19 level endpoints end at the write enable or write data of the router's local-port input FIFO (`u_r/g_port[0]/u_in/mem_reg`). The router itself is group 4: 96 endpoints, none fails at 8.5 ns.

**Transfer engine request cone.** The tile screen leaves the tile ports unconstrained, so the path from `t_unit_reg` to the tile's mesh output was cut and never optimised. `tile_ports.tcl` (`evidence/r42/clk2/ports_u1/summary.md`) times it on the arm-A checkpoint with output delay 0: **`u_txf/t_unit_reg` -> `l_in_flit` arrives at 10.20 ns, 17 levels (718 bits), `u_txf` -> `l_in_valid` 4.92 ns**. The path: `t_unit` -> `w0 = 8*t_unit - r_m` and the in-bounds compares (7 CARRY8) -> `ld_nlo` / `ld_nhi` -> `mem_req_valid` (4 LUT levels, 3.99 ns) -> the core memory mux gating all 1,244 flit bits with that valid (5.9 ns of net) -> host mux -> flit. Run-3 reached these at 9.3 ns in the 10 ns image; an 8.0 ns image cannot. **Bit 12 (`TREQ_REG`)** registers the request at the transfer engine's port (valid, address, enables, data, tag; accepts when empty or when its content leaves, so throughput is unchanged): the path ends at that register inside the tile, like every other tile-internal path, and the mux/NI/mesh tail starts from a flop. **Port-delay screen of the A tile plus bit 12 (A12p, `tile_screen_ports.tcl`, 2.5 ns on every input and output, 5.6 ns; `evidence/r42/clk2/u12p_report_p56.md`):** 9,048 of 256,243 endpoints fail (WNS -1.455 ns): 7,090 register-to-register (-1.18), 1,244 input-to-register, 649 register-to-output, 65 input-to-output. **No `u_txf` -> `l_in_flit` / `l_in_valid` endpoint fails**; what remains at the ports belongs to other units: `tmu_wr_ready` -> `g_home_pipe` 767 (-0.78), `u_lsu` -> `l_in_flit` 510 (-1.07), `l_in_ready` -> `u_txf` 158 (-0.28, mine), `launch_valid` -> matrix / transfer engine 128 / 96, `g_home_pipe` -> `mem_req_addr` 29 (-1.455; CLKFIX 383 has no bit 9), `rst_n` -> `u_lsu` 66. The bit's own stage inputs were a failing family (`t_unit` -> the 512-lane data shifter -> `rq_d`: 315 endpoints, -0.49 ns), which is why v2 puts the shift behind the register. The register families that fail are mostly not clk2's: `u_core/w_sdata` -> `u_bar/done_epoch` 579 (-0.93), `fu_t_reg_rep` -> `dbyp_line` 200, `rq_v` -> `read_tag` 192 (home pipe). Price: +1 cycle of request latency per transfer chain (sim: +3.0 % geomean on the directed tiny programs, which are transfer-dominated; TLM proxy `dma_setup_cycles` +2: +0.15 % geomean; ArchBench stand-in: pending). 

**Other port-side items in the A checkpoint (not mine, for clk and the lead):** `g_home_pipe` -> `mem_req_addr` 7.10 ns (29 bits, 17 levels; the home slice's memory request select: R42-clk bit 9 closes it in its unit screen, CLKFIX 383 does not contain bit 9), `g_home_pipe` -> `mem_req_tag` 4.93 ns, `u_lsu` -> `l_in_flit` 5.21 ns (2 bits); inputs: `launch_valid` -> core own / matrix / transfer engine 6.81 / 6.74 / 5.16 ns (3,171 + 2,704 + 3,253 endpoints: one shell register fanning out into every unit's enables), `l_in_ready` -> transfer engine 4.40 ns, `tmu_wr_ready` -> home pipe 4.03 ns (8,395 endpoints).

**TMU.** 192 endpoints, `s3_v_reg` (home slice) -> `mw_data_q_reg` (three replicas x 64 bits): 3 levels, 8.28 ns of which 7.81 ns net: the arbiter mux and the capture enable sit behind a cross-SLR wire. **Bit 10 (`IN_REG`)** copies each slice's write channel into a per-slice register first (data copied while the copy is empty, valid set from the slice's valid, cleared when ready is given to that slice, which is also the edge at which the slice drops valid): the cross-SLR path becomes register to register with no LUT in front of the data and one in front of the valid, and the arbiter works on local registers. Cost: one cycle on every register write (writes are MMIO / descriptor events: 0.5 cycle each on average in the back-to-back bench). Evidence (sim): `tb/clk2/tb_tmu_inreg.v`, three slices x 300 random writes with disjoint register sets, REGISTER_WRITES 0 and 1: every write acknowledged once, final POLICY/PARAMS/GEAR/TILE, tensor table and STAT_REG equal to IN_REG=0; the 2x2 top programs are cycle-identical (18,591 / 1,488 cycles) at bit 10 because they do not write the TMU through the slices. OOC: not screened (a wrapper with registered ports does not contain the SLR net; the unit job was stopped under memory pressure).

**Mesh router (bit 11).** `tnca_router_fast` = `tnca_router` with the same ports and cycles: route one-hot stored with the flit on the four link ports (not the local injection port, whose flit comes late from the tile), one-hot round-robin pointer and arbiter, AND-OR output mux, registered occupancy flags. Evidence (sim): `tb/clk2/tb_router_miter.v` drives both routers with the same random traffic (3x3 node positions, NV 1 and 2, random back-pressure, unknown flits on idle inputs): 1,072,760 transfers over 30,000 cycles, in_ready / out_valid / flit equal every cycle; `tb_mesh` (2x2, 3 seeds): trace hashes identical to the original router at `LINK_STAGES` 0, 1, 2. OOC unit screen (3x1 mesh, 724-bit flits, NV 2, `LINK_STAGES` 2, wrapper with registered ports, 5.6 ns, run-3 reproduction = the unmodified router in the same wrapper): unmodified: WNS +0.484 ns, max 9 logic levels, 9,094 endpoints under 2.0 ns slack, 22,851 LUT; fast (first version of the file): WNS +0.581 ns, max 4 levels, 3,944 under 2.0 ns, 23,063 LUT (+212, +0.9 %); both are limited by the link FIFO write-address net (0 levels, 4.9 ns). The router unit screen of the final file (local port computed after the FIFO) was stopped under memory pressure (see section 6). `NOC_LINK_STAGES` 3 (the fallback): TLM tiny27 +1 hop cycle: +3.6 % geomean (+4.3 % sum); it is not needed, group 4 above does not fail at 8.5 ns.

## 5. Gates (sim)

sim (GB10 until 02:25 UTC on 2026-11-29, then thor), iverilog, FMA_IMPL 465 for the candidates; counts and comparisons in `evidence/r42/clk2/gates/summary.txt` and `gates/thor_summary.txt`:

- **Default-off identity of the union head** (R42-union with R42-clk c4fdcc41 and clk2 bits 0-14; tree on thor): `core-run2` 88 / 88 programs and `core-r42` 136 / 136 PASS and cycle-identical to the base (origin/R42 merge-base 77b63da8, run on the same host); earlier heads on GB10: the same 88 / 136, plus `core-g2c4` 86, `core-mmadp` 5, `unit` 11, `matrix-ovl` 12.
- **Candidates** (`CLKFIX` 268435455): `CLKFIX2` 32711 (Z + bits 10-14): 88 / 88 `core-run2`, 136 / 136 `core-r42`; 16327 (the recommendation): 88 / 88; the A fallback 31999: 88 / 88; cycles against the FMA_IMPL 465 control: +3.23 % geomean on the directed programs (Z, with or without bit 14), +3.77 % (A).
- **Bit 12 v1 against v2** (the lane shift moved behind the stage): 88 / 88 cycle-identical. **Bit 14 against bit 12:** 88 / 88 PASS, geomean 1.0000 (two out-of-order runs -7, +27 cycles).
- **NoC / TMU:** `tb_router_miter` PASS (1,072,760 transfers, 18 router pairs); `tb_mesh` PASS at `LINK_STAGES` 0, 1, 2 with `ROUTER_FAST` 0 and 1, three seeds (trace hashes equal in the runs compared); `tb_tmu_inreg` PASS for `IN_REG` 0 / 1, `REGISTER_WRITES` 0 / 1, `RDY_LATE` 0 / 1, and with the guard removed it fails (stat_reg 109 against 75).
- **2x2 system top** (`gates_top.sh`, DCO_REGISTER_WRITES 1, DCO_TLW_PIPE_STAGES 2): `t10_mesh` 18,591 cycles and `t24_amo_mesh` 1,488 PASS and identical at every top-level `CLKFIX2` bit (1024, 2048, 3072, 8192, 15360) with `CLKFIX` 0; with `CLKFIX` 268435455 `t10_mesh` is 18,591 and `t24_amo_mesh` 1,489 (R42-clk's atomic bit, +1 cycle).
- **DCO bench** (`tools/r38/dco_bench.py`, real TMU registration writes, workload `xw`, policies rr and at): earlier GB10 run of bits 10 + 11: 132,988 -> 132,010 cycles (rr) and 133,028 -> 131,792 (at), -0.7 / -0.9 %, a timing shift of the registrations, not a price. (DCO bench on thor for the final head: pending)

## 6. Failures and negative results kept

- **Memory incidents on the x86 host (shared with R42-clk, one 31 GB machine).** Own processes killed, each logged with its pid and reason in `~/r42_clk2_out/killed_own_pids.txt` (x86) and `evidence/r42/clk2/killed_own_pids_gb10.txt` (GB10): tile synthesis / screens and unit jobs several times when MemAvailable fell under 2 GB (the last two: `u_rtmu_base_p56`, `u_mesh_rf2_p56`, both unit screens, at 3.3 GB available with three foreign jobs running). The TMU unit screens (`u_rtmu_*`) were therefore not completed; a unit screen with registered ports does not model the SLR crossing that bit 10 is about, so it would not have shown the effect.
- **Wrong first reading of the mesh cone.** The first plan was a router restructure (bit 11) for the census's 2,581 "mesh router" endpoints. The census start points (above) show 1,648 are the transfer engine, 839 the outlet adapters and 96 the router; the router unit screen already closes 5.6 ns with 9 levels. Bit 11 is built, equal in cycles and useful as margin (9 -> 4 logic levels), but it is not what the 2,581 need. The tile screen's blind spot (unconstrained ports) hid the actual cone for the whole of this task; `tile_ports.tcl` is the correction.
- **`tnca_router_fast` first version deadlocked the 2x2 mesh bench** (`tb_mesh`, ROUTER_FAST=1, sent=17 received=1) while the isolated miter passed: the occupancy counter was updated with arithmetic on `in_valid && in_ready`, and the mesh left the east and north edge inputs undriven (Z), so one unknown poisoned every counter. Fixed by the same `case ({push, pop})` structure as `tnca_fifo` and by tying the edge inputs off in `tnca_mesh`; the miter now also drives unknown flits on invalid inputs. `tb_mesh` trace hashes are identical to the original router at `LINK_STAGES` 0, 1 and 2 (3 seeds).
- **First version of the full 2x2 top gate timed out in every row, including the default.** The hex files were not built (`make BUILD=... t10_mesh.hex` is not a target; it is `$(BUILD)/t10_mesh.hex`); a missing program shows as "all_idle never asserted". Fixed in `gates_top.sh`; the row at default is 18,591 cycles (t10_mesh), 1,488 (t24_amo_mesh).
- **t39_freeze_drop +16 % at `CLKFIX2` 127** (and +10.7 % with out-of-order memory): the program is eight chains of dependent `vf.mul` (190 dependent operations), each costs +3 cycles at FP latency 5; t39_isolate is -3 % from shifted stalls. The TLM key "all nine families +1 cycle each = -1.9 %" does not describe the vector FPU at latency 5: the price of the FP-latency bits on tiny kernels is +7.1 % (sim), +2.8 % (TLM).
- **Bit 12 costs +32 cycles on a word-path TensorMap load** (unaligned descriptor: 32 serial word requests, each one cycle later), visible in the faulting-descriptor programs (t17_descfault, t35_tdesc_*, t32_xpose_badsize: 115 -> 147 cycles). A line-aligned descriptor (four lines in flight) pays +2..3. Not changed: the word path is the rare one, but it is the reason bit 12 is a priced bit and not a free one.
- **Z did not close 5.6 ns** (-0.405 ns, 4,257 failing): the FP-latency bits are what closes the vector FPU there; see section 2.
- **Earlier incidents** (queue wrapper pid killed instead of the queue child, stale output directories making a queue skip synthesis, a stand-in arm launched on a stale tree and relaunched) are in the transcript logs; none changed a reported number.
- **GB10 unreachable from about 02:25 UTC on 2026-11-29.** It took the gate chain of the union head and the TLM runs of the full bit set with it. The gates were redone on thor (base and union trees synced there, three processes, `gates_thor.sh`); the clock rows of the full bit set in `net_union.md` are derived from the screened set because the TLM binary is only on GB10 (marked as derived in the table).
- **Wrong-branch merge (reverted before any push).** Merging origin/R42-clk into the worktree while R42-clk2 was checked out put R42-clk's commits into R42-clk2; `git reset --hard` to my last commit undid it, nothing had been pushed. R42-clk2 contains only clk2's work.
- **Stale script in the second DCO attempt on thor.** The first DCO run on thor failed (`No module named tnca`: the script did not set PYTHONPATH), the second started with the clk2-branch copy of `dco_bits.sh`, which lacked the mask-list variable; both chains were stopped (own pids logged) and the third run uses the union's script.
- **cz4 (bit 14) is worse than U20 / U21 at tile level** (6.17 against 5.97 / 6.03 ns, 6,658 against 3,258 / 3,007 failing) although bit 14 is zero-cycle and halves the transfer engine's failing endpoints: tool spread, not a measurement of the bit; recorded as is, and the recommendation follows the better measured plateau.
- **The 1.4-1.5 derate is unresolved.** With the lead's rule the tile and ports support 8.0-9.0 ns with 24-32 % margin; with the derate on the register-to-register path the equivalent period is 8.5-9.1 ns. No screen of one tile can decide this.

## 7. Candidate image parameter set, staged tree, link recipe (nothing linked)

Nothing in this file was linked, loaded or requested from a card; the link clock is an input, not a number in the RTL: `TNCA_KERNEL_MHZ` in the environment of `flow/fpga/link.sh` (`--kernel_frequency`, `EXPECT_MHZ`) and `AP_CLK_HZ` in `flow/fpga/package_xo.tcl`; 8.0 ns = 125, 8.5 ns = 118 (8.475 ns) or 117.

**Final: `CLKFIX` 268435455 + `CLKFIX2` 16327 (image arm `cand_Z` of `tools/r42/clk2_images.py` is 268435455 / 32711 = with bit 14; set `CLKFIX2` to 16327 for the recommendation).** **The first image is built on `cand_Z` (lead's decision: at derate 1.4-1.5 A and Z give the same wall time, Z costs +1.1 % cycles against +7.6 % and 11k fewer FF); `cand_A` is the fallback.** **Parameter sets** (the run-3 image `evidence/r41/hbm_bw/g4/run2/image.tcl` plus `FMA_IMPL 465`, `SHRINK 42` and the bit fields; image files `evidence/r42/clk2/images/clk2_<arm>.tcl`, simulator-side copies `tools/r42/clk2/images/clk2_<arm>_sim.tcl`, generated by `tools/r42/clk2_images.py`):

| arm | `CLKFIX` | `CLKFIX2` | tile at 5.6 ns (OOC) | sim cycles (tiny27 geomean) | note |
|---|--:|--:|---|---|---|
| `cand_A` | 268435455 | 15615 | A fallback (FP latency, +7.6 % cycles in the stand-in); not screened with R42-clk's bits 14+ | A +7.6 % + bits 10-13 | fallback only |
| `cand_Z` | 268435455 | 16327 | U21 (R42-clk's screen of exactly this mask with the port-delay script): longest path 6.03 ns, WNS -0.430, 3,007 failing | TLM +2.0 % central, stand-in +4.9 % (12 tiny points, before R42-clk bits 14+) | **the first-image set** |
| `cand_Z14` | 268435455 | 32711 | cz4 (8388607 / 32711): 6.17 ns, WNS -0.574 | same + 0 | with the request skid; not recommended |
| `union_A`, `union_Z` | 383 | 255 / 967 | the screened tiles | as above | R42-clk's `staging_union.txt` names (`clk_union_A_lf.tcl` ...) |

`CLKFIX` 268435455 = bits 0-27 of R42-clk (16383 = bits 0-13; the later bits 14-27 are RSTTREE copies, registers and one-hot picks of R42-clk's round 2 and 3, all 0 cycles except 14 (+1 per word-path request), 15 (+1 per launch), 18 (+1 per memory request leaving the slice) and 23 (+1 on a fill-unit atomic)): 383 (bits 0-6, 8) + 128 (bit 7, MMIO all_idle register) + 512 (bit 9, AMO_PIPE) + 1024 (bit 10, RQ_BYPASS) + 2048 (bit 11, RSTTREE) + 4096 (bit 12, AXI_REQREG) + 8192 (bit 13, IDLE_SRC); all in the union head (R42-clk 8566ff6e merged). CLKFIX2 7423 = 255 + 1024 (bit 10, TMU) + 2048 (bit 11, router) + 4096 (bit 12, transfer request); 8135 = 967 + 7168.

**Staged tree.** `R42-union` head (this file's commit) = origin/R42 + R42-clk 8466ce13 + R42-clk2: stage it with the recipe of `evidence/r42/clk/staging_union.txt` (git archive without evidence/, doc/, tutorial/, examples/, deliverables/, plus the arm's image file; FRESH_BUILD_ROOT must not exist; `source ~/x86_link_env.sh; export XILINX_HLS=$HOME/Xilinx/Vitis_HLS/2023.2`; `TNCA_KERNEL_MHZ=125 setsid nohup nice -n 5 bash flow/fpga/run_r40_attempt01.sh $FRESH_BUILD_ROOT <tree>/evidence/r42/clk2/images/clk2_cand_A.tcl` with `LINK_EXTRA='--vivado.prop run.impl_1.STEPS.PLACE_DESIGN.ARGS.DIRECTIVE=SSI_SpreadSLLs'`). Software side: the profile `core-r42-clk2c` (control) / `core-r42-clk2` (255) or clk's `core-r42-img-lf`; CLKFIX and CLKFIX2 are hardware parameters with unchanged architectural results (`TNCA_RTL_PARAMS=CLKFIX2=<n>` selects them in the simulator).
**What else the census says must change before an 8.0 ns link** (not mine, listed so the set is not read as sufficient): the reset tree (21,160 endpoints), the HBM outlet adapter enables (5,748), the dispatch/status counters (1,284), device control (1,470), home links (1,520, R42-clk bit 9), `launch_valid` fan-out into the core (the port-side screen above), `g_home_pipe` -> `mem_req_addr`.

## 8. Remaining

- **Image-equivalent period.** One tile with port delays gives 6.03 ns for the final mask (U21); whether the image sees 6.0 ns or up to 9.1 ns is the derate question of `net_union.md` section 3. The first image census of the candidate (a link, not started here) answers it; until then the net speed-up of 8.5 ns (+12.0 %) holds only if the image closes within about 1.4x the tile's 6.0 ns.
- **Vector FPU multiplier stage** (the Z residual: `x_vb_f` / `x_va_f` -> `g_c1.q`, 750-1,200 endpoints at -0.45 ns in the plateau): either the FP-latency bits (+7.6 % cycles, arm A, rejected) or a zero-cycle cut that unpacks the operands before the operand register (touches the VRF forwarding path, R42-clk's unit); not started.
- **Transfer engine, remaining cones** (about 300 endpoints in U20 / U21): `t_unit` -> `vw_data` (the in-bounds zero fill into the window), `t_mp` -> multiplier DSP, `t_i3` -> `sr_data` (store prefetch behind the odometer). Designed, not built: registered odometer increment flags need a stall that also holds the request already fired in the same cycle (stale flags for one cycle after every row advance), and a two-stage word-store data select costs +1 cycle on word-path stores only.
- **TLM for the full bit set at the three clocks** was run only at 100 MHz (zF100, no credit) before GB10 became unreachable; the other rows of the final-candidate table are derived. `tools/r42/clk2/tlm_chain8.sh` runs them when GB10 is back. The 32 xl points were never run directly (their base results come from the dse worker's runs).
- **Bit 13 (RDY_LATE) and bit 10** cost +0.8 / +0.5 cycle per TMU register write in the bench; their cost on a kernel that registers many tensors is covered by the DCO bench only (section 5); no three-core stand-in arm with the TMU bits was run.
- **Unit screens** of the TMU and of the final router were stopped under x86 memory pressure (section 6); they would not contain the cross-SLR wire anyway.
