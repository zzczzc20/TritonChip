# R42 clk2: clock-pipelining fixes for the matrix engine, vector FPU, transfer engine, TMU and mesh (worker `clk2`, branch `R42-clk2`, union `R42-union`)

Domains used in every number: **sim** = iverilog on GB10 (`make core-run2`, ArchBench on the single-core RTL profile `core-r42-clk2c`, tiny tier, 27 points), **OOC** = Vivado 2023.2 out-of-context synthesis, place and route on the x86 host (xcu280; the tile screens pin one `tnca_tile` to SLR0 with no shell, no other tile, no SLR crossing and **no constraint on the tile's ports**), **TLM** = the SystemC model (tiny27 point list), **image census** = the area worker's routed run-3 image endpoint list (10 ns), **derived** = arithmetic on recorded figures. No link, no card, no board number anywhere in this file; the link clock is an input (`TNCA_KERNEL_MHZ`, 125 for 8.0 ns).

## 0. Results in six lines

1. **Tile at 5.6 ns (OOC, routed): the union arm A (R42-clk `CLKFIX` 383 + `CLKFIX2` 255) closes: WNS +0.001 ns, 0 of 207,513 endpoints failing** (baseline tile s3: -1.392 ns, 31,203 failing; clk's bits alone c383: -0.894 ns, 10,970; clk2's bits alone T1 = `CLKFIX2` 127: -1.312 ns, 17,940). At 5.0 ns A misses by 0.698 ns (7,503 failing), i.e. it is good to about 5.7 ns.
2. **Arm Z (same, but no FP-latency bits: `CLKFIX2` 967 = bits 0, 1, 2, 6, 7, 8, 9): WNS -0.405 ns at 5.6 ns (4,257 failing), 0 endpoints with a path above 6.2 ns**: the zero-cycle set closes 6.2 ns and misses 5.6 ns by 0.4 ns, in the FMA multiplier stage and the converters of the vector FPU (1,309 of the 4,257).
3. **Cycle price (sim, 27 tiny ArchBench points, geomean): A +7.6 %, Z +1.1 %** (FP-latency bits alone `CLKFIX2` 56: +7.1 %; bits 0-6: +7.3 %). TLM prices the same FP bits at +2.8 % (+0.28 % for the matrix bits): TLM underestimates the FP latency by about 2.5x, the RTL figure is the one to use.
4. **The "mesh router cone" of the image census is not the router.** Of the 2,583 non-reset image endpoints that end in `u_mesh` (slack < 2.0 ns at 10 ns), 1,648 start in the transfer engine (`t_unit_reg` 1,445, `t_ps_reg` 203; 14-19 levels), 839 in the HBM outlet adapters (clk's), and 96 in the router's own FIFO read pointer (slack >= +1.75 ns: none fails at 8.5 ns). The same cone is visible in the A checkpoint once the tile ports are timed: `u_txf/t_unit_reg` -> tile port `l_in_flit` arrives at **10.2 ns, 17 levels** (the tile screen never times it).
5. **New bits: 10 (TMU input registers), 11 (`tnca_router_fast`, zero cycles), 12 (transfer engine request register, +1 cycle of request latency).** Bit 12 is the fix for item 4, and the port-delay screen shows it: with 2.5 ns on every tile port the arm-A tile plus bit 12 has **no failing `u_txf` -> `l_in_flit` / `l_in_valid` endpoint** (they were 10.2 ns arrivals); it fails 9,048 endpoints elsewhere (WNS -1.455 ns, mostly clk's home pipe / LSU / TMU-ready cones and the core's `w_sdata` fan-out; section 4). 
7. **Decision of the lead: the first image is built on Z** (zero FP latency): the candidate arm `cand_Z` = `CLKFIX` 16383 (R42-clk bits 0-13) / `CLKFIX2` 8135 is being screened with the same port delays at 5.6 ns and, if that does not close, at 6.2 ns (synthesis, 5.6 ns screen and conditional 6.2 ns screen running on the x86 host: `~/r42_union_out/cz2_syn`, `tscr_cz2_p56`, `tscr_cz2_p62`).
6. Gates (sim): default-off identity 88/88 programs cycle-identical to the base; every program passes with bit 12 (88/88, +3.0 % cycles geomean on the tiny directed programs); NoC benches: router miter 1.07 M transfers equal, mesh trace hashes identical at `LINK_STAGES` 0/1/2 (top benches above).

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

sim, GB10, iverilog, FMA_IMPL 465 (`evidence/r42/clk2/gates/summary.txt` has every count and comparison):

- **Default-off identity:** `core-run2` of this tree at `CLKFIX2` 0 against the base: 88 / 88 runs PASS, 88 / 88 identical cycle counts (gB12 vs gF); union (R42-union at the time, CLKFIX/CLKFIX2 default): `core-run2` 88 and `core-r42` 136 runs identical; `core-g2c4` 86, `core-mmadp` 5, `unit` 11, `matrix-ovl` 12 PASS.
- **Masks:** `CLKFIX2` 7, 56, 127, 4096: 88 / 88 PASS each; union `CLKFIX` 383 with `CLKFIX2` 255 (A) and 967 (Z): 88 / 88 PASS each; `CLKFIX` 511 with `CLKFIX2` 127: 88 (`core-run2`) and 136 (`core-r42`) PASS.
- **Bit 12 against the control:** 88 / 88 PASS; 34 programs slower, geomean +3.04 % (the transfer programs, `t33`/`t34` +1.6..4.3 %, `t12_tensor` +4.0 %; the faulting-descriptor programs +32 cycles of 115-159).
- **Candidate gates on the union head** (`tools/r42/clk2/gates_cand.sh`, first bit-12 version, union with R42-clk 8566ff6e): default-off identity 88 / 88 (`core-run2`) and 136 / 136 (`core-r42`) programs cycle-identical to the base; `cand_Z` (`CLKFIX` 16383, `CLKFIX2` 8135, FMA_IMPL 465): 88 / 88 and 136 / 136 PASS, +3.2 % cycles geomean on the directed programs; `cand_A` (16383 / 7423): 88 / 88 and 136 / 136 PASS, +3.8 %. The gates of bit 12 v2 (shift behind the stage) and the identity of v1 against v2 (`identity_b12_v1_v2.txt`) are the head's final gate: pending (running on GB10, results in `evidence/r42/clk2/gates/`)
- **NoC (tools/r42/clk2/gates_noc.sh):** `tb_router_miter` PASS (1,072,760 transfers, 30,000 cycles, 18 router pairs: 3x3 node positions x NV 1/2); `tb_tmu_inreg` PASS (REGISTER_WRITES 0 and 1); `tb_mesh` PASS for `LINK_STAGES` 0, 1, 2 with `ROUTER_FAST` 0 and 1, three seeds each (trace hashes of the two routers equal in the runs compared: seeds 1 and 2 at `LINK_STAGES` 0 and 2).
- **2x2 system top (tools/r42/clk2/gates_top.sh, DCO_REGISTER_WRITES 1, DCO_TLW_PIPE_STAGES 2):** `t10_mesh` 18,591 cycles and `t24_amo_mesh` 1,488 cycles PASS at `CLKFIX2` 0, 1024, 2048 and 3072: identical cycle counts (these programs do not write the TMU through the slices, so bit 10 is exercised by `tb_tmu_inreg` and by the DCO bench below).
- **DCO bench (real TMU writes, bits 10 + 11): pending** (tools/r42/clk2/dco_bits.sh, GB10).

## 6. Failures and negative results kept

- **Memory incidents on the x86 host (shared with R42-clk, one 31 GB machine).** Own processes killed, each logged with its pid and reason in `~/r42_clk2_out/killed_own_pids.txt` (x86) and `evidence/r42/clk2/killed_own_pids_gb10.txt` (GB10): tile synthesis / screens and unit jobs several times when MemAvailable fell under 2 GB (the last two: `u_rtmu_base_p56`, `u_mesh_rf2_p56`, both unit screens, at 3.3 GB available with three foreign jobs running). The TMU unit screens (`u_rtmu_*`) were therefore not completed; a unit screen with registered ports does not model the SLR crossing that bit 10 is about, so it would not have shown the effect.
- **Wrong first reading of the mesh cone.** The first plan was a router restructure (bit 11) for the census's 2,581 "mesh router" endpoints. The census start points (above) show 1,648 are the transfer engine, 839 the outlet adapters and 96 the router; the router unit screen already closes 5.6 ns with 9 levels. Bit 11 is built, equal in cycles and useful as margin (9 -> 4 logic levels), but it is not what the 2,581 need. The tile screen's blind spot (unconstrained ports) hid the actual cone for the whole of this task; `tile_ports.tcl` is the correction.
- **`tnca_router_fast` first version deadlocked the 2x2 mesh bench** (`tb_mesh`, ROUTER_FAST=1, sent=17 received=1) while the isolated miter passed: the occupancy counter was updated with arithmetic on `in_valid && in_ready`, and the mesh left the east and north edge inputs undriven (Z), so one unknown poisoned every counter. Fixed by the same `case ({push, pop})` structure as `tnca_fifo` and by tying the edge inputs off in `tnca_mesh`; the miter now also drives unknown flits on invalid inputs. `tb_mesh` trace hashes are identical to the original router at `LINK_STAGES` 0, 1 and 2 (3 seeds).
- **First version of the full 2x2 top gate timed out in every row, including the default.** The hex files were not built (`make BUILD=... t10_mesh.hex` is not a target; it is `$(BUILD)/t10_mesh.hex`); a missing program shows as "all_idle never asserted". Fixed in `gates_top.sh`; the row at default is 18,591 cycles (t10_mesh), 1,488 (t24_amo_mesh).
- **t39_freeze_drop +16 % at `CLKFIX2` 127** (and +10.7 % with out-of-order memory): the program is eight chains of dependent `vf.mul` (190 dependent operations), each costs +3 cycles at FP latency 5; t39_isolate is -3 % from shifted stalls. The TLM key "all nine families +1 cycle each = -1.9 %" does not describe the vector FPU at latency 5: the price of the FP-latency bits on tiny kernels is +7.1 % (sim), +2.8 % (TLM).
- **Bit 12 costs +32 cycles on a word-path TensorMap load** (unaligned descriptor: 32 serial word requests, each one cycle later), visible in the faulting-descriptor programs (t17_descfault, t35_tdesc_*, t32_xpose_badsize: 115 -> 147 cycles). A line-aligned descriptor (four lines in flight) pays +2..3. Not changed: the word path is the rare one, but it is the reason bit 12 is a priced bit and not a free one.
- **Z did not close 5.6 ns** (-0.405 ns, 4,257 failing): the FP-latency bits are what closes the vector FPU there; see section 2.
- **Earlier incidents** (queue wrapper pid killed instead of the queue child, stale output directories making a queue skip synthesis, a stand-in arm launched on a stale tree and relaunched) are in the transcript logs; none changed a reported number.

## 7. Candidate image parameter set, staged tree, link recipe (nothing linked)

Nothing in this file was linked, loaded or requested from a card; the link clock is an input, not a number in the RTL: `TNCA_KERNEL_MHZ` in the environment of `flow/fpga/link.sh` (`--kernel_frequency`, `EXPECT_MHZ`) and `AP_CLK_HZ` in `flow/fpga/package_xo.tcl`; 8.0 ns = 125, 8.5 ns = 118 (8.475 ns) or 117.

**The first image is built on `cand_Z` (lead's decision: at derate 1.4-1.5 A and Z give the same wall time, Z costs +1.1 % cycles against +7.6 % and 11k fewer FF); `cand_A` is the fallback.** **Parameter sets** (the run-3 image `evidence/r41/hbm_bw/g4/run2/image.tcl` plus `FMA_IMPL 465`, `SHRINK 42` and the bit fields; image files `evidence/r42/clk2/images/clk2_<arm>.tcl`, simulator-side copies `tools/r42/clk2/images/clk2_<arm>_sim.tcl`, generated by `tools/r42/clk2_images.py`):

| arm | `CLKFIX` | `CLKFIX2` | tile at 5.6 ns (OOC) | sim cycles (tiny27 geomean) | note |
|---|--:|--:|---|---|---|
| `cand_A` | 16383 | 7423 | A (383 / 255) closes (+0.001 ns); A12 screen port-delay screen A12p: 9,048 failing (-1.455 ns), no transfer-engine port failure | A +7.6 % (+ bit 12 pending) | the 5.6 ns set; needs every other class of the image census (reset tree, adapter enables, dispatch counters, device control, home links) for an 8.0 ns link |
| `cand_Z` | 16383 | 8135 | Z (383 / 967) -0.405 ns, 0 paths above 6.2 ns | Z +1.1 % (+ bit 12 pending) | the zero-FP-latency set; about 6.0 ns tile, same ns-equivalent wall as A within the derate band |
| `union_A`, `union_Z` | 383 | 255 / 967 | the screened tiles | as above | R42-clk's `staging_union.txt` names (`clk_union_A_lf.tcl` ...) |

`CLKFIX` 16383 = bits 0-13 of R42-clk: 383 (bits 0-6, 8) + 128 (bit 7, MMIO all_idle register) + 512 (bit 9, AMO_PIPE) + 1024 (bit 10, RQ_BYPASS) + 2048 (bit 11, RSTTREE) + 4096 (bit 12, AXI_REQREG) + 8192 (bit 13, IDLE_SRC); all in the union head (R42-clk 8566ff6e merged). CLKFIX2 7423 = 255 + 1024 (bit 10, TMU) + 2048 (bit 11, router) + 4096 (bit 12, transfer request); 8135 = 967 + 7168.

**Staged tree.** `R42-union` head (this file's commit) = origin/R42 + R42-clk 8466ce13 + R42-clk2: stage it with the recipe of `evidence/r42/clk/staging_union.txt` (git archive without evidence/, doc/, tutorial/, examples/, deliverables/, plus the arm's image file; FRESH_BUILD_ROOT must not exist; `source ~/x86_link_env.sh; export XILINX_HLS=$HOME/Xilinx/Vitis_HLS/2023.2`; `TNCA_KERNEL_MHZ=125 setsid nohup nice -n 5 bash flow/fpga/run_r40_attempt01.sh $FRESH_BUILD_ROOT <tree>/evidence/r42/clk2/images/clk2_cand_A.tcl` with `LINK_EXTRA='--vivado.prop run.impl_1.STEPS.PLACE_DESIGN.ARGS.DIRECTIVE=SSI_SpreadSLLs'`). Software side: the profile `core-r42-clk2c` (control) / `core-r42-clk2` (255) or clk's `core-r42-img-lf`; CLKFIX and CLKFIX2 are hardware parameters with unchanged architectural results (`TNCA_RTL_PARAMS=CLKFIX2=<n>` selects them in the simulator).
**What else the census says must change before an 8.0 ns link** (not mine, listed so the set is not read as sufficient): the reset tree (21,160 endpoints), the HBM outlet adapter enables (5,748), the dispatch/status counters (1,284), device control (1,470), home links (1,520, R42-clk bit 9), `launch_valid` fan-out into the core (the port-side screen above), `g_home_pipe` -> `mem_req_addr`.

## 8. Remaining

- Union gates at the candidate masks (`CLKFIX` 2047 with `CLKFIX2` 7423 / 8135, FMA_IMPL 465) and the port-constrained A12 screen (queued on the x86 host behind the A12 port analysis) are the two open checks; results go into `evidence/r42/clk2/` as they land.
- Bit 12 prices on ArchBench beyond the tiny tier (small tier on the single-core stand-in, three-core stand-in with the `b10` / `b1011` / `cand_*` image arms for bit 10 and the TMU registration writes of the DCO flow).
- Zero-cycle alternative to bit 12 (running address registers for the load/store/transposed walks plus registered next-unit in-bounds flags, 6 update sites in `S_TMUL` / `S_TRUN` / `S_SRUN` / `S_XWRITE`): designed, not built; worth doing only if the ArchBench price of bit 12 turns out above about 0.3 %.
- A zero-cycle cut of the vector FPU multiplier stage (unpack before the operand register) would bring Z towards 5.6 ns without the +7 % cycles of the FP-latency bits; it touches the VRF forwarding path (R42-clk's unit) and is not started.
- TMU unit screen (`u_rtmu_*`) and the final-RTL router unit screen (`u_mesh_rf2_p56`) were stopped under x86 memory pressure; queue files `tools/r42/clk2/queue_noc.txt`, `queue_noc2.txt`.
- **Jobs still running when this text was written (results land in files, nothing else to start):** x86: `chain_u12.sh` (arm A12 = `CLKFIX` 383 / `CLKFIX2` 4351: synthesis `~/r42_union_out/u12_syn`, 5.6 ns screen `tscr_u12_p56`, port timing `tports_u12_p56`) then `chain_u12p.sh` (the same synthesis screened with 2.5 ns delays on every tile port, `tscr_u12p_p56`, `tools/r42/clk2/tile_screen_ports.tcl`); read with `tools/r42/clk2/arm_table.py` / `tile_report.py` / `ports_summary.py` as for A and Z. GB10: ArchBench tiny arms `clk2_m4096_tiny`, `clk2_m7_tiny` (`~/r42/out/*.jsonl`, compare with `~/r42/r42_cmp.py clk2_ctrl_tiny.jsonl <arm>.jsonl`) and `dco_bits.sh` (`~/r42/out/dco.log`).
