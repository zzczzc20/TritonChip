# R42 clk: path-family clock fixes (CLKFIX bits 0-27, final candidate staged), results of the clock-path pipeline work

Status: all of this is simulation, OOC or model; nothing here is a board number. Domains: sim = RTL simulation (iverilog, GB10), OOC = out-of-context Vivado on the x86 host, routed = after route_design, TLM = SystemC model, derived = arithmetic on recorded numbers.

## 1. What was built (all default-off; `CLKFIX` bit field, threaded shell/axi/fpga/hbm_xo/tile/core and benches; `R42_CLKFIX=<mask>` Make variable)

| bit | module | change | cycles at the bit |
|---|---|---|---|
| 0 | `tnca_lsu_line` (hybrid LSU line path) | `PICK_REG`: the rotating completion pick over the done slots is registered (skips the slot being completed, starts behind it); +1 cycle on every fast-path completion | +1 per fast completion |
| 1 | `tnca_home_pipe` | `FREE_WR`: the MSHR address array is written into the first free entry every cycle (enable = MSHR states only) instead of by the S2 allocation decision | 0 (cycle-exact, miter) |
| 2 | `tnca_core` + `tnca_vrf_banked` | `W_PHYS_IN`: the writeback's physical vector register (base + index) is registered with `w_*` (like `w_bank_q`) and the VRF write decode starts from it | 0 (core-run2 identical) |
| 3 | `tnca_core` | private copies of the writeback registers (select, context, index, data) for the scalar and the predicate register file write ports (`dont_touch`) | 0 (core-run2 identical) |
| 4 | `tnca_home_pipe` | `S2SPLIT`: the S2 decision cone (tag compare, victim choice, MSHR CAM) is registered, S2 acts one cycle later; same-set requests behind an install/allocation are replayed (as S1 stale already is); a registered flag invalidates an MSHR match whose MSHR the fill unit freed | +1 per slice request |
| 5 | `tnca_home_pipe` | `ARB_SAME`: the arbiter's pairwise same-line compare is a registered matrix written at request acceptance | 0 (cycle-exact, miter) |
| 6 | `tnca_lsu` (word path) | `FREE_LOAD`: lane address/write-data/read-data arrays load in every idle cycle (enable = state only) | 0 |
| 7 | `tnca_multicore_mmio` (image control path only; not in the tile screens) | `IDLE_REG`: `all_idle` (every core quiescent, ANDed across the SLRs) is registered before it gates the doorbell and the command completion | +1 on admit/complete |
| 8 | `tnca_core` + `tnca_scalar_rf` | `TOKR`: the second m.mma token (Sc+1) / first transfer coordinate (Sb+1) is read in R (new read port H) and registered like operands A-C, instead of an asynchronous RAM read in X in front of the barrier-token validity compare -> `x_bar_illegal` -> enables of the barrier, matrix and transfer engines | 0 (core-run2 identical) |
| 9 | `tnca_home_pipe` | `AMO_PIPE`: an atomic that writes (hit atomic in S3, atomic target of the fill unit) computes its result into a register in one cycle and merges it the next; the 64-bit atomic ALU is out of the merge and the URAM write path | +1 on an atomic access only |
| 10 | `tnca_home_pipe` | `RQ_BYPASS`: a request accepted into an empty request buffer starts its tag read in the accept cycle (S1 takes it directly), as the arbiter would have chosen it alone one cycle later: -1 cycle on an uncontended request, paying back the S2 split's +1 for latency-bound code | -1 on an uncontended request |
| 11 | `tnca_tile` (home pipe), `tnca_core` (LSU, matrix), `tnca_top` (TMU, each home link), `tnca_mesh` (`RST_LOC`, each router), `tnca_multicore_axi` (each HBM adapter) | `RSTTREE`: a registered `dont_touch` copy of the reset for each unit; every copy is exactly one register behind the root, because the root is passed down unchanged and each unit registers it (copies are never chained), so all copies assert and release in the same cycle | 0 in operation (the units see reset one cycle later than the modules left on the root) |
| 12 | `tnca_line_axi` (HBM outlet adapter, `REQ_REG`) | one-entry request register between the outlet link and the admission logic (address legality, free-slot search, hazard compare, enables of `address`/`bus_address`/`tag`/`source`): the link's read pointer no longer feeds that cone; a faulted adapter refuses new requests, `idle` ignores a request parked behind a fault | +1 per memory request |
| 13 | `tnca_multicore_axi` (`IDLE_SRC`) | registered `memory_drained` (md_q) and registered (all-idle AND drained) (idle_q) for `cmd_ready`, the launch gating, `done_valid`/`done_ready`, `all_idle`, `busy`; the dispatch counters' enables no longer start at the adapters' `active` registers. Done is only given on idle_q: when everything was empty in the cycle before, nothing can have been pushed toward memory in between, so the one-cycle-old value never reports done with a request in flight. Cache-maintenance completion keeps the unregistered drained | +1 per launch and per done |

Parameter threading: `CLKFIX` through `tnca_multicore_hbm_xo`, `tnca_multicore_axi`, `tnca_multicore_fpga`, `tnca_multicore_shell`, `tnca_top`, `tnca_tile`, `tnca_core` (and `tnca_home_pipe`, `tnca_lsu_hybrid/pair/lsu/line`, `tnca_vrf_banked`, `tnca_scalar_rf`, `tnca_multicore_mmio` below it); benches `tb_tnca_core`, `tb_core_hybrid`, `tb_lsu_line`, `tb_lsu_hybrid`, `tb_home_pipe(_special)`, `tb_home_pipe_miter`, board-regs bench; `R42_CLKFIX` Make variable; `tools/r42/clk_images.py` writes the image parameter files of the arms (`tools/r42/clk/images/`); `tools/r40/image_geometry_tests.py` and `tools/r41/link_budget_rtl.py` know `CLKFIX`.

## 2. Verification (simulation; GB10)

| gate | command | result |
|---|---|---|
| core-run2 at CLKFIX 0 on the R42-clk head | `make core-run2` | 88 PASS, all 88 rows (cycles, issued, hazard, lsu, wb, squash) identical to origin/R42 (`sim/run2_*.cycles.gz`) |
| core-run2 at CLKFIX 1, 4, 8, 256 | `make core-run2 R42_CLKFIX=...` | 88 PASS each, rows identical to origin/R42 (the non-hybrid LSU has no fast path, so bit 1 is a no-op there) |
| core-g2c4, core-mmadp, unit | `make ...` | 86 PASS (rows identical to origin/R42), 5 PASS, 11 PASS |
| home-pipe miter, A = origin/R42's `tnca_home_pipe` (renamed copy), B = the new module at CLKFIX 0, 2, 32, 34 with data/aux RAM 0:0 and 2:2, 14 stimulus configurations (reads, byte stores, full-line stores, atomics, MMIO, maintenance, hot lines, tiny and 128-set geometries), 150k cycles each, every output compared every cycle (`mem_req_addr` only while valid) | `tools/r42/clk/run_home_miter_clk.sh` (REF=1) | 112 of 112 PASS, 0 mismatches (`sim/miter_ref*_summary.txt.gz`) |
| home-pipe functional regression (`tools/r41/g4_home_pipe_tests.py --quick`: byte-shadow traffic, maintenance, atomics, TMU page, service throughput) at CLKFIX 16 and 18 (S2 split alone, with FREE_WR), fill chain 0 and 1 | `CLKFIX=16 python3 tools/r41/g4_home_pipe_tests.py ...` | 81 of 81 cases each; CLKFIX 50: 81 of 81 |
| hybrid LSU line engine at PICK_REG 1 | `PICK_REG=1 python3 tools/r41/lsu_line_tests.py` | 48 of 48 configurations |
| hybrid core bench (`tb_core_hybrid`, line-wide port, memory latency 6 with random stalls and reordering), 19 programs | `tools/r42/clk/core_hybrid_clk.py` | CLKFIX 2, 3, 6, 7: cycle-identical to CLKFIX 0 on every program; CLKFIX 1 (PICK_REG): all programs pass, cycles differ by -6..+297 (the random stalls move with every latency change) |

| bits 12, 11, 13 (R42-clk 03985485): `tools/r40/line_axi_tests.py` (REQ_REG plumbed into `tb_line_axi` and the stream bench; the illegal-address check waits two cycles at REQ_REG 1) | `REQ_REG=0|1 python3 tools/r40/line_axi_tests.py` | LINE AXI MATRIX PASS at REQ_REG 0 and at 1 (all configurations plus the stream cases) |
| head with bits 11-13 at CLKFIX 0: `make core-run2`, `core-g2c4`, `core-mmadp`, `unit` | `make ...` | 88, 86, 5, 11 PASS; core-run2 and core-g2c4 rows identical to origin/R42 (`sim/bits11_13_gates.tgz`) |
| `make core-run2 R42_CLKFIX=2048` (bit 11 on) | | 88 PASS, rows identical to CLKFIX 0 |
| hybrid core bench at CLKFIX 2048 | `core_hybrid_clk.py --fixes 0,2048` | 19 programs pass, cycles identical |
| `tnca_multicore_fpga` elaboration at CLKFIX 16383 (all bits), iverilog | | clean (the first version nested `generate` regions in `tnca_top`/`tnca_tile`; the stand-in found it, fixed in 03985485) |
| bits 9/10 gates on the stable commit 8466ce13: home-pipe miter vs origin/R42 at CLKFIX 0 and 34 (all shapes, d/a 0:0 and 2:2, 100k cycles), `g4_home_pipe_tests.py --quick` at CLKFIX 0 | `run_home_miter_clk.sh`, `g4_home_pipe_tests.py` | every miter run MITER PASS (0 mismatches); g4 81 of 81 |

Home-slice service throughput (`tb_home_pipe` SERVICE modes, 2048 requests): CLKFIX 0 and 2 identical; CLKFIX 16/50 add +0 to +2 cycles except mode 2 with 8 MSHRs (12,068 -> 12,279, +1.7 %): the S2 split adds latency, not a throughput limit.

## 3. Cycle cost (RTL stand-in and model)

Three-core board-top RTL stand-in at the run-3 image geometry (`tools/r42/clk_mc.sh`, profile `core-vrf-sync-v5-x8-g2c4-dp`), 7 ArchBench tiny points, numerics pass in every arm (`sim/mc7_*.tgz`; `tools/r42/clk/mc_table.py`):

| arm (CLKFIX) | geomean cycles vs base | per point (add, gemv, linear, matmul, rope, softmax, transpose) |
|---|---|---|
| pick (1) | 1.0032 | 1.0034, 0.9981, 1.0007, 0.9995, 1.0009, 1.0144, 1.0056 |
| s2 (16) | 1.0542 | 1.0237, 1.1757, 1.0435, 1.0518, 1.0645, 1.0183, 1.0102 |
| c23 (0,1,2,4) | 1.0557 | 1.0186, 1.1753, 1.0417, 1.0534, 1.0650, 1.0249, 1.0192 |
| all (0-8) | 1.0553 | (as c23 within 0.1 %) |
| idle (128, 3 points) | 1.0001 | 0.9998, 0.9996, 1.0010 |
| c529 (0,4,9; 10 points) | 1.0481 | (10 points of `points_mc10.txt`) |
| c1553 (0,4,9,10; 10 points) | 1.0331 | add 1.0068, gemv 1.1672, linear 1.0262, matmul 1.0288, rope 1.0473, softmax 1.0160, transpose 1.0102 (7 common points) |
| r11 (11, 3 points) | 0.9998 | gemv 1.0004, linear 1.0007, matmul 0.9984 |
| r12 (12, 3 points) | 1.0006 | gemv 1.0017, linear 0.9984, matmul 1.0016 |
| r13 (13, 3 points) | 1.0000 | gemv 0.9998, linear 0.9987, matmul 1.0016 |
| f14 (all bits 0-13, 7 points) | 1.0438 | add 1.0085, gemv 1.1695, linear 1.0292, matmul 1.0340, rope 1.0499, softmax 1.0166, transpose 1.0079 |

Bits 11-13 together add +0.2 % on average over the bit 0/4/9/10 arm (per point -0.2 to +0.5 %, inside the +-3 cycle start-up noise of the stand-in); the price of the set is the S2 split (bit 4) and PICK_REG (bit 0), as before.

The TLM (SystemC model, 77 tiny/small/medium points, slice hit latency +1 and slice-to-outlet +1): geomean +1.55 % cycles (tiny +1.98, small +1.24, medium +1.40; gemv +3.6, bmm +4.8). On the tiny stand-in points the RTL cost of the S2 split is 3 to 4 times the model's; the tiny tier is the most latency-bound.



## 4. OOC results (Vivado 2023.2, xcu280, routed; no board number)

Method: tile = `tnca_tile` of the shrunk image configuration (SHRINK 42, FMA_IMPL 465; 230,979 LUT in the baseline synthesis), pinned to SLR0, no shell, no other tile (`tools/r42/area/tile_screen.tcl`, copy with flow directives `tools/r42/clk/tile_screen2.tcl`), constraint 5.6 ns, tile synthesised at 10 ns as the baseline, one run each (run-to-run noise about 0.1-0.2 ns on single endpoints). Unit screens: isolated unit with registered ports, constraint and synthesis at 5.6 ns (`tools/r42/clk/clk_job.sh`, wrappers `tools/r42/shrink/ooc/`).

Tile at 5.6 ns (routed). Endpoints = within 1.5 ns of closing; "longer than X" = routed path (5.6 - slack) above X ns:

| screen | CLKFIX | WNS | TNS | failing at 5.6 | longer than 6.0 / 6.2 / 6.4 / 6.667 ns | LUT / FF (synth) |
|---|---|--:|--:|--:|---|---|
| baseline s3 (`tscr_s3_p56`) | 0 | -1.392 | -16,091 | 31,203 | 17,304 / 11,733 / 7,430 / 2,558 | 230,979 / 69,348 |
| T1 (`tscr_s3_c23_p56`) | 0,1,2,4 = 23 | -1.411 | -9,509 | 20,030 | 10,767 / 7,046 / 3,583 / 1,039 | 226,270 / 69,690 |
| T2 (`tscr_s3_c383_p56`) | 0-6,8 = 383 | -0.894 | -3,752 | 10,970 | 4,228 / 1,756 / 211 / 0 | 227,005 / 70,074 |
| T2, flow directives x2 (`tscr_s3_c383_p56_x2`: opt Explore, place ExtraTimingOpt, phys_opt AggressiveExplore, route AggressiveExplore, post-route AggressiveFanoutOpt; same RTL) | 383 | -0.481 | -1,118 | 5,906 | 126 / 0 / 0 / 0 | (as T2) |
| T3 (`tscr_s3_c4095_p56`; bits 0-11, bit 7 included but not visible in a tile; `rst_n` with a 3.5 ns input delay) | 4095 | -0.681 | -2,047 | 6,719 | 2,401 / 240 / 0 / 0 | 226,324 / 71,049 |
| T4 (`tscr_s3_c4095b_p56_x2`: T3 with the home-pipe reset copy by `max_fanout`, flow directives x2) | 4095 | -0.358 | -697 | 4,675 | 0 / 0 / 0 / 0 | 226,324 / 71,049 |

T2's longest routed path is 6.49 ns: the tile alone closes at about 6.5 ns with the default flow. Per unit (failing at 5.6 / longer than 6.2) base -> T1 -> T2: home slice 7,190/3,715 -> 3,009/852 -> 1,291/282; VRF 4,060/1,105 -> 662/273 -> 330/84; core own 4,311/1,279 -> 2,514/953 -> 1,313/75; LSU 3,305/843 -> 2,828/1,128 -> 137/0; barrier 1,469/688 -> 1,524/623 -> 193/0; valu 573/307 -> 246/0 -> 110/0; matrix 4,342/1,476 -> 4,971/1,443 -> 2,586/599; vFPU 1,976/1,505 -> 2,460/1,478 -> 1,671/606; txf 3,318/731 -> 1,812/296 -> 3,335/107 (`evidence/r42/clk/baseline/tile_cmp_base_t1_t2.md`, endpoint lists `endpoints_*.csv.gz`). Matrix, vFPU, txf, barrier are clk2's units.

Targeted families per bit (failing at 5.6 / longer than 6.2 ns; the tool shifts effort between families, so a family can be absent in one screen and present in another):
see `evidence/r42/clk/baseline/bit_families.md`.

Unit screens at 5.6 ns (isolated, routed):

| unit | CLKFIX / parameters | WNS | failing endpoints (of the 20,000 listed) | LUT / FF |
|---|---|--:|--:|---|
| hybrid LSU | PICK_REG 0 | -0.743 | 577 | 19,991 / 11,988 |
| hybrid LSU | PICK_REG 1 | +0.363 | 0 | 19,408 / 12,017 |
| hybrid LSU | PICK_REG 1, FREE_LOAD 1 | +0.325 | 0 | 19,345 / 12,020 |
| home slice (URAM) | 0 | -1.012 | 5,989 | 30,449 / 9,217 |
| home slice | 34 (bits 1, 5; no S2 split) | -0.596 | 3,272 | 30,680 / 9,442 |
| home slice | 50 (bits 1, 4, 5) | -0.165 | 180 | 29,026 / 9,692 |
| home slice | 50, flow directives (opt Explore, place ExtraTimingOpt, phys_opt AggressiveExplore, route AggressiveExplore, post-route AggressiveFanoutOpt) | -0.054 | 10 | 29,258 / 9,695 |

Without the S2 split the slice does not close at 5.6 ns even in isolation (worst: S1 address -> S3 payload enables, d/v/cl bits, MSHR state, tag-bank write enables, 12-15 levels); with it, the remaining paths are the fill-merge / atomic ALU into the URAM write (AMO_PIPE, bit 9).


T3 (CLKFIX 4095, default flow) against T2 (383), failing at 5.6 ns per unit: matrix 2,586 -> 2,114, vFPU 1,671 -> 1,579, core own 1,313 -> 1,052, VRF 330 -> 626, home slice 1,291 -> 594, transfer engine 3,335 -> 453, barrier 193 -> 133, LSU 137 -> 104, valu 110 -> 62. The longest routed path is 6.28 ns (T2: 6.49 ns, T2 with flow directives x2: 6.08 ns). What is left at the top is arithmetic (matrix MAC array, vFPU, core-own datapath), not control: the control families of this worker are below 6.2 ns except the reset copy of the home pipe (section 5).

## 5. Reset tree, outlet adapter, dispatch counters: unit and slice screens (no tile screen times them)

Why a wrapper: none of the three is inside a tile OOC screen (the reset port is a port, the adapter and the dispatch counters are in the shell), so each has its own screen with the neighbour modelled. Wrappers are in `tools/r42/clk/ooc/`; runs are on the x86 host, one unit job at a time, routed, no board number.

**Outlet-control slice** (`ooc_outlet_ctl`): one HBM outlet as `tnca_multicore_axi` builds it (home link, `tnca_line_axi` with 32 slots / 512-bit / LUTRAM lines / striped HBM / dynamic limit as the run-3 image), the `memory_drained` / launch / done handshake written exactly as in `tnca_multicore_axi` (bit 13 selects the registered form, bit 12 is the adapter's REQ_REG), and the three-core `tnca_grid_dispatch` with its counters (`done_cycles`, `active_cycles`, `issued`, `completed`); the other two outlets and the shell's all-idle enter as one registered input each. 5.6 ns, routed, 29.5k-30.7k timing endpoints.

| screen | placement | WNS | worst path class | endpoints within 1.0 ns |
|---|---|--:|---|--:|
| unmodified (CLKFIX 1553) | compact | +0.547 | link `rptr_reg` -> adapter `issue_slot`/`source`/`tag`/`address` CE, 12 levels, 4.95 ns | 3,144 |
| bits 12+13 (13841) | compact | +0.097 | adapter-internal: `q_addr` -> admission cone -> `source` CE, 8 levels, 5.40 ns; link -> adapter now +2.02 (1 level) | 3,731 |
| unmodified | link SLR1, adapter SLR0, dispatch SLR1 (SLR crossing as in the image) | +0.141 | link `rptr_reg` -> adapter `address` CE, 14 levels, 5.35 ns; adapter `active` -> dispatch `completed` R: +1.157 (7 levels, 4.32 ns) | 4,228 |
| bits 12+13 | same | +0.578 | adapter `q_addr` -> link `rptr`/`cnt` (the ready path back into the link), 14 levels, 5.00 ns; adapter-internal +0.785 (142 endpoints); dispatch class above +2.2 | 147 |

What the census reproduces: the wrapper contains the census class (same start register `rptr_reg`, same end registers `address`/`tag`/`source`/`bus_address` CE, the dispatch class `active_reg` -> counters) but not its length: the image path is 9.52 ns (net 8.5 ns), the wrapper's 4.95-5.35 ns. So the wrapper passes at 5.6 ns unmodified as well, and a pass at 5.6 ns here is a statement about the cone, not about the image. What it shows: with the SLR crossing modelled, bits 12+13 remove the link-to-adapter cone (worst +0.141 -> +0.578; endpoints within 1.0 ns 4,228 -> 147) and lift the dispatch-counter class from +1.157 to above +2.2; the compact variant is 0.45 ns worse for the fixed version because the admission cone (hazard compare over 32 slots, free-slot search, the 99-bit x 32 enables) is then the longest path, at 8 levels; the two placements disagree by +-0.45 ns, which is the run-to-run noise of such a small design. At the 1.5 derate the fixed adapter is 7.5-8.1 ns in the image; the admission cone is its next limit (registering `legal_address` and the hazard compare against a registered copy of the active addresses is the next step, +1 more cycle per request, not built).

**Reset** (`ooc_home_pipe_rst`, home slice at CLKFIX 1586, the largest reset consumer; `rst_n` is a port with `set_input_delay`):

| screen | constraint | reset-started endpoints | worst slack |
|---|---|--:|---|
| unmodified (RSTREG 0), root delay 6.8 ns | 8.0 ns | 10,717 (8,950 within 1.0 ns) | +0.011: root port -> `ms_addr` CE, 2 levels, in-unit part 1.11 ns |
| one registered `dont_touch` copy (RSTREG 1), root delay 3.5 ns to the copy | 8.0 ns | root port -> copy D: 1 endpoint, +4.449; copy -> endpoints 1,567 listed | +3.238 (copy -> `ms_addr` CE, 3 levels, 4.66 ns); none within 2.0 ns |

Calibration against the census: the census's worst reset path into the tile boundary is 9.46-9.83 ns (net 9.24 ns, 13,929 endpoints below 2.0 ns slack over three tiles, +0.168 at 10 ns). The wrapper's in-unit part is 1.11 ns, so the census root delay corresponds to about 8.7 ns, not the 6.8 ns used: at that delay the unmodified home slice reads -1.8 ns at 8.0 ns and -1.3 ns at 8.5 ns, i.e. the wrapper reproduces the census failure (10.7k endpoints, all starting at the root), and the copy removes the class: the root net now ends at one register (+4.4 ns slack at 3.5 ns of net) and the copy's own distribution has 3.2 ns of slack at 8.0 ns. In the tile screen T3 (same copy, `rst_n` input delay 3.5 ns, 5.6 ns): the copy `hp_q` -> home pipe endpoints worst +0.154 (5.33 ns, 0 logic levels: the net alone, 540 endpoints below 2.0 ns), the matrix copy +0.237; no reset path fails. The copy of the home pipe is the one at the limit: one register drives all 10k reset/enable endpoints of the home slice because its whole control `always` block is a synchronous reset (the reset is the enable of every register assigned in its else branch). 5.33 ns x 1.4-1.5 = 7.5-8.0 ns in the image: it meets 8.5 ns, it is the edge at 8.0 ns. Splitting that copy needs the home pipe's reset block split (not built). The same wrapper at the tile constraint, 5.6 ns, root delay 3.5 ns: the `dont_touch` copy -> endpoints worst +1.395 (3.80 ns, 0 levels, 91 endpoints within 2.0 ns); with `max_fanout 1500` instead of `dont_touch` (RSTREG 2) synthesis makes 11 registers of the copy (`q_reg`, `q_reg_replica` .. `_10`) and the worst is +1.739 (3.76 ns, 29 endpoints within 2.0 ns). The tile placement spreads the single copy more than the wrapper does (5.33 ns in T3), so the home pipe's copy is now `max_fanout 1500` in `tnca_tile` (R42-clk a70db99f; the small copies of the core, TMU, links, mesh and adapters keep `dont_touch`). Even if the kernel synthesis merged the three tiles' copies (same D), `max_fanout` keeps them replicated. T4 = T3 with this copy and the x2 flow directives (section 4): no reset-started endpoint of the home-pipe copy is below +1.5 ns slack (T3: 540 endpoints below +2.0 ns, worst +0.154); the matrix copy is at +0.468 (179 endpoints).

Reset-release sequencing: the copies are all one register behind the root, so every copy asserts and releases in the same cycle; modules left on the root (core-own logic, tile network interfaces, mesh links, device control, dispatch, shell) see the reset change one cycle before the copies, in both directions. Nothing self-starts after reset (all work is command driven; the dispatch has a four-cycle admission pipeline before its first command, and a host command needs AXI-lite cycles), so a copy is released at least three cycles before any command can reach its unit; on assertion a unit on the root is cleared one cycle before a copy, which only affects traffic that is being discarded. Stand-in (3 points, bit 11 alone): geomean 0.9998, numerics pass.

## 6. Does a 3-tile kernel-level routed OOC fit this x86 host? (31.8 GB, shared, 16 cores)

Recorded numbers on this host: routed tile screen (231k LUT, 71k FF) peak 9.6 GB (`report_*` lines of the x2 run), tile synthesis about 12 GB with its helper processes (three `task_worker`/`parallel_synth_helper` processes of 3.0-3.4 GB each plus the main process 4.4 GB), kernel-level synthesis 6.5 GB (9.2 GB at the checkpoint, plus helpers). During this work MemAvailable fell to about 2 GB (0.5 GB free) while one tile synthesis of mine, one tile screen and one unit job of clk2 ran together; the unit queue is now limited to one job and the tile queue to one.
- 3 tiles + mesh + three outlet adapters + device control (about 750k LUT, 57 % of the device) with the reset port timed and no shell: place and route needs (assuming 3 GB for the device database, which leaves 6.6 GB per 231k LUT of the 9.6 GB tile screen) about 24 GB, 27-28 GB with the checkpoint writes; with the 20 GB the other workers' jobs normally hold, it does not fit, and alone it leaves under 4 GB of margin and blocks every other job for hours. Verdict: it does not fit as a pre-link gate on this host.
- Best slice that does: one tile + one outlet link and adapter + the mmio / dispatch / device control (about 280-300k LUT; 10-11 GB routed, 12 GB for its synthesis) with `rst_n` timed by `set_input_delay` and the neighbouring tiles and the other outlets as registers with source delays (pblocks across SLR as in the pb screens above). Two tiles (about 520k LUT, 17-18 GB) fit only when the host is otherwise idle.
- What the slice cannot see: the mesh and cross-tile SLR traffic (clk2's mesh screens cover the routers), and the shell. It does time the reset copies, the adapter and the launch/done handshake together with a real tile, which is what the pre-link gate needs.

## 7. What this means for the link clock

Tile at 5.6 ns OOC (routed, no shell): T3 default flow 6.28 ns; T4 (the final configuration, flow directives x2) 5.96 ns: WNS -0.358, 4,675 failing, no endpoint longer than 6.0 ns. Flow effect measured on T2 (same RTL): +0.41 ns. Image estimate at derate 1.4-1.5: 8.3-8.9 ns for T4 (112-120 MHz), 8.8-9.4 ns with the default flow (`net_benefit.md`; the 5.96 ns rows: +13.9 % over today's 100 MHz at derate 1.4 and +7.5 % at 1.5, after the TLM cycle price). The non-tile classes of the run-3 census after these fixes: reset copies (home pipe: no endpoint below +1.5 ns at 5.6 ns in T4, i.e. under 4.1 ns), outlet adapter 7.5-8.1 ns, dispatch counters below 6 ns, home links (bit 9 closes `wbq_addr` in the unit screen), device control (bit 7); mesh and TMU are clk2's (4)-(5). So the arithmetic pipelines of the tile (matrix MAC array, vFPU, core-own datapath: 1,574 / 1,282 / 634 failing endpoints at 5.6 ns in T4; control: home pipe 469, VRF 260, LSU 69) set the image period, not these control classes: 8.5 ns (118 MHz) is inside the 8.3-8.9 ns range and is the target; 8.0 ns (125 MHz) needs the union arm that shortens the MAC array and vFPU (clk2) on top. Decision rule for the first image: link at 8.5 ns, read the new census before moving to 8.0.

Port-delay view (clk2's tile screen of the union tile with 2.5 ns on every tile port, CLKFIX 383 + CLKFIX2 4351, 9,048 failing, WNS -1.455) lists the cones that live at the tile boundary; those in this worker's families and what covers them: `g_home_pipe` -> `mem_req_addr` (29 endpoints, -1.455 ns): bit 9 (not in 383); `rst_n` -> `u_lsu` (66, -0.39): bit 11's LSU copy puts the root at a register; `launch_valid` -> matrix / transfer engine (128 / 96, about -0.4 to -0.5): the launch is a registered handshake with bit 13 on the device side, the tile-side enables are not changed here; `tmu_wr_ready` -> `g_home_pipe` (767, -0.78): the home pipe's stall/enable fan-out of the TMU write ready, not covered by bits 0-13 (open item 1); `rq_v` -> `read_tag` (192, -0.84) and `fu_t_reg_rep` -> `dbyp_line` (200, -0.85): home pipe, bits 4/5/10 change the cone, the cand_Z screen (CLKFIX 16383) will show what is left.

## 8. Open items

- `tmu_wr_ready` -> home pipe stall/enable fan-out (767 endpoints, -0.78 ns with 2.5 ns port delay): owned by clk2 (CLKFIX2 bit 13: `tnca_tmu` RDY_LATE plus a registered `tm_wr_ready` per slice in `tnca_top`, +1 cycle per TMU register write); clk2's bit 10 (TMU IN_REG) does not register the ready. Not covered by bits 0-13 here.
- Home-pipe reset copy: done as `max_fanout` (T4: class above +1.5 ns); splitting the home pipe's reset block would remove it completely.
- Adapter admission cone (8 levels, 5.4 ns): registered hazard/legal compare, +1 cycle per request.
- The next census needs a link and is not started (no link in this task).
- `tnca_mesh.v`: take clk2's version (R42-clk2 362f163e, same `RST_LOC` interface); RST_LOC=1 is covered only by the stand-in arm r11 (CLKFIX 2048) here.


## 9. Round 2: the port-delay boundary families of the union tile (bits 14-19)

Reference screens (clk2, same script `tools/r42/clk2/tile_screen_ports.tcl`: 2.5 ns input delay on every tile input, 2.5 ns output delay on every tile output, 5.6 ns, routed, default flow, tile in SLR0, no shell): A12p = CLKFIX 383 + CLKFIX2 4351: WNS -1.455, 9,048 failing of 86,236 listed; cand_Z = CLKFIX 16383 + CLKFIX2 8135: WNS -1.469, 17,359 failing. Method here: the R42-union head merged into this worktree branch locally (clk2 owns the union branch), new bits 14 and up, default-off, tile synthesised at 10 ns, screened with that script; unit/slice wrappers for the iteration loop.

| bit | module | change | cycles | gates |
|---|---|---|---|---|
| 14 | `tnca_word_line_adapter` (via `tnca_lsu_hybrid`, `tnca_core`) | `MEM_OREG`: a two-entry register stage (main + skid, the producer's ready is a register) on the line-wide word-path request, after the word shift: the lane-mask expansion of the LSU queue head (an OR over 16 lanes, 5 levels), the word shift (2) and the fast/slow select ended at the tile port in one cycle (`u_lsu` slow `q_hhi`/`q_hlo` -> `l_in_flit`, 7 levels, 4.1 ns; -1.07 ns in A12p, -1.13 in cand_Z) | +1 per word-path request (scalar, byte, indexed, atomic accesses); line-eligible accesses +0 | `lsu_hybrid_tests.py` at MEM_OREG 1; hybrid core bench 19 programs pass, cycles +0..+583 (atomics +4.4 %, stores +1.9 %, straddle +1.8 %); `lsu_hybrid_tests.py` at MEM_OREG 1 with the two-entry stage: 54 MITER PASS, 0 fail; hybrid core bench 19 programs pass, identical cycle deltas to the one-entry stage (the skid keeps full rate); `core-run2` at CLKFIX 16384 all PASS |
| 15 | `tnca_tile` | `LREG`: the launch (valid and payload: pc, role mask, slice, pid/npid, argument base, vbase) is registered in the tile before the core; `launch_valid_r` is `max_fanout 800` so synthesis makes one copy per ~800 endpoints; `core_idle` stays low in the cycle the core has not started yet (the shell reads `started && tile_idle` as completion). Family: `launch_valid` -> core / matrix / transfer engine enables (arrival 6.8 / 6.7 / 5.2 ns with input delay 0; 3,171 + 2,704 + 3,253 endpoints; 608 + 31 failing in cand_Z at -0.66) | +1 per launch | stand-in numerics pass (3 points); a tile-level change, not seen by the core benches |
| 16 | `tnca_core` | `SREP`: private `dont_touch` copies of the scalar operand forward network (w_sdata, x_s*_q, x_s*_fw) for three consumer groups: C = barrier / control (token validity -> `x_bar_illegal`, `tok_sl`/barrier epoch, branch compare and target, the matrix row address), M = the matrix scale and the accumulator-read address, V = the vector ALU's scalar operand; the original copy keeps the ALU, the address generators and the rest | 0 | hybrid core bench 19 programs identical cycles (both versions); `core-run2` at CLKFIX 65536 all PASS, cycles identical |
| 19 | `tnca_lsu_hybrid` | `SLOW_DIRECT`: the word-path admission is written with its own terms (`!atomic_pending && slow_mode && slow_ready`) instead of `req_ready_load`, which for a non-fast-eligible request is the same function but structurally contains `fast_ready`, the line engine's request-register readiness and so the port's ready (U19B path report: `l_in_ready` -> host mux `c_ready` -> `fast/mem_req_ready` -> `fast_ready` -> `req_ready_load` -> slow admit -> the word unit's length/pending registers, 8 levels, 1,351 endpoints at -0.71 ns) | 0 (logically identical) | hybrid core bench 19 programs identical cycles (+0 on every program); `core-run2` at CLKFIX 524288 90 PASS, 0 fail, cycles identical to CLKFIX 0 |
| 17 | `tnca_home_pipe` | `ONEHOT_SEL`: the set the tag RAM is read at comes from the arbiter's one-hot choice (eligible with no older eligible entry) as an AND-OR, instead of the encoded index (a 16-deep priority chain of `sel_idx = i`) in front of the `rq_addr` mux; `rq_v` -> `read_tag`, 17 levels, -0.84 ns in A12p | 0 (cycle-exact) | home-pipe miter against origin/R42's module at CLKFIX 131072 and 131106, 56 of 56 MITER PASS; `g4_home_pipe_tests.py` 81 of 81 |
| 18 | `tnca_home_pipe` | `MEMREG`: one register stage on the memory request (valid, store, address, write data, tag); the request counts as issued (MSHR to WAIT, writeback dequeued) when the stage takes it, `idle` and the maintenance drain wait for the stage to empty. The read pick over 64 MSHRs, the writeback queue read and the MSHR address mux ran to the home link / tile port in 17 levels (run-3 census class "home links": 8.8-9.0 ns; port-delay screens: `mem_req_addr` -1.47 ns, `mem_req_wdata` -0.63 ns) | +1 per memory request (read miss, writeback) | `g4_home_pipe_tests.py` 81 of 81 at CLKFIX 262144 and 263730 (with bits 1, 4, 5, 9, 10) |

Stand-in price (3-core RTL, run-3 geometry, geomean cycles against base, numerics pass in every arm): bit 14 alone 1.0066 (3 points, two-entry stage; the first stage position in the pair 1.0064), bit 15 0.9998, bit 16 v2 0.9992, bit 18 1.0013, bit 11 with the core-wide copy 0.9988; all bits 0-13 1.0438 (7 points), all bits 0-16 1.0543, all bits 0-18 1.0562 (per point: add 1.0085..., gemv 1.1772, linear 1.0354, matmul 1.0466, rope 1.0752, softmax 1.0227, transpose 1.0147): bits 14-16 add +1.0 %, bit 18 +0.2 %.

**Family 1, unit screen** (`ooc_lsu_hybrid_po`: the hybrid LSU with the request outputs unregistered and `set_output_delay` 3.5 ns, 5.6 ns, routed): unmodified, the worst paths to the request port are the family itself (`q_hhi`/`q_hlo` -> `mem_req_wdata`, 5 levels, 2.01 ns, +0.027 at 3.5 ns; at the tile's calibrated delay of 4.6 ns, which reproduces the tile's 4.10 ns path, that is -1.07 ns = A12p's -1.066); with the stage every path to the port is one level (the fast/slow select), 520 endpoints at 5 levels -> 716 at 1 level. The wrapper's slack stays about +0.05 either way because the wrapper's ports sit at an arbitrary distance (a 2.0 ns net floor), so the number is read from the tile screen.

**Tile screen U19** (CLKFIX 508287 = 383 + bits 14-18, CLKFIX2 4351, same script): WNS -1.178 ns, 11,244 failing of 80,338 listed (A12p -1.455 / 9,048; cand_Z -1.469 / 17,359).

| failing group | A12p | U19 |
|---|--:|--:|
| reg -> port | 649 | 31 |
| `u_lsu` -> `l_in_flit` | 510 (-1.07) | 2 (-0.22, the fast/slow select) |
| `g_home_pipe` -> `mem_req_*` | 29 + 6 + 5 + 1 (-1.46) | 0 |
| `launch_valid` -> matrix / transfer engine / core | 128 + 96 + 8 (-0.54) | 0 (`launch_valid_r`: +1.1 ns) |
| `x_sb_q` / `w_sdata` -> matrix `o_a`/`o_c` | 169 + 134 (-0.72) | 415 + 403 (-0.85/-0.95): the accumulator read address (`ard_row`, `cmd_row`) was still on the original copy; moved to the copies (bit 16 v2, see U19B) |
| `l_in_ready` -> `u_lsu` | 14 (-0.39) | **1,300 (-0.76)**: with one entry the port ready reached the LSU queue pop through `o_take`; fixed by the skid stage (bit 14 v2) |
| `slice_k` -> `done_epoch` | 535 in cand_Z (-0.84) | 0 |

Port-delay artifacts that do not exist in the image: `host_*` -> `l_in_flit` (port to port, 524 endpoints, -0.54: the tile's idle host bypass, 5 ns budget) and `imem_data`; the tool's effort moves between groups, so the failing count of a single screen is not a measure of the groups.

**Tile screen U19B** (CLKFIX 510335 = 383 + bit 11 + bits 14-18, with the two-entry stage of bit 14 and bit 16 v2, plus a core-wide `max_fanout` reset copy in `tnca_tile` under bit 11 for the core-own registers and the transfer engine; CLKFIX2 4351): WNS -1.041 ns, 8,072 failing of 71,957 listed, longest routed path 6.64 ns, none above 6.67 ns (U19 -1.178 / 11,244; A12p -1.455 / 9,048; cand_Z -1.469 / 17,359). reg -> port 26, port -> reg 1,967, reg -> reg 5,594. Unit by failing endpoints: transfer engine 1,700 (clk2's), LSU 1,644 (1,351 of them the `l_in_ready` cone above), home pipe 1,638 (worst -1.04), core own 1,131, vFPU 615, ports 511, VRF 347, matrix 269, barrier 113, valu 104. Largest register families left in these units: home pipe `wbq_addr` -> `ms_state` 231 (-0.97), `rq_v` -> `read_tag` 223 (-0.39: bit 17 took it from -0.84), `fu_t` -> `dbyp_line` 98 (-0.57); core `w_sdata_m` -> `w_vdata` 212 (-0.81) and `u_valu` `q_gt` -> `w_vdata` 150 (-0.80), LSU `fast/valid` -> `pc_reg` 256 (-0.65); `rst_n` no longer appears as a group.

**Tile screen U19C** (CLKFIX 1034623 = U19B + bit 19; CLKFIX2 4351; same script, default flow): **WNS -0.478 ns, 6,432 failing of 75,368 listed, longest routed path 6.08 ns, nothing above 6.2 ns** (A12p -1.455 ns / 9,048 failing / 7.06 ns; cand_Z -1.469 / 17,359; U19B -1.041 / 8,072 / 6.64 ns):

| kind | A12p | cand_Z | U19C |
|---|--:|--:|--:|
| reg -> reg | 7,090 | 14,931 | 5,727 (worst -0.470) |
| port -> reg | 1,244 | 1,588 | **167** (-0.440) |
| reg -> port | 649 | 641 | **30** (-0.305) |
| port -> port | 65 | 199 | 508 (-0.478: the host bypass `host_*` -> `l_in_flit`, an artifact of timing both ends of a combinational tile path at 2.5 ns, not in the image) |

Port groups left in U19C: `host_*` -> `l_in_flit` 508 (artifact), `l_in_ready` -> `u_lsu` 90 (-0.44; was 1,351 in U19B, 186 in cand_Z, 14 in A12p), `tmu_wr_ready` -> home pipe 74 (-0.40: clk2's CLKFIX2 bit 13), `u_txf` -> `l_in_flit` 26 (clk2), `imem_data` 3. Units by failing endpoints: transfer engine 1,986 (clk2), core own 1,378, home pipe 887, LSU 581, ports 538, matrix 348, vFPU 292, barrier 179. The largest register families left: transfer engine `t_unit` -> `vw_data` / `rq_d` 440 / 372 (-0.28 / -0.44), LSU `command_reg` -> `fast/mem_req_wdata_reg` 276 (-0.27, the line engine's write data), core `slice_k_reg` -> `sb_s` / `pc` / `sb_v` / `f_pc` 219 / 215 / 151 / 118 (-0.39..-0.44: `slice_k` feeds the token-validity compare of every X-stage instruction; a private copy beside the SREP copies is the next cut, 0 cycles), home pipe `s3_wb_addr` -> `ms_state` 101 (-0.43), matrix `st` / `w_sdata_m` -> `o_c` 156 (-0.40..-0.43). No reset-started group is among them.

What U19C says about the period: the tile with 2.5 ns on every port closes 6.08 ns routed with the default flow (the flow directives took 0.41 ns off the plain tile screens in section 4: T2 6.49 -> 6.08 ns). By clk2's rule (the port-delay screen's longest path is the image-equivalent period, no further derate; their net table is `evidence/r42/clk2/net_union.md`) the equivalent period is 6.08 ns; with the 1.4-1.5 derate it is 8.5-9.1 ns, the 8.5 ns target of section 7. Both readings put 8.5 ns inside the range this tile supports; 8.0 ns is supported only under the no-derate reading.

Remaining families of cand_Z in these units, with the cone and the proposed cut (not built): home pipe `ms_state` -> `ms_state`/`d_bits`/`v_bits`/`ms_tail` (2,169 endpoints at -1.25 ns in cand_Z, 18-20 levels: the 64-entry first-free pick (`ms_free_idx`/`ms_has_free`) and the fill pick (`fill_pick`, `fill_next_pick`) feeding the S2 action stage's enables; cut: a free-MSHR counter instead of the 64-way OR, one-hot writes at allocation, a registered fill pick = +1 cycle per fill start); home pipe `fu_t` -> `dbyp_line` / URAM write data (426-559, -0.93: target merge into the line); `x_rctx` -> `pc_reg` / `f_pc` / barrier epoch CE (415, -0.72: redirect and context decode, 12-15 levels); `u_cni` `rsp_tag` -> LSU `lane_rdata` (265-376, -0.8..-1.19: the response tag decoded at the network interface fans out to 16 lanes x 32 bits over a 6 ns net).


## 10. Round 3: the open items of round 2 (bits 20-22) and the tile U20

Same method as section 9, on the R42-union head 92052656 merged into this branch locally (mask CLKFIX2 16327 = clk2's Z set plus bits 10-13, CLKFIX2 bit 14 not in it).

| bit | module | change | cycles | gates |
|---|---|---|---|---|
| 20 | `tnca_core` | `TOKPRE`: the slice parameters (`slice_q`, `pair_q`, `slice_k`) are written once at launch, so what the token validity compare derives from them is held in registers: per context the barrier base (what `x_bar_sl` computes from `x_rctx` and `bar_sh`) and base + count, plus the slice's barrier count; the compare starts at registers and the token. Family: `slice_k` -> `token_bar_valid` -> `x_bar_illegal` -> the enables of the fetch/decode/execute registers, 11-13 levels | 0 (the tables follow the slice registers one cycle later; nothing is in X before three cycles after launch) | hybrid core bench 19 programs +0 at bit 20 alone, bit 22 alone and both; `core-run2` at CLKFIX 5242880 (bits 20, 22) 90 PASS, cycles identical to CLKFIX 0 |
| 21 | `tnca_home_pipe` | `MSOH`: the first-free MSHR pick, the first-free target pick and the MSHR read pick (writeback-blocked check included) are explicit prefix one-hots (lowest index first, an entry is picked when it is eligible and no lower one is) with the binary index an OR-encode, the read address an AND-OR and the MSHR state writes at allocation and at read issue one-hot, instead of 64- and 128-deep "last assignment wins" chains followed by an index decode | 0 (cycle-exact) | home-pipe miter against origin/R42's module at CLKFIX 2097152, 2228224 (with 17), 2228258 (with 17, 1, 5), 84 of 84 MITER PASS; `g4_home_pipe_tests.py` 81 of 81 at 2097152 |
| 22 | `tnca_lsu_line` (via `tnca_lsu_hybrid`, `tnca_core`) | `REQ_LOAD`: the line engine's request register (address, store, byte enables, write data, tag, hint) loads whenever it is free or draining, `q_valid` still set only by an admitted command, instead of under `admit` (eligibility compare, free slot and the port's ready in front of the write data's enable and reset) | 0 | as bit 20 |

**Tile screen U20** (CLKFIX 8388607 = bits 0-22, CLKFIX2 16327; the script and constraints of A12p/cand_Z/U19C, 2.5 ns on every port, 5.6 ns, routed, default flow; 242,759 LUT / 85,181 FF in synthesis): **WNS -0.368 ns, 3,258 failing of 69,455 listed, longest routed path 5.97 ns, nothing above 6.0 ns** (U19C -0.478 / 6,432 / 6.08 ns; A12p -1.455 / 9,048 / 7.06 ns; endpoints in `baseline/endpoints_u20_p56.csv.gz`).

| kind | A12p | U19C | U20 |
|---|--:|--:|--:|
| reg -> reg | 7,090 | 5,727 | 2,685 (worst -0.368) |
| port -> reg | 1,244 | 167 | 53 (-0.328) |
| reg -> port | 649 | 30 | 23 (-0.288) |
| port -> port (the `host_*` -> `l_in_flit` artifact) | 65 | 508 | 497 (-0.368) |

Per item, failing endpoints (worst slack) in U19C -> U20:

| family | U19C | U20 |
|---|--:|--:|
| `slice_k` as start register (token validity cone into `sb_v`/`sb_s`/`pc`/`f_pc`/`d_valid`) | 788 (-0.444) | 0; the cone now starts at the tables (`tp_*`): 276 (-0.329: `tp_hi` -> `done_epoch` 148, -> `pc` 77) |
| `x_rctx` as start register (`pc`/`done_epoch`/`sb_v` CE) | 0 (not a separate cone: it is inside the token cone) | 0 (worst slack +0.07) |
| home pipe, endpoints at `ms_state` | 133 (-0.428) | 2 (-0.184) |
| home pipe, start at `s3_wb_addr` / `wbq_addr` | 145 (-0.47) | 27 (-0.32) |
| home pipe, start at `ms_state` (to `d_bits`/`v_bits`/`tg_wdata_uram` address) | 14 (-0.25) | 22 (-0.21) |
| LSU `command_reg` -> `fast/mem_req_*` | 290 (-0.269) | 0 (worst slack +0.44) |
| port group `l_in_ready` -> `u_lsu` | 90 (-0.44) | 38 (-0.29) |

(The 2,169-endpoint `ms_state` class of cand_Z was already 133 endpoints in U19C: U19C lacks bits 9 and 10 and the cand_Z mask, so cand_Z's size came from the combination with those bits; U20 has them all.)

Units by failing endpoints in U20: vFPU 958 (clk2: `x_vb_f` -> `g_c1.q` 486, `x_fpctl` -> `g_c1.q` 130), core own 662 (`x_sa_fw` -> `command_reg` 338 at -0.19, the token tables' `tp_hi` -> `done_epoch` / `pc`), ports 520 (the artifact), transfer engine 305 (clk2), home pipe 290 (`fu_t` -> `fu_amo_q` 190 at -0.33), LSU 215 (`fast/pk_i` -> `out_vector` 49 at -0.34), barrier 155, VRF 102. By the rule of section 7 (port-delay screen's longest path as the image-equivalent period): 5.97 ns; with the 1.4-1.5 derate 8.4-9.0 ns.


## 11. Round 4: what was left in U20 in these units (bits 23-27) and the tile U21

Gates ran on Thor (GB10 was unreachable from 02:25 UTC): `g4_home_pipe_tests.py` 81 of 81 at CLKFIX 8389120 (bits 9, 23) and 8390194 (bits 1, 4, 5, 9, 10, 23); hybrid core bench 19 programs, +0 cycles at bits 24, 25, 26, 27 and at all four; `core-run2` at CLKFIX 251658240 (bits 24-27) 90 PASS, 0 fail, cycles identical to CLKFIX 0.

| bit | module | change | cycles |
|---|---|---|---|
| 23 | `tnca_home_pipe` | `AMO_PIPE2` (needs bit 9): the fill unit's atomic takes two cycles; the operands (op, byte enables, the line the target sees, write and compare words) are registered first and the 64-bit ALUs run from those registers (`fu_t` -> target array reads -> line word select -> ALU -> `fu_amo_q`, 12 levels, 190 endpoints at -0.33 ns in U20) | +1 on a fill-unit atomic |
| 24 | `tnca_core` | `SREP2`: a fourth consumer group of the scalar forward network, L = the LSU command (base address, store data / compare, atomic operand), with its own copies of `w_sdata`, `x_s*_q`, `x_s*_fw` (`x_sa_fw` -> `command_reg`, 353 endpoints at -0.19) | 0 |
| 25 | `tnca_core` | `TOKTAB` (with BAR_N = 2^BAR_W): token validity = high bits zero and a registered per-context bit per barrier index, built from the same launch-time slice registers as bit 20's tables; no comparators in the cone (`tp_hi` -> `done_epoch`/`pc`/`sb_*`, 264 endpoints at -0.32) | 0 |
| 26 | `tnca_lsu_line` (via `tnca_lsu_hybrid`, `tnca_core`) | `PICK_COPY` (with bit 0): private copies of the registered pick for the landing-RAM read (one per 128 bits) and the slot attributes (`fast/pk_i` -> `out_vector` / `out_scalar`, 108 endpoints at -0.34) | 0 |
| 27 | `tnca_lsu` (via `tnca_lsu_pair`, `tnca_lsu_hybrid`, `tnca_core`) | `STRAD`: whether a lane straddles two words from the byte offset and the length instead of from the words of a 64-bit add (`nbytes`/`lane_addr` -> `ln_lo_wd`, 15 levels, 54 endpoints at -0.31) | 0 |

**Tile screen U21** (CLKFIX 268435455 = bits 0-27, CLKFIX2 16327, same script and flow as U20; 244,357 LUT / 86,526 FF in synthesis): WNS -0.430 ns, 3,007 failing of 66,161 listed, longest routed path 6.03 ns, 6 endpoints above 6.0 ns (U20: -0.368 / 3,258 / 5.97 ns; endpoints in `baseline/endpoints_u21_p56.csv.gz`).

Per item, failing endpoints (worst slack) in U20 -> U21:

| family | U20 | U21 |
|---|--:|--:|
| `fu_t` -> `fu_amo_q` | 190 (-0.33) | 0 |
| `x_sa_fw` -> `command_reg` | 353 (-0.19) | 0 |
| token cone (`tp_*`) and all barrier endpoints | 276 (-0.33) / 155 (-0.32) | 0 / 0 |
| LSU `nbytes`/`lane_addr` -> `ln_*_wd` | 57 (-0.31) | 0 |
| LSU `pk_i` -> `out_vector` / `out_scalar` | 113 (-0.34) | 50 (-0.33: `pca` -> `out_vector` 19, `pk_i` -> the copies 24) |
| home pipe, all | 290 | 119 |
| LSU, all | 215 | 170 |
| new in U21: home pipe `data_mem_uram` -> `s3_amo_q` (the hit atomic, hidden behind the fill-unit one) | 1 (-0.10) | 76 (-0.33) |
| new in U21: VRF `r_dsti` -> `s1_vld` / `s1_byp_mask` (claim of a destination against the bank's read) | 0 | 103 (-0.39) |
| new in U21: core own `x_func` -> `w_sdata*` (the result mux into the six copies of `w_sdata`) | 1 | 129 (-0.34) |

Where the tile stands: the families named in the round are gone (0 endpoints), but the screen is at a plateau of about 6.0 ns and the tool moves the worst paths between cones that all sit at 5.5-6.0 ns: three cones that were clean in U20 (VRF claim, scalar result mux, hit atomic) fail by 0.3-0.4 ns in U21, so U21's WNS (-0.43) is not better than U20's (-0.37), and a list of "my endpoints above 5.6 ns" does not reach zero by cutting cones one at a time: what is left in these units is about 550 endpoints (VRF 152, LSU 170, core own 129 + the vector ALU/FPU results into `w_vdata`, home pipe 119), each at -0.1 to -0.4 ns. The remainder of the tile is clk2's: vFPU 1,204 (`x_vb_f` -> `g_c1.q` 750), transfer engine 267, matrix 7, and the port artifact (`host_*` -> `l_in_flit`, 536). Next cuts if wanted: the hit atomic with the same two-stage operand register (+1 cycle on hit atomics), the VRF claim cone (`r_dsti` -> physical register -> bank valid bits: a registered claim, one cycle), and fewer copies of `w_sdata` (each copy adds a load to the result mux). By the rule of section 7 the tile's longest path is 6.03 ns (8.4-9.0 ns with the 1.4-1.5 derate).


## 12. Summary: every bit with its cycle price and gates, the tile screens per mask, the plateau, the final candidate

**Bit table** (cycle price in a program that does the thing the bit touches; "0" = cycle-identical on `core-run2` / the hybrid core bench or miter-exact; stand-in = 3-core RTL, geomean cycles vs base, numerics pass; TLM = clk2's 145-point prices in `evidence/r42/clk2/net_union.md`):

| bit | name | module | cycle price | gates |
|---|---|---|---|---|
| 0 | PICK_REG | `tnca_lsu_line` | +1 per fast-path completion; stand-in 1.0032, TLM +0.44 % | `lsu_line_tests` 48/48, hybrid core bench 19 programs pass, `core-run2` 88 PASS |
| 1 | FREE_WR | `tnca_home_pipe` | 0 | home-pipe miter exact, g4 81/81 |
| 2 | W_PHYS_IN | `tnca_core`, `tnca_vrf_banked` | 0 | `core-run2` at CLKFIX 4 identical, hybrid bench identical |
| 3 | WREP | `tnca_core` | 0 | `core-run2` at CLKFIX 8 identical |
| 4 | S2SPLIT | `tnca_home_pipe` | +1 per slice request; stand-in 1.0542, TLM +1.3 % | g4 81/81 at 16, 18, 50 |
| 5 | ARB_SAME | `tnca_home_pipe` | 0 | miter exact |
| 6 | FREE_LOAD | `tnca_lsu` | 0 | `lsu_hybrid_tests` at FREE_LOAD 1; in every all-bits stand-in arm (numerics pass) |
| 7 | IDLE_REG | `tnca_multicore_mmio` | +1 on admit and +1 on completion; stand-in 1.0001 | stand-in numerics (3 points) |
| 8 | TOKR | `tnca_core`, `tnca_scalar_rf` | 0 | `core-run2` at CLKFIX 256 identical |
| 9 | AMO_PIPE | `tnca_home_pipe` | +1 on an atomic access only | miter (no atomics), g4 81/81 |
| 10 | RQ_BYPASS | `tnca_home_pipe` | -1 on an uncontended request (recovers a third of bit 4 on the tiny points) | g4 81/81, stand-in c1553 1.0331 (bits 0, 4, 9, 10; 10 points) |
| 11 | RSTTREE | tile, core, top, mesh, axi | 0; stand-in 0.9998 / 0.9988 | `core-run2` identical at 2048, hybrid identical |
| 12 | AXI_REQREG | `tnca_line_axi` | +1 per memory request; stand-in 1.0006, TLM +0.19 % | line_axi matrix PASS at REQ_REG 0/1 |
| 13 | IDLE_SRC | `tnca_multicore_axi` | +1 per launch, +1 per done; stand-in 1.0000 | stand-in numerics |
| 14 | MEM_OREG | `tnca_word_line_adapter` | +1 per word-path request; stand-in 1.0066, TLM +0.14 % | lsu_hybrid miter 54 PASS, hybrid bench, `core-run2` |
| 15 | LREG | `tnca_tile` | +1 per launch; stand-in 0.9998 | stand-in numerics (tile level) |
| 16 | SREP | `tnca_core` | 0; stand-in 0.9992 | hybrid +0, `core-run2` identical |
| 17 | ONEHOT_SEL | `tnca_home_pipe` | 0 | miter 56/56, g4 81/81 |
| 18 | MEMREG | `tnca_home_pipe` | +1 per memory request; stand-in 1.0013 | g4 81/81 at 262144 and 263730 |
| 19 | SLOW_DIRECT | `tnca_lsu_hybrid` | 0 | hybrid +0, `core-run2` identical |
| 20 | TOKPRE | `tnca_core` | 0 | hybrid +0, `core-run2` / `core-g2c4` identical at 5242880 |
| 21 | MSOH | `tnca_home_pipe` | 0 | miter 84/84, g4 81/81 |
| 22 | REQ_LOAD | `tnca_lsu_line` | 0 | as bit 20 |
| 23 | AMO_PIPE2 | `tnca_home_pipe` | +1 on a fill-unit atomic (rare) | g4 81/81 at 8389120, 8390194 |
| 24 | SREP2 | `tnca_core` | 0 | hybrid +0; `core-run2` 90 PASS identical and `core-g2c4` 88 PASS at 251658240 (bits 24-27) |
| 25 | TOKTAB | `tnca_core` | 0 | as bit 24 |
| 26 | PICK_COPY | `tnca_lsu_line` | 0 | as bit 24 |
| 27 | STRAD | `tnca_lsu` | 0 | as bit 24 |

Stand-in prices of the sets: bits 0-13 1.0438, 0-16 1.0543, 0-18 1.0562 (7 points); bits 19-27 add nothing but +1 cycle on a fill-unit atomic.

**Tile screens per mask** (routed OOC tile, 5.6 ns, 2.5 ns input and output delay on every tile port, default flow, tile in SLR0, no shell; the script and constraints of clk2's `tile_screen_ports.tcl`; longest path = 5.6 ns - WNS):

| screen | CLKFIX | CLKFIX2 | WNS | failing | longest path | by |
|---|--:|--:|--:|--:|--:|---|
| A12p | 383 | 4351 | -1.455 | 9,048 | 7.06 ns | clk2 |
| cand_Z | 16383 | 8135 | -1.469 | 17,359 | 7.07 ns | clk2 |
| U19C | 1034623 | 4351 | -0.478 | 6,432 | 6.08 ns | clk |
| cz3 | 1048575 | 16327 | -0.483 | 7,675 | 6.08 ns | clk2 |
| U20 | 8388607 | 16327 | -0.368 | 3,258 | 5.97 ns | clk |
| U21 | 268435455 | 16327 | -0.430 | 3,007 | 6.03 ns | clk |

| cz4 | 8388607 | 32711 | -0.574 | 6,658 | 6.17 ns | clk2 (with its bit 14: no gain above the noise, so bit 14 is not in the final mask) |

(Without port delays, with the flow directives x2: T4 5.96 ns, section 4.)

**Plateau reading.** From A12p to U20 the longest path fell 1.1 ns (7.06 -> 5.97), the failing endpoints by 64 %, and every family the screens named in this worker's units was cut to 0 endpoints one by one (reset copies, outlet adapter, dispatch counters, LSU request, launch, scalar forward copies, token validity, home-pipe picks, atomics, memory request). U21 is not better than U20 (6.03 vs 5.97 ns, within the 0.1 ns run-to-run noise of one screen) because the tile now sits on a plateau of about 6.0 ns at which hundreds of cones lie between 5.5 and 6.0 ns and the tool trades the worst path between them: three cones clean in U20 (VRF claim, scalar result mux, hit atomic) fail by 0.3-0.4 ns in U21. A further cut round was not built.

**What is left in U21 and who owns it.**

| owner | cone | failing endpoints (worst) |
|---|---|--:|
| clk2 | vector FPU (`x_vb_f` / `x_va_f` / `x_fpctl` -> `g_c1.q` 929, `g_c3.q` -> `w_vdata` 172, fcvt -> `dly_v`) | 1,204 (-0.40) |
| clk2 | transfer engine (`t_mp` -> DSP, `t_unit` -> `st_prev`, `dl_word` -> `dl_boxel`, `vw_rctx`) | 267 (-0.28) |
| clk2 | matrix | 7 (-0.27) |
| artifact | `host_*` -> `l_in_flit` (the tile's idle host bypass timed as 2.5 + 2.5 ns port to port), `imem_data` | 536 + 7 (-0.42) |
| clk | VRF claim `r_dsti` -> `s1_vld` / `s1_byp_mask` | 152 (-0.39) |
| clk | LSU (`pca` -> `out_vector` 19, `pk_i` -> copies 24, `pending` -> `pending`/`partial` 24, `nbytes` -> `lane_rdata` 15) | 170 (-0.35) |
| clk | core own (`x_func` -> `w_sdata*` 129, `x_rctx` -> `sb_v` 35, plus the vector ALU / FPU results into `w_vdata` which are clk2's logic) | 536 (-0.34), about 170 of them clk's |
| clk | home pipe (`data_mem_uram` -> `s3_amo_q` 76, `s3_wb` / `wbq_addr` -> `o_addr` 20, `ms_state`/`tg_v` -> `d_bits` 11) | 119 (-0.33) |

Next cuts if another round is wanted (not built): the hit atomic with the operand register of bit 23 (+1 cycle on hit atomics), a registered VRF claim (+1 cycle), fewer copies of `w_sdata`; each moves its own cone and exposes the next at 5.8-6.0 ns.

**Final candidate** (staged in `staging_final.txt`; nothing linked): CLKFIX 268435455 + CLKFIX2 16327 (clk2's final choice; 32711 with its bit 14 staged as the alternative; three-core stand-in of the final image on three tiny points: +2.98 % cycles over the same image with no clock bits, numerics pass, `sim/mc_final_candidate_thor.tgz`), shrunk tile (SHRINK 42, FMA_IMPL 465) + TENSOR_LINE_HALF 1 + MAC_F32 1, VRF_FWD off. Link clock settings and what a failed-timing link does are in `staging_final.txt`.
