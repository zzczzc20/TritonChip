# R42 clk3v: the vector-FPU cones of the link-1c census (worker `clk3v`, branch `R42-clk3v`, base R42 955e0666)

Domains used in every number: **sim** = iverilog / Verilator on thor; **OOC** = Vivado 2023.2 out-of-context synthesis, place and route of one `tnca_tile` on the x86 host (pinned to SLR0, no shell, no other tile, 2.5 ns of delay on every port: `tools/r42/clk2/tile_screen_ports.tcl`, the U21 tile generics of `tools/r42/clk/queue_u21.txt`, `CLKFIX` 268435455); **synth** = the same tile's synthesis-level timing (`synth_endpoints.csv`, no placement); **census** = the routed link-1c image endpoint list (`evidence/r42/clk/link1c`); **derived** = arithmetic on recorded figures. No link, no card, no board number in this file. The reference of every screen is the shipped final candidate: `CLKFIX2` 16327 on the U21 synthesis (`~/r42_clk_out/tile_u21_syn`), screened at 5.2 ns by the sibling worker `clk3t` (`tscr_base_p52`, the same script) and at 5.6 ns by R42-clk (`tscr_u21_p56`).

## 1. What the census cone was (diagnosis, U21 routed checkpoint, 5.6 ns)

The "multiplier stage" `x_vb_f -> u_fma_x/g_c1.q` (1,473 endpoints at -0.40 in the tile screen, 2,877 in the image census, 17 logic levels, cell delay up to 3.5 ns) is not the multiplier alone. Its worst paths (1,158 endpoints) ran: operand exponent -> zero detect (LUT5) -> hidden bit -> the two cascaded DSP48E2 (2.2 ns of cell delay) -> product shift / zero select (LUT6) -> unit-product select (LUT3) -> swap select (LUT6) -> four shifter levels -> the 150-bit stage register; the rest ran through the exponent chain (operand exponent, `x_fpctl` or `red_busy` -> exponent sum -> two CARRY8 -> shift amount -> shifter, 12-15 levels with 3.9 of 5.9 ns in nets). The converter (`u_cvt/p0_* -> dly_v`, about 110 endpoints in the census) had a first stage that started with a 1.67 ns net (the shared operand register `x_va_f` has 47 loads and the converter sat 68 columns away) and a second stage of 19-22 levels ending in a 3:1 select and a 0.73 ns net to the delay-line register at the writeback.

## 2. What was built (all behind CLKFIX2 bits 16-21, default 0 = the shipped RTL cycle for cycle)

| bit | unit | change | cycles |
|---|---|---|---|
| 16 | `tnca_fmax_x1` (new), `tnca_fmax_fma` X1R, `tnca_vector_fpu` X1R | The first FMA stage restructured. The decode of every lane operand (hidden bit, zero / all-ones flags: nine bits per lane) and the multiplier operand registers (`{~e0, fraction}`, which the DSP48E2 takes as its A and B registers) are registered in front of the operand registers, from the R stage's operand values (`of_v*`, ports `pa pb pc`); private copies of the lane's three operands and of `x_fpctl`; exponent differences from one three-operand sum each and the >80 shift clamp moved behind the shifter; the swap select in five private copies; one four-way select behind the DSP pair replaces the product shift / zero, the unit-product and the swap selects in series. Same 150-bit FmaAligned word bit for bit (miters, section 3). Needs bit 8 (UNITP) and the banked VRF. | 0 |
| 17 | `tnca_core` operand fetch, `tnca_selcopy` | every vector lane of the operand mux (`of_v0/1/2`) has its own copy of the response select (dont_touch LUT3 from the same three flops) instead of one net of 1,026 loads (4.4 ns in the tile screen) | 0 |
| 18 | X1K (with bit 16) | the multiplier path's exponent sum registered in R, the unit-product path's exponent difference without constants; built, gated, not screened | 0 |
| 20 | `tnca_vector_fpu` CVTL | the float-to-float and int converters read private operand / mode / function registers loaded from the R stage's values, and write a register of their own (`cvt_q`) instead of the delay line's select; the result select picks `cvt_q` in the cycle `dly_v[1]` would have been read | 0 |
| 21 | `tnca_cvt2b_xls` (new, generated), CVTB (with bit 20) | the same DSLX conversion, two stages, same latency, scheduled with a 3000 ps XLS period and 1300 ps accounted behind the last stage (`tools/xls/config.json`; new key `output_delay_ps` in `xlsgen.py`): the register boundary moves | 0 |

Cycles are zero for every bit: the added registers load, every cycle, what the operand registers load (same D input); the private control copies follow R every cycle where `x_fpctl` / `x_mod` / `x_func` hold in a stalled cycle, which changes only what the unit computes for the bubble in X (never used). Where that matters the simulation checks are written for it (the stage-1 conversion assertion is not applied under CVTL; the miters compare a bubble's slot only where the instruction was valid).

## 3. Bit-exactness and gates (sim, thor)

| check | what | result |
|---|---|---|
| `tb/clk3v/x1_miter` (Verilator, `build_x1.sh`) | `tnca_fmax_fma` X1R 1 / 2 (X1F 0 / 1) against the shipped `tnca_fmax_mul + tnca_fmax_unitp + tnca_fmax_alignp` lane (UNITP 1, CUTS 4'b1010) driven by a model of the lane's R / X registers: the 150-bit stage word every cycle and the result y two cycles later; operands biased to zero, subnormal, infinity, NaN, maximum exponent, minimum normal, near 1.0, equal / near / far exponents (every alignment shift 0..90 and the clamp), all select combinations (vf.add / sub / mul / fma / fms, random controls), reductions (acc operands), FTZ both ways, random load enables | 2 x 100 M + 20 M cycles (first shape), 20 M per later revision and variant: 0 mismatches. Mutations of the constants of the exponent differences, the select codes, the reduction select, the output word, a shifter-group select are detected (7 of 7) |
| `tb/clk3v/vfpu_miter` | the whole `tnca_vector_fpu` at the image parameters (FP_LAT 2, FMA_IMPL 465, FCUTS 4'b1010, UNITP 1, CVT2 1, SFUX 1, SFU) with X1R 1 or 2, CVTL 1, CVTB 1 against the same unit with all of them 0, random instructions (vector FP, convert, reduction, SFU, random opcodes), every output compared every cycle (`vres` only for slots whose instruction entered X) | 2 x 40 M cycles per revision, 0 mismatches (final RTL: X1R 1 and 2); mutations of the converter select and of the addend zero test are detected |
| `tb/clk3v/cvt_miter` | `tnca_cvt2b_xls` against `tnca_cvt_comb_xls`: every 16-bit pattern for every (src, dst) in 0..7, then 30 M random words | 34,194,300 compares, 0 mismatches (the variants e, f, g6 of the XLS schedule alike) |
| `make unit`, `make mesh` | existing unit benches, 2x2 mesh | PASS (EXIT 0) |
| `core-run2` (88 programs x run2 / ooo-memory pairs) and `core-r42` (136), default-off identity against the base tree 955e0666, same host | defaults; image mask (FMA_IMPL 465, CLKFIX 268435455, CLKFIX2 16327) | 88 / 88 and 136 / 136 PASS, cycle-identical (geometric mean 1.0000) |
| the same two with bits on | CLKFIX2 16327 + bits 16, 17 (first shape), 16, 17, 20, 18, then the final 3358663 (16, 17, 20, 21) | PASS, every program cycle-identical to the image-mask run (first shapes recorded in `gates/`; final RTL: see `gates/summary.txt`) |
| 2x2 top bench at the image parameters (`tools/r42/clk3v/run_top_img.sh`, `tb_tnca_top_img.v` with the banked VRF) | t10_mesh, t24_amo_mesh | see `gates/summary.txt` |

Failures kept: (1) the first core-run2 run with the new bits failed `t04_roles` on the sim check "control copies differ from x_fpctl": the copies' load enable did not include `!launch_valid` (the core's R->X load is inside the non-launch branch); fixed. (2) The next shape failed `t03_fp` on the pre-existing stage-1 conversion assertion once the converter mode copies lost their load enable (the bubble's conversion differs); the assertion is not applied under CVTL, valid results and cycles are unchanged (t03_fp 3,101 cycles). (3) `v1_bits16_17` in the first top-bench run failed on X: the clk2 top bench runs the behavioural register file, where bits 16 and 20 have no R-stage values; the core now refuses that configuration at elaboration (`tnca_selcopy` bad-port guard), and the bench copy of clk3v runs the banked file. (4) The first vfpu_miter wiring passed only `r_mod[5:0]` to the widened port: a miter bug, found by the 16 k mismatching cycles and fixed (core runs were unaffected).

## 4. Tile screens at 5.2 ns (OOC routed, 2.5 ns on every port, SLR0): the cones before and after

Reference `base` = the shipped final candidate (U21 synthesis, `CLKFIX2` 16327), screened by the sibling worker `clk3t` with the same script (`~/r42_clk3t_out/tscr_base_p52`). vA = bits 16, 17, 20 (first shape of each); vB = bits 16, 17, 20, 21 plus swap-select copies and control copies without load enable; **vC = bits 16, 17, 20, 21 with the final RTL** (`CLKFIX2` 3358663: 16327 + 65536 + 131072 + 1048576 + 2097152). Cells: endpoints listed (slack < 1.5 ns) / failing / worst slack (longest path = 5.2 ns - worst slack). The cone definitions are in `tools/r42/clk3v/cone_table.py`; the raw endpoint lists are `screens/endpoints_*_p52.csv.gz`.

| cone | base | vA | vB | **vC** |
|---|---|---|---|---|
| first FMA stage (`-> u_fma_x/g_c1.q`) | 2,181 / 1,248 / -0.805 (6.00 ns) | 2,036 / 262 / -0.632 | 1,697 / 784 / -0.601 | **1,792 / 675 / -0.490 (5.69 ns)** |
| converter stage 0 (`-> u_cvt/p0_*`) | 926 / 453 / -0.735 (5.94 ns) | 786 / 119 / -0.629 | 232 / 0 / +0.087 | **242 / 0 / +0.519 (4.68 ns)** |
| converter stage 1 (`u_cvt/p0_* -> dly_v / cvt_q`) | 236 / 223 / -0.780 (5.98 ns) | 245 / 160 / -0.642 | 7 / 0 / +1.120 | **none listed (all > 1.5 ns slack)** |
| FMA stage C + D | 367 / 116 / -0.719 | 366 / 112 / -0.697 | 368 / 97 / -0.586 | 367 / 80 / -0.475 |
| FMA stage E (`g_c3.q -> w_vdata`) | 183 / 183 / -0.801 | 55 / 55 / -0.664 | 37 / 37 / -0.587 | 126 / 94 / -0.497 |
| R-stage registers in front of them | 703 / 0 / +0.079 | 3,053 / 39 / -0.589 | 2,414 / 16 / -0.472 | 2,956 / 24 / -0.371 (5.57 ns) |
| endpoints inside `u_vfpu` failing (all kinds) | 2,598 | 854 | 1,110 | **899** |
| **tile** | 11,394 failing, WNS -0.805, longest 6.00 ns | 8,930, -0.740 | 10,512, -0.781 | **8,644, -0.689, 5.89 ns** (TNS -1,836 against -3,322) |

Reading. (1) The census cones of this task are gone from the top of the list: the converter cones are closed at 5.2 ns (stage 0 4.68 ns); the multiplier stage lost its DSP-path family (1,100 endpoints at -0.805 -> 16 at -0.15) and its lane exponent-chain families (the `add_q` / `x_fpctl` / `c_e0` families: 123 -> 3); what is left of the first stage in vC are the REDUCTION paths only: `acc_reg -> g_c1.q` 369 (-0.490), `red_mod_reg -> g_c1.q` 224 (-0.462, the FTZ bit of the latched reduction fanning out to 16 lanes), `red_busy -> g_c1.q` 63 (-0.382). They are one more mux and two more decode levels than a lane operation (the acc operand's flags are decoded combinationally, the lane operands' are registered in R). (2) The first FMA stage, the C + D stage and the E stage now all sit at 5.67-5.70 ns in the same screen: the unit is balanced at about 5.7 ns, so removing the reduction residual alone would not lower the vector FPU's worst path; the next step for the unit is a cut (FP latency +1, `CLKFIX2` bits 3-5, +7.6 % cycles in the stand-in, rejected) or logic work in stages C + D and E (not in this brief). (3) The tile as a whole does not reach 5.2 ns: its WNS (-0.689) is the port paths `host_wdata -> l_in_flit` and families of other units (`l_in_ready -> u_txf`, the matrix sequencer, `x_rctx -> pc`, `tile_families_p52.md`), the plateau the lead already measured (6.0 ns at 5.6 ns).
(4) The tile-level failing count moves with router luck (vA 8,930, vB 10,512, vC 8,644 failing, the placed stage 3,232 / 3,749 / 2,233): it is not a measure of these cones.

## 5. Area, depth, and the converter

| synthesis (tile, FLATTEN none, `synth_util.rpt`) | CLB LUT | CLB registers | DSP48E2 |
|---|--:|--:|--:|
| U21 (shipped final candidate, `CLKFIX2` 16327) | 244,357 | 86,526 | 269 |
| vA (bits 16, 17, 20) | 245,507 (+1,150) | 91,016 | 269 |
| vB (bits 16, 17, 20, 21) | 240,492 (-3,865) | 90,923 | 269 |
| **vC (final)** | **241,516 (-2,841, -1.2 %)** | 90,939 (+4,413) | 269 |

The first FMA stage costs about +1,150 LUT per tile (+1,024 more for the dont_touch copies in vC) and +4.4 k registers (private operand copies 96 per lane, flags 9, converter copies 78 per lane); the DSP48E2 count is unchanged because the multiplier operand registers are the DSPs' own A / B registers (confirmed: 109 fabric flip-flops per lane in `tnca_fmax_x1`, not 157). The re-staged converter saves 370 LUT per lane (5.9 k per core), more than all the rest costs.
Synthesis-level depth (unplaced, `synth_endpoints.csv`): first FMA stage 17 levels / 4.81 ns (U21) -> 12 / 3.74 (vA) -> 13 / 3.99 (vB) -> 15 / 4.34 (vC: the copies add levels but remove 1.0-1.8 ns nets after placement); converter stage 1 22 levels / 5.11 ns -> not in the top list (wrapper synthesis of the converter: 12 / 22 levels for `tnca_cvt2_xls`, 6 / 7 for `tnca_cvt2b_xls`; `cvt_variants.txt`).
The XLS schedules of the converter (period, output delay in ps; same DSLX, same function, same latency): base 2304 (minimum): 1046 LUT, 12 / 22 levels; e = 3000 / 1300 (shipped as `tnca_cvt2b_xls`): 604 LUT, 6 / 7; f = 3300 / 1700: **486 LUT**, 6 / 7 (bit-exact, not screened: a further -1.9 k LUT per core if wanted); g6 = 3000 / 1100: as e; g8 = 3200 / 1300: as f.

## 6. Tile screen at 5.6 ns (the reference of `evidence/r42/clk2/RESULTS.md`, section 2): U21 against vC

Same script (port delays 2.5 ns), U21 = `tscr_u21_p56` of R42-clk, vC = `tscr_vC_p56` (`CLKFIX2` 3358663 on the vC synthesis). Cells: endpoints listed / failing / worst slack (longest path).

| cone | U21 (`CLKFIX2` 16327) | **vC** (`CLKFIX2` 3358663) |
|---|---|---|
| first FMA stage | 1,973 / 957 / -0.398 (6.00 ns) | **1,439 / 53 / -0.154 (5.75 ns)** |
| converter stage 0 | 833 / 127 / -0.360 (5.96 ns) | **56 / 0 / +0.937 (4.66 ns)** |
| converter stage 1 | 238 / 102 / -0.376 (5.98 ns) | **5 / 0 / +1.147 (4.45 ns)** |
| FMA stage C + D | 352 / 1 / -0.187 | 354 / 2 / -0.125 |
| FMA stage E | 235 / 172 / -0.317 | 141 / 30 / -0.152 |
| R-stage registers | 474 / 0 / +0.361 | 1,096 / 2 / -0.114 |
| endpoints inside `u_vfpu` failing (all kinds) | 1,204 (worst -0.398) | **66 (worst -0.154)** |
| **tile** | 66,161 listed, **3,007 failing, WNS -0.430, 6.03 ns** | 64,491 listed, **1,026 failing, WNS -0.336, TNS -100.5, 5.94 ns** |

At 5.6 ns the vector FPU no longer appears among the failing families except `acc_reg -> g_c1.q` (53, -0.154: the reduction residual) and stage E (30, -0.152); the 1,026 failing endpoints of the tile are the port paths `host_wdata / host_addr / host_be -> l_in_flit` (505), the transfer engine (`t_mp -> mul_q` DSP 48, `t_unit` 31), the home pipe, the scoreboard (`sb_s -> pc` 21) and the matrix sequencer: other workers' cones (`screens/tile_families_p56.md`). The U21 reference had 1,204 failing endpoints inside `u_vfpu` (750 of them `x_vb_f -> g_c1.q`, the census cone of this task).
Reading against the clock (derived, not measured at image level): the census put the unit's estimated image floors at 7.11 (multiplier stage) and 7.33 ns (converter); with these bits the unit's tile paths are at 5.67-5.75 ns (5.2 ns screen: the first stage's reduction paths, C + D, E) or below 4.7 ns (converters), i.e. the vector FPU is no longer the cell-delay-limited cone of the census; what the image does with that depends on the image-to-tile derate (1.4-1.5 on earlier tiles; link 1c closed at 8.0 ns against a 6.0 ns tile plateau and did not stop at its floor), which only a link measures.

## 7. Cycle price

Zero for every bit (16, 17, 18, 19, 20, 21): `core-run2` and `core-r42` programs are cycle-identical to the image mask run at every mask tried (section 3, `gates/summary.txt`), the top bench cycle counts match, and the stage structure is unchanged (FP latency 2 stays 2). No TLM key is needed. The only option with a price that this work found and did NOT build: registering the reduction operands' flags (one extra cycle per fold level, +4 cycles per FP reduction, 12 -> 16 cycles; the TLM key for a reduction's latency was not looked up and the stand-in counts of reductions per kernel were not taken, so the price is stated per instruction only).

## 8. What is not done, ranked by expected gain

1. **Stage C + D and stage E of the FMA** (5.67 / 5.70 ns in the 5.2 ns screen, -0.475 / -0.497): with this work they are the vector FPU's remaining worst paths together with the reduction residual. No zero-cycle cut is left in the unit's three stages (total FMA logic about 16 ns over three stages): the remaining options are the FP-latency bits (+7.6 % cycles in the stand-in, rejected) or restructuring (the three 49-bit adds plus select / LZC of C + D, 20 levels with 9 CARRY8; round plus the writeback mux of E, the route to `w_vdata` is 4.5 ns).
2. **Reduction paths** (`acc_reg`, `red_mod_reg`, `red_busy` -> first stage, 5.69 ns, 656 endpoints in the 5.2 ns screen): a per-lane copy of `red_mod[8]` (16 flops, not built; 224 endpoints at -0.46) and, for the acc operand's flags, either one extra cycle per fold level (price above) or nothing; only worth doing together with item 1.
3. **R stage hidden-bit decode in front of the DSP48E2 A register** (24 failing endpoints, worst -0.37 ns): bit 19 (X1F, fabric registers in place of the DSP's) is built and gated, not screened.
4. **Bit 18 (X1K, registered exponent sum)**: built, gated, not screened; the screens show the lane exponent chain closed, so it has no remaining target.
5. **Converter schedule f (486 LUT)**: bit-exact, not screened; area only (-1.9 k LUT per core).
6. Optional items of the brief not touched: the scoreboard cone (`u_core/x_rctx / x_sa_q_c -> sb_v / sb_s / pc`, 202-255 endpoints at -0.28 .. -0.6 in the screens, R42-clk's unit: late `x_bar_illegal` and `stall_front` fan-out into 256 scoreboard bits), the SFU interaction (the `x_func -> u_sfu src_reg` family, 405 endpoints in the reference, is not in the top families of the bit-on screens).

## 9. Failures and incidents kept

- Shared x86 host under memory pressure (foreign jobs, free memory 0.2-0.8 GB at 02:51 CST): my own diagnostic `report_timing` job was killed once; every kill of my own processes is logged in `~/r42_clk3v_out/killed_own_pids.txt` (a `v1_syn` started on a stale tree, two `tscr_vA/vB_p56` screens superseded by RTL revisions, the diagnostic job, `chain_b` on thor).
- vA -> vB got worse in the first FMA stage (262 -> 784 failing): the swap-select copies and the removal of the load enable moved no net where it mattered because synthesis folded the shift amount into the shifter's LUTs and merged the lane control copies; diagnosed on the routed checkpoint (`diag/vB_*.rpt`) and fixed in vC.
- The three-stage converter (`tnca_cvt3_xls`) was built and proven bit-exact, then dropped: the third stage has no slot (R-stage tail 0.6 ns, W-stage tail 1 ns); the schedule change that moves the register boundary (`tnca_cvt2b_xls`) did what it was meant to do.
- `make xls --check` (the `r1-check-generated` content) reports `tnca_widen_pair_xls` and the `tnca_mac_*_xls` modules as stale on the base tree 955e0666 as well (the same eight files with the same XLS release): not caused by this work; the new `tnca_cvt2b_xls` and every converter module regenerate identically.
- The vfpu_miter first compared a stalled cycle's garbage slot (the private control copies deliberately differ there); the miter now masks `vres` of slots whose instruction did not enter X.

## 10. Files

RTL: `rtl/core/tnca_fmax_x1.v` (new, also holds `tnca_x1_shc`, `tnca_x1_shamt`), `tnca_selcopy.v` (new), `tnca_fmax_fma.v`, `tnca_vector_fpu.v`, `tnca_core.v`, `rtl/gen/tnca_cvt2b_xls.v` (generated), `tools/xls/config.json` + `xlsgen.py` (`output_delay_ps`). Benches: `tb/clk3v/` (`x1_miter`, `vfpu_miter`, `cvt_miter`, `lane_wrap`, build scripts). Tools: `tools/r42/clk3v/` (`cone_table.py`, `families.py`, `lut_levels.py`, `cvt_wrap.py`, `gates_thor.sh`, `gates_summary.sh`, `run_top_img.sh`, `tb_tnca_top_img.v`). Evidence: `evidence/r42/clk3v/` (this file, `PROGRESS.md`, `screens/`, `diag/`, `gates/`, `cvt_variants.txt`).
