# R42 clk3t progress (worker `clk3t`, branch `R42-clk3t`, from R42 `955e0666`)

Domains: sim = iverilog on thor; OOC = Vivado 2023.2 on the x86 host (tile screens, one tile in SLR0, 2.5 ns on every port); nothing here is a board number.

## 2026-11-30 18:50 UTC (first entry)
- Read the brief, CENSUS.md, clk2 RESULTS (sections 2, 6, 8), the txf (`rtl/core/tnca_tensor.v`), the outlet adapter (`rtl/fpga/tnca_line_axi.v`) and the reset plumbing.
- x86: own tree `~/r42_clk3t`, outputs `~/r42_clk3t_out`. Reference screen RUNNING: `tscr_base_p52` = the shipped final candidate's synthesized tile (`~/r42_clk_out/tile_u21_syn/synth.dcp`, CLKFIX 268435455 / CLKFIX2 16327, read only) placed and routed at 5.2 ns with 2.5 ns on every port (`tile_screen_ports.tcl`), the "before" of the txf cones.
- Diagnosis from the routed U21 checkpoint (`tscr_u21_p56/routed.dcp`, 5.6 ns screen): `t_mp_reg -> mul_q_reg` is a 64x64 product mapped to a cascade of 4 DSP blocks with NO input / M registers (mux LUT6+LUT3, DSP A->M->ALU x4: 12-13 levels, 5.80 ns, WNS -0.22 at 5.6); `dl_word_reg -> dl_boxel_reg` is the factor mux and compares (5 LUT levels) in front of a 2-DSP 21x21 multiply and a 4-LUT saturate (17 levels, 5.86 ns); `x_q_reg -> vw_lane_en_reg` has a 32x32 DSP multiply (x_ddst) and 32-bit compares (21 levels, 5.65 ns).
- RTL written (all default-off, behind CLKFIX2 bits): 24 TXF_MULOP, 25 TXF_BOXEL, 26 TXF_XLANE (tnca_tensor), 28 FREE_WR (tnca_line_axi), 29 RSTTREE2 (tile-level second tier, mesh links on the router copy, outlet link copy), 30 RSTDATA (payload memories / data registers of link queues and the NI response registers lose their reset enable). Bit 27 reserved (odometer / store prefetch), not needed by the census.
- Verification started: lockstep bench `tb/core/tb_txf_clk3t.v` (txf against itself as it was, every output every cycle) on thor: 82 of 150 configurations PASS so far, 0 fail (`~/r42/clk3t_out/lock1`).
- Next: finish the lock run, mutants, adapter lockstep (`tb_line_axi`, FREE_WR), core-run2 / core-r42 identity, mesh / top benches with bits 29/30; then synthesize the tile with bits 24-26 and screen at 5.2 ns.

## 2026-11-30 19:00 UTC
- Pushed `2aaf68b3` (gated RTL for bits 24-26, 28, 29, 30; lockstep benches). All bits default-off.
- Gates so far (sim, thor): txf lockstep `tb_txf_clk3t` 150 of 150 configurations cycle-identical to the engine as it was (word / line engine, LINE_HALF, TCHK_REG, request stages; TXF 0, 1, 2, 4, 7; two latency settings, 3 seeds); `box_mul_check.py` exhaustive over 2^20 x 258 operand pairs; adapter matrix (`line_axi_tests.py`, FREE_WR 1 against the delivered build in lockstep inside the bench, REQ_REG 0/1, LINE_LUTRAM 0/1): all PASS; mutants: 8 of 10 txf mutants killed on the first bench version, the survivors (`boxf9` needs a block extent of exactly 256, `boxsel` needs the line engine) led to a stronger generator (re-run `mut2`: boxf9 and boxsel killed; `lanemask` then survived the new random stream: the 1-byte 8-row transposed case was too rare, generator changed to cycle the six element-size / row-count combinations; lock and mutants to be re-run on the final bench); adapter mutants: wrong slot, missing tag, missing LUTRAM data killed, the reply-tag mutant is equivalent (the speculative reply registers are overridden at every valid cycle).
- Running now: mesh gates (bits 11/29/30 at LINK_STAGES 0-2), core-run2 / core-r42 default identity base vs branch.
- x86: base screen `tscr_base_p52` in placement (the host is short of memory: MemAvailable 0.8 GB, swap in use; processes of other workers; I do not start a second job). Own x86 pids: tscr_base_p52 = 2344039 (vivado).
- thor: killed own mesh_gates pids 3677372 3682879 3682880 once (20000 packets x 3 seeds was too slow, restarted with 6000 x 2).

## 2026-11-30 19:15 UTC
- Gates passed (sim, thor, on the RTL of `2aaf68b3`..`db19a28f`; some re-runs pending after later RTL edits, listed below):
  - core-run2 default identity base (`955e0666`) vs branch: 88 of 88 programs PASS and cycle-identical (`gate_cmp.py --identical` exit 0).
  - mesh (`tb_mesh`, 2x2, 6000 packets, seeds 1-2, LINK_STAGES 0/1/2, ROUTER_FAST 0/1): 60 of 60 PASS; for every (LINK_STAGES, RST_LOC, seed) the trace hash and packet counts are identical across RST_LINK 0/1, RSTD 0/1 and ROUTER_FAST 0/1. (The mesh RTL changed afterwards: the links now take their own `max_fanout` reset copy `ql` instead of the router's dont_touch copy; mesh gate to be re-run.)
  - link queues `tb_rstd_lock` (tnca_line_link and tnca_elastic_link with RSTD 0 beside RSTD 1, random traffic, 204 random reset pulses of 1-6 cycles per run, every flag every cycle, payload with its valid): PASS at STAGES 1, 2, 3, 200,000 cycles each.
  - adapter lockstep (FREE_WR 1 against the delivered build inside `tb_line_axi`): `line_axi_tests.py` 78 configurations + 8 stream cases PASS at REQ_REG 0/1 x LINE_LUTRAM 0/1.
- Running: core-r42 default identity, kernel-level `image_geometry_tests.py` at the final image (sim form without HBM_STRIPED, CLKFIX2 16327) as the reference for the bits-on run.
- x86: base screen is after placement; memory on the host recovered (5.8 GB available).
