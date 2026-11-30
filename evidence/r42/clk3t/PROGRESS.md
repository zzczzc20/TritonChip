# R42 clk3t progress (worker `clk3t`, branch `R42-clk3t`, from R42 `955e0666`)

Domains: sim = iverilog on thor; OOC = Vivado 2023.2 on the x86 host (tile screens, one tile in SLR0, 2.5 ns on every port); nothing here is a board number.

## 2026-11-30 18:50 UTC (first entry)
- Read the brief, CENSUS.md, clk2 RESULTS (sections 2, 6, 8), the txf (`rtl/core/tnca_tensor.v`), the outlet adapter (`rtl/fpga/tnca_line_axi.v`) and the reset plumbing.
- x86: own tree `~/r42_clk3t`, outputs `~/r42_clk3t_out`. Reference screen RUNNING: `tscr_base_p52` = the shipped final candidate's synthesized tile (`~/r42_clk_out/tile_u21_syn/synth.dcp`, CLKFIX 268435455 / CLKFIX2 16327, read only) placed and routed at 5.2 ns with 2.5 ns on every port (`tile_screen_ports.tcl`), the "before" of the txf cones.
- Diagnosis from the routed U21 checkpoint (`tscr_u21_p56/routed.dcp`, 5.6 ns screen): `t_mp_reg -> mul_q_reg` is a 64x64 product mapped to a cascade of 4 DSP blocks with NO input / M registers (mux LUT6+LUT3, DSP A->M->ALU x4: 12-13 levels, 5.80 ns, WNS -0.22 at 5.6); `dl_word_reg -> dl_boxel_reg` is the factor mux and compares (5 LUT levels) in front of a 2-DSP 21x21 multiply and a 4-LUT saturate (17 levels, 5.86 ns); `x_q_reg -> vw_lane_en_reg` has a 32x32 DSP multiply (x_ddst) and 32-bit compares (21 levels, 5.65 ns).
- RTL written (all default-off, behind CLKFIX2 bits): 24 TXF_MULOP, 25 TXF_BOXEL, 26 TXF_XLANE (tnca_tensor), 28 FREE_WR (tnca_line_axi), 29 RSTTREE2 (tile-level second tier, mesh links on the router copy, outlet link copy), 30 RSTDATA (payload memories / data registers of link queues and the NI response registers lose their reset enable). Bit 27 reserved (odometer / store prefetch), not needed by the census.
- Verification started: lockstep bench `tb/core/tb_txf_clk3t.v` (txf against itself as it was, every output every cycle) on thor: 82 of 150 configurations PASS so far, 0 fail (`~/r42/clk3t_out/lock1`).
- Next: finish the lock run, mutants, adapter lockstep (`tb_line_axi`, FREE_WR), core-run2 / core-r42 identity, mesh / top benches with bits 29/30; then synthesize the tile with bits 24-26 and screen at 5.2 ns.
