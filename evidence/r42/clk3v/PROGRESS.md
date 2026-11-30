# R42 clk3v progress (worker `clk3v`, branch R42-clk3v, base R42 955e0666)

Domains: sim = iverilog / Verilator on thor; OOC = Vivado 2023.2 on the x86 host (one tile, port delays 2.5 ns, SLR0, routed); nothing linked, nothing on the card.

## 2026-11-30 19:00 UTC (x86 clock Dec 1 03:00) -- diagnosis and first RTL
- Diagnosis of the tile screen U21 (`~/r42_clk_out/tscr_u21_p56/routed.dcp`, 5.6 ns, read only): the "multiplier stage" `x_vb_f -> g_c1.q` (1,470 endpoints at -0.40) is NOT the multiplier alone: 1,158 of the worst endpoints go b exponent -> zero detect (LUT5) -> hidden bit -> DSP48E2 pair (2.2 ns cell) -> product select (LUT6) -> unit-product select (LUT3) -> swap select (LUT6) -> 4 shifter levels; the rest is the exponent chain (a exponent, `x_fpctl`, `red_busy`) -> kab -> two CARRY8 -> clamp -> shift amount -> shifter (12-15 levels, nets 3.9 ns of 5.9). Stage C+D (`g_c1.q -> g_c3.q`, -0.19) and stage E (`g_c3.q -> w_vdata`, -0.32) are the next limits of the unit.
- R stage: `adv_q` / `pf_tag` -> operand select (fan-out 1026, 4.4 ns net) -> `x_vb_f` has +0.68 ns at 5.6 ns; BRAM -> `x_va_f` +1.0 ns. Any decode in front of the operand register needs the select copies first.
- Built: `rtl/core/tnca_fmax_x1.v` (stage A+B restructured, decode in R, DSP operand registers, x_fpctl copies; CLKFIX2 bit 16), `tnca_selcopy.v` + per-lane select copies in `tnca_core` (bit 17), plumbing in `tnca_fmax_fma` (X1R), `tnca_vector_fpu`, `tnca_core`. Miter `tb/clk3v/x1_miter.*` (Verilator, thor): 2M cycles PASS, mutations (4 of 4) detected; 2 x 100M cycle runs started.
- Running: default-off identity bases on thor (`~/r42/clk3v_out`), core-run2 at bits 16+17 (CLKFIX2 212935).
- Shared x86 host under memory pressure (foreign jobs, free 0.8 GB at 02:51 CST); killed my own diagnostic report_timing job (pids logged in `~/r42_clk3v_out/killed_own_pids.txt`). The sibling `clk3t` runs the U21 reference screen at 5.2 ns (`~/r42_clk3t_out/tscr_base_p52`, same tile_screen_ports.tcl, same synth.dcp); I use it as the reference instead of repeating it.
- Next: converter (bits 20-21), gate results, tile synthesis with the bits.
