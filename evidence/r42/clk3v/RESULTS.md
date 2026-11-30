# R42 clk3v: the vector-FPU cones of the link-1c census (worker `clk3v`, branch `R42-clk3v`, base R42 955e0666)

Domains used in every number: **sim** = iverilog / Verilator on thor; **OOC** = Vivado 2023.2 out-of-context synthesis, place and route of one `tnca_tile` on the x86 host (pinned to SLR0, no shell, no other tile, 2.5 ns of delay on every port: `tools/r42/clk2/tile_screen_ports.tcl`), final-candidate parameters (CLKFIX 268435455, CLKFIX2 16327 for the reference); **census** = the routed link-1c image endpoint list (`evidence/r42/clk/link1c`); **derived** = arithmetic on recorded figures. No link, no card, no board number in this file.

(The result tables are filled in as the screens finish; see the end of this file for what is still running.)

## 1. What was built (all behind CLKFIX2 bits 16-23, default 0 = the shipped RTL cycle for cycle)

| bit | unit | change | cycles |
|---|---|---|---|
| 16 | vector FPU first FMA stage (`tnca_fmax_x1`, `tnca_vector_fpu` X1R, `tnca_fmax_fma` X1R) | the operand decode of every lane operand (hidden bit, zero / all-ones flags) and the multiplier operand registers are registered in front of the operand registers from their D inputs (the R stage's `of_v*`); lane controls are private copies of `x_fpctl`; private copies of the lane's operands; parallel exponent chain with the clamp behind the shifter; one four-way select behind the DSP48E2 pair instead of three selects in series | 0 |
| 17 | banked VRF operand fetch (`tnca_core`, `tnca_selcopy`) | every vector lane of the operand mux has its own copy of the response select (dont_touch LUT3 from the same three flops), instead of one net of 1026 loads | 0 |
| 18 | vector FPU (X1K, with bit 16) | the multiplier path's exponent sum registered in R; the unit-product path takes e_a - e_c (constants cancel) | 0 |
| 20 | vector FPU converters (`tnca_vector_fpu` CVTL) | private operand / mode / function registers for the float-to-float and int converters, loaded from the R stage's values; the converters' own output register (`cvt_q`) instead of the delay line's select; the result select picks it where `dly_v[1]` would have been read | 0 |
