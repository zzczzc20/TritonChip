# R42 joint2: merged clk3v + clk3t tile screens (OOC routed, 5.2 ns, 2.5 ns on every tile port)

Domain: OOC routed tile screen (one tnca_tile, no shell / other tiles / SLR crossing), the tile generics of the workers' U21 / vC / t1 runs (no TENSOR_LINE_HALF / MAC_F32), CLKFIX 268435455.
Not a board or image number.

`tscr_j1_p52` = CLKFIX2 2134065095 = 16327 + bits 16, 17, 20, 21 (clk3v) + bits 24..30 (clk3t). Synthesis `j1_syn`: 241,388 CLB LUT / 90,971 FF / 265 DSP48E2 (11 min).

| quantity | base (final candidate) | clk3t alone | clk3v alone | joint (J1) |
|---|---|---|---|---|
| WNS / TNS (ns) | -0.805 / -3321.7 | -0.798 / -3323.2 | -0.689 / -1836.3 | -0.700 / -1542.5 |
| failing endpoints | 11,394 of 249,243 | 11,370 of 250,167 | 8,644 of 254,677 | 9,186 of 254,534 |
| longest routed path, all (ns) | 6.00 | 6.00 | 5.89 | 5.90 |
| longest routed path, reg -> reg (ns) | 6.00 | 6.00 | 5.79 | 5.79 |
| u_txf endpoints failing | 2,148 | 2,466 | 1,743 | 970 |
| u_txf endpoints with a path above 5.6 ns | 372 | 689 | 241 | 16 |
| CLB LUT / FF / DSP (routed) | 244,283 / 86,768 / 269 | 245,183 / 86,752 / 265 | 240,281 / 90,788 / 269 | 241,274 / 90,745 / 265 |

Reading (`wall_j1.md`, made with `tools/r42/joint2/wall.py`): endpoints with a path above 5.6 ns fall from about 3,500 (base) to about 800 (joint); about 480 of those are the screen's own artifact (combinational host_wdata / host_addr / host_be -> l_in_flit
port-to-port paths, 3-5 logic levels, with 2.5 ns of artificial delay on both ports), about 320 are register-to-register (core own 144, vFPU 58, VRF 34, home pipe 26, matrix 19, LSU 18, transfer engine 16). Nothing is above 5.9 ns except the port-to-port family;
the longest register-to-register path is 5.79 ns. The two workers' cones are gone from the top of the list; what remains is a broad band of paths between 5.2 and 5.6 ns (9,186 failing at 5.2 ns).
