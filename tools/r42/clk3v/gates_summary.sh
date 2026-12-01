#!/bin/bash
# gates_summary.sh   (thor) -- the clk3v gate comparisons as text: every `make core-run2` / `core-r42` log pair of ~/r42/clk3v_out (frozen RTL, tags G_*, see final_gates_G.sh) against its reference, through tools/r42/clk2/gate_cmp.py --identical
O=$HOME/r42/clk3v_out; G=$HOME/r42/clk3v/tools/r42/clk2/gate_cmp.py
cmp() { # label ref cand
  echo "== $1: $2 vs $3"; python3 $G $O/$2.log $O/$3.log --identical 2>&1 | tail -2; }
cmp "core-run2 default-off identity (defaults; reference = base tree 955e0666)" core-run2_base core-run2_G_def
cmp "core-r42  default-off identity (defaults; reference = base tree 955e0666)" core-r42_base core-r42_G_def
for t in core-run2 core-r42; do
  cmp "$t image mask, bits 16-23 off (FMA_IMPL 465, CLKFIX 268435455, CLKFIX2 16327; reference = base tree)" ${t}_base465 ${t}_G_m16327
  cmp "$t bits 16, 17, 20, 21 (CLKFIX2 3358663)" ${t}_base465 ${t}_G_b3358663
  cmp "$t bits 16, 17, 18, 20, 21 (CLKFIX2 3620807)" ${t}_base465 ${t}_G_b3620807
done
cmp "core-run2 bits 16, 17, 19, 20, 21 (CLKFIX2 3882951)" core-run2_base465 core-run2_G_b3882951
cmp "core-run2 bits 16-21 (CLKFIX2 4145095)" core-run2_base465 core-run2_G_b4145095
cmp "core-run2 VRF_FWD 1: bits off (16327) vs bits 16, 17, 20, 21 (3358663)" core-run2_G_fwd16327 core-run2_G_fwd3358663
