#!/bin/bash
# gates_summary.sh   (thor) -- the clk3v gate comparisons as text: every `make core-run2` / `core-r42` log pair of ~/r42/clk3v_out against its reference, through tools/r42/clk2/gate_cmp.py --identical
O=$HOME/r42/clk3v_out; G=$HOME/r42/clk3v/tools/r42/clk2/gate_cmp.py
cmp() { # label ref cand
  echo "== $1: $2 vs $3"; python3 $G $O/$2.log $O/$3.log --identical 2>&1 | tail -2; echo "   exit=$?"; }
for t in core-run2 core-r42; do
  cmp "$t default-off identity (defaults)" ${t}_base ${t}_F_def
  cmp "$t image mask, bits 16-23 off (FMA_IMPL 465, CLKFIX 268435455, CLKFIX2 16327)" ${t}_base465 ${t}_F_m16327
  cmp "$t bits 16, 17, 20, 21 (CLKFIX2 3358663)" ${t}_base465 ${t}_F_b3358663
  cmp "$t bits 16, 17, 18, 20, 21 (CLKFIX2 3620807)" ${t}_base465 ${t}_F_b3620807
done
