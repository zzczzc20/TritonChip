#!/bin/bash
# gates_final.sh TREE  (GB10, one process at a time) -- the gates of the union head after the merge of R42-clk bits 14-18:
#   gates_cand.sh (default identity against the base logs, bit 12 v1 vs v2, all-bits cand_Z / cand_A on core-run2 and core-r42),
#   2x2 top programs (t10_mesh, t24_amo_mesh) at CLKFIX 0 / 268435455 with CLKFIX2 top-level bits (10, 11, 13) and the DCO bench (real TMU writes) likewise.
U=$1; O=${GOUT:-$HOME/r42/clk2_out/gF3}; mkdir -p $O
bash $U/tools/r42/clk2/gates_cand.sh $U $O/cand > $O/cand.log 2>&1
TOP_CLKFIX=0 TOP_MASKS="0 8192 15360" bash $U/tools/r42/clk2/gates_top.sh $U $O/top0 > $O/top0.log 2>&1
TOP_CLKFIX=268435455 TOP_MASKS="0 15360" bash $U/tools/r42/clk2/gates_top.sh $U $O/top1 > $O/top1.log 2>&1
DCO_CLKFIX=0 DCO_MASKS="0 8192 15360" bash $U/tools/r42/clk2/dco_bits.sh $U $O/dco0 > $O/dco0.log 2>&1
DCO_CLKFIX=268435455 DCO_MASKS="15360" bash $U/tools/r42/clk2/dco_bits.sh $U $O/dco1 > $O/dco1.log 2>&1
echo FINAL_GATES_DONE > $O/done.txt
