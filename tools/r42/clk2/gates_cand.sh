#!/bin/bash
# gates_cand.sh UNION_TREE OUTDIR  (GB10, one process at a time, nice 19) -- the candidate gates of R42-union:
#   1. default-off identity of the union head (CLKFIX 0, CLKFIX2 0) against the base logs (core-run2, core-r42), every program PASS, cycles identical;
#   2. all-bits runs, FMA_IMPL 465: cand_Z (CLKFIX 268435455 = R42-clk bits 0-27, CLKFIX2 32711 = Z set + bits 10-14) and cand_A (268435455, 31999) on core-run2 and core-r42, every program PASS;
#   3. cycles of 2. against the FMA_IMPL 465 control of the same tree at CLKFIX/CLKFIX2 0 (core-run2 only).
U=$1; OUT=$2; mkdir -p $OUT
source ~/tc_env/env.sh
BASELOGS=$HOME/r42/clk2_out/gU
run() { tag=$1; tgt=$2; shift 2; ( cd $U && nice -n 19 make BUILD=sim/build_cand_$tag $tgt "$@" > $OUT/${tgt}_$tag.log 2>&1; echo "EXIT=$?" >> $OUT/${tgt}_$tag.log ); }
cmp() { python3 $U/tools/r42/clk2/gate_cmp.py "$@"; }
for tgt in core-run2 core-r42; do
  run def $tgt
  cmp $BASELOGS/${tgt}_base.log $OUT/${tgt}_def.log --identical > $OUT/identity_${tgt}.txt 2>&1; echo "identity exit=$?" >> $OUT/identity_${tgt}.txt
done
run c465 core-run2 R41_RUN2_FMA_IMPL=465
# bit 12 with the lane shift behind the stage (v2) must give the cycles of the first version (gB12/m4096.log)
run b12 core-run2 R41_RUN2_FMA_IMPL=465 R42_CLKFIX2=4096
cmp $HOME/r42/clk2_out/gB12/m4096.log $OUT/core-run2_b12.log --identical > $OUT/identity_b12_v1_v2.txt 2>&1; echo "identity exit=$?" >> $OUT/identity_b12_v1_v2.txt
run candZ core-run2 R41_RUN2_FMA_IMPL=465 R42_CLKFIX=268435455 R42_CLKFIX2=32711
cmp $OUT/core-run2_c465.log $OUT/core-run2_candZ.log > $OUT/cmp_core-run2_candZ.txt 2>&1
run candA core-run2 R41_RUN2_FMA_IMPL=465 R42_CLKFIX=268435455 R42_CLKFIX2=31999
cmp $OUT/core-run2_c465.log $OUT/core-run2_candA.log > $OUT/cmp_core-run2_candA.txt 2>&1
run candZ core-r42 R41_RUN2_FMA_IMPL=465 R42_CLKFIX=268435455 R42_CLKFIX2=32711
run candA core-r42 R41_RUN2_FMA_IMPL=465 R42_CLKFIX=268435455 R42_CLKFIX2=31999
echo CAND_GATES_DONE >> $OUT/done.txt
