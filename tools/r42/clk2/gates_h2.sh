#!/bin/bash
# gates_h2.sh UNION_TREE OUTDIR (GB10) -- gates of the union head with CLKFIX2 bit 14 (transfer request skid) merged: default-off identity of core-run2 / core-r42 against the base logs and
# the candidate with bit 14 (CLKFIX 1048575, CLKFIX2 16327 + 16384 = 32711) on core-run2 and core-r42, every program PASS.
U=$1; OUT=$2; mkdir -p $OUT
source ~/tc_env/env.sh
BASELOGS=$HOME/r42/clk2_out/gU
run() { tag=$1; tgt=$2; shift 2; ( cd $U && nice -n 19 make BUILD=sim/build_h2_$tag $tgt "$@" > $OUT/${tgt}_$tag.log 2>&1; echo "EXIT=$?" >> $OUT/${tgt}_$tag.log ); }
for tgt in core-run2 core-r42; do
  run def $tgt
  python3 $U/tools/r42/clk2/gate_cmp.py $BASELOGS/${tgt}_base.log $OUT/${tgt}_def.log --identical > $OUT/identity_${tgt}.txt 2>&1; echo "identity exit=$?" >> $OUT/identity_${tgt}.txt
done
run candZ14 core-run2 R41_RUN2_FMA_IMPL=465 R42_CLKFIX=1048575 R42_CLKFIX2=32711
run candZ14 core-r42 R41_RUN2_FMA_IMPL=465 R42_CLKFIX=1048575 R42_CLKFIX2=32711
echo H2_GATES_DONE >> $OUT/done.txt
