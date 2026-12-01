#!/bin/bash
# gates_thor.sh PHASE   (thor, nice 19; trees ~/r42/clk3v = this branch, ~/r42/clk3v_base = R42 955e0666; outputs ~/r42/clk3v_out) -- the clk3v gates
#   base:    core-run2 / core-r42 of the base tree at the defaults and at the image mask (FMA_IMPL 465, CLKFIX 268435455, CLKFIX2 16327)
#   def:     the same two targets of this tree at the defaults (identity against the base)
#   img:     this tree at the image mask with CLKFIX2 = 16327 (bits off), 212935 (+16, 17), 1261511 (+16, 17, 20), 1523655 (+16, 17, 18, 20)
#   compare: tools/r42/clk2/gate_cmp.py <ref log> <cand log> --identical
PH=$1; O=$HOME/r42/clk3v_out; mkdir -p $O
source ~/tc_env/env.sh
run() { # tree tag target [make args]
  t=$1; tag=$2; tgt=$3; shift 3
  ( cd $t && nice -n 19 make BUILD=sim/build_$tag $tgt "$@" > $O/${tgt}_$tag.log 2>&1; echo "EXIT=$?" >> $O/${tgt}_$tag.log )
}
IMG="R41_RUN2_FMA_IMPL=465 R42_CLKFIX=268435455"
case $PH in
 base) for g in core-run2 core-r42; do run $HOME/r42/clk3v_base base $g; run $HOME/r42/clk3v_base base465 $g $IMG R42_CLKFIX2=16327; done ;;
 def)  for g in core-run2 core-r42; do run $HOME/r42/clk3v def $g; done ;;
 img)  for m in 16327 212935 1261511 1523655; do for g in core-run2 core-r42; do run $HOME/r42/clk3v m$m $g $IMG R42_CLKFIX2=$m; done; done ;;
 compare) for g in core-run2 core-r42; do
            python3 $HOME/r42/clk3v/tools/r42/clk2/gate_cmp.py $O/${g}_base.log $O/${g}_def.log --identical > $O/identity_${g}_def.txt 2>&1; echo "exit=$?" >> $O/identity_${g}_def.txt
            for m in 16327 212935 1261511 1523655; do python3 $HOME/r42/clk3v/tools/r42/clk2/gate_cmp.py $O/${g}_base465.log $O/${g}_m$m.log --identical > $O/identity_${g}_m$m.txt 2>&1; echo "exit=$?" >> $O/identity_${g}_m$m.txt; done
          done ;;
esac
