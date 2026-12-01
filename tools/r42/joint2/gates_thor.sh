#!/bin/bash
# gates_thor.sh PHASE   (thor, nice 19; tree ~/r42/joint2 = the merged R42 (clk3v + clk3t); outputs ~/r42/joint2_out) -- joint gates of the merged tree
#   def:  core-run2 / core-r42 at the defaults                                  (identity against the base 955e0666, logs ~/r42/clk3v_out/*_base.log)
#   j1:   image mask FMA_IMPL 465, CLKFIX 268435455, CLKFIX2 2134065095 = 16327 + bits 16,17,20,21 + 24..30     (identity against *_base465.log)
#   j2:   the same with bits 18, 19 added: CLKFIX2 2134851527
#   top:  2x2 top bench at the image parameters (tools/r42/clk3v/run_top_img.sh with the joint masks)
#   compare: tools/r42/clk2/gate_cmp.py --identical for every pair
PH=$1; O=$HOME/r42/joint2_out; B=$HOME/r42/clk3v_out; T=$HOME/r42/joint2; mkdir -p $O
source ~/tc_env/env.sh
run() { tag=$1; tgt=$2; shift 2
  ( cd $T && nice -n 19 make BUILD=sim/build_$tag $tgt "$@" > $O/${tgt}_$tag.log 2>&1; echo "EXIT=$?" >> $O/${tgt}_$tag.log ); }
IMG="R41_RUN2_FMA_IMPL=465 R42_CLKFIX=268435455"
case $PH in
 def) for g in core-run2 core-r42; do run def $g; done ;;
 j1)  for g in core-run2 core-r42; do run j1 $g $IMG R42_CLKFIX2=2134065095; done ;;
 j2)  for g in core-run2 core-r42; do run j2 $g $IMG R42_CLKFIX2=2134851527; done ;;
 compare) for g in core-run2 core-r42; do
    python3 $T/tools/r42/clk2/gate_cmp.py $B/${g}_base.log $O/${g}_def.log --identical > $O/identity_${g}_def.txt 2>&1; echo "exit=$?" >> $O/identity_${g}_def.txt
    for m in j1 j2; do python3 $T/tools/r42/clk2/gate_cmp.py $B/${g}_base465.log $O/${g}_$m.log --identical > $O/identity_${g}_$m.txt 2>&1; echo "exit=$?" >> $O/identity_${g}_$m.txt; done
  done; tail -n 3 $O/identity_*.txt ;;
esac
