#!/bin/bash
# gates_thor.sh PHASE UNION_TREE BASE_TREE OUTDIR  (thor, one process per phase, nice 19; GB10 was unreachable) -- the gates of the union head, same content as gates_cand.sh / gates_final.sh:
#   base:    core-run2 and core-r42 of the base tree (origin/R42 sources), the references of the identity check
#   union:   default-off core-run2 / core-r42 of the union head; candidate cand_Z (CLKFIX 268435455 = R42-clk bits 0-27, CLKFIX2 32711 = Z + bits 10-14 and 16327 = Z + 10-13) and cand_A (31999), FMA_IMPL 465
#   top:     2x2 top programs and the DCO bench at CLKFIX 0 / 268435455 with the top-level CLKFIX2 bits
#   cmp:     identity and cycle comparisons once base and union are done
PH=$1; U=$2; B=$3; O=$4; mkdir -p $O
source ~/tc_env/env.sh
mk() { t=$1; tag=$2; tgt=$3; shift 3; ( cd $t && nice -n 19 make BUILD=sim/build_$tag $tgt "$@" > $O/${tgt}_$tag.log 2>&1; echo "EXIT=$?" >> $O/${tgt}_$tag.log ); }
case $PH in
 base)  mk $B base core-run2; mk $B base core-r42; echo BASE_DONE > $O/base.done ;;
 union) mk $U def core-run2; mk $U def core-r42
        mk $U c465 core-run2 R41_RUN2_FMA_IMPL=465
        mk $U candZ core-run2 R41_RUN2_FMA_IMPL=465 R42_CLKFIX=268435455 R42_CLKFIX2=32711
        mk $U candZ core-r42 R41_RUN2_FMA_IMPL=465 R42_CLKFIX=268435455 R42_CLKFIX2=32711
        mk $U candZ13 core-run2 R41_RUN2_FMA_IMPL=465 R42_CLKFIX=268435455 R42_CLKFIX2=16327
        mk $U candA core-run2 R41_RUN2_FMA_IMPL=465 R42_CLKFIX=268435455 R42_CLKFIX2=31999
        echo UNION_DONE > $O/union.done ;;
 top)   TOP_CLKFIX=0 TOP_MASKS="0 8192 15360" bash $U/tools/r42/clk2/gates_top.sh $U $O/top0 > $O/top0.log 2>&1
        TOP_CLKFIX=268435455 TOP_MASKS="0 15360" bash $U/tools/r42/clk2/gates_top.sh $U $O/top1 > $O/top1.log 2>&1
        DCO_CLKFIX=0 DCO_MASKS="0 8192 15360" bash $U/tools/r42/clk2/dco_bits.sh $U $O/dco0 > $O/dco0.log 2>&1
        DCO_CLKFIX=268435455 DCO_MASKS="15360" bash $U/tools/r42/clk2/dco_bits.sh $U $O/dco1 > $O/dco1.log 2>&1
        echo TOP_DONE > $O/top.done ;;
 cmp)   while [ ! -f $O/base.done ] || [ ! -f $O/union.done ]; do sleep 60; done
        for t in core-run2 core-r42; do python3 $U/tools/r42/clk2/gate_cmp.py $O/${t}_base.log $O/${t}_def.log --identical > $O/identity_$t.txt 2>&1; echo "identity exit=$?" >> $O/identity_$t.txt; done
        for m in candZ candZ13 candA; do python3 $U/tools/r42/clk2/gate_cmp.py $O/core-run2_c465.log $O/core-run2_$m.log > $O/cmp_core-run2_$m.txt 2>&1; done
        echo CMP_DONE > $O/cmp.done ;;
esac
