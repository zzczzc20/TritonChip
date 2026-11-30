#!/bin/bash
# core_gates.sh TAG TREE OUTDIR "make-args" TARGETS...   (thor, one process, nice 19) -- `make BUILD=sim/build_<TAG>_<target> <target> <make-args>` in TREE for each target; log in OUTDIR/<target>_<TAG>.log (EXIT= at the end)
TAG=$1; T=$2; O=$3; ARGS=$4; shift 4
mkdir -p $O; source ~/tc_env/env.sh >/dev/null 2>&1
for tgt in "$@"; do
  ( cd $T && nice -n 19 make BUILD=sim/build_${TAG}_$tgt $tgt $ARGS > $O/${tgt}_$TAG.log 2>&1; echo "EXIT=$?" >> $O/${tgt}_$TAG.log )
done
echo "CORE_GATES_DONE $TAG" >> $O/done_$TAG.txt
