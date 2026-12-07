#!/bin/bash
# usage: nt_mc.sh TREE IMAGE(rel path) PROFILE OUTNAME POINT...   three-core board-top RTL stand-in (tools/r41/link_budget_rtl.py) at an image's geometry, one point after the other
TREE=$1; IMAGE=$2; PROFILE=$3; OUT=$4; shift 4
cd ~/r42/$TREE || exit 2
rm -rf python/tnca/data
source ~/tc_env/env.sh; export PYTHONPATH=$PWD:$PWD/tools/r42/nt:$PWD/python:$PWD/compiler/python:$PWD/tools/asm
export NT_POINTS=1
PY=$HOME/tc_env/torchenv/bin/python
D=~/r42/nt_out/mc/$OUT; mkdir -p $D
for p in "$@"; do f=$(echo $p | tr '/' '_'); [ -s $D/$f.jsonl ] && continue
  nice -n 19 $PY tools/r41/link_budget_rtl.py --point $p --out $D/$f.jsonl --image $IMAGE --profile $PROFILE --memory-bytes $((8<<20)) $MCSET > $D/$f.log 2>&1; echo "$p exit $?"; done
echo DONE
