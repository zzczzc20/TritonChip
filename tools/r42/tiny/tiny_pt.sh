#!/bin/bash
# usage: tiny_pt.sh TREE_NAME OUTNAME POINT [VAR=VAL ...]
# One ArchBench point on the probed single-core device (domain: sim): +tprobe event file, perf counters (--counters), kernel dump incl. .s/.hex.
# Needs ~/r42/tiny_out/probe/device.vvp from tiny_mkprobe.sh. Everything under ~/r42/tiny_out/<OUTNAME>/.
TREE=$HOME/r42/$1; OUT=$2; POINT=$3; shift 3
for kv in "$@"; do export "$kv"; done
cd $TREE || exit 2
rm -rf python/tnca/data
source ~/tc_env/env.sh
export PYTHONPATH=$PWD/python:$PWD/compiler/python:$PWD/tools/asm PYTHONDONTWRITEBYTECODE=1
PY=$HOME/tc_env/torchenv/bin/python
PROFILE=${PROFILE:-core-vrf-sync-v5-x8-g2c4-dp}
O=$HOME/r42/tiny_out/$OUT; mkdir -p $O
tag=$(echo $POINT | tr '/' '_')
rm -rf $O/$tag.* $O/dump_$tag; mkdir -p $O/dump_$tag
export TNCA_KERNEL_DUMP=1 TNCA_DUMP_DIR=$O/dump_$tag
export TNCA_DEVICE=$HOME/r42/tiny_out/probe/device.vvp
export TNCA_DEVICE_PLUSARGS="+tprobe=$O/$tag.probe"
nice -n 19 $PY -m archbench.run --platform tnca --profile $PROFILE --point $POINT --counters --out $O/$tag.jsonl > $O/$tag.log 2>&1
echo DONE $? >> $O/$tag.log
