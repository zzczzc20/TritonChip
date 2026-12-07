#!/bin/bash
# usage: tiny_runlist.sh TREE_NAME OUTNAME POINT...   ArchBench points one after another (--jobs 1) on the single-core RTL stand-in
# (profile core-vrf-sync-v5-x8-g2c4-dp, default knobs, nice 19). Records -> ~/r42/tiny_out/OUTNAME.jsonl, per-point logs beside it.
TREE=$HOME/r42/$1; OUT=$2; shift 2
cd $TREE || exit 2
rm -rf python/tnca/data
source ~/tc_env/env.sh
export PYTHONPATH=$PWD/python:$PWD/compiler/python:$PWD/tools/asm PYTHONDONTWRITEBYTECODE=1
PY=$HOME/tc_env/torchenv/bin/python
mkdir -p ~/r42/tiny_out
rm -f ~/r42/tiny_out/$OUT.jsonl
nice -n 19 $PY -m archbench.run --platform tnca --profile core-vrf-sync-v5-x8-g2c4-dp --jobs 1 --out ~/r42/tiny_out/$OUT.jsonl --point "$@"
echo DONE $?
