#!/bin/bash
# usage: nt_dump.sh TREE OUTDIRNAME point...   (compile-only kernel dumps of probe or suite points; ~/r42/nt_out/dump/OUTDIRNAME/<point>/)
TREE=$1; OUT=$2; shift 2
cd ~/r42/$TREE || exit 2
rm -rf python/tnca/data
source ~/tc_env/env.sh
export PYTHONPATH=$PWD:$PWD/tools/r42/nt:$PWD/python:$PWD/compiler/python:$PWD/tools/asm
export NT_POINTS=1
PY=$HOME/tc_env/torchenv/bin/python
for p in "$@"; do
  f=$(echo $p | tr '/' '_')
  d=$HOME/r42/nt_out/dump/$OUT/$f; rm -rf $d; mkdir -p $d
  TNCA_KERNEL_DUMP=1 TNCA_DUMP_DIR=$d nice -n 19 $PY -m archbench.run --platform tnca --profile core-vrf-sync-v5-x8-g2c4-dp --point $p --compile-only --jobs 1 --out $d/rec.jsonl > $d/run.log 2>&1
  echo "$p exit $? $(ls $d | tr '\n' ' ')"
done
