#!/bin/bash
# usage: start_audit.sh cand|base   (on thor)  Starts, detached, the 145-point compile-only audit of one tree (board native path,
# tools/r42/int5/audit145.py unchanged) and records the pid. Own torch extension dir per tree.
W=$1
case $W in cand) TREE=$HOME/r42/int6; LAB=cand_a57ac541;; base) TREE=$HOME/r42/int6_base; LAB=base_c5_348da550;; *) exit 2;; esac
OUT=$HOME/r42/int6_out/audit_$W
mkdir -p $OUT $HOME/r42/int6_out/torch_ext_$W
cd $TREE || exit 2
rm -rf python/tnca/data
source ~/tc_env/env.sh
export PYTHONPATH=$PWD/python:$PWD/compiler/python:$PWD/tools/asm
nohup nice -n 19 $HOME/tc_env/torchenv/bin/python tools/r42/int5/audit145.py run --source-root $TREE \
  --ids $HOME/r42/int6_out/in/ids145_ordered.txt --label $LAB --out $OUT --jobs 1 --resume \
  --torch-extensions-dir $HOME/r42/int6_out/torch_ext_$W > $OUT/audit.log 2>&1 &
echo $! > $OUT/audit.pid
echo started audit $W pid $(cat $OUT/audit.pid)
