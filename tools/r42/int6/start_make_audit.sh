#!/bin/bash
# usage: start_make_audit.sh   (on thor)   Starts, detached, `make compiler` on the candidate tree and records the pid.
# Domain of everything started from here: compile-only / static (make compiler = unit tests, no hardware, no simulator).
OUT=$HOME/r42/int6_out
mkdir -p $OUT
cd $HOME/r42/int6 || exit 2
rm -rf python/tnca/data
source ~/tc_env/env.sh
export PYTHONPATH=$PWD/python:$PWD/compiler/python:$PWD/tools/asm
nohup nice -n 19 make compiler TORCH_PYTHON=$TORCH_PYTHON TRITON_PYTHON=$TORCH_PYTHON > $OUT/make_compiler_cand.log 2>&1 &
echo $! > $OUT/make_compiler_cand.pid
echo started make pid $(cat $OUT/make_compiler_cand.pid)
