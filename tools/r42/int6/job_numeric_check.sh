#!/bin/bash
# tools/r42/sdpa/numeric_check.py on the merged tree (15 shapes, eager CPU). Domain: CPU eager.
cd $HOME/r42/int6; source ~/tc_env/env.sh; export PYTHONPATH=$PWD/python:$PWD/compiler/python:$PWD/tools/asm
OMP_NUM_THREADS=4 nice -n 19 $HOME/tc_env/torchenv/bin/python tools/r42/sdpa/numeric_check.py > $HOME/r42/int6_out/numeric_check_cand.txt 2>&1
echo "numeric_check rc=$?" >> $HOME/r42/int6_out/numeric_check_cand.txt
