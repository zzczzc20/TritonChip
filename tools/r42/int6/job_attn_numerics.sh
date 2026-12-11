#!/bin/bash
cd $HOME/r42/int6; source ~/tc_env/env.sh; export PYTHONPATH=$PWD:$PWD/python:$PWD/compiler/python:$PWD/tools/asm
export OMP_NUM_THREADS=4 NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
nice -n 19 $HOME/tc_env/torchenv/bin/python tools/r42/int6/attn_numerics.py --out $HOME/r42/int6_out/attn_numerics.json > $HOME/r42/int6_out/attn_numerics.txt 2>&1
echo "attn_numerics rc=$?" >> $HOME/r42/int6_out/attn_numerics.txt
