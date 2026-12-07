#!/bin/bash
# the tiny-tier points that launch a GEMM template, single-core RTL (profile core-vrf-sync-v5-x8-g2c4-dp), pre-copy on (default) and off (TNCA_GEMM_PREPACK=0)
cd ~/r42/nt || exit 2
rm -rf python/tnca/data
source ~/tc_env/env.sh
export PYTHONPATH=$PWD:$PWD/python:$PWD/compiler/python:$PWD/tools/asm
PY=$HOME/tc_env/torchenv/bin/python
PTS="op.matmul/tiny/fp16-m16-k32-n16 op.linear/tiny/fp16-m16-k64-n64 op.gemv/tiny/fp16-k64-n64 op.bmm/tiny/fp16-b2-m16-k16-n16 model.mlp/tiny/fp16-t16-d64"
for arm in on off; do
  SET=""; [ $arm = off ] && SET="--set TNCA_GEMM_PREPACK=0"
  rm -f ~/r42/out/nt_tinysel_$arm.jsonl
  nice -n 19 $PY -m archbench.run --platform tnca --profile core-vrf-sync-v5-x8-g2c4-dp --point $PTS --jobs 1 $SET --out ~/r42/out/nt_tinysel_$arm.jsonl > ~/r42/nt_out/tinysel_$arm.log 2>&1
done
echo DONE
