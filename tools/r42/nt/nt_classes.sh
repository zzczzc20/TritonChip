#!/bin/bash
# DSE-rule proxy classes: NT (TNCA_GEMM_PREPACK=0) and prepack (default) on the l2 config, one after the other
cd ~/r42/nt_out
CFG=${CFG:-$HOME/r42/nt_out/cfg/l2.cfg}; TAG=${TAG:-l2}
for sh in "512 1024 1024" "512 2048 512" "512 4096 256" "512 8192 128" "2048 2048 512"; do
  set -- $sh; id=op.linearnb/large/fp16-m$1-k$2-n$3; t=cls_${TAG}_m$1_k$2_n$3
  TENV="TNCA_GEMM_PREPACK=0" JOBS=1 ./nt_tlm.sh nt $CFG ${t}_nt $id
  JOBS=1 ./nt_tlm.sh nt $CFG ${t}_pp $id
done
echo ALLDONE
