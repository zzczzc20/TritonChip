#!/bin/bash
cd ~/r42/nt_out
for id in model.mlp/large/fp16-t256-d1024 model.gpt2_block/large/fp16-d1024-h16-b1-s256; do
  n=$(echo $id | tr '/' '_' | tr -d '.')
  TENV="TNCA_GEMM_PREPACK=0" JOBS=1 ./nt_tlm.sh nt $HOME/r42/nt_out/cfg/l2.cfg comp_${n}_nt $id
  JOBS=1 ./nt_tlm.sh nt $HOME/r42/nt_out/cfg/l2.cfg comp_${n}_pp $id
done
echo ALLDONE
