#!/bin/bash
# usage: tiny_dump_points.sh TREE_NAME OUTNAME [TIER]   one compile-only dump directory per point (kernel names repeat across points),
# default tier tiny: ~/r42/tiny_out/pd_<OUTNAME>/<point tag>/<kernel>/{*.s,*.hex,...}; one job at a time.
TREE=$HOME/r42/$1; OUT=$2; TIER=${3:-tiny}
cd $TREE || exit 2
rm -rf python/tnca/data
source ~/tc_env/env.sh
export PYTHONPATH=$PWD/python:$PWD/compiler/python:$PWD/tools/asm PYTHONDONTWRITEBYTECODE=1
PY=$HOME/tc_env/torchenv/bin/python
O=$HOME/r42/tiny_out/pd_$OUT; rm -rf $O; mkdir -p $O
IDS=$($PY -c "
from archbench import registry
for p in registry.points(tier='$TIER'): print(p.id)
")
for ID in $IDS; do
  tag=$(echo $ID | tr '/' '_'); mkdir -p $O/$tag
  TNCA_COMPILE_CACHE_DIR=$O/cache_$tag TNCA_KERNEL_DUMP=1 TNCA_DUMP_DIR=$O/$tag nice -n 19 $PY -m archbench.run --platform tnca --profile core-vrf-sync-v5-x8-g2c4-dp --point $ID --compile-only --out $O/$tag/cov.jsonl > $O/$tag/log 2>&1
done
echo DONE
