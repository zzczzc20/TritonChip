#!/bin/bash
# one_dump.sh TREE OUTDIR POINT...  fresh compile-only dump of the named points (own cache dir per point)
TREE=$HOME/r42/$1; O=$HOME/r42/tiny_out/$2; shift 2
cd $TREE; rm -rf python/tnca/data; source ~/tc_env/env.sh
export PYTHONPATH=$PWD/python:$PWD/compiler/python:$PWD/tools/asm PYTHONDONTWRITEBYTECODE=1
PY=$HOME/tc_env/torchenv/bin/python
mkdir -p $O
for ID in "$@"; do tag=$(echo $ID | tr "/" "_"); rm -rf $O/$tag; mkdir -p $O/$tag
  TNCA_COMPILE_CACHE_DIR=$O/cache_$tag TNCA_KERNEL_DUMP=1 TNCA_DUMP_DIR=$O/$tag nice -n 19 $PY -m archbench.run --platform tnca --profile core-vrf-sync-v5-x8-g2c4-dp --point $ID --compile-only --out $O/$tag/cov.jsonl > $O/$tag/log 2>&1
done; echo DONE
