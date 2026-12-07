#!/bin/bash
# usage: audit.sh TREE ARMNAME IDFILE JOBS [ENV=VAL ...]   compile-only kernel dumps of every point of IDFILE into ~/r42/fp8_out/audit/ARMNAME/<point>/
# (one process per point, private compile caches so that no kernel is a cache hit), then sha256 of every .s -> ~/r42/fp8_out/audit/ARMNAME.sha256
# (same layout as the audit of the nt worker, evidence/r42/nt/audit_pp_off.sha256.gz, so the two can be compared by path). Domain: static (assembly).
TREE=$1; ARM=$2; IDS=$3; JOBS=$4; shift 4
cd ~/r42/$TREE || exit 2
rm -rf python/tnca/data
source ~/tc_env/env.sh
export PYTHONPATH=$PWD:$PWD/python:$PWD/compiler/python:$PWD/tools/asm
for kv in "$@"; do export "$kv"; done
PY=$HOME/tc_env/torchenv/bin/python
OUT=$HOME/r42/fp8_out/audit/$ARM; rm -rf $OUT; mkdir -p $OUT
run1() { p=$1; f=$(echo $p | tr '/' '_'); d=$OUT/$f; mkdir -p $d/cc $d/tr $d/ind
  TNCA_COMPILE_CACHE_DIR=$d/cc TRITON_CACHE_DIR=$d/tr TORCHINDUCTOR_CACHE_DIR=$d/ind TNCA_KERNEL_DUMP=1 TNCA_DUMP_DIR=$d nice -n 19 $PY tools/r42/fp8/run_with_proxies.py --platform tnca --profile core-vrf-sync-v5-x8-g2c4-dp --point $p --compile-only --jobs 1 --out $d/rec.jsonl > $d/run.log 2>&1; echo "$p exit $?"; for f in $(find $d/tr -name '*.tnca' 2>/dev/null); do python3 $HOME/r42/$TREE/tools/r42/fp8/prov.py $f schedule_slack schedule_estimate rctx_spmd opt_value_numbering schedule_fallback > $d/prov_$(basename $f .tnca).txt 2>&1; done
  rm -rf $d/cc $d/tr $d/ind; }
export -f run1; export OUT PY TREE
cat $IDS | xargs -P $JOBS -I{} bash -c 'run1 {}'
(cd $OUT; find . -name "*.s" | sort | xargs sha256sum > ../$ARM.sha256)
echo DONE
