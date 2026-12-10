#!/bin/bash
# usage: sim_points.sh TREEDIR OUTDIR LISTFILE [PROXYTREE]
# One archbench.run per point of LISTFILE (one id per line), sequentially, on the single-core RTL simulator (profile
# core-vrf-sync-v5-x8-g2c4-dp, default knobs), records to OUTDIR/<id with / -> _>.jsonl. archbench, tnca and the compiler come from
# TREEDIR; the runner script (tools/r42/fp8/run_with_proxies.py: it also registers the FP8 measurement proxies, which are not in any
# suite) comes from PROXYTREE (default TREEDIR) so that the 6feda543 tree, which lacks it, is run by the same script. Domain: sim.
TREE=$1; OUT=$2; LIST=$3; PT=${4:-$1}
# WAITPID=<pid>: start only after that process (an earlier point of this tree still running) has ended
[ -n "$WAITPID" ] && while kill -0 $WAITPID 2>/dev/null; do sleep 20; done
cd $TREE || exit 2
rm -rf python/tnca/data
source ~/tc_env/env.sh
export PYTHONPATH=$PWD:$PWD/python:$PWD/compiler/python:$PWD/tools/asm
PY=$HOME/tc_env/torchenv/bin/python
$PY -c "import tnca,tnca_cc,tnca_asm;print('tnca from',tnca.__file__,tnca_cc.__file__,tnca_asm.__file__)"
mkdir -p $OUT
while read -r ID; do
  [ -z "$ID" ] && continue
  TAG=$(echo "$ID" | tr '/' '_')
  rm -f $OUT/$TAG.jsonl
  S0=$(date +%s)
  nice -n 19 $PY $PT/tools/r42/fp8/run_with_proxies.py --platform tnca --profile core-vrf-sync-v5-x8-g2c4-dp --point "$ID" --jobs 1 \
     --out $OUT/$TAG.jsonl > $OUT/$TAG.log 2>&1
  echo "$ID rc=$? wall=$(( $(date +%s) - S0 ))s"
done < $LIST
echo DONE
