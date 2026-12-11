#!/bin/bash
# usage: sim_worker.sh WORKERNAME [WAITPID]   (on thor, one background worker = one process slot)
# Pops "ARM POINT_ID" lines from ~/r42/int6_out/queue.txt (atomic, flock) and runs each point on the single-core RTL simulator
# (profile core-vrf-sync-v5-x8-g2c4-dp, default knobs, CPU-tensor path, one process per point) with PRIVATE compile caches.
# ARM cand = ~/r42/int6 (R42 a57ac541), base = ~/r42/int6_base (C5 348da550). The runner script (it also registers the FP8
# measurement proxies, absent from every suite) is the candidate's tools/r42/fp8/run_with_proxies.py for BOTH arms.
# Output: ~/r42/int6_out/sim_<arm>/<id with / -> _>.jsonl and .log; ~/r42/int6_out/sim_done.log gets one line per finished job.
# WAITPID: start only after that process (an audit of mine) has ended: never more than 2 of my processes on thor.
# Domain: sim (single-core RTL stand-in).
W=$1; WAITPID=$2
O=$HOME/r42/int6_out
Q=$O/queue.txt
[ -n "$WAITPID" ] && while kill -0 $WAITPID 2>/dev/null; do sleep 20; done
source ~/tc_env/env.sh
PY=$HOME/tc_env/torchenv/bin/python
RUNNER_FP8=$HOME/r42/int6/tools/r42/fp8/run_with_proxies.py
RUNNER_LAYER=$HOME/r42/int6/tools/r42/int6/run_with_layer_proxies.py     # the reduced FP8 layer proxies (ids with -h128)
while true; do
  LINE=$(flock $Q.lock bash -c 'l=$(head -n1 "$0"); [ -n "$l" ] && sed -i 1d "$0"; echo "$l"' $Q)
  [ -z "$LINE" ] && break
  ARM=${LINE%% *}; ID=${LINE#* }
  if [ "$ARM" = job ]; then   # "job NAME": run tools/r42/int6/job_NAME.sh (static / CPU-eager jobs share the two process slots)
    echo "$(date +%H:%M:%S) $W start job $ID" >> $O/sim_done.log; S0=$(date +%s)
    bash $HOME/r42/int6/tools/r42/int6/job_$ID.sh; echo "$(date +%H:%M:%S) $W done job $ID rc=$? wall=$(( $(date +%s) - S0 ))s" >> $O/sim_done.log
    continue
  fi
  case $ARM in cand) TREE=$HOME/r42/int6;; base) TREE=$HOME/r42/int6_base;; *) echo "bad arm $LINE" >> $O/sim_done.log; continue;; esac
  TAG=$(echo "$ID" | tr '/' '_')
  case $ID in *-h128) RUNNER=$RUNNER_LAYER;; *) RUNNER=$RUNNER_FP8;; esac
  RD=$O/simrun/${ARM}_$TAG
  rm -rf $RD; mkdir -p $RD $O/sim_$ARM
  cd $TREE || exit 2
  rm -rf python/tnca/data
  export PYTHONPATH=$PWD:$PWD/python:$PWD/compiler/python:$PWD/tools/asm
  export TNCA_COMPILE_CACHE_DIR=$RD/cc TRITON_CACHE_DIR=$RD/tr TORCHINDUCTOR_CACHE_DIR=$RD/ind TMPDIR=$RD
  mkdir -p $RD/cc $RD/tr $RD/ind
  rm -f $O/sim_$ARM/$TAG.jsonl
  S0=$(date +%s)
  echo "$(date +%H:%M:%S) $W start $ARM $ID" >> $O/sim_done.log
  nice -n 19 $PY $RUNNER --platform tnca --profile core-vrf-sync-v5-x8-g2c4-dp --point "$ID" --jobs 1 \
     --out $O/sim_$ARM/$TAG.jsonl > $O/sim_$ARM/$TAG.log 2>&1
  RC=$?
  echo "$(date +%H:%M:%S) $W done $ARM $ID rc=$RC wall=$(( $(date +%s) - S0 ))s" >> $O/sim_done.log
  rm -rf $RD
done
echo "$(date +%H:%M:%S) $W queue empty" >> $O/sim_done.log
