#!/bin/bash
# usage: tlm_run.sh TREE CFGFILE OUTNAME ID [ID...]   TLM (model) on a software tree (~/r42/TREE) with the fp8 proxies of tools/r42/fp8/points.py (copy of tools/r42/fp8/tlm_run.sh writing under ~/r42/fp8b_out). Domain: SystemC/TLM model, not RTL, not board.
# Results: ~/r42/fp8b_out/tlm/OUTNAME (run directories), collected json ~/r42/fp8b_out/col/OUTNAME.json. Domain: SystemC/TLM model, not RTL, not board.
# env: JOBS (default 2), BIN (default ~/r42/fp8b_out/tlm-bin/tnca-chip, a copy of the SystemC model built by worker nt from the R42 sources), TENV (KEY=VAL compile knobs)
TREE=$1; CFG=$2; OUTN=$3; shift 3
cd ~/r42/$TREE || exit 2
rm -rf python/tnca/data 2>/dev/null
source $HOME/tc_env/env.sh
export PYTHONPATH=$PWD:$PWD/python:$PWD/compiler/python:$PWD/tools/asm
PY=$HOME/tc_env/torchenv/bin/python
OUT=$HOME/r42/fp8b_out/tlm/$OUTN
rm -rf $OUT; mkdir -p $(dirname $OUT) $HOME/r42/fp8b_out/col
BIN=${BIN:-$HOME/r42/fp8b_out/tlm-bin/tnca-chip}
OUTSTAND=$(grep '^outstanding=' $CFG | cut -d= -f2)
NX=$(grep '^nx=' $CFG | cut -d= -f2); NY=$(grep '^ny=' $CFG | cut -d= -f2)
OUTL=$(grep '^outlets=' $CFG | cut -d= -f2)
CORES=${CORES:-$((NX*NY))}
ARGS=()
for ID in "$@"; do ARGS+=(--point "$ID"); done
for E in $TENV; do ARGS+=(--env "$E"); done
nice -n 19 $PY tools/r42/kfuse_speed_tlm_run.py --source-root $PWD --points-module $PWD/tools/r42/fp8/points.py --binary $BIN --config $CFG --out $OUT \
  "${ARGS[@]}" --active-cores $CORES --profile core-vrf-sync-v5-x8-g2c4-dp \
  --env TNCA_RTL_MEM_PORTS=$OUTL --env TNCA_RTL_OUTSTANDING=$OUTSTAND --env TNCA_TRANSFER_POLICY=resident \
  ${SEED:+--cache-seed $SEED} --jobs ${JOBS:-2} --timeout 7200 > $OUT.log 2>&1
echo RUN_EXIT=$? >> $OUT.log
python3 tools/r42/kfuse_speed_collect.py $OUT $HOME/r42/fp8b_out/col/$OUTN.json >> $OUT.log 2>&1
