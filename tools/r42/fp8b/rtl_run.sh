#!/bin/bash
# usage: rtl_run.sh TREE TAG POINT [KEY=VAL ...]   one point on the single-core RTL simulator (profile core-vrf-sync-v5-x8-g2c4-dp) with the
# per-issue probe, private compile caches (so no cache hit across trees / knobs). Output: ~/r42/fp8b_out/TAG/{record.jsonl,probe.iprobe,digest,kernel.s}.
# Domain: sim (single-core RTL, one program per point proxy). Needs the probed device from tools/r42/fp8sw/mkprobe.sh in ~/r42/fp8b_out/probe.
TREE=$1; TAG=$2; ID=$3; shift 3
O=$HOME/r42/fp8b_out/$TAG
rm -rf $O; mkdir -p $O/dump
cd $HOME/r42/$TREE || exit 2
. tools/r42/fp8/env.sh
for kv in "$@"; do export "$kv"; done
export TNCA_COMPILE_CACHE_DIR=$O/cc TRITON_CACHE_DIR=$O/tr TORCHINDUCTOR_CACHE_DIR=$O/ind
export TNCA_KERNEL_DUMP=1 TNCA_DUMP_DIR=$O/dump
export TNCA_DEVICE=$HOME/r42/fp8b_out/probe/device.vvp TNCA_DEVICE_PLUSARGS=+iprobe=$O/probe.iprobe FP8SW_DIGEST_DIR=$O/dig
TAGF=$(echo "$ID" | tr '/' '_')
nice -n 19 $PY tools/r42/fp8/run_with_proxies.py --platform tnca --profile core-vrf-sync-v5-x8-g2c4-dp --point "$ID" --counters --out $O/record.jsonl > $O/run.log 2>&1
echo "$ID rc=$?" > $O/done.txt
cat $O/dig/*.digest >> $O/done.txt 2>/dev/null
python3 - <<PY >> $O/done.txt
import json
for l in open('$O/record.jsonl'):
    d=json.loads(l)
    print(d['point_id'], d['status'], 'cycles', (d.get('time') or {}).get('first_call',{}).get('device_cycles'), 'err', (d.get('correctness') or {}).get('max_rel_err'), (d.get('problems') or [''])[0][:100])
PY
cp $(ls $O/dump/*/*.s | head -1) $O/kernel.s 2>/dev/null
rm -rf $O/cc $O/tr $O/ind
