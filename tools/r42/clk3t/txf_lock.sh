#!/bin/bash
# txf_lock.sh TREE OUTDIR [SEEDS] [NCMD] [JOBS]  (thor, nice 19) -- lockstep bench tb/core/tb_txf_clk3t.v: the transfer engine of TREE against itself as it was (tnca_tensor_ref = the base
# commit's rtl/core/tnca_tensor.v, renamed, in TREE/sim_ref_tmp/tnca_tensor_ref.v: `git show 955e0666:rtl/core/tnca_tensor.v | sed 's/^module tnca_tensor #(/module tnca_tensor_ref #(/'`).
# Every output of both engines is compared on every cycle, plus dl_boxel at every parse and the final memories and registers. Configurations (LINE LHALF TCHK_REG TREQ_REG TREQ2): word engine,
# line engine, with LINE_HALF, and the image's request stages; TXF = 0 (default identity), 1 MULOP, 2 BOXEL, 4 XLANE, 9 MULOP + MULSPLIT, 15 all four; two latency / stall settings; SEEDS seeds each.
T=$1; O=$2; SEEDS=${3:-3}; NC=${4:-300}; JOBS=${5:-3}
mkdir -p $O; cd $T || exit 2
source ~/tc_env/env.sh >/dev/null 2>&1
one() { # LINE LH TCHK TREQ TREQ2 TXF SEED LAT VW RQ
  tag=l$1$2$3$4$5_x$6_s$7_m$8
  v=$O/$tag.vvp
  iverilog -g2012 -Irtl/common -s tb_txf_clk3t -Ptb_txf_clk3t.LINE=$1 -Ptb_txf_clk3t.LHALF=$2 -Ptb_txf_clk3t.TCHKREG=$3 -Ptb_txf_clk3t.TREQ=$4 -Ptb_txf_clk3t.TREQ2=$5 \
    -Ptb_txf_clk3t.TXF=$6 -Ptb_txf_clk3t.SEED=$7 -Ptb_txf_clk3t.MAXLAT=$8 -Ptb_txf_clk3t.VW_STALL=$9 -Ptb_txf_clk3t.REQ_STALL=${10} -Ptb_txf_clk3t.NCMD=$NC \
    -o $v tb/core/tb_txf_clk3t.v rtl/core/tnca_tensor.v sim_ref_tmp/tnca_tensor_ref.v > $O/$tag.build 2>&1 || { echo "FAIL(build) $tag"; return; }
  out=$(nice -n 19 timeout 3000 vvp $v 2>&1 | grep -E "PASS|FAIL|LOCK|FATAL|timeout|differ" | head -3)
  case "$out" in *"TXF LOCK PASS"*) echo "PASS $tag $out";; *) echo "FAIL $tag $out";; esac
  rm -f $v
}
export -f one; export O NC
for cfg in "0 0 0 0 0" "0 0 1 1 0" "1 0 0 0 0" "1 0 1 1 1" "1 1 1 1 0"; do
  for txf in ${TXFLIST:-0 1 2 4 9 15}; do
    for seed in $(seq 1 $SEEDS); do
      echo "$cfg $txf $seed 20 20 20"
      echo "$cfg $txf $seed 4 5 0"
    done
  done
done | xargs -P $JOBS -L 1 bash -c 'one $@' _ | tee $O/summary.txt
echo "TXF_LOCK_DONE pass=$(grep -c '^PASS' $O/summary.txt) fail=$(grep -c '^FAIL' $O/summary.txt)" | tee -a $O/summary.txt
