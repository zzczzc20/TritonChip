#!/bin/bash
# KN (output dir name) and CFGNAME (image tcl) env override the defaults.
# chain3_x86.sh (x86 host, tree ~/r42_joint2) -- kernel-level synthesis of the link-2 candidate image (joint_J1_lf_fwd) and the placement-hook name dry run on it.
# Writes $C2OUT/kern_J1fwd/{synth.dcp,utilization.rpt,...} and $C2OUT/kern_J1fwd/hook.result. One Vivado job at a time, MemAvailable >= 12 GB; STOP file $C2OUT/STOP_CHAIN3.
source ~/x86_link_env.sh
ROOT=$HOME/r42_joint2; OUT=$HOME/r42_joint2_out; KN=${KN:-kern_J1fwd}; K=$OUT/$KN; mkdir -p $K; echo $$ >> $OUT/own_pids.txt
CFG=$ROOT/evidence/r42/clk/images/${CFGNAME:-clk_joint_J1_lf_fwd}.tcl
guard() { while true; do [ -f $OUT/STOP_CHAIN3 ] && { echo "$(date -u +%T) stop file (chain3)" >> $OUT/chain.log; exit 0; }
  av=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ "$av" -ge 12000 ] && break; sleep 30; done; }
guard; echo "$(date -u +%T) start $KN synth" >> $OUT/chain.log
( cd $K && nice -n 5 vivado -mode batch -nojournal -log synth_kernel.vivado.log -source $ROOT/tools/r42/area/synth_kernel.tcl -tclargs $ROOT $CFG $K > /dev/null 2>&1 )
echo "$(date -u +%T) end $KN synth" >> $OUT/chain.log
if [ -f $K/synth.dcp ]; then
  guard; echo "$(date -u +%T) start $KN hook dry run" >> $OUT/chain.log
  ( cd $K && nice -n 5 vivado -mode batch -nojournal -log hook_dryrun.vivado.log -source $ROOT/tools/r42/joint2/hook_dryrun.tcl -tclargs $K/synth.dcp $CFG $ROOT/flow/fpga/place_r40_multicore.tcl $K/hook > /dev/null 2>&1 )
  echo "$(date -u +%T) end $KN hook dry run: $(cat $K/hook.result 2>/dev/null)" >> $OUT/chain.log
fi
echo "$(date -u +%T) chain3 done ($KN)" >> $OUT/chain.log
