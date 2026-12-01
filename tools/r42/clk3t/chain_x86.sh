#!/bin/bash
# chain_x86.sh  (x86 host, tree ~/r42_clk3t) -- my Vivado jobs one after the other (never two at a time), each started only when MemAvailable >= 12 GB:
#   0. wait for the reference screen tscr_base_p52 to end (it was started by hand: the shipped final candidate's tile at 5.2 ns, 2.5 ns port delays)
#   1. t1_syn   tile synthesis, CLKFIX 268435455 / CLKFIX2 = 16327 + bits 24-26            (queue_t1_syn.txt)
#   1b. synth_cones.tcl on t1_syn (post-synthesis levels / DSP flags of the three cones)
#   2. tscr_t1_p52  tile screen of t1_syn at 5.2 ns with port delays
#   3. t2_syn   tile synthesis with bits 24-26 + 29 + 30 (synth only: the netlist fan-out of the tile's reset)    (queue_t2_syn.txt)
#   4. mesh_c3_base / mesh_c3_new  synthesis of the mesh wrapper (root reset fan-out)     (queue_mesh.txt)
#   5. oc3_base_p52 / oc3_new_p52  outlet unit screens at 5.2 ns with the link / adapter / dispatch pblocks (queue_outlet.txt)
#   6. fan-out reports (tools/r42/clk3t/ooc/fanout.tcl) of the netlists of 3, 4 and of the shipped final candidate's tile netlist (u21_syn: a symlink in $C2OUT to ~/r42_clk_out/tile_u21_syn, read only)
# Own pids are in $C2OUT/own_pids.txt. A STOP file $C2OUT/STOP_CHAIN ends the chain between jobs.
source ~/x86_link_env.sh
export C2ROOT=$HOME/r42_clk3t C2OUT=$HOME/r42_clk3t_out TILE_TCL=$HOME/r42_clk3t/tools/r42/clk2/tile_screen_ports.tcl THREADS=6
cd $C2ROOT
OUT=$C2OUT
guard() { # wait for memory, honour the stop file
  while true; do
    [ -f $OUT/STOP_CHAIN ] && { echo "$(date -u +%T) stop file, ending" >> $OUT/chain.log; exit 0; }
    av=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    [ "$av" -ge 12000 ] && break
    sleep 30
  done
}
job() { # queue-file line-number
  IFS='|' read -r NAME ENVS TOP FILES GEN < <(sed -n "${2}p" tools/r42/clk3t/$1)
  guard; echo "$(date -u +%T) start $NAME" >> $OUT/chain.log
  bash tools/r42/clk2/c2_job.sh "$NAME" "$ENVS" "$TOP" "$FILES" "$GEN"; echo "$(date -u +%T) end $NAME" >> $OUT/chain.log
}
ocjob() { IFS='|' read -r NAME ENVS TOP FILES GEN < <(sed -n "${2}p" tools/r42/clk3t/$1)
  guard; echo "$(date -u +%T) start $NAME" >> $OUT/chain.log
  bash tools/r42/clk3t/c3_job.sh "$NAME" "$ENVS" "$TOP" "$FILES" "$GEN"; echo "$(date -u +%T) end $NAME" >> $OUT/chain.log; }
fanout() { # NAME SPEC...   (the netlist is $OUT/NAME/synth.dcp, or an absolute path given as the first word)
  n=$1; shift
  d=$OUT/$n/synth.dcp; [ -f $d ] || return
  guard; echo "$(date -u +%T) start fanout $n" >> $OUT/chain.log
  ( cd $OUT && nice -n 5 vivado -mode batch -nojournal -nolog -source $C2ROOT/tools/r42/clk3t/ooc/fanout.tcl -tclargs $d $OUT/fan_$n "$@" > $OUT/fan_$n.log 2>&1 )
  echo "$(date -u +%T) end fanout $n" >> $OUT/chain.log
}
while ! grep -q "end tscr_base_p52" $OUT/run.log; do sleep 30; done
echo "$(date -u +%T) base screen ended, chain starts" >> $OUT/chain.log
job queue_t1_syn.txt 1
guard; echo "$(date -u +%T) start synth_cones t1_syn" >> $OUT/chain.log
( cd $OUT && nice -n 5 vivado -mode batch -nojournal -nolog -source $C2ROOT/tools/r42/clk3t/ooc/synth_cones.tcl -tclargs $OUT/t1_syn/synth.dcp $OUT/cones_t1_syn > $OUT/cones_t1_syn.log 2>&1 )
echo "$(date -u +%T) end synth_cones t1_syn" >> $OUT/chain.log
guard; echo "$(date -u +%T) start tscr_t1_p52" >> $OUT/chain.log
bash tools/r42/clk2/c2_tilejob.sh tscr_t1_p52 "PERIOD=5.2" $OUT/t1_syn/synth.dcp 0
echo "$(date -u +%T) end tscr_t1_p52" >> $OUT/chain.log
job queue_t2_syn.txt 1
job queue_mesh.txt 1
job queue_mesh.txt 2
ocjob queue_outlet.txt 1
ocjob queue_outlet.txt 2
fanout u21_syn "net:rst_n" "cell:*g_rst_core.rc_q_reg*"
fanout t2_syn "net:rst_n" "cell:*g_rst_t2.rt_q_reg*" "cell:*g_rst_core.rc_q_reg*"
fanout mesh_c3_base "cell:*r_rst_n_reg*"
fanout mesh_c3_new "cell:*r_rst_n_reg*"
echo "$(date -u +%T) chain done" >> $OUT/chain.log
