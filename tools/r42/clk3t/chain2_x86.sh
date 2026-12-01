#!/bin/bash
# chain2_x86.sh PID_OF_CHAIN1  (x86, tree ~/r42_clk3t) -- the rest of the Vivado jobs once chain_x86.sh (which stops after its screen of t1_syn) has exited: diagnosis of the routed base and T1 checkpoints,
# T2 synthesis, mesh wrapper syntheses, outlet unit screens, fan-out reports. One job at a time, MemAvailable >= 12 GB before each.
source ~/x86_link_env.sh
export C2ROOT=$HOME/r42_clk3t C2OUT=$HOME/r42_clk3t_out THREADS=6
cd $C2ROOT; OUT=$C2OUT
while kill -0 $1 2>/dev/null; do sleep 30; done
rm -f $OUT/STOP_CHAIN
echo "$(date -u +%T) chain2 starts" >> $OUT/chain.log
guard() { while true; do [ -f $OUT/STOP_CHAIN2 ] && { echo "$(date -u +%T) stop file, ending" >> $OUT/chain.log; exit 0; }; av=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ "$av" -ge 12000 ] && break; sleep 30; done; }
vv() { n=$1; shift; guard; echo "$(date -u +%T) start $n" >> $OUT/chain.log; ( cd $OUT && nice -n 5 vivado -mode batch -nojournal -nolog "$@" > $OUT/$n.log 2>&1 ); echo "$(date -u +%T) end $n" >> $OUT/chain.log; }
job() { IFS='|' read -r NAME ENVS TOP FILES GEN < <(sed -n "${2}p" tools/r42/clk3t/$1); guard; echo "$(date -u +%T) start $NAME" >> $OUT/chain.log; bash tools/r42/clk2/c2_job.sh "$NAME" "$ENVS" "$TOP" "$FILES" "$GEN"; echo "$(date -u +%T) end $NAME" >> $OUT/chain.log; }
ocjob() { IFS='|' read -r NAME ENVS TOP FILES GEN < <(sed -n "${2}p" tools/r42/clk3t/$1); guard; echo "$(date -u +%T) start $NAME" >> $OUT/chain.log; bash tools/r42/clk3t/c3_job.sh "$NAME" "$ENVS" "$TOP" "$FILES" "$GEN"; echo "$(date -u +%T) end $NAME" >> $OUT/chain.log; }
vv diag_t1 -source $C2ROOT/tools/r42/clk3t/ooc/diag_cones.tcl -tclargs $OUT/tscr_t1_p52/routed.dcp $OUT/diag_t1_p52
vv diag_base -source $C2ROOT/tools/r42/clk3t/ooc/diag_cones.tcl -tclargs $OUT/tscr_base_p52/routed.dcp $OUT/diag_base_p52
job queue_t2_syn.txt 1
job queue_mesh.txt 1
job queue_mesh.txt 2
vv fan_u21 -source $C2ROOT/tools/r42/clk3t/ooc/fanout.tcl -tclargs $OUT/u21_syn/synth.dcp $OUT/fan_u21_syn net:rst_n "cell:*g_rst_core.rc_q_reg*"
vv fan_t2 -source $C2ROOT/tools/r42/clk3t/ooc/fanout.tcl -tclargs $OUT/t2_syn/synth.dcp $OUT/fan_t2_syn net:rst_n "cell:*g_rst_t2.rt_q_reg*" "cell:*g_rst_core.rc_q_reg*"
vv fan_mesh_base -source $C2ROOT/tools/r42/clk3t/ooc/fanout.tcl -tclargs $OUT/mesh_c3_base/synth.dcp $OUT/fan_mesh_base "cell:*r_rst_n_reg*"
vv fan_mesh_new -source $C2ROOT/tools/r42/clk3t/ooc/fanout.tcl -tclargs $OUT/mesh_c3_new/synth.dcp $OUT/fan_mesh_new "cell:*r_rst_n_reg*"
ocjob queue_outlet.txt 1
ocjob queue_outlet.txt 2
echo "$(date -u +%T) chain2 done" >> $OUT/chain.log
