#!/bin/bash
# chain3_x86.sh PID_OF_CHAIN2  (x86, tree ~/r42_clk3t) -- after chain2 has stopped (STOP_CHAIN2 after its current job): the second tile build of bits 24-27 (registered operand / factor selects: t1b),
# its synthesis, its 5.2 ns port-delay screen and the diagnosis of the routed checkpoint, then the jobs chain2 had not started (T2 synthesis, mesh wrapper syntheses, fan-out reports, outlet unit screens).
source ~/x86_link_env.sh
export C2ROOT=$HOME/r42_clk3t C2OUT=$HOME/r42_clk3t_out TILE_TCL=$HOME/r42_clk3t/tools/r42/clk2/tile_screen_ports.tcl THREADS=6
cd $C2ROOT; OUT=$C2OUT
while kill -0 $1 2>/dev/null; do sleep 20; done
rm -f $OUT/STOP_CHAIN2
echo "$(date -u +%T) chain3 starts" >> $OUT/chain.log
guard() { while true; do [ -f $OUT/STOP_CHAIN3 ] && { echo "$(date -u +%T) stop file, ending" >> $OUT/chain.log; exit 0; }; av=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ "$av" -ge 12000 ] && break; sleep 30; done; }
vv() { n=$1; shift; guard; echo "$(date -u +%T) start $n" >> $OUT/chain.log; ( cd $OUT && nice -n 5 vivado -mode batch -nojournal -nolog "$@" > $OUT/$n.log 2>&1 ); echo "$(date -u +%T) end $n" >> $OUT/chain.log; }
job() { IFS='|' read -r NAME ENVS TOP FILES GEN < <(sed -n "${2}p" tools/r42/clk3t/$1); guard; echo "$(date -u +%T) start $NAME" >> $OUT/chain.log; bash tools/r42/clk2/c2_job.sh "$NAME" "$ENVS" "$TOP" "$FILES" "$GEN"; echo "$(date -u +%T) end $NAME" >> $OUT/chain.log; }
ocjob() { IFS='|' read -r NAME ENVS TOP FILES GEN < <(sed -n "${2}p" tools/r42/clk3t/$1); guard; echo "$(date -u +%T) start $NAME" >> $OUT/chain.log; bash tools/r42/clk3t/c3_job.sh "$NAME" "$ENVS" "$TOP" "$FILES" "$GEN"; echo "$(date -u +%T) end $NAME" >> $OUT/chain.log; }
job queue_t1b_syn.txt 1
guard; echo "$(date -u +%T) start tscr_t1b_p52" >> $OUT/chain.log
bash tools/r42/clk2/c2_tilejob.sh tscr_t1b_p52 "PERIOD=5.2" $OUT/t1b_syn/synth.dcp 0
echo "$(date -u +%T) end tscr_t1b_p52" >> $OUT/chain.log
vv diag_t1b -source $C2ROOT/tools/r42/clk3t/ooc/diag_cones.tcl -tclargs $OUT/tscr_t1b_p52/routed.dcp $OUT/diag_t1b_p52
job queue_t2_syn.txt 1
job queue_mesh.txt 1
job queue_mesh.txt 2
vv fan_u21 -source $C2ROOT/tools/r42/clk3t/ooc/fanout.tcl -tclargs $OUT/u21_syn/synth.dcp $OUT/fan_u21_syn net:rst_n "cell:*g_rst_core.rc_q_reg*"
vv fan_t2 -source $C2ROOT/tools/r42/clk3t/ooc/fanout.tcl -tclargs $OUT/t2_syn/synth.dcp $OUT/fan_t2_syn net:rst_n "cell:*g_rst_t2.rt_q_reg*" "cell:*g_rst_core.rc_q_reg*"
vv fan_mesh_base -source $C2ROOT/tools/r42/clk3t/ooc/fanout.tcl -tclargs $OUT/mesh_c3_base/synth.dcp $OUT/fan_mesh_base "cell:*r_rst_n_reg*"
vv fan_mesh_new -source $C2ROOT/tools/r42/clk3t/ooc/fanout.tcl -tclargs $OUT/mesh_c3_new/synth.dcp $OUT/fan_mesh_new "cell:*r_rst_n_reg*"
ocjob queue_outlet.txt 1
ocjob queue_outlet.txt 2
echo "$(date -u +%T) chain3 done" >> $OUT/chain.log
