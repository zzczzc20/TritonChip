#!/bin/bash
# chain4_x86.sh PID_OF_CHAIN3 (x86) -- the mesh wrapper syntheses and their fan-out reports once chain3 is done (the first wrapper version had a declaration error)
source ~/x86_link_env.sh
export C2ROOT=$HOME/r42_clk3t C2OUT=$HOME/r42_clk3t_out THREADS=6
cd $C2ROOT; OUT=$C2OUT
while kill -0 $1 2>/dev/null; do sleep 20; done
guard() { while true; do av=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ "$av" -ge 12000 ] && break; sleep 30; done; }
job() { rm -rf $OUT/$(sed -n "${2}p" tools/r42/clk3t/$1 | cut -d'|' -f1); IFS='|' read -r NAME ENVS TOP FILES GEN < <(sed -n "${2}p" tools/r42/clk3t/$1); guard; echo "$(date -u +%T) start $NAME (retry)" >> $OUT/chain.log; bash tools/r42/clk2/c2_job.sh "$NAME" "$ENVS" "$TOP" "$FILES" "$GEN"; echo "$(date -u +%T) end $NAME" >> $OUT/chain.log; }
vv() { n=$1; shift; guard; echo "$(date -u +%T) start $n" >> $OUT/chain.log; ( cd $OUT && nice -n 5 vivado -mode batch -nojournal -nolog "$@" > $OUT/$n.log 2>&1 ); echo "$(date -u +%T) end $n" >> $OUT/chain.log; }
job queue_mesh.txt 1
job queue_mesh.txt 2
vv fan_mesh_base -source $C2ROOT/tools/r42/clk3t/ooc/fanout.tcl -tclargs $OUT/mesh_c3_base/synth.dcp $OUT/fan_mesh_base "cell:*r_rst_n_reg*"
vv fan_mesh_new -source $C2ROOT/tools/r42/clk3t/ooc/fanout.tcl -tclargs $OUT/mesh_c3_new/synth.dcp $OUT/fan_mesh_new "cell:*r_rst_n_reg*"
echo "$(date -u +%T) chain4 done" >> $OUT/chain.log
