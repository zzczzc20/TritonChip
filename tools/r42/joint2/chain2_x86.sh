#!/bin/bash
# chain2_x86.sh (x86 host, tree ~/r42_joint2) -- tile screens of the link-2 candidate tile and of the two timing-risky levers on top of it (5.2 ns, 2.5 ns port delays, same script as the workers' references):
#   jI   : J1 mask (CLKFIX2 2134065095) + the image's TENSOR_LINE_HALF 1 and MAC_F32 1 (the earlier screens did not carry them)   (queue_lever.txt line 1)
#   jIf  : jI + VRF_FWD 1                                                                                                     (line 2)
#   jIs  : jI + SETS 128 / SET_W 7 (sets128)                                                                                  (line 3)
# One Vivado job at a time, each only when MemAvailable >= 12 GB; STOP file $C2OUT/STOP_CHAIN2 ends the chain between jobs.
source ~/x86_link_env.sh
export C2ROOT=$HOME/r42_joint2 C2OUT=$HOME/r42_joint2_out TILE_TCL=$HOME/r42_joint2/tools/r42/clk2/tile_screen_ports.tcl THREADS=6
cd $C2ROOT; OUT=$C2OUT; echo $$ >> $OUT/own_pids.txt
guard() { while true; do [ -f $OUT/STOP_CHAIN2 ] && { echo "$(date -u +%T) stop file (chain2)" >> $OUT/chain.log; exit 0; }
  av=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ "$av" -ge 12000 ] && break; sleep 30; done; }
for n in 1 2 3; do
  IFS='|' read -r NAME ENVS TOP FILES GEN < <(sed -n "${n}p" tools/r42/joint2/queue_lever.txt)
  guard; echo "$(date -u +%T) start $NAME" >> $OUT/chain.log
  bash tools/r42/clk2/c2_job.sh "$NAME" "$ENVS" "$TOP" "$FILES" "$GEN"; echo "$(date -u +%T) end $NAME" >> $OUT/chain.log
  guard; SC=tscr_${NAME%_syn}_p52; echo "$(date -u +%T) start $SC" >> $OUT/chain.log
  bash tools/r42/clk2/c2_tilejob.sh $SC "PERIOD=5.2" $OUT/$NAME/synth.dcp 0; echo "$(date -u +%T) end $SC" >> $OUT/chain.log
done
echo "$(date -u +%T) chain2 done" >> $OUT/chain.log
