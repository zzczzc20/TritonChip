#!/bin/bash
# chain_x86.sh  (x86 host, tree ~/r42_joint2) -- the joint tile screen of the merged R42 (clk3v bits 16, 17, 20, 21 + clk3t bits 24-30), one Vivado job at a time,
# each started only when MemAvailable >= 12 GB:
#   1. j1_syn      tile synthesis, CLKFIX 268435455 / CLKFIX2 = 16327 + bits 16, 17, 20, 21 + 24..30 = 2134065095   (queue_syn.txt line 1)
#   2. tscr_j1_p52 tile screen at 5.2 ns with 2.5 ns port delays (tile_screen_ports.tcl, the screen of the workers' reference runs)
# Same tile generics as the workers' U21 / vC / t1 syntheses, so the numbers are comparable (reference: tscr_base_p52 -0.805 ns / 11,394 failing; vC -0.689 / 8,644; t1b -0.798 / 11,370).
# A STOP file $C2OUT/STOP_CHAIN ends the chain between jobs. Own pids: $C2OUT/own_pids.txt.
source ~/x86_link_env.sh
export C2ROOT=$HOME/r42_joint2 C2OUT=$HOME/r42_joint2_out TILE_TCL=$HOME/r42_joint2/tools/r42/clk2/tile_screen_ports.tcl THREADS=6
cd $C2ROOT; OUT=$C2OUT; mkdir -p $OUT
echo $$ >> $OUT/own_pids.txt
guard() { while true; do [ -f $OUT/STOP_CHAIN ] && { echo "$(date -u +%T) stop file" >> $OUT/chain.log; exit 0; }
  av=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ "$av" -ge 12000 ] && break; sleep 30; done; }
job() { IFS='|' read -r NAME ENVS TOP FILES GEN < <(sed -n "${2}p" tools/r42/joint2/$1)
  guard; echo "$(date -u +%T) start $NAME" >> $OUT/chain.log
  bash tools/r42/clk2/c2_job.sh "$NAME" "$ENVS" "$TOP" "$FILES" "$GEN"; echo "$(date -u +%T) end $NAME" >> $OUT/chain.log; }
job queue_syn.txt 1
guard; echo "$(date -u +%T) start tscr_j1_p52" >> $OUT/chain.log
bash tools/r42/clk2/c2_tilejob.sh tscr_j1_p52 "PERIOD=5.2" $OUT/j1_syn/synth.dcp 0
echo "$(date -u +%T) end tscr_j1_p52" >> $OUT/chain.log
echo "$(date -u +%T) chain done" >> $OUT/chain.log
