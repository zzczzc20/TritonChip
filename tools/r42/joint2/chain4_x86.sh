#!/bin/bash
# chain4_x86.sh (x86 host, tree ~/r42_joint2) -- does a stronger implementation directive set move the tile plateau? Same synthesis as tscr_jI_p52 (jI_syn: J1 + LF + MAC_F32), same screen (5.2 ns, 2.5 ns port delays),
# directives: phys_opt AggressiveExplore, route AggressiveExplore, post-route phys_opt AggressiveExplore (the plain screen uses default directives). Waits for chain3 (kernel synthesis + hook dry run).
# One Vivado job at a time, MemAvailable >= 12 GB; STOP file $C2OUT/STOP_CHAIN4.
source ~/x86_link_env.sh
export C2ROOT=$HOME/r42_joint2 C2OUT=$HOME/r42_joint2_out TILE_TCL=$HOME/r42_joint2/tools/r42/joint2/tile_screen_ports_x.tcl THREADS=6
OUT=$C2OUT; cd $C2ROOT; echo $$ >> $OUT/own_pids.txt
while ! grep -q "chain3 done" $OUT/chain.log; do [ -f $OUT/STOP_CHAIN4 ] && exit 0; sleep 60; done
guard() { while true; do [ -f $OUT/STOP_CHAIN4 ] && { echo "$(date -u +%T) stop file (chain4)" >> $OUT/chain.log; exit 0; }
  av=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ "$av" -ge 12000 ] && break; sleep 30; done; }
guard; echo "$(date -u +%T) start tscr_jI_aggr_p52" >> $OUT/chain.log
POPT1_DIR=AggressiveExplore ROUTE_DIR=AggressiveExplore POPT2_DIR=AggressiveExplore bash tools/r42/clk2/c2_tilejob.sh tscr_jI_aggr_p52 "PERIOD=5.2" $OUT/jI_syn/synth.dcp 0
echo "$(date -u +%T) end tscr_jI_aggr_p52" >> $OUT/chain.log
echo "$(date -u +%T) chain4 done" >> $OUT/chain.log
