#!/bin/bash
# chain5_x86.sh (x86 host, tree ~/r42_joint2) -- two more directive screens on the same jI synthesis, in parallel (memory guard 2 x 12 GB): the first, plain-directive result was
# tscr_jI_aggr_p52 (phys_opt / route / post-route phys_opt AggressiveExplore): WNS -0.692 -> -0.518, failing 8,954 -> 4,187, longest reg->reg path 5.86 -> 5.63 ns.
#   tscr_jI_rt_p52: phys_opt (post-place) AlternateFlowWithRetiming, route AggressiveExplore, post-route phys_opt AggressiveExplore
#   tscr_jI_af_p52: opt_design Explore, phys_opt AggressiveFanoutOpt, route AggressiveExplore, post-route phys_opt AggressiveExplore
# The place directive stays SSI_SpreadSLLs (the link's: the tile has one SLR so SSI directives are neutral here). STOP file $C2OUT/STOP_CHAIN5.
source ~/x86_link_env.sh
export C2ROOT=$HOME/r42_joint2 C2OUT=$HOME/r42_joint2_out TILE_TCL=$HOME/r42_joint2/tools/r42/joint2/tile_screen_ports_x.tcl THREADS=6
OUT=$C2OUT; cd $C2ROOT; echo $$ >> $OUT/own_pids.txt
guard() { while true; do [ -f $OUT/STOP_CHAIN5 ] && { echo "$(date -u +%T) stop file (chain5)" >> $OUT/chain.log; exit 0; }
  av=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ "$av" -ge 12000 ] && break; sleep 30; done; }
guard; echo "$(date -u +%T) start tscr_jI_rt_p52" >> $OUT/chain.log
( POPT1_DIR=AlternateFlowWithRetiming ROUTE_DIR=AggressiveExplore POPT2_DIR=AggressiveExplore bash tools/r42/clk2/c2_tilejob.sh tscr_jI_rt_p52 "PERIOD=5.2" $OUT/jI_syn/synth.dcp 0; echo "$(date -u +%T) end tscr_jI_rt_p52" >> $OUT/chain.log ) &
sleep 600   # the first job's memory peak is in placement; give it time before the second guard looks
guard; echo "$(date -u +%T) start tscr_jI_af_p52" >> $OUT/chain.log
( OPT_DIR=Explore POPT1_DIR=AggressiveFanoutOpt ROUTE_DIR=AggressiveExplore POPT2_DIR=AggressiveExplore bash tools/r42/clk2/c2_tilejob.sh tscr_jI_af_p52 "PERIOD=5.2" $OUT/jI_syn/synth.dcp 0; echo "$(date -u +%T) end tscr_jI_af_p52" >> $OUT/chain.log ) &
wait
echo "$(date -u +%T) chain5 done" >> $OUT/chain.log
