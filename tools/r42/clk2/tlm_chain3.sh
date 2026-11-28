#!/bin/bash
# TLM on the 113 ArchBench points of the R42 yardstick (ids/all113.txt): the control config and the transfer setup +2 (dma_setup_cycles 4, proxy of CLKFIX2 bit 12) and, for
# the hop price, noc_stages 4. JOBS env (default 2). Domain: SystemC/TLM model.
TREE=$HOME/r42/dse; BIN=$HOME/r42/dse_out/tnca-chip-v5; IDF=$HOME/r42/dse_out/ids/all113.txt
R=$HOME/r42/clk2/tools/r42/clk2/tlm_run.sh
for pair in "base:$HOME/r42/shrink_out/cfg/dse_base.cfg" "t4:$HOME/r42/clk2_out/tlmcfg/dse_t4.cfg"; do
  n=${pair%%:*}; c=${pair#*:}
  JOBS=${JOBS:-2} bash $R $TREE $c all113_$n $BIN $IDF
  echo "done all113 $n" >> $HOME/r42/clk2_out/tlm_chain3.log
done
