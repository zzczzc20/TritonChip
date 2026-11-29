#!/bin/bash
# TLM tiny27 with the mesh hop latency +1 / -1 (noc_stages 4 / 2: NOC_LINK_STAGES 3 / 1) and the transfer setup +2 (dma_setup_cycles 4: proxy for the txf request
# register stage, CLKFIX2 bit 12: one cycle on the descriptor read and one on the first walk request), one process (JOBS=1). Domain: SystemC/TLM model.
TREE=$HOME/r42/dse; BIN=$HOME/r42/dse_out/tnca-chip-v5; IDF=$HOME/r42/dse_out/ids/tiny27.txt
R=$HOME/r42/clk2/tools/r42/clk2/tlm_run.sh
for pair in "t4:$HOME/r42/clk2_out/tlmcfg/dse_t4.cfg" "n4:$HOME/r42/clk2_out/tlmcfg/dse_n4.cfg" "n2:$HOME/r42/clk2_out/tlmcfg/dse_n2.cfg"; do
  n=${pair%%:*}; c=${pair#*:}
  JOBS=1 bash $R $TREE $c tiny27_$n $BIN $IDF
  echo "done $n" >> $HOME/r42/clk2_out/tlm_chain2.log
done
