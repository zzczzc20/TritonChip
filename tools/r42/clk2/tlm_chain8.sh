#!/bin/bash
# TLM runs of the final candidate (all bits): zFC100, then zFN/zFC at 125 / 117.65 / 111.1 MHz; skips tags another worker has.
TREE=$HOME/r42/dse; BIN=$HOME/r42/dse_out/tnca-chip-v5; IDF=$HOME/r42/dse_out/ids/tsm77.txt
R=$HOME/r42/clk2/tools/r42/clk2/tlm_run.sh
for tag in ${TAGS:-zFC100 zFN125 zFC125 zFN118 zFC118 zFN111 zFC111}; do
  [ -f $HOME/r42/clk2_out/col/head_dse_${tag}_tsm.json ] && continue
  [ -d $HOME/r42/clk2_out/tlm/head_dse_${tag}_tsm ] && continue
  JOBS=${JOBS:-1} bash $R $TREE $HOME/r42/clk2_out/tlmcfg_u/dse_$tag.cfg head_dse_${tag}_tsm $BIN $IDF
  echo "done $tag" >> $HOME/r42/clk2_out/tlm_chain8.log
done
