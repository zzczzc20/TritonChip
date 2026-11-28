#!/bin/bash
# control-at-clock TLM runs (cycles of today's machine at 125 / 117.65 / 111.1 MHz, same method as the candidate rows), then the remaining single-bit tags; skips tags another worker has.
TREE=$HOME/r42/dse; BIN=$HOME/r42/dse_out/tnca-chip-v5; IDF=$HOME/r42/dse_out/ids/tsm77.txt
R=$HOME/r42/clk2/tools/r42/clk2/tlm_run.sh
for tag in ${TAGS:-ctl125 ctl118 ctl111 bFP bOREG bSFU bLAUNCH bDMA}; do
  [ -f $HOME/r42/clk2_out/col/head_dse_${tag}_tsm.json ] && continue
  [ -d $HOME/r42/clk2_out/tlm/head_dse_${tag}_tsm ] && continue
  JOBS=${JOBS:-1} bash $R $TREE $HOME/r42/clk2_out/tlmcfg_u/dse_$tag.cfg head_dse_${tag}_tsm $BIN $IDF
  echo "done $tag" >> $HOME/r42/clk2_out/tlm_chain7.log
done
