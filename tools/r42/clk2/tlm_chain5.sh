#!/bin/bash
# second TLM worker for the union candidate configurations: same as tlm_chain4.sh but skips a tag whose col/head_dse_<tag>_tsm.json exists or whose run directory exists (another worker has it).
TREE=$HOME/r42/dse; BIN=$HOME/r42/dse_out/tnca-chip-v5; IDF=$HOME/r42/dse_out/ids/tsm77.txt
R=$HOME/r42/clk2/tools/r42/clk2/tlm_run.sh
for tag in ${TAGS:-zF100 zC111 zN111 zC118 zN118}; do
  [ -f $HOME/r42/clk2_out/col/head_dse_${tag}_tsm.json ] && continue
  [ -d $HOME/r42/clk2_out/tlm/head_dse_${tag}_tsm ] && continue
  JOBS=${JOBS:-1} bash $R $TREE $HOME/r42/clk2_out/tlmcfg_u/dse_$tag.cfg head_dse_${tag}_tsm $BIN $IDF
  echo "done $tag" >> $HOME/r42/clk2_out/tlm_chain5.log
done
