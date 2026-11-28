#!/bin/bash
# TLM on the 77 light points of the 145-point bundle (ids/tsm77.txt) for the union candidate configurations of tlm_mkcfg_union.py; result col/head_dse_<tag>_tsm.json
# (the name tools/r42/shrink/tlm/shr_eval.py expects). JOBS env (default 1); TAGS env (default: the order below). Domain: SystemC/TLM model.
TREE=$HOME/r42/dse; BIN=$HOME/r42/dse_out/tnca-chip-v5; IDF=$HOME/r42/dse_out/ids/tsm77.txt
R=$HOME/r42/clk2/tools/r42/clk2/tlm_run.sh
for tag in ${TAGS:-zN100 zC100 zF100 zN125 zC125 zN118 zC118 zN111 zC111}; do
  JOBS=${JOBS:-1} bash $R $TREE $HOME/r42/clk2_out/tlmcfg_u/dse_$tag.cfg head_dse_${tag}_tsm $BIN $IDF
  echo "done $tag" >> $HOME/r42/clk2_out/tlm_chain4.log
done
