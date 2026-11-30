#!/bin/bash
# final_gates.sh TREE OUTROOT  (thor, three chains in parallel, nice 19) -- the gate set of the final RTL of R42 clk3t:
#   chain 1: txf lockstep (all configurations, TXF 0 1 2 4 9 15), then the txf mutants
#   chain 2: core-run2 and core-r42 at the defaults (identity of the final RTL; the base logs are those of the base tree run earlier), then at the image parameters (FMA_IMPL 465, CLKFIX 268435455) with CLKFIX2 16327 (reference) and 16327 + bits 24-27
#   chain 3: the 2x2 top bench at the image parameters for the masks of the bits, the same with a reset in the middle of the run, the board-top host-protocol bench with all bits, the mesh gates, the adapter
#            matrix and mutants, the link queue lockstep
T=$1; R=$2; mkdir -p $R
M="ref:0 full:16327 b2427:251674567 b28:268451783 b29:536887239 b30:1073758151 b2930:1610629063 all:2130722759"
( bash $T/tools/r42/clk3t/txf_lock.sh $T $R/lock2 3 200 1 > $R/lock2.log 2>&1; bash $T/tools/r42/clk3t/txf_mutants.sh $T $R/mut3 > $R/mut3.log 2>&1 ) &
( bash $T/tools/r42/clk3t/core_gates.sh deffinal $T $R/core "" core-run2 core-r42
  bash $T/tools/r42/clk3t/core_gates.sh candC $T $R/core "R41_RUN2_FMA_IMPL=465 R42_CLKFIX=268435455 R42_CLKFIX2=16327" core-run2 core-r42
  bash $T/tools/r42/clk3t/core_gates.sh candD $T $R/core "R41_RUN2_FMA_IMPL=465 R42_CLKFIX=268435455 R42_CLKFIX2=251674567" core-run2 core-r42 ) &
( bash $T/tools/r42/clk3t/top_gates.sh $T $R/top1 "$M"
  EXTRA_ARGS="+midreset=500 +rstlen=12 +rstgap=3" bash $T/tools/r42/clk3t/top_gates.sh $T $R/top2 "ref:0 full:16327 b2930:1610629063 all:2130722759" tools/r42/clk3t/tb_tnca_top_rst.v
  EXTRA_ARGS="+midreset=500 +rstlen=4 +rstgap=2" bash $T/tools/r42/clk3t/top_gates.sh $T $R/top3 "full:16327 all:2130722759" tools/r42/clk3t/tb_tnca_top_rst.v
  bash $T/tools/r42/clk3t/image_geometry.sh $T $R/geom allbits 2130722759
  bash $T/tools/r42/clk3t/mesh_gates.sh $T $R/mesh2 > $R/mesh2.log 2>&1
  bash $T/tools/r42/clk3t/adapter_gates.sh $T $R/adapter2 > $R/adapter2.log 2>&1
  bash $T/tools/r42/clk3t/adapter_mutants.sh $T $R/admut2 > $R/admut2.log 2>&1
  source ~/tc_env/env.sh >/dev/null 2>&1; cd $T
  for st in 1 2 3; do iverilog -g2012 -Irtl/common -s tb_rstd_lock -Ptb_rstd_lock.STAGES=$st -Ptb_rstd_lock.CYCLES=200000 -o $R/rstd$st.vvp tb/clk3t/tb_rstd_lock.v rtl/common/tnca_line_link.v rtl/common/tnca_elastic_link.v rtl/common/tnca_fifo.v && nice -n 19 vvp $R/rstd$st.vvp | grep RSTD >> $R/rstd.log; done ) &
wait
echo FINAL_GATES_DONE > $R/final_done.txt
