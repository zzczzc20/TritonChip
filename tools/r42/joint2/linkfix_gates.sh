#!/bin/bash
# linkfix_gates.sh  (thor, nice 19, one process at a time; tree ~/r42/joint2, outputs ~/r42/joint2_out/linkfix) -- gates of the tnca_line_link RSTD restructure (no generate block around rd / rv):
#   1. tb_rstd_lock (link queues with and without the reset on their payload, random reset pulses) at STAGES 1, 2, 3
#   2. the outlet adapter matrix (tools/r40/line_axi_tests.py; tb_line_axi against the delivered build in lockstep) with REQ_REG / LINE_LUTRAM / FREE_WR 0 / 1: adapter_gates.sh
#   3. the 2x2 top bench at the image parameters for masks 16327, J1 (run_top_img.sh of the joint2 variant)
T=$HOME/r42/joint2; O=$HOME/r42/joint2_out/linkfix; mkdir -p $O; cd $T || exit 2
source ~/tc_env/env.sh >/dev/null 2>&1
: > $O/rstd.log
for st in 1 2 3; do iverilog -g2012 -Irtl/common -s tb_rstd_lock -Ptb_rstd_lock.STAGES=$st -Ptb_rstd_lock.CYCLES=200000 -o $O/rstd$st.vvp tb/clk3t/tb_rstd_lock.v rtl/common/tnca_line_link.v rtl/common/tnca_elastic_link.v rtl/common/tnca_fifo.v && nice -n 19 vvp $O/rstd$st.vvp | grep RSTD >> $O/rstd.log; done
echo "RSTD_DONE" >> $O/rstd.log
bash tools/r42/clk3t/adapter_gates.sh $T $O/adapter
bash tools/r42/joint2/run_top_img.sh; cp $HOME/r42/joint2_out/top_img/summary.txt $O/top_summary.txt
touch $O/linkfix.done
