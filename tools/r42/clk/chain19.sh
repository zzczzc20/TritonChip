#!/bin/bash
# chain19.sh (GB10): bit 17 (ONEHOT_SEL of the home pipe tag read set) is cycle-exact: miter against origin/R42's module (tools/r42/clk/run_home_miter_clk.sh, REF=1) at CLKFIX 131072 and
# 131106 (with bits 1, 5), then g4_home_pipe_tests.py --quick at CLKFIX 131072 (fill chain 1)
source ~/tc_env/env.sh
O=~/r42/clk_out
while ! grep -q CHAIN17_DONE $O/chain17.log 2>/dev/null; do sleep 30; done
cd ~/r42/clkb
rm -rf $O/miter_b17
REF=1 REFFILE=$HOME/r42/clk_base/rtl/nuca/tnca_home_pipe.v CFS="131072 131106" COMBOS="0:0 2:2" CYC=100000 nice -n 19 bash tools/r42/clk/run_home_miter_clk.sh ~/r42/clkb $O/miter_b17 2 > $O/miter_b17.log 2>&1
CLKFIX=131072 nice -n 19 python3 tools/r41/g4_home_pipe_tests.py --quick --fill-chain 1 > $O/g4_b17.log 2>&1
echo CHAIN19_DONE >> $O/g4_b17.log
