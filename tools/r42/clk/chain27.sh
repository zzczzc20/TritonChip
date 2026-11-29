#!/bin/bash
# chain27.sh (GB10): gates of bits 23 (AMO_PIPE2, needs bit 9), 24 (SREP2), 25 (TOKTAB), 26 (PICK_COPY), 27 (STRAD): bit 23 by the home-pipe regression (atomics included), 24-27 are cycle-exact
# (hybrid core bench +0 on every program, core-run2 and core-g2c4 identical at 24+25+26+27 = 251658240)
source ~/tc_env/env.sh
O=~/r42/clk_out
while ! grep -q CHAIN26_DONE $O/chain26.log 2>/dev/null; do sleep 30; done
cd ~/r42/clkb
for cf in 8389120 8390194; do
  CLKFIX=$cf nice -n 19 python3 tools/r41/g4_home_pipe_tests.py --quick --fill-chain 1 > $O/g4_b23_$cf.log 2>&1; echo "g4 CLKFIX=$cf exit $? $(grep 'HOME PIPE' $O/g4_b23_$cf.log | tail -n 1)" >> $O/chain27.log
done
nice -n 19 python3 tools/r42/clk/core_hybrid_clk.py --fixes 0,16777216,33554432,67108864,134217728,251658240 --jobs 2 --out $O/hyb_b2427 > $O/hyb_b2427.log 2>&1; echo "core hybrid 0,24,25,26,27,all exit $?" >> $O/chain27.log
nice -n 19 make BUILD=sim/build_g_run2_b2427 core-run2 R42_CLKFIX=251658240 > $O/gate27_run2.log 2>&1; echo "core-run2 251658240 exit $?" >> $O/chain27.log
grep -E "^  [a-z0-9_]+ \(.*(PASS|FAIL)" $O/gate27_run2.log > $O/gate27_run2.cycles
nice -n 19 make BUILD=sim/build_g_g2c4_b2427 core-g2c4 R42_CLKFIX=251658240 > $O/gate27_g2c4.log 2>&1; echo "core-g2c4 251658240 exit $?" >> $O/chain27.log
echo CHAIN27_DONE >> $O/chain27.log
