#!/bin/bash
# chain18.sh (GB10): bit 16 (SREP: copies of the scalar operand forward network per consumer group) gates on tree ~/r42/clkb, after chain16 and chain17
source ~/tc_env/env.sh
O=~/r42/clk_out
while ! grep -q CHAIN16_DONE $O/chain16.log 2>/dev/null; do sleep 30; done
cd ~/r42/clkb
nice -n 19 python3 tools/r42/clk/core_hybrid_clk.py --fixes 0,65536 --jobs 2 --out $O/hyb_b16 > $O/hyb_b16.log 2>&1; echo "core hybrid 0,65536 exit $?" >> $O/chain18.log
nice -n 19 make BUILD=sim/build_g_run2_b16 core-run2 R42_CLKFIX=65536 > $O/gate18_run2_c65536.log 2>&1; echo "core-run2 65536 exit $?" >> $O/chain18.log
grep -E "^  [a-z0-9_]+ \(.*(PASS|FAIL)" $O/gate18_run2_c65536.log > $O/gate18_run2_c65536.cycles
while ! grep -q CHAIN17_DONE $O/chain17.log 2>/dev/null; do sleep 30; done
bash ~/r42/clkb/tools/r42/clk/clk_mc.sh clkb tools/r42/clk/images/clk_b16_sim.tcl core-vrf-sync-v5-x8-g2c4-dp mc3_b16 ~/r42/clkb/tools/r42/clk/points_mc3.txt 2 > $O/mc3_b16.log 2>&1
bash ~/r42/clkb/tools/r42/clk/clk_mc.sh clkb tools/r42/clk/images/clk_f17_sim.tcl core-vrf-sync-v5-x8-g2c4-dp mc7_f17 ~/r42/clkb/tools/r42/clk/points_mc7.txt 2 > $O/mc7_f17.log 2>&1
echo CHAIN18_DONE >> $O/chain18.log
