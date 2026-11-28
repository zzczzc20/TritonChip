#!/bin/bash
# chain15.sh (GB10): core-run2 and core-g2c4 with bit 11 (RSTTREE) on, after the gates at CLKFIX 0 (chain14); rows must PASS, cycles identical (the copy is outside the datapath)
source ~/tc_env/env.sh
O=~/r42/clk_out
while ! grep -q CHAIN14_DONE $O/gate14_unit.log 2>/dev/null; do sleep 30; done
cd ~/r42/clkb
nice -n 19 make BUILD=sim/build_g_run2_r11 core-run2 R42_CLKFIX=2048 > $O/gate15_run2_c2048.log 2>&1
grep -E "^  [a-z0-9_]+ \(.*(PASS|FAIL)" $O/gate15_run2_c2048.log > $O/gate15_run2_c2048.cycles
nice -n 19 make BUILD=sim/build_g_g2c4_r11 core-g2c4 R42_CLKFIX=2048 > $O/gate15_g2c4_c2048.log 2>&1
echo CHAIN15_DONE >> $O/gate15_g2c4_c2048.log
