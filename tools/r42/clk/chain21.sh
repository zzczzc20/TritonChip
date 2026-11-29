#!/bin/bash
# chain21.sh (GB10): stand-in arm b14 (bit 14 alone, the stage now in tnca_word_line_adapter) after chain18
source ~/tc_env/env.sh
O=~/r42/clk_out
while ! grep -q CHAIN18_DONE $O/chain18.log 2>/dev/null; do sleep 30; done
rm -rf ~/r42/mc/mc3_b14
bash ~/r42/clkb/tools/r42/clk/clk_mc.sh clkb tools/r42/clk/images/clk_b14_sim.tcl core-vrf-sync-v5-x8-g2c4-dp mc3_b14 ~/r42/clkb/tools/r42/clk/points_mc3.txt 2 > $O/mc3_b14.log 2>&1
echo CHAIN21_DONE >> $O/chain21.log
