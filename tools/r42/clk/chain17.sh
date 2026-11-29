#!/bin/bash
# chain17.sh (GB10): stand-in arms of bits 14 (MEM_OREG), 15 (LREG) and all bits 0-15 on tree ~/r42/clkb
source ~/tc_env/env.sh
O=~/r42/clk_out
for arm in b14 b15; do
  bash ~/r42/clkb/tools/r42/clk/clk_mc.sh clkb tools/r42/clk/images/clk_${arm}_sim.tcl core-vrf-sync-v5-x8-g2c4-dp mc3_${arm} ~/r42/clkb/tools/r42/clk/points_mc3.txt 2 > $O/mc3_${arm}.log 2>&1
done
bash ~/r42/clkb/tools/r42/clk/clk_mc.sh clkb tools/r42/clk/images/clk_f16_sim.tcl core-vrf-sync-v5-x8-g2c4-dp mc7_f16 ~/r42/clkb/tools/r42/clk/points_mc7.txt 2 > $O/mc7_f16.log 2>&1
echo CHAIN17_DONE >> $O/chain17.log
