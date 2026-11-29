#!/bin/bash
# chain13b.sh (GB10): the stand-in arms of bits 11-13 again after the nested-generate fix in tnca_top/tnca_tile (chain13's arms failed to elaborate; its line_axi and hybrid-core results stand)
source ~/tc_env/env.sh
O=~/r42/clk_out
rm -rf ~/r42/mc/mc3_r11 ~/r42/mc/mc3_r12 ~/r42/mc/mc3_r13 ~/r42/mc/mc7_f14
for arm in r11 r12 r13; do
  bash ~/r42/clkb/tools/r42/clk/clk_mc.sh clkb tools/r42/clk/images/clk_${arm}_sim.tcl core-vrf-sync-v5-x8-g2c4-dp mc3_${arm} ~/r42/clkb/tools/r42/clk/points_mc3.txt 2 > $O/mc3_${arm}.log 2>&1
done
bash ~/r42/clkb/tools/r42/clk/clk_mc.sh clkb tools/r42/clk/images/clk_f14_sim.tcl core-vrf-sync-v5-x8-g2c4-dp mc7_f14 ~/r42/clkb/tools/r42/clk/points_mc7.txt 2 > $O/mc7_f14.log 2>&1
echo CHAIN13B_DONE >> $O/chain13.log
