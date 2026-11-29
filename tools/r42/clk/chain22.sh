#!/bin/bash
# chain22.sh (GB10): bit 18 (home pipe MEMREG: register stage on the memory request): home-pipe functional regression at CLKFIX 262144 and 263730 (with bits 1,4,5,9,10), then stand-in arms b18 and f19 (all bits 0-18)
source ~/tc_env/env.sh
O=~/r42/clk_out
cd ~/r42/clkb
for cf in 262144 263730; do
  CLKFIX=$cf nice -n 19 python3 tools/r41/g4_home_pipe_tests.py --quick --fill-chain 1 > $O/g4_b18_$cf.log 2>&1; echo "g4 CLKFIX=$cf exit $? pass $(grep -c 'CASE PASS' $O/g4_b18_$cf.log)" >> $O/chain22.log
done
while ! grep -q CHAIN21_DONE $O/chain21.log 2>/dev/null; do sleep 30; done
rm -rf ~/r42/mc/mc3_b18 ~/r42/mc/mc7_f19
bash ~/r42/clkb/tools/r42/clk/clk_mc.sh clkb tools/r42/clk/images/clk_b18_sim.tcl core-vrf-sync-v5-x8-g2c4-dp mc3_b18 ~/r42/clkb/tools/r42/clk/points_mc3.txt 2 > $O/mc3_b18.log 2>&1
bash ~/r42/clkb/tools/r42/clk/clk_mc.sh clkb tools/r42/clk/images/clk_f19_sim.tcl core-vrf-sync-v5-x8-g2c4-dp mc7_f19 ~/r42/clkb/tools/r42/clk/points_mc7.txt 2 > $O/mc7_f19.log 2>&1
echo CHAIN22_DONE >> $O/chain22.log
