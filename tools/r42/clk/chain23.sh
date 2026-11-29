#!/bin/bash
# chain23.sh (GB10): bit 14 with the two-entry (skid) stage in tnca_word_line_adapter: function gates, then the stand-in arms b14 and f19 again
source ~/tc_env/env.sh
O=~/r42/clk_out
cd ~/r42/clkb
MEM_OREG=1 nice -n 19 python3 tools/r41/lsu_hybrid_tests.py > $O/lsu_hybrid_mo1_skid.log 2>&1; echo "lsu_hybrid MEM_OREG=1 skid exit $?" >> $O/chain23.log
nice -n 19 python3 tools/r42/clk/core_hybrid_clk.py --fixes 0,16384 --jobs 2 --out $O/hyb_b14s > $O/hyb_b14s.log 2>&1; echo "core hybrid 0,16384 skid exit $?" >> $O/chain23.log
rm -rf ~/r42/mc/mc3_b14s ~/r42/mc/mc7_f19s
bash ~/r42/clkb/tools/r42/clk/clk_mc.sh clkb tools/r42/clk/images/clk_b14_sim.tcl core-vrf-sync-v5-x8-g2c4-dp mc3_b14s ~/r42/clkb/tools/r42/clk/points_mc3.txt 2 > $O/mc3_b14s.log 2>&1
bash ~/r42/clkb/tools/r42/clk/clk_mc.sh clkb tools/r42/clk/images/clk_f19_sim.tcl core-vrf-sync-v5-x8-g2c4-dp mc7_f19s ~/r42/clkb/tools/r42/clk/points_mc7.txt 2 > $O/mc7_f19s.log 2>&1
nice -n 19 make BUILD=sim/build_g_run2_b14s core-run2 R42_CLKFIX=16384 > $O/gate23_run2_c16384.log 2>&1; echo "core-run2 16384 skid exit $?" >> $O/chain23.log
echo CHAIN23_DONE >> $O/chain23.log
