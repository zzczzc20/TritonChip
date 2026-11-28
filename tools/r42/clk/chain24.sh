#!/bin/bash
# chain24.sh (GB10): bit 16 (SREP) again after the matrix row/accumulator-read copies were added: hybrid core bench, core-run2, stand-in arms b16 and r11 (bit 11 with the core-wide copy in the tile)
source ~/tc_env/env.sh
O=~/r42/clk_out
while ! grep -q CHAIN23_DONE $O/chain23.log 2>/dev/null; do sleep 30; done
cd ~/r42/clkb
nice -n 19 python3 tools/r42/clk/core_hybrid_clk.py --fixes 0,65536 --jobs 2 --out $O/hyb_b16b > $O/hyb_b16b.log 2>&1; echo "core hybrid 0,65536 v2 exit $?" >> $O/chain24.log
nice -n 19 make BUILD=sim/build_g_run2_b16b core-run2 R42_CLKFIX=65536 > $O/gate24_run2_c65536.log 2>&1; echo "core-run2 65536 v2 exit $?" >> $O/chain24.log
grep -E "^  [a-z0-9_]+ \(.*(PASS|FAIL)" $O/gate24_run2_c65536.log > $O/gate24_run2_c65536.cycles
rm -rf ~/r42/mc/mc3_b16b ~/r42/mc/mc3_r11b
bash ~/r42/clkb/tools/r42/clk/clk_mc.sh clkb tools/r42/clk/images/clk_b16_sim.tcl core-vrf-sync-v5-x8-g2c4-dp mc3_b16b ~/r42/clkb/tools/r42/clk/points_mc3.txt 2 > $O/mc3_b16b.log 2>&1
bash ~/r42/clkb/tools/r42/clk/clk_mc.sh clkb tools/r42/clk/images/clk_r11_sim.tcl core-vrf-sync-v5-x8-g2c4-dp mc3_r11b ~/r42/clkb/tools/r42/clk/points_mc3.txt 2 > $O/mc3_r11b.log 2>&1
echo CHAIN24_DONE >> $O/chain24.log
