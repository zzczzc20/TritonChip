#!/bin/bash
# chain16.sh (GB10): bit 14 (MEM_OREG: register stage on the word-path memory request) function gates on tree ~/r42/clkb
source ~/tc_env/env.sh
O=~/r42/clk_out
cd ~/r42/clkb
MEM_OREG=1 nice -n 19 python3 tools/r41/lsu_hybrid_tests.py > $O/lsu_hybrid_mo1.log 2>&1; echo "lsu_hybrid MEM_OREG=1 exit $?" >> $O/chain16.log
MEM_OREG=0 nice -n 19 python3 tools/r41/lsu_hybrid_tests.py > $O/lsu_hybrid_mo0.log 2>&1; echo "lsu_hybrid MEM_OREG=0 exit $?" >> $O/chain16.log
nice -n 19 python3 tools/r42/clk/core_hybrid_clk.py --fixes 0,16384 --jobs 2 --out $O/hyb_b14 > $O/hyb_b14.log 2>&1; echo "core hybrid 0,16384 exit $?" >> $O/chain16.log
nice -n 19 make BUILD=sim/build_g_run2_b14 core-run2 R42_CLKFIX=16384 > $O/gate16_run2_c16384.log 2>&1; echo "core-run2 16384 exit $?" >> $O/chain16.log
echo CHAIN16_DONE >> $O/chain16.log
