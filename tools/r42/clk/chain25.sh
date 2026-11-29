#!/bin/bash
# chain25.sh (GB10): bit 19 (SLOW_DIRECT, cycle-exact rewrite of the word-path admission): hybrid core bench and core-run2 must be cycle-identical to CLKFIX 0
source ~/tc_env/env.sh
O=~/r42/clk_out
while ! grep -q CHAIN24_DONE $O/chain24.log 2>/dev/null; do sleep 30; done
cd ~/r42/clkb
nice -n 19 python3 tools/r42/clk/core_hybrid_clk.py --fixes 0,524288 --jobs 2 --out $O/hyb_b19 > $O/hyb_b19.log 2>&1; echo "core hybrid 0,524288 exit $?" >> $O/chain25.log
nice -n 19 make BUILD=sim/build_g_run2_b19 core-run2 R42_CLKFIX=524288 > $O/gate25_run2_c524288.log 2>&1; echo "core-run2 524288 exit $?" >> $O/chain25.log
grep -E "^  [a-z0-9_]+ \(.*(PASS|FAIL)" $O/gate25_run2_c524288.log > $O/gate25_run2_c524288.cycles
echo CHAIN25_DONE >> $O/chain25.log
