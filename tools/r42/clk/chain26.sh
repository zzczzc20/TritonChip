#!/bin/bash
# chain26.sh (GB10): gates of bits 20 (TOKPRE), 21 (MSOH), 22 (REQ_LOAD): all cycle-exact. Home-pipe miter against origin/R42's module and g4 for 21; hybrid core bench, core-run2 and core-g2c4 at 20+22.
source ~/tc_env/env.sh
O=~/r42/clk_out
cd ~/r42/clkb
rm -rf $O/miter_b21
REF=1 REFFILE=$HOME/r42/clk_base/rtl/nuca/tnca_home_pipe.v CFS="2097152 2228224 2228258" COMBOS="0:0 2:2" CYC=100000 nice -n 19 bash tools/r42/clk/run_home_miter_clk.sh ~/r42/clkb $O/miter_b21 2 > $O/miter_b21.log 2>&1; echo "miter bit 21 exit $? pass $(grep -c 'MITER PASS' $O/miter_b21/*.log | grep -c ':1')/$(ls $O/miter_b21/*.log | wc -l)" >> $O/chain26.log
CLKFIX=2097152 nice -n 19 python3 tools/r41/g4_home_pipe_tests.py --quick --fill-chain 1 > $O/g4_b21.log 2>&1; echo "g4 bit 21 exit $? $(grep 'HOME PIPE' $O/g4_b21.log | tail -n 1)" >> $O/chain26.log
nice -n 19 python3 tools/r42/clk/core_hybrid_clk.py --fixes 0,1048576,4194304,5242880 --jobs 2 --out $O/hyb_b2022 > $O/hyb_b2022.log 2>&1; echo "core hybrid 0,20,22,20+22 exit $?" >> $O/chain26.log
nice -n 19 make BUILD=sim/build_g_run2_b2022 core-run2 R42_CLKFIX=5242880 > $O/gate26_run2.log 2>&1; echo "core-run2 5242880 exit $?" >> $O/chain26.log
grep -E "^  [a-z0-9_]+ \(.*(PASS|FAIL)" $O/gate26_run2.log > $O/gate26_run2.cycles
nice -n 19 make BUILD=sim/build_g_g2c4_b2022 core-g2c4 R42_CLKFIX=5242880 > $O/gate26_g2c4.log 2>&1; echo "core-g2c4 5242880 exit $?" >> $O/chain26.log
echo CHAIN26_DONE >> $O/chain26.log
