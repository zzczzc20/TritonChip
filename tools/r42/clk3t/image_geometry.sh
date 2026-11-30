#!/bin/bash
# image_geometry.sh TREE OUTDIR NAME CLKFIX2  (thor, nice 19, one process) -- tools/r40/image_geometry_tests.py: the BOARD-TOP RTL (tnca_multicore_hbm_xo through tnca_multicore_board_regs) at the parameters of the
# R42 final image (tools/r42/clk/images/clk_final_Z16_lf_sim.tcl: CLKFIX 268435455, CLKFIX2 16327, SHRINK 42, FMA_IMPL 465, three outlets of 512 bits x 32 ids) with CLKFIX2 overridden, running the MMIO v2 host protocol
# (code upload / readback, two 455-program grids with every result slot checked, memory controls 1/1 1/8 3/1 3/8, coherent host window, ownership handoff, deadline abort, quiesce). Exercises the reset of the
# kernel wrapper (reset_sync -> second tier), the first launch after the reset, and the outlet adapters (FREE_WR) at kernel level.
T=$1; O=$2; NAME=$3; C2=$4; mkdir -p $O; cd $T || exit 2
source ~/tc_env/env.sh >/dev/null 2>&1
( time nice -n 19 python3 tools/r40/image_geometry_tests.py --image-tcl tools/r42/clk/images/clk_final_Z16_lf_sim.tcl --rtl-param CLKFIX2=$C2 ) > $O/geom_$NAME.log 2>&1
echo "EXIT=$?" >> $O/geom_$NAME.log
