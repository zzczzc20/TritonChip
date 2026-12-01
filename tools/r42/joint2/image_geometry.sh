#!/bin/bash
# image_geometry.sh  (thor, nice 19, one process; tree ~/r42/joint2) -- tools/r40/image_geometry_tests.py on the BOARD-TOP RTL at the parameters of the link-2 candidate image (tools/r42/clk/images/clk_joint_J1_lf_fwd_sim.tcl:
# CLKFIX 268435455, CLKFIX2 2134065095, SHRINK 42, FMA_IMPL 465, TENSOR_LINE_HALF 1, MAC_F32 1, VRF_FWD 1, three outlets of 512 bits x 32 ids): the MMIO v2 host protocol (code upload / readback, two 455-program grids, memory controls,
# coherent host window, ownership handoff, deadline abort, quiesce) through the kernel wrapper's reset and outlet adapters.
T=$HOME/r42/joint2; O=$HOME/r42/joint2_out/geom; mkdir -p $O; cd $T || exit 2
source ~/tc_env/env.sh >/dev/null 2>&1
( time nice -n 19 python3 tools/r40/image_geometry_tests.py --image-tcl tools/r42/clk/images/clk_joint_J1_lf_fwd_sim.tcl ) > $O/geom_J1fwd.log 2>&1
echo "EXIT=$?" >> $O/geom_J1fwd.log
touch $O/geom.done
