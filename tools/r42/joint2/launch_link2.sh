#!/bin/bash
# launch_link2.sh MHZ DIRSET   (x86 host, run as: nohup setsid bash launch_link2.sh 135 aggr > ... &)
# Link 2 of the R42 clock work: the joint image (clk_joint_J1_lf_fwd.tcl = clk3v bits 16,17,20,21 + clk3t bits 24-30 on the final candidate, VRF_FWD 1) from the staged tree
# ~/r42link2/stage/src_final_174b18c1 (R42 174b18c1, RTL a0f3dd9e; tarball sha256 5720360423884ba124d0470aded28de80042fadf979c1a3e797048055de3692c).
# DIRSET: "base" = the old LINK_EXTRA (SSI_SpreadSLLs only); "aggr" = SSI_SpreadSLLs + phys_opt / route / post-route phys_opt AggressiveExplore (tile screen: reg->reg plateau 5.86 -> 5.63 ns).
# No other Vivado job on the host while it runs. The build root must not exist. No card load, no approval implied.
MHZ=${1:?MHZ}; DS=${2:-aggr}
source ~/x86_link_env.sh
export XILINX_HLS=$HOME/Xilinx/Vitis_HLS/2023.2
export PATH=$XILINX_HLS/bin:$HOME/r41-codex-t9d-bin:$PATH
export TNCA_KERNEL_MHZ=$MHZ
P=--vivado.prop
case $DS in
 base) unset R42_LINK_EXTRA ;;
 aggr) export R42_LINK_EXTRA="$P run.impl_1.STEPS.PLACE_DESIGN.ARGS.DIRECTIVE=SSI_SpreadSLLs $P run.impl_1.STEPS.PHYS_OPT_DESIGN.IS_ENABLED=true $P run.impl_1.STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE=AggressiveExplore $P run.impl_1.STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE=AggressiveExplore $P run.impl_1.STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED=true $P run.impl_1.STEPS.POST_ROUTE_PHYS_OPT_DESIGN.ARGS.DIRECTIVE=AggressiveExplore" ;;
 *) echo "unknown DIRSET $DS" >&2; exit 2 ;;
esac
SRC=$HOME/r42link2/stage/src_final_174b18c1
ROOT=$HOME/r42link2/link2_${MHZ}_$DS
[ -e $ROOT ] && { echo "build root $ROOT exists" >&2; exit 2; }
cd $SRC || exit 2
echo $$ > $HOME/r42link2/link2_${MHZ}_$DS.pid
echo "$(date -u +%FT%TZ) launch MHZ=$MHZ DIRSET=$DS R42_LINK_EXTRA=${R42_LINK_EXTRA:-<default>}" >> $HOME/r42link2/launch.log
exec nice -n 5 bash flow/fpga/run_r40_attempt01.sh $ROOT $SRC/evidence/r42/clk/images/clk_joint_J1_lf_fwd.tcl
