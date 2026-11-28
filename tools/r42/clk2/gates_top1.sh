#!/bin/bash
# gates_top1.sh TREE OUTDIR RW TLWP MASK PROG  (GB10) -- one tb_tnca_top run: DCO_REGISTER_WRITES=RW, DCO_TLW_PIPE_STAGES=TLWP, CLKFIX2=MASK
R=$1; O=$2; RW=$3; TL=$4; M=$5; P=$6; mkdir -p $O; cd $R || exit 2
source ~/tc_env/env.sh >/dev/null 2>&1
RTL=$R/rtl
RTLY="-y $RTL/common -y $RTL/core -y $RTL/gen -y $RTL/nuca -y $RTL/noc -y $RTL/tile -y $RTL/fpga -y $RTL -I $RTL/noc"
[ -f $O/b/$P.hex ] || make BUILD=$O/b $O/b/$P.hex >/dev/null 2>&1
v=$O/top_rw${RW}_t${TL}_m${M}.vvp
iverilog -g2005 -I $RTL/common $RTLY -P tb_tnca_top.CLKFIX2=$M -P tb_tnca_top.DCO_RW=$RW -P tb_tnca_top.DCO_TLWP=$TL -o $v tb/top/tb_tnca_top.v $RTL/tnca_top.v tb/common/tnca_dram_model.v 2>&1 | grep -v warning | head -3
extra="+needmesh"; [ $P = t10_mesh ] && extra="+needevict +needmesh"
echo "rw=$RW tlwp=$TL CLKFIX2=$M $P: $(nice -n 19 vvp $v +hex=$O/b/$P.hex +maxcycles=2000000 $extra 2>&1 | grep -E '^(PASS|FAIL|cycles=|tb_)' | tr '\n' ' ')"
