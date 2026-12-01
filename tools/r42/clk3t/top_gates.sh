#!/bin/bash
# top_gates.sh TREE OUTDIR "NAME:CLKFIX2 ..." [TB]  (thor, nice 19, one process) -- the 2x2 top bench at the image-defining parameters (FMA_IMPL 465, MAC_DP 1, MAC_F32 1, TENSOR_LINE 1,
# TENSOR_LINE_HALF 1, SHRINK 42, CLKFIX 268435455) for each NAME:CLKFIX2 pair; runs t10_mesh and t24_amo_mesh and prints PASS / FAIL and the cycle count of each.
# TB defaults to tools/r42/clk2/tb_tnca_top_img.v (extra plusargs for the programs in EXTRA_ARGS).
T=$1; O=$2; MASKS=$3; TB=${4:-tools/r42/clk2/tb_tnca_top_img.v}
mkdir -p $O; cd $T || exit 2
source ~/tc_env/env.sh >/dev/null 2>&1
RTLY="-y rtl/common -y rtl/core -y rtl/gen -y rtl/nuca -y rtl/noc -y rtl/tile -y rtl/fpga -y rtl -I rtl/noc -I rtl/common"
make BUILD=$O/b $O/b/t10_mesh.hex $O/b/t24_amo_mesh.hex >/dev/null 2>&1
IMG="-P tb_tnca_top.FMA_IMPL=465 -P tb_tnca_top.MAC_DP=1 -P tb_tnca_top.MAC_F32=1 -P tb_tnca_top.TENSOR_LINE=1 -P tb_tnca_top.TENSOR_LINE_HALF=1 -P tb_tnca_top.SHRINK=42"
: > $O/summary.txt
for nm in $MASKS; do
  name=${nm%%:*}; c2=${nm##*:}
  cf=268435455; [ "$name" = "ref" ] && cf=0
  v=$O/top_$name.vvp
  iverilog -g2005 $RTLY -P tb_tnca_top.CLKFIX2=$c2 -P tb_tnca_top.CLKFIX=$cf -P tb_tnca_top.DCO_RW=1 -P tb_tnca_top.DCO_TLWP=2 $IMG -o $v $TB rtl/tnca_top.v tb/common/tnca_dram_model.v > $O/build_$name.log 2>&1 \
    || { echo "$name CLKFIX2=$c2 BUILD FAIL" >> $O/summary.txt; continue; }
  for p in t10_mesh t24_amo_mesh; do
    extra="+needmesh"; [ $p = t10_mesh ] && extra="+needevict +needmesh"
    echo "$name CLKFIX=$cf CLKFIX2=$c2 $p: $(nice -n 19 vvp $v +hex=$O/b/$p.hex +maxcycles=2000000 $extra $EXTRA_ARGS 2>&1 | grep -E '^(PASS|FAIL|cycles=|tb_)' | tr '\n' ' ')" >> $O/summary.txt
  done
  rm -f $v
done
echo TOP_GATES_DONE >> $O/summary.txt
