#!/bin/bash
# top bench at the image-defining parameters (thor, nice 19, one process)
T=$HOME/r42/fix_m; O=$HOME/r42/top_img_out; mkdir -p $O; cd $T || exit 1
source ~/tc_env/env.sh >/dev/null 2>&1
RTLY="-y rtl/common -y rtl/core -y rtl/gen -y rtl/nuca -y rtl/noc -y rtl/tile -y rtl/fpga -y rtl -I rtl/noc -I rtl/common"
make BUILD=$O/b $O/b/t10_mesh.hex $O/b/t24_amo_mesh.hex >/dev/null 2>&1
: > $O/summary.txt
run() { # name clkfix clkfix2 extra-params
  nm=$1; cf=$2; c2=$3; shift 3
  v=$O/top_$nm.vvp
  iverilog -g2005 $RTLY -P tb_tnca_top.CLKFIX2=$c2 -P tb_tnca_top.CLKFIX=$cf -P tb_tnca_top.DCO_RW=1 -P tb_tnca_top.DCO_TLWP=2 "$@" -o $v $HOME/r42/topimg/tb_tnca_top_img.v rtl/tnca_top.v tb/common/tnca_dram_model.v > $O/build_$nm.log 2>&1
  for p in t10_mesh t24_amo_mesh; do
    extra="+needmesh"; [ $p = t10_mesh ] && extra="+needevict +needmesh"
    echo "$nm $p: $(nice -n 19 vvp $v +hex=$O/b/$p.hex +maxcycles=2000000 $extra 2>&1 | grep -E '^(PASS|FAIL|cycles=|tb_)' | tr '\n' ' ')" >> $O/summary.txt
  done
}
IMG="-P tb_tnca_top.FMA_IMPL=465 -P tb_tnca_top.MAC_DP=1 -P tb_tnca_top.MAC_CUTS=29 -P tb_tnca_top.MAC_F32=1 -P tb_tnca_top.TENSOR_LINE=1 -P tb_tnca_top.TENSOR_LINE_HALF=1"
run ref_img 0 0 $IMG
run img_shrink 0 0 $IMG -P tb_tnca_top.SHRINK=42
run full 268435455 16327 $IMG -P tb_tnca_top.SHRINK=42
run full_noshrink 268435455 16327 $IMG
echo DONE >> $O/summary.txt
