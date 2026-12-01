#!/bin/bash
# joint2 variant: masks 0, 16327, 2134065095 (j1), 2134851527 (j2) with the banked VRF parameters.
# run_top_img.sh (thor, nice 19, one process) -- the 2x2 top bench at the image-defining parameters (as tools/r42/clk2/run_top_img.sh) for the clk3v masks:
#   CLKFIX 268435455 with CLKFIX2 16327 (the shipped final mask), + bits 16 and 17 (212935), + bits 16, 17 and 20 (1261511); also mask 0 as the reference
T=$HOME/r42/joint2; O=$HOME/r42/joint2_out/top_img; mkdir -p $O; cd $T || exit 1
source ~/tc_env/env.sh >/dev/null 2>&1
RTLY="-y rtl/common -y rtl/core -y rtl/gen -y rtl/nuca -y rtl/noc -y rtl/tile -y rtl/fpga -y rtl -I rtl/noc -I rtl/common"
make BUILD=$O/b $O/b/t10_mesh.hex $O/b/t24_amo_mesh.hex >/dev/null 2>&1
: > $O/summary.txt
run() { # name clkfix clkfix2 extra-params
  nm=$1; cf=$2; c2=$3; shift 3
  v=$O/top_$nm.vvp
  iverilog -g2005 $RTLY -P tb_tnca_top.CLKFIX2=$c2 -P tb_tnca_top.CLKFIX=$cf -P tb_tnca_top.DCO_RW=1 -P tb_tnca_top.DCO_TLWP=2 "$@" -o $v $T/tools/r42/clk3v/tb_tnca_top_img.v rtl/tnca_top.v tb/common/tnca_dram_model.v > $O/build_$nm.log 2>&1
  for p in t10_mesh t24_amo_mesh; do
    extra="+needmesh"; [ $p = t10_mesh ] && extra="+needevict +needmesh"
    echo "$nm $p: $(nice -n 19 vvp $v +hex=$O/b/$p.hex +maxcycles=2000000 $extra 2>&1 | grep -E '^(PASS|FAIL|cycles=|tb_)' | tr '\n' ' ')" >> $O/summary.txt
  done
}
BNK="-P tb_tnca_top.USE_BANKED_VRF=1 -P tb_tnca_top.VRF_BYPASS=1 -P tb_tnca_top.FE_NOBUBBLE=1 -P tb_tnca_top.VRF_PREFETCH=1"
IMG="-P tb_tnca_top.FMA_IMPL=465 -P tb_tnca_top.MAC_DP=1 -P tb_tnca_top.MAC_CUTS=29 -P tb_tnca_top.MAC_F32=1 -P tb_tnca_top.TENSOR_LINE=1 -P tb_tnca_top.TENSOR_LINE_HALF=1 -P tb_tnca_top.SHRINK=42"
run ref_bank 0 0 $IMG $BNK
run full_bank 268435455 16327 $IMG $BNK
run j1_bank 268435455 2134065095 $IMG $BNK
run j2_bank 268435455 2134851527 $IMG $BNK
echo DONE >> $O/summary.txt
