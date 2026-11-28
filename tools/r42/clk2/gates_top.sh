#!/bin/bash
# gates_top.sh TREE OUTDIR  (GB10, nice 19) -- tb_tnca_top (2x2 system: cores, slices, TMU, mesh), single-role runs of the programs of `make top`
# (t10_mesh, t24_amo_mesh), DCO_REGISTER_WRITES 1 / DCO_TLW_PIPE_STAGES 2 (the image's setting), at CLKFIX2 = 0 (reference), 1024 (bit 10, TMU
# input registers), 2048 (bit 11, fast router) and 3072 (both). Prints the PASS line and cycle count of every run; bit 11 must give the cycles of 0.
R=$1; O=$2; mkdir -p $O; cd $R || exit 2
source ~/tc_env/env.sh >/dev/null 2>&1
RTL=$R/rtl
RTLY="-y $RTL/common -y $RTL/core -y $RTL/gen -y $RTL/nuca -y $RTL/noc -y $RTL/tile -y $RTL/fpga -y $RTL -I $RTL/noc"
make BUILD=$O/b $O/b/t10_mesh.hex $O/b/t24_amo_mesh.hex >/dev/null 2>&1; ls $O/b/*.hex 2>/dev/null | head -3
for m in ${TOP_MASKS:-0 2048 1024 3072}; do
  v=$O/top_m${m}.vvp
  iverilog -g2005 -I $RTL/common $RTLY -P tb_tnca_top.CLKFIX2=$m -P tb_tnca_top.CLKFIX=${TOP_CLKFIX:-0} -P tb_tnca_top.DCO_RW=1 -P tb_tnca_top.DCO_TLWP=2 -o $v tb/top/tb_tnca_top.v $RTL/tnca_top.v tb/common/tnca_dram_model.v 2>&1 | grep -v warning | head -5
  for p in t10_mesh t24_amo_mesh; do
    extra="+needmesh"; [ $p = t10_mesh ] && extra="+needevict +needmesh"
    echo "CLKFIX=${TOP_CLKFIX:-0} CLKFIX2=$m $p: $(nice -n 19 vvp $v +hex=$O/b/$p.hex +maxcycles=2000000 $extra 2>&1 | grep -E '^(PASS|FAIL|cycles=|tb_)' | tr '\n' ' ')"
  done
done
echo TOP_GATES_DONE
