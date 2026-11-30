#!/bin/bash
# mesh_gates.sh TREE OUTDIR  (thor, nice 19) -- tb_mesh (2x2 mesh, random traffic and back-pressure, per-flow order check, trace hash) with the reset options of R42 clk / clk3t:
#   RST_LOC (clk bit 11, per-router reset copy; the first injection waits 4 cycles), + RST_LINK (CLKFIX2 bit 29), + RSTD (bit 30), at LINK_STAGES 0 / 1 / 2 (NOC_LINK_STAGES 2 in the image), ROUTER_FAST 0 / 1,
#   seeds 1..2, 6000 packets. Every run must print PASS; the trace hash and the packet counts of the options must equal those of RST_LOC alone.
T=$1; O=$2; mkdir -p $O; cd $T || exit 2
source ~/tc_env/env.sh >/dev/null 2>&1
: > $O/summary.txt
for ls in 0 1 2; do for rf in 0 1; do
  for cfg in "0 0 0 0" "1 0 0 4" "1 1 0 4" "1 0 1 4" "1 1 1 4" "0 1 1 4"; do
    set -- $cfg; rl=$1; rk=$2; rd=$3; rw=$4
    v=$O/m_${ls}${rf}${rl}${rk}${rd}.vvp
    iverilog -g2012 -Irtl/common -Irtl/noc -y rtl/common -y rtl/noc -s tb_mesh -Ptb_mesh.LINK_STAGES=$ls -Ptb_mesh.ROUTER_FAST=$rf -Ptb_mesh.RST_LOC=$rl -Ptb_mesh.RST_LINK=$rk -Ptb_mesh.RSTD=$rd -Ptb_mesh.RST_WAIT=$rw \
      -o $v tb/noc/tb_mesh.v rtl/noc/tnca_mesh.v > $O/b_${ls}${rf}${rl}${rk}${rd}.log 2>&1 || { echo "BUILD FAIL ls=$ls rf=$rf loc=$rl link=$rk rstd=$rd" >> $O/summary.txt; continue; }
    for sd in 1 2; do
      echo "ls=$ls rf=$rf loc=$rl link=$rk rstd=$rd seed=$sd: $(nice -n 19 vvp $v +npkt=6000 +seed=$sd 2>&1 | grep -E 'trace_hash|PASS|FAIL|FATAL|sent|received' | tr '\n' ' ')" >> $O/summary.txt
    done
    rm -f $v
  done
done; done
echo MESH_GATES_DONE >> $O/summary.txt
