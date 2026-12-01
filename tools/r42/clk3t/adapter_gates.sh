#!/bin/bash
# adapter_gates.sh TREE OUTDIR  (thor, nice 19) -- the HBM outlet adapter's matrix (tools/r40/line_axi_tests.py: widths 64..512, slots, fault modes, link stages, pipelined issue, runtime limit, stream cases)
# with FREE_WR 1 (CLKFIX2 bit 28): tb_line_axi runs the DUT beside a twin that is the delivered build (FREE_WR 0, LINE_LUTRAM 0) on the same inputs and compares every output on every cycle
# (AXI address only while its valid is high). REQ_REG 0 and 1 (the image: 1), LINE_LUTRAM 0 and 1 (the image: 1).
T=$1; O=$2; mkdir -p $O; cd $T || exit 2
source ~/tc_env/env.sh >/dev/null 2>&1
: > $O/summary.txt
for rr in 0 1; do for lr in 0 1; do for fw in 0 1; do
  la=""; [ $lr = 1 ] && la="--line-lutram"
  echo "REQ_REG=$rr LINE_LUTRAM=$lr FREE_WR=$fw: $(REQ_REG=$rr FREE_WR=$fw nice -n 19 python3 tools/r40/line_axi_tests.py $la 2>&1 | tail -3 | tr '\n' ' ')" >> $O/summary.txt
done; done; done
echo ADAPTER_GATES_DONE >> $O/summary.txt
