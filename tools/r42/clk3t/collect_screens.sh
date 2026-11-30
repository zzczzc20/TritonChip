#!/bin/bash
# collect_screens.sh DEST NAME...  (local) -- fetches the reports of x86 screens ~/r42_clk3t_out/NAME (tile screens: timing_routed.rpt, utilization_routed.rpt, endpoints.csv, top_paths_routed.rpt) into DEST/NAME, compressed.
S=/tmp/claude-1000/-home-ubuntu-TritonChip/3dd1d4a8-6f0c-47d5-bf28-f88428fc463d/scratchpad
D=$1; shift
for n in "$@"; do
  mkdir -p $D/$n
  for f in timing_routed.rpt utilization_routed.rpt endpoints.csv top_paths_routed.rpt; do
    timeout 300 $S/vx "cat ~/r42_clk3t_out/$n/$f 2>/dev/null" | gzip -9 > $D/$n/$f.gz
  done
  ls -la $D/$n
done
