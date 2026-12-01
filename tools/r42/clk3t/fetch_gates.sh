#!/bin/bash
# fetch_gates.sh DEST  (local) -- copies the small summaries of the thor gate runs (~/r42/clk3t_out) into DEST (evidence/r42/clk3t/gates); core logs are reduced to the cycle lines and compressed.
S=/tmp/claude-1000/-home-ubuntu-TritonChip/3dd1d4a8-6f0c-47d5-bf28-f88428fc463d/scratchpad
D=$1; mkdir -p $D
$S/t232_rsh zhongchun@tmp232.ece.ust.hk 'cd ~/r42/clk3t_out && tar c --exclude="*.vvp" --exclude="*.build" --exclude="b" --exclude="*.hex" lock1/summary.txt lock2/summary.txt mut2.log mut3.log admut.log adapter/summary.txt mesh/summary.txt top*/summary.txt geom*.log 2>/dev/null' | tar x -C $D 2>/dev/null
for f in $($S/t232_rsh zhongchun@tmp232.ece.ust.hk 'cd ~/r42/clk3t_out/core && ls *.log 2>/dev/null'); do
  $S/t232_rsh zhongchun@tmp232.ece.ust.hk "cd ~/r42/clk3t_out/core && grep -E '^ +[A-Za-z0-9_]+ \\(|^EXIT=|PASS|FAIL' $f" | gzip -9 > $D/core_$f.gz
done
ls -la $D
