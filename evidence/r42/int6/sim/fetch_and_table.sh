#!/bin/bash
S=/tmp/claude-1000/-home-ubuntu-TritonChip/3dd1d4a8-6f0c-47d5-bf28-f88428fc463d/scratchpad
for A in base cand; do
  $S/t232_rsh zhongchun@tmp232.ece.ust.hk "cd ~/r42/int6_out/sim_$A && tar cf - *.jsonl 2>/dev/null" < /dev/null | tar xf - -C $S/int6_sim/sim_$A 2>/dev/null
done
python3 /home/ubuntu/r42-wt/int6/tools/r42/int6/sim_table.py $S/int6_sim/sim_base $S/int6_sim/sim_cand
