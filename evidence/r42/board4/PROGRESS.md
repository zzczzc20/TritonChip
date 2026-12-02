# R42 board4 worker progress (branch R42-board4; live file, newest entry last)

Brief: make the board A/B harness able to measure the link-2 image (xclbin sha256 `7c148168...fbff0`, 135 MHz) in
device time against the stored R41 run-3 baselines. Everything here is local or x86-Vivado; no thor, GB10, FPGA host or card.

## 2026-12-02 07:10 UTC
- x86: ONE read-only Vivado job (own PIDs 2901955 runner script, 2901968/2901987 launchers, 2902036 vivado) running
  `tools/r42/board4_analyze.tcl` on `level0_wrapper_postroute_physopt.dcp` (the checkpoint the bitstream was written
  from), output `~/r42link2/board4_analysis` (log `~/r42link2/board4_analysis.d/`). Source scripts copied to `~/r42link2/board4_src`.
- Finding sent to the lead (answered: approved): the measured process imports `python/tnca/operating_clock.py` from its own
  tree, so a 135 MHz round needs C4 = 44070eb0 + that one file; guard tree holds auto.py / acceptance_queue.py /
  clock_qualify.py / board_ab.py changes.
- Next: operating_clock.py per-image table, tests; clock-evidence assembly tools; HBM map; board_ab.py image specs; comparison tools.
