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

## 2026-12-02 07:40 UTC
Finished (all local or x86; nothing touched thor, GB10, the FPGA host or the card):
- x86 Vivado job (PIDs 2901955 / 2902036) finished, exit 0, 07:01 to 07:18 UTC, read-only: `tools/r42/board4_analyze.tcl` on
  `level0_wrapper_postroute_physopt.dcp` (sha256 `56d21459...57a5`, the checkpoint the bitstream was written from; the brief's
  `level0_wrapper_routed.dcp` is the copy before post-route phys_opt, sha256 `5a9ebb68...00d4`; the routed timing summaries of both
  and of v++'s `dr_timing_summary.rpt` are identical: WNS +0.016, kernel +0.053, hbm +0.023, hold +0.001). Raw reports in
  `link2/reports/` (gz where large; `SHA256SUMS_decompressed`), run log `link2/analysis_run.log`.
- Findings: kernel clock period 7.407 ns (135 MHz) and hbm_aclk 2.222 ns (450 MHz) read from the checkpoint; 1,270,012 of 1,270,012
  routable nets routed, 0 routing errors; 0 failing setup and 0 failing hold endpoints in all path groups; bus skew all MET; the three
  cores and three local TMUs sit in SLR0/1/2 (placement audit pass); **56 Critical CDC findings, the (rule, source, destination) set is
  identical to the individually reviewed run-3 list (0 new, 0 absent)** and the summary table of the CDC report is identical to
  run 3's (423 / 12 / 13 / 32 / 7 / 32 / 4 / 5324); `platform_irq_logic.txt` and `platform_irq_trace.txt` have the sha256 of run 3's.
- `link2/clock_review.json` (status pass, no author exception needed: design WNS >= 0, hbm_aclk 450, DATA_CLK 135), `link2/cdc_review.draft.json`
  (a draft: no disposition written; `board4_clock.py cdc-confirm` is for the lead or the author), `link2/image_source.json` (build ledger:
  200 files of rtl/, flow/fpga/, fpga/ and the image parameters on the build host equal git `174b18c1`; tarball sha256 matches),
  `link2/xclbin_hbm_map.json` (identical to run 3's map except the `image_sha256` field; same MEM_TOPOLOGY bytes), xclbinutil dumps.
- Code: per-image table `IMAGES` in `tools/r42/board_ab.py` (run-3 registrations regenerate byte for byte), `python/tnca/operating_clock.py`
  (entry `r42-link2-135mhz`, exact), `acceptance_queue.py` (admits the link-2 sha at 135 MHz only), `clock_qualify.py verify --clock-hz`,
  `candidate_clock.py` / `candidate_identity.py` (frequency parameter, defaults unchanged), `--cross-image` in the three comparison tools,
  `tools/r42/test_board4.py` (23 tests), `tools/r42/board4_stage.sh`, `tools/r42/board4_clock.py`.
- C4 = `R42-board4-sw` (44070eb0 + python/tnca/operating_clock.py only), local ref, pushed with the final report.
Next: final registrations ab-int4 / xl-cand4 (local, untracked), final report.

## 2026-12-02 07:45 UTC -- final
- Pushed: `origin/R42-board4` (guard commit `01a2b256870c086ecf510546270bc53b4158d8cf`; later commits change only tests and this file)
  and `origin/R42-board4-sw` = C4 `d91b692f8e7542cae3b26c6385f3985145844f2c` (44070eb0 + python/tnca/operating_clock.py only).
- Local, untracked, not pushed (the lead commits them just before the launch): `spec/r42/board/ab-int4/` and `spec/r42/board/xl-cand4/`
  in this worktree (`/home/ubuntu/r42-wt/board4`), registered on C4 with `--derived-from 44070eb0 --guard-commit 01a2b256`.
- Tests: `python3 -m unittest tools/r42/test_board4.py` 24 tests OK (with `R42_LINK2_XCLBIN` set to a local copy of the xclbin; 18 run and 6 skip without,
  the end-to-end ones skip); `tools/r41/run2_board/test_*.py` all OK; `tools/performance_harness` tests: same failing sets as at the
  base commit `1e89a8a9` (missing evidence files in the sparse checkout), see the report.
- x86: no job running; no PIDs of mine alive. Nothing under `~` except `~/r42link2/board4_*` was written.

## 2026-12-02 10:55 UTC -- follow-up: one-point repeat of the original suite
- Merged origin/R42 (fast-forward; the lead's ab-int4 / xl-cand4 registrations are byte-identical to the ones generated here).
- `board_ab.py register --suite original --only POINT --of NAME` (scratch registration `ab-int4r`, not in the repo) and
  `board_compare.py --new-repeat` (both modes); tests `tools/r42/test_board4_repeat.py` (12 tests) + `test_board4.py` (24): all OK.
- Guard files unchanged since `01a2b256`; commit `547d79fb` on `origin/R42-board4`.
