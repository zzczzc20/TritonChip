# R42 round 5, worker `tiny` (branch R42-tiny): progress log

Rules: SOFTWARE ONLY, no board, domain labels on every number (board = round-4 records only; sim = single-core RTL stand-in, profile
core-vrf-sync-v5-x8-g2c4-dp; TLM). Host: edits locally, runs on thor `~/r42/tiny` (tree) and `~/r42/tiny_out` (output), at most 2 jobs, nice 19.

## 2026-12-07 ~10:30 UTC -- first findings (board records only, no new measurement)

Source: `tools/r42/tiny/records_table.py` over the round-4 `ab-int4` records and the R41 run-3 baseline records;
full table `evidence/r42/tiny/records_tiny.{md,json}` (domain: board, device-cycles-serial-grid medians, R42 135 MHz, R41 100 MHz).

1. The tiny tier is NOT a bag of launch floors. 27 points, median 2,254 cycles, geomean cycles ratio R41/R42 1.578, device time 2.131x (= 1.578 x 1.35).
   Smallest launch in all 113 original points: 200 cycles (a 1-program kernel). Floor share = launches x 200 / total:
   single-launch points 5-34 % (add fp32 n256 0.34, transpose 0.23, silu 0.23, cumsum 0.20, matmul fp16 0.14, layernorm 0.09, linear 0.05);
   composite points 1-6 % (llama_decode 42 launches 0.06, others 0.01-0.03). So a launch/accept floor of ~200 cycles bounds only the very smallest kernels.
2. The 27 points fall in three groups (cycles R42):
   - 13 single-kernel elementwise / reduction / gather points, 580-2,500 cycles (add, transpose, silu, cumsum, swiglu, gelu, rmsnorm, softmax x2, argmax, layernorm, embedding): bound term mem_bytes, eta 0.06-0.74
     (3-core bound is the 1-core bound / 3 at best, so eta understates the headroom).
   - 8 single-kernel GEMM-shaped points (bmm, matmul fp16/fp32, gemv, linear) 1.4k-3.7k cycles, and rope / attention decode / prefill (3-7 launches, 4k-12k).
   - 6 composite model points: mlp 35.7k, conv2d 60k, gpt2_block 85k, llama_decode 135k, resnet_block 145k, llama_prefill 269k. In them the matmul / convolution templates are 60-95 % of the cycles (conv2d: tem_convolution_2 = 55,218 of 60,230; resnet: two tem_convolution = 129k of 145k). These belong to the `nt` and `conv` workers.
3. Host protocol is not in the metric: `device-graph-makespan` (first accepted launch to last completion) is 12x (mlp, 2 launches) to 170x (attention_prefill, 7 launches) the serial-grid time on the same points; the serial-grid value counts only launch-accept to core-idle. So the host launch protocol cannot be the cause of the tiny-tier gap in the certified metric.
4. Where R42 gained over R41 on tiny single-launch points: grid sizes shrank (16->8, 63->8, 64->8 programs: add fp16 n1000 63 -> 8 programs 2.16x; embedding 64 -> 8 programs 7.86x; cumsum, rmsnorm, layernorm, transpose 1.5-2.6x with identical grids = HW levers), points with the same grid and the same kernel gained only the 1.2-1.4x of the cycle-level levers (add/silu/swiglu/gelu 1.21-1.35x).
   Softmax fp32 r3 c37 did not gain at all (1,957 vs 1,936 cycles, 0.99x).

## Next (running)
- thor: baseline of the unchanged head (tree copy `~/r42/tiny_base`, tiny tier, single-core RTL, 2 jobs) -> `~/r42/out/tiny_head_base.jsonl`.
- thor: compile-only kernel dump of the tiny tier at the head (done, `~/r42/tiny_out/dump_head`, 76 kernels); static look: every tiny kernel starts with 3-4 pointer loads from the argument block (`s.ld.d`), reduction loops run one load -> convert -> accumulate chain per iteration (no overlap across iterations), and `v.rcp.approx` + Newton is executed at run time for division by compile-time constants (layernorm 2x per program, rmsnorm 1x).
- Then: counters (`--counters`) per kernel on the stand-in to split issue / stall_lsu / hazard / frontend, empty-kernel floor measurement.

## 2026-12-07 ~10:15 UTC (18:15 HKT) -- static findings from the compile-only kernel dump of the tiny tier at the R42 head (domain: compiler output, no cycles yet)

Dump: `~/r42/tiny_out/dump_head` on thor (76 kernels, `.s` / `.hex` / IR stages), script `tools/r42/tiny/tiny_dump` (compile-only, 2 jobs, 130 s). Static scan: `.li` words, divisions, fences per kernel.

A. `.li` is four words for every scalar constant (`s.movz` + three `s.movk`, a dependent chain of four, each movk waiting two cycles for the previous one). `codegen._materialise` only
   shortened values below 2**16. The 32-bit binary32 patterns the vector math uses as constants (0.5, 1.0, -inf, NaN, log2 e, ...) need one or two words (movz with `lsl #16`; a small negative number is one `s.movn`).
   Static counts in the tiny dump: gelu 7 `.li` (28 words -> 11), silu 3 (12 -> 5), softmax 5 (20 -> 7), layernorm / rmsnorm 5 (20 -> 6), the GEMM templates 4-12.
   That is 10-13 % of the static words of the small reduction / pointwise kernels. First patch written (`const_words` in codegen.py; exact for all 64-bit patterns, 22k random values checked); not yet run on the simulator.
B. The embedding + RMSNorm kernels (`triton_red_fused_*embedding_mean_mul_pow_rsqrt_*`, 440-735 words) build the 64-bit gather index of the embedding row lane by lane
   (`v.extract` / `s.or` / `s.add` / `v.insert` x 16 lanes, about 330 instructions per loop iteration, then a `narrow_ok` trap check, then a gather) although the row base is one scalar
   (`s.ld.d` of the token id, "the same in every lane") plus a contiguous arange: the second pass of the same kernel (`for_5`, in_ptr2) is a single contiguous `v.ld.h`.
   Board cycles of these launches in `model.llama_prefill/tiny` (grid 16): 22,563 + 22,584 + 20,761 + 15,440 = 81,348 of 268,670 (30 %); in `model.llama_decode/tiny` (grid 1) 7,875 of 135,302 (5.8 %).
   Candidate (general): treat `where(uniform cond, uniform a, uniform b)` and the i64 `idx * stride + arange` of a loaded scalar as uniform scalar + contiguous, so the load becomes one vector load.
C. The GEMM templates (`tem_*`, bmm shown) execute a scalar signed-division preamble per program (sign fix-up, `cmp.eq divisor,1`, branch over a 32-iteration restoring loop) for
   `pid % group_size` and `(pid % width) // group_size`; with `group_size` a function of the program id (Inductor's GROUP_M arithmetic) the compiler cannot prove it constant. The loop is skipped when
   the divisor is 1 (all tiny points), but the sign handling is about 25 scalar instructions per division (a dependent chain of about twelve two-cycle operations) in every program.
D. `v.rcp.approx` + Newton (about 45-50 cycles of dependent latency: SFU 28 + three FMA-class operations of 5) is executed at run time for division by compile-time constants:
   layernorm 2x per program (mean, variance), rmsnorm 1x (mean). A constant divisor could be folded to RN(1/c) (the refined reciprocal equals it unless 1/c is within 2**-44 of a rounding midpoint).
E. Largest single launches of the tiny tier (board, R42): the two `tem_convolution` of resnet_block 67k + 62k, conv2d 55k (conv worker), `tem_addmm_gelu_t` 26.8k (mlp) and 26.6k (gpt2), `poi_sdpa` 2669-word kernel 25.3k + 25.1k (llama_prefill),
   the four embedding RMSNorm launches 81k (llama_prefill), `tem_..._mm_mul_silu` 11.7k (x4 in llama). The sum of the GEMM / conv templates is 60-95 % of every composite tiny point.

## Next
- the baseline run of the unchanged head is still running (2 jobs, started 17:47 HKT); the probe build and the empty-kernel ladder start when it ends (job limit).
- tools written: `tiny_probe.v` (R-stage issue / hold / bubble per cycle, from the xfer worker's probe idea), `tiny_mkprobe.sh`, `tiny_pt.sh`, `tiny_trace.py` (per-instruction attribution), `floor_bench.py` (micro-kernel ladder for the launch floor).

## 2026-12-07 ~11:00 HKT-evening (18:25 HKT) -- stand-in measurements: floor, where the cycles go, first two mechanisms (domain: sim = single-core RTL stand-in, profile core-vrf-sync-v5-x8-g2c4-dp, default knobs)

The head baseline run was stopped after two points (llama_decode 177,017 and gpt2_block 173,811 cycles, both identical to the round-3 run `int3_tiny.jsonl`) to free the two job slots for diagnostics; every head probe
run since (add 825, silu 1462, layernorm 2043, softmax fp32 1340 / fp16 2465, matmul 1007, gelu 1972, rmsnorm 1406, transpose 2268, bmm 1864, cumsum 1075, embedding 4248; 13 of 13 points) reproduced the `int3` number
exactly, so the unchanged head = `int3_tiny.jsonl` for the stand-in (RTL deterministic). Points the candidate does not change are not re-run (code identity by hex hash, `tools/r42/tiny/kernel_hashes.py`).

1. Launch floor (stand-in, `tools/r42/tiny/floor_bench.py`, micro-kernels through AOT, one program per launch): empty kernel 22 cycles; 1 vector load + 1 store 62; 2 loads + 2 stores 84; load, load, add, store 79.
   The floor is 22 cycles per launch on the stand-in and at most 200 on the board (smallest board launch in the 113 points; a 1-program kernel of ~90 instructions), i.e. 0.6-4 % of a single-kernel tiny point.
2. Where a tiny kernel's cycles go (per-instruction attribution, `tiny_probe.v` + `tiny_trace.py`, R-stage issue / hold / bubble per cycle):
   - op.add fp32 n256: 828 cycles, 328 instruction issues, 468 cycles held for the load/store unit (57 %). The core's LSU has one access in flight; a 64-byte vector access costs about 18 cycles, a scalar `s.ld.d` 11-16.
     Four contexts each load three kernel-argument pointers before their first program (12 LSU accesses, ~130 cycles = 16 %), then every program does 4 vector loads + 2 stores. The kernel is LSU-bound; its instruction count is not the limit.
   - op.layernorm fp16 d64 (4 programs): 2046 cycles, 956 issues, 1005 held: lsu 412, fpu 294 (vf.reduce 42-85 per use, v.rcp.approx 38-63, v.rsqrt.approx 40), vrf 116, rsv 115, hazard 29.
   - op.matmul fp16 m16 k32 n16 (1 program, 1009 cycles): prologue to the first K step 235 cycles (descriptor build 14 scalar stores and 2 fences ~110, scalar signed-division preamble ~50, three 4-word `.li` chains ~24),
     K loop 560 (transfer-engine waits 235, `mb.wait`), epilogue 210 (16 x `a.vread` + convert + 16 row stores, 7-8 LSU cycles each).
   - Stand-in vs board on the same kernels (per launch of the round-4 records vs `int3` per launch, same names and grids): single-program or one-per-core kernels run 0.7-1.6x of the stand-in time on the board
     (matmul fp16 1.48, softmax fp32 1.56, layernorm 1.10, rmsnorm 1.03, matmul fp32 0.99, cumsum 0.93); kernels with 8+ programs are 0.4-0.7x (three cores). So the instruction-level critical path of a program is at least
     two thirds of its board time: compile-side cycles of a tiny kernel carry to the board at about 0.65-1.0 of the stand-in change (not measurable here).
3. Mechanism A, constants in the fewest words (`codegen.const_words`; `.li` stays for O0): stand-in cycles head -> candidate, same numerics (max_rel_err identical to all digits):
   gelu 1972 -> 1825 (-7.5 %), softmax fp32 1340 -> 1276 (-4.8 %), rmsnorm 1406 -> 1350 (-4.0 %), layernorm 2043 -> 1977 (-3.2 %), silu 1462 -> 1417 (-3.1 %), softmax fp16 2465 -> 2400 (-2.6 %), matmul 1007 -> 993 (-1.4 %), add 825 -> 825.
4. Mechanism B, division by a compile-time float constant as a multiply by the constant reciprocal (`mathlib.exact_reciprocal`; only when the run-time refined reciprocal is provably that number, bit for bit):
   layernorm 2043 -> 1683 (-17.6 % with A), rmsnorm 1406 -> 1217 (-13.4 % with A), max_rel_err identical. A first version read the float constant's bit pattern as an integer and gave wrong numerics (error 358 at layernorm: caught by the point's own check, fixed).
5. Mechanism C in progress: the embedding RMSNorm kernels' 330-instruction lane-wise 64-bit index (finding B above): `wide._track_form` did not carry a one-element form through `tt.broadcast`, so the existing uniform + contiguous path (`_rebase`) never saw it. Three-line change written, not yet measured.
6. Reduction block policy experiment prepared (REDUCTION_MIN_BLOCKS 4 -> 1 or 2: a short row runs as one wide block instead of 4 dependent 16-lane iterations): not yet run.

## 2026-12-07 19:55 HKT (11:55 UTC) -- status after the interrupted tool call
The previous session stopped on a hung tool call (a rejected / unanswered Bash at 10:29 UTC); nothing of mine was running on thor. Restarted, detached, 2 jobs (one each):
- baseline of the unchanged head (tree `~/r42/tiny_base`, no change to compiler/runtime), 25 points (the two already done, llama_decode 177,017 and gpt2_block 173,811, are in `~/r42/out/tiny_head_base.jsonl`), light points first:
  `~/r42/tiny_out/run_base.jsonl`, wrapper pid in `~/r42/tiny_out/run_base.pid` (430670), script `tools/r42/tiny/tiny_runlist.sh`.
- candidate = this branch at 03db6fbb (`const_words`, `exact_reciprocal`, `wide._track_form` broadcast; tree `~/r42/tiny_cand`): `~/r42/tiny_out/run_cand.jsonl`, pid 430672.
Measured so far (sim, probe runs, head -> const_words [+ reciprocal fold]; same max_rel_err): gelu 1972 -> 1825, softmax fp32 1340 -> 1276, rmsnorm 1406 -> 1350 -> 1217, layernorm 2043 -> 1977 -> 1683,
silu 1462 -> 1417, softmax fp16 2465 -> 2400, matmul fp16 1007 -> 993. Code-identity table head vs candidate (hex hashes, c2 = const_words + reciprocal fold): 4 of 27 points unchanged (add fp16 / fp32, embedding, rope), 23 changed.
Next: per-point table from the two runs, `make compiler` gate, measure the wide.py broadcast change (llama_prefill / decode embedding RMSNorm kernels), then the scalar division preamble of the GEMM templates.

## 2026-12-08 ~20:50 HKT -- measured table of the 21 light tiny points, head vs candidate 03db6fbb (sim = single-core RTL, profile core-vrf-sync-v5-x8-g2c4-dp, default knobs)
Files: `evidence/r42/tiny/sim/table_light_03db6fbb.md` (+ raw records `head_light.jsonl.gz`, `cand_03db6fbb_light.jsonl.gz`, the two head heavy points `head_llama_decode_gpt2.jsonl.gz`).
Head = tree `~/r42/tiny_base` (R42 6feda543 code, unchanged); candidate = `~/r42/tiny_cand` (this branch at 03db6fbb: `const_words`, `exact_reciprocal` fold, one-element broadcast form in `wide._track_form`).
21 of 21 pass, max_rel_err identical to all digits at every point (outputs unchanged at the checks), geomean head/candidate 1.030, no point slower than 2 %:
layernorm 1.214, rmsnorm 1.155, gelu 1.081, softmax fp32 1.050, silu 1.032, swiglu 1.030, attention_decode 1.028, softmax fp16 1.027, matmul fp16 1.014, bmm 1.014, cumsum 1.011, argmax 1.005, transpose 1.005, linear 1.004, matmul fp32 1.004,
add fp16 / fp32, embedding, rope 1.000 (identical code), attention_prefill 0.995 and gemv 0.988 (a changed kernel schedule: gemv 365 -> 355 words but +60 cycles; scheduling noise of the in-order core, not a mechanism of the change; within the 2 % limit).
Heavy points (mlp, gpt2_block, llama_decode, conv2d, resnet_block, llama_prefill) are running (candidate: `run_cand.jsonl`; head: `run_base_heavy.jsonl`, pid 439675).
Negative / mixed results kept (sim, head-like trees; one point each unless stated):
- Scalar signed-division preamble of the GEMM templates (test the divisor for 1 first, skip the sign fix-ups: `frontend._scalar_sdivide_dynamic`, 25 fewer instructions per program): op.matmul fp16 tiny 993 -> 993 cycles. The preamble runs while the transfer engine is still busy with the first
  descriptor snapshot (`td.load d1` held 39 cycles, `w.def` 46), so it is hidden; no gain, change dropped (not committed).
- REDUCTION_MIN_BLOCKS 4 -> 1 (short rows as one wide block; trees on top of const_words + reciprocal fold): layernorm 1683 -> 2057, rmsnorm 1217 -> 1435, softmax fp16 2400 -> 2786, fp32 1276 -> 1944: worse everywhere. 4 -> 2: layernorm 1728 (+2.7 %), rmsnorm 1131 (-7 %), softmax fp16 2037 (-15 %), softmax fp32 1634 (+28 %, the cause of this one is not understood): mixed, not adopted.

## 2026-12-07 ~21:35 HKT -- candidate 4: persistent (whole-row) reductions; embedding RMSNorm kernels; (sim, single-core RTL)
(correction: the heading of the previous block says 2026-12-08; the date is 2026-12-07.)
- Embedding RMSNorm kernels with the one-element broadcast form (`wide._track_form`), compile-only dump, words per kernel head -> candidate: llama_prefill 641 -> 141, 691 -> 191, 735 -> 235, 440 -> 181
  (the 257 `v.extract`/`v.insert` of the lane-wise 64-bit index are gone: 1 left). Cycles and numerics of `model.llama_prefill/tiny` with this change (candidate 03db6fbb) are in `run_cand_prefill.jsonl` (running, ~40 min).
- Persistent reductions (`inductor.py`: `TNCA_PERSISTENT_REDUCTION`, default 64; power-of-two rows of 16..64 elements; sum / max / min only; one row per program, one block of up to four registers):
  micro-benchmark (`tools/r42/tiny/persist_bench.py`, hand-written layer norm D=64, one program per launch, AOT): looped 1195 cycles per program, persistent 581 (2.06x; same max_rel_err 1.72e-02 against an fp32 reference).
  Through Inductor (probe runs, head -> candidate 4, same max_rel_err to all digits): layernorm 2043 -> 1589, rmsnorm 1406 -> 1077, softmax fp16 r4 c64 2465 -> 1954, attention_decode 9181 -> 8153,
  softmax fp32 c37 1340 -> 1276 (not persistent: a 37-element row in a 64-lane block was 19 % SLOWER than the loop, 1522 cycles; the rule is now: extent a power of two). On four contexts of one core the looped form's per-iteration latencies are partly
  hidden by the other contexts; one program per core (the board at these sizes) shows the micro-benchmark's 2x more.
  Failure found and fixed on the way: a persistent RMSNorm+embedding kernel got a 1-D tensor-descriptor load of its weight (`expand_dims`, `trans`, `reshape` of a 64-lane value: "wide register block operation tt.trans" in the register-block lowering);
  persistent kernels now use pointer loads (`_install_pointer_loads_in_persistent`), as the looped kernels do. Compile-only sweep of tiny / small / medium with this in progress (`~/r42/tiny_out/pd_pers*`).

## 2026-12-07 ~21:10 HKT (13:10 UTC) -- llama_prefill with the embedding fix measured; gate; heavy runs queued
- `model.llama_prefill/tiny` (sim, single-core RTL): head 473,919 cycles -> candidate 03db6fbb (const_words + reciprocal fold + one-element broadcast form) **358,356 cycles = 1.32x**, max_rel_err 2.2569e-04 (head 2.26e-04, tolerance 0.05), 40 launches pass.
  The first embedding + RMSNorm launch (grid 16) 43,278 -> 11,584 cycles (3.7x). Record: `sim/cand_03db6fbb_llama_prefill.jsonl.gz`.
- Gate: `make compiler` on the synced tree (thor `~/r42/tiny_gate`, = 21e4fa41): `compiler-unit PASS 200 tests, 67 skipped` (the skipped ones need the RTL benches / Triton / tnca-opt: `compiler-ir SKIP`), `evidence/r42/tiny/make_compiler_21e4fa41.log.gz`.
  The RTL-bench unit tests (`make core*`) were not built here; the compiled code is checked by the ArchBench points on the single-core RTL instead.
- Compile-only sweep of the final candidate (persistent reductions, pointer loads in persistent kernels, const words, reciprocal fold, broadcast form) over tiny, small and medium: 27 + 25 + 25 points compile, no failure (`~/r42/tiny_out/pd_pers{,_small,_medium}`; before the pointer-load fix two llama points failed to compile, see above).
- Running (detached, 2 jobs): final candidate on all 23 changed tiny points (`run_final.jsonl`, pid 457962: lights, mlp, gpt2, llama decode, llama prefill, conv2d, resnet) and the head's remaining heavy points (`run_base_heavy.jsonl`, pid 459587: mlp, conv2d, prefill, resnet).

## 2026-12-07 ~22:30 HKT (14:30 UTC) -- merged with R42 (e5882709: nt, conv, fp8); new baseline
- `git merge R42` (local ref e5882709 = origin/R42 4c66ce6d + the fp8 merge a731f72b, which origin had not received when fetched) into R42-tiny: automatic, no conflict (merge commit 2a134be5).
  `make compiler` on the merged tree (`~/r42/tiny_gate`): `compiler-unit PASS 211 tests, 67 skipped` (`make_compiler_merged_2a134be5.log.gz`).
- The earlier tables of this file (6feda543 as head) are superseded for the final report: new baseline = R42 e5882709 code (tree `~/r42/tiny_nb`: merged tree with my five files restored from R42), candidate = merged tree (`~/r42/tiny_m`).
  Old-tree runs of the heavy points were stopped (head conv2d on 6feda543 = 110,395 cycles, not the round-3 120,608: the head moved since round 3).
- Running (detached, 2 jobs): `m_base.jsonl` (pid 471016) and `m_cand.jsonl` (pid 471018): all 27 tiny points each, light first, then llama_decode, gpt2, mlp, llama_prefill, conv2d, resnet.

## 2026-12-07 ~23:10 HKT -- merged tree, 21 light tiny points (sim, single-core RTL; baseline = R42 e5882709 code, candidate = merged tree 2a134be5)
`evidence/r42/tiny/sim/table_merged_light.{md,json}`, raw `merged_{base,cand}_light.jsonl.gz`. 21 of 21 pass, max_rel_err identical to all digits, geomean baseline/candidate 1.0434, none slower than 2 %:
softmax fp16 1.405 (2579 -> 1836), rmsnorm 1.308 (1409 -> 1077), layernorm 1.132 (1791 -> 1582), gelu 1.040, attention_decode 1.026, attention_prefill 1.024, silu 1.018, swiglu 1.016, bmm 1.014, matmul fp16 1.014, cumsum 1.012, matmul fp32 1.005, transpose 1.005, argmax 1.005, linear 1.004,
add fp16 / fp32, embedding, rope 1.000 (identical code), softmax fp32 0.991 (1279 -> 1291), gemv 0.988 (4760 -> 4820).
fp8's tiny regressions against 6feda543 (silu 1462 -> 1561, swiglu 1660 -> 1775, softmax fp16 2465 -> 2579) are recovered partly or fully by these changes: softmax fp16 1836 (below 6feda543's 2465), silu 1533 and swiglu 1747 (28 of the 99 / 115 cycles recovered); softmax fp32 is 1291 (fp8's merge made it faster, 1340 -> 1279, mine adds +1 %).
Heavy points (llama_decode, gpt2_block, mlp, llama_prefill, conv2d, resnet_block) are running in both trees.

## 2026-12-08 ~01:40 HKT (2026-12-07 17:40 UTC) -- FINAL: merged tree, all 27 tiny points (sim = single-core RTL, profile core-vrf-sync-v5-x8-g2c4-dp, default knobs)
Baseline = R42 e5882709 code (tree `~/r42/tiny_nb`: nt + conv + fp8 merged, none of my five files), candidate = R42-tiny 2a134be5 code (merge of R42 e5882709 into R42-tiny; `~/r42/tiny_m`). Files: `sim/table_merged_all27.{md,json}`, raw `sim/merged_{base,cand}_all27.jsonl.gz`.
27 of 27 pass on both sides, max_rel_err identical to all digits at all 27 points, geomean baseline/candidate **1.0530**, no point slower than 2 % (gemv 0.988, softmax fp32 0.991 are the slowest).
Heavy points: llama_prefill 465,864 -> 308,660 (1.509x), gpt2_block 151,487 -> 143,773 (1.054), llama_decode 170,431 -> 166,814 (1.022), mlp 61,050 -> 60,196 (1.014), conv2d 45,237 -> 45,086 (1.003), resnet_block 113,361 -> 113,315 (1.000).
llama_prefill per launch class (baseline -> candidate cycles): embedding + RMSNorm reductions (4 launches) 175,790 -> 20,973; everything else unchanged within 0.5 %.
Estimate for the 145-point geomean: tiny tier only, exp(27/145 x ln 1.053) = +0.97 % if the board shows the stand-in's cycle change; the stand-in change reaches the board at about 0.65-1.0 (per-launch board/stand-in ratios of one-program kernels, see above), so +0.6 to +1.0 %.
Not measured: small and medium tier cycles (a compile-only sweep of the pre-merge candidate over small and medium found no failure; not repeated on the merged tree); TLM; the board.
