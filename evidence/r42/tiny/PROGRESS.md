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
