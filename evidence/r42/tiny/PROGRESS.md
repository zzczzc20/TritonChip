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
