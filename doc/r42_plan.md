# R42: plan, registration and log

> **Binding:** [`engineering_discipline.md`](engineering_discipline.md). Every number below names its domain
> (RTL simulation, SystemC/TLM model, board, analytic). Nothing here is a board result unless it says so.

Branch `R42`, opened from `main` at `4b61abd8` on 2026-11-20. Goal given by the author: implement the reasonable
parts of the scaling blueprint (wider tensor core, line-wide memory path, compiler and runtime work) and obtain a
significant improvement of the ArchBench geometric mean.

## 1. Registration

The first registration (tiny and small tiers, single-core simulator, 2026-11-20) was withdrawn the same day on the
author's instruction, before any R42 change existed: the yardstick is the whole suite and the baseline is the R41
three-core instance. Source: the author's chat message of 2026-11-20, "你为什么只以tiny small为基准？以及你的baseline应该是R41
3核实例". The single-core runs started under the first registration are kept as diagnostics only.

**Benchmark set.** All 113 frozen original ArchBench points (tiers tiny, small, medium, large, hbm), every point,
through the standard path with default knobs.

**Baseline (B41).** The R41 three-core U280 instance: three cores, a NUCA home slice per core, three HBM outlets,
100 MHz. Two R41 images have complete 113-point board records, and both are reported:
- B41-run1, image `30e79769` (profile `core-vrf-sync-v5-x8`, 256-bit outlets), the image of `doc/r41_report.md`;
- B41-run3, image `791b8af2` (profile `core-vrf-sync-v5-x8-g2c4-dp`, line-wide path, `m.mma.dp`), the latest R41
  three-core image (`evidence/r41/hbm_bw/g4/run3/board/`). It is the stronger baseline and the primary one: work
  that R41 already built is not counted as an R42 gain.

**Candidate.** The `R42` head as a three-core instance of the same shell, default knobs.

**Domain.** Board measurements are the only basis of a result (author, chat, 2026-11-20: "以上板测试数据为唯一可靠基准").
The R42 result is the 113 points measured on the U280 with an R42 three-core image, against the board records of
the R41 images above, same harness and boundary. That needs a full link and a card load; the load is requested from
the author when a candidate image has passed its gates.

RTL simulation of the three-core image (`fpga-multicore-sim`, board top, image geometry), the SystemC/TLM model and
single-core RTL simulation are screens: they decide what goes into the image, they are labelled as such, and they
never stand in for a board number.

**Metric.** `S_geo = exp(mean_i log(T_B41,i / T_R42,i))` over the points of a domain, `T` the serial-grid device
time at equal clock (cycles); the per-tier and per-family geometric means and the per-point table are reported
beside it. A point failing numerically on either side is reported failed and the result is "not certified".
Every point slower than the baseline by more than 2 % is listed with its cause. A clock-frequency gain is a
separate claim that needs routed timing.

**Numerics.** Each point's frozen tolerance. No tolerance changes.

**Hardware cost.** Every RTL change records per-module resources and out-of-context timing before it is counted as
deliverable on the U280; SLR packing of the R41 image is the budget (`evidence/r41/hbm_bw/RESOURCES.md`).

## 2. Triage of the blueprint

Ordering rule: the result is a board geometric mean over 113 points, so a family at eta 0.02 counts as much as one
at 0.6. The board baseline (`evidence/r42/baseline/b41_board.json`, run-3 image) puts attention_prefill (0.021),
conv2d (0.032), resnet_block (0.035), attention_decode (0.057), rope, softmax, bmm and the norms at the bottom.
The R41 image is about 96 % packed in SLR0, so hardware that goes into the R42 image has to be nearly free or paid
for by a removal.

**Stage A: software on the R41 run-3 image** (measurable on the board without a link)

| Item | Blueprint row | State |
|---|---|---|
| Tiled element-wise lowering as the default | Full Inductor fusion and numerics | in work (`R42-red`) |
| Reductions, norms, softmax, argmax, rope lowering | same | in work (`R42-red`) |
| Attention (SDPA) and bmm lowering | TNCA_SDPA / fusion | in work (`R42-attn`) |
| GEMM register blocking and overlap of transfers with matrix commands | 64x64 blocking, async pipelining | next |

**Stage B: RTL for the R42 image** (one link, then the board)

| Item | Blueprint row | State |
|---|---|---|
| Matrix engine without bubbles: B prefetch, command overlap | Zero-bubble matrix pipeline | in work (`R42-mtx`) |
| FP32 element format on the matrix engine (conv2d, resnet, fp32 matmul) | native formats | in work (`R42-fp32`) |
| h4 set index, allocate-on-fill in the home slice | Production entry prefetch + h4 | next, small |
| Line-wide path (LINE_ENGINE, hybrid LSU) | Native 512-bit datapath | already in the R41 run-3 image; kept |
| `m.mma.dp` grouped dot product | K-fused tensor core | already in the R41 run-3 image; kept |

**Not in this round, with the reason**

| Item | Reason |
|---|---|
| 128-512 MAC/cycle core, DSP48E2 mapping, 6 cores at 250-300 MHz | A new physical design: every lane mapped to DSPs, the VRF read rate raised to feed it, a new floorplan and timing closure. It cannot be screened by one link on a 96 %-packed image. The matrix engine is busy about 44 % of a GEMM point's cycles (R40 model attribution), so the binding limits today are transfers and issue; those are attacked first. |
| Dual-issue front end | The front-end-bound share measured in R39 is 4.3 %. |
| URAM NUCA, 16-24 HBM ports, 256/512-bit NoC | The home engine and the core port bind before the outlets (R41 link budget: outlets busy 2-5 %). Kept for the image after this one. |
| C++ MLIR middle end | It changes compile time, not device cycles, which is what ArchBench scores. |
| Command ring, device-side decode loop | They change host time, not the serial-grid device time ArchBench scores. |
| Hardware multicast, offline weight pre-packing, graph-level layout pass | No ArchBench point is bound by them today; revisit with the model points. |

## 3. Log

**2026-11-20.**
- Branch opened; registration rewritten twice on the author's instructions (113 points; R41 three-core baseline;
  board only).
- Board baseline table from the R41 records: `tools/r42/baseline_table.py` -> `evidence/r42/baseline/b41_board.json`.
  Run 3 over run 1: geometric mean 1.347x over the 113 points (board).
- Screening environment: GB10 and thor. A first set of single-core screening runs on GB10 imported the compiler
  package (`tnca_cc`) from an unrelated old mirror because only `python/` was on `PYTHONPATH`; those records were
  discarded unused (moved to `~/r42/invalid_stale_compiler` on GB10) and the runs restarted with
  `PYTHONPATH=python:compiler/python:tools/asm`.
- Work packages started on their own branches: `R42-red` (tiled element-wise default, reductions and norms),
  `R42-attn` (attention, bmm), `R42-gemm` (register blocking, transfer overlap), `R42-mtx` (matrix engine B
  prefetch and command overlap, RTL), `R42-fp32` (FP32 matrix format, ISA + RTL + compiler); a board worker
  re-measures the 113-point baseline on the run-3 image with the software of `main` through the guarded queue.

**2026-11-21. First board A/B (`ab-int1`).** Board, U280, run-3 image `791b8af2` on both sides, 100 MHz,
serial-grid device cycles, default knobs, 113/113 points pass on both sides
(`evidence/r42/board/ab-int1/comparison.json`, computed by `tools/r42/board_compare.py`).
- Baseline `b41-run3-base`: software of `main` `4b61abd8`. It reproduces the R41 run-3 records at a geometric mean
  of 0.9995.
- Candidate: `R42` at `da6be2b8` (the merge of `R42-red` and `R42-attn`): tiled element-wise lowering by default,
  the loop pass, 64-lane reduction blocks, the attention/bmm/GEMM-pointer fixes.
- Result: geometric mean speed-up **1.613x** over the 113 points; sum of cycles 1.305x. By tier: hbm 1.72x,
  large 1.70x, medium 1.84x, small 1.68x, tiny 1.28x.
- Slower by more than 2 %: `op.matmul/small/fp16-m64-k128-n128` (1.049), `op.gemv/hbm` (1.024),
  `op.gemv/large` (1.022). Causes not yet established.
This is a software-only result on the R41 image. The RTL work (`R42-mtx`, `R42-fp32`) and `R42-gemm` are not in it.

**2026-11-23. Numerics decision for the wide core (author, chat: "尽管数值精度有别，我们还是要比较FP8之前版本和用了DSP后的新版本。最终关注的是软件层面精度是正确的").**
A DSP-based K-fused dot-product lane (G products aligned to the group's maximum exponent, a wide fixed-point adder
tree, one rounding per group) may differ in bits from the sequential one-rounding-per-step fp32 FMA of ISA sec 9C.1.
The author accepts that, and wants the previous FP8 version and the new DSP version compared. What is judged is that
accuracy at the software level is correct. Consequences, registered here before any emulation result exists:
1. The new lane is a NEW mode/opcode beside the existing one; the sequential contract stays available and
   reproducible, so the two versions can be compared on the same image and the same points.
2. Accuracy gate (no tolerance is changed after results are seen): every point of the 113 set and of the `xl` tier
   stays inside its frozen tolerance with the new lane, AND the relative L2 error of each GEMM-based point against
   its binary64 reference is at most 1.5x the error of the sequential path on the same inputs, AND the end-to-end
   checks the R41 contract names (rel L2 <= max(0.05, 2x CPU rounding floor) with the chosen-token match, and the
   registered chat-quality check) still pass. A failure is a result and is kept.
3. Order of work: a bit-accurate Python model of the lane and an accuracy study on CPU first (no hardware, no board);
   RTL and resources only after the gate is met in the model; speed is then measured on the board with the same
   A/B recipe as the software rounds.

**2026-11-23. Second board A/B (`ab-int2`).** Board, U280, run-3 image `791b8af2` on both sides, 100 MHz, serial-grid
device cycles, default knobs, 113/113 points pass on both sides (`evidence/r42/board/ab-int2/comparison.json`).
- Candidate: `R42` at `5327118c` (`ab-int1` plus `R42-gemm`: broadcast-row fragment and the GEMM software pipeline).
  Queue ran 14:07-16:10 UTC, 5,432 s of board time, no failed configuration, no missing formal record.
- Result: geometric mean speed-up **1.638x** over the 113 points (`ab-int1`: 1.613x); sum of cycles 1.312x
  (`ab-int1`: 1.305x). By tier (new/old): hbm 0.567, large 0.581, medium 0.537, small 0.584, tiny 0.774.
- No point is slower than the baseline by more than 2 % (largest ratio 1.019). The three `ab-int1` regressions are
  gone: `op.gemv/hbm` and `op.gemv/large` now 1.19x and 1.17x faster, `op.matmul/small/fp16-m64-k128-n128` within noise.
  Family gemv 0.99 -> 1.17, llama_decode 1.73 -> 1.91.
- What the GEMM pipeline did not do: fp16 GEMM points are unchanged to within 1-4 % (matmul fp16 large 1.04x, hbm
  1.04x, linear 1.02, mlp 1.03). Those points are bound by the matrix engine and the transfer rate, not by the issue of
  software around them; the software headroom there is exhausted on this image.
- Remaining gap to the target: the families at 1.0x (embedding, transpose, linear, mlp, fp16 matmul) are the bulk of
  what the run-3 image cannot give more of in software; each needs hardware (matrix engine rate, line path), which
  is the case for the next image. The K-fused DSP lane study (`R42-kfuse`) and the `xl` tier board A/B are open.

**2026-11-23. K-fused lane numerics study (`R42-kfuse`, model, CPU).** Report: `evidence/r42/kfuse/REPORT.md`.
The registered gate (frozen tolerance for every point studied, rel-L2 vs binary64 at most 1.5x the sequential path, whole-layer
xl FP8 checks) passes for E4M3, E5M2, FP16 and BF16 at every registered guard width W in {0,3,8,24} and G in {2,4,8,16}.
The `sum_fma` structure (the existing `m.mma.dp` back end) is never worse than the sequential contract; a G=16 lane with a
29-bit adder tree and W=0 is enough. The numerics are therefore not what blocks a wider DSP-mapped lane; area, issue rate and
the transfer path are. Not covered: end-to-end token match (needs the model), the two prefill decoders. Next, in the order
registered: RTL of a DSP48E2-mapped lane and its resources (screen), then a speed prediction, then the board.

**2026-11-23. K-fused E4M3 lane on DSP48E2 (`R42-kfuse-rtl`, RTL sim + OOC screen).** Report: `evidence/r42/kfuse_rtl/REPORT.md`.
- Bit-exact to the numerics model (`sum_fma`, `trunc`, W=0): 10,175,920 vectors over 20 configurations, 0 mismatches; netlist
  simulation clean; 16 of 16 non-equivalent mutants caught (RTL sim, iverilog).
- Mapping: 3G-1 DSP48E2 per lane (two per product: one forms the 4x4 mantissa product, one aligns/truncates by a one-hot
  multiply; a DSP adder tree sums), because the window anchor needs the exact leading one of each product, so a PCIN
  cascade cannot align first. The unchanged R41 back end (1,437 LUT/lane) is 53 % of the G=16 lane.
- OOC place and route at 10 ns, one lane: G=4 1,734 LUT / 11 DSP, G=8 1,979 / 23, G=16 2,538 / 47 (434, 247, 159 LUT per
  MAC/cycle); R41 DP4 path in the same flow 1,729 LUT / 4 DSP (432 per MAC/cycle). G=16 closes at 4 ns (+0.224 ns);
  latency 12/13/14 cycles for G=4/8/16.
- Per core, derived: a 16-lane E4M3 array is 28.0k / 31.9k / 40.7k LUT (176 / 368 / 752 DSP) for G=4/8/16 against 44.7k LUT
  for the shared-lane array, at 64 / 128 / 256 MAC/cycle. It is E4M3 only: as a replacement it would drop the FP32, FP16/BF16
  and E5M2 modes; beside the shared lanes it fits no SLR. Not an image, not a board number.
- Consequence: the lane screens well for FP8 but the 113 points are FP16/FP32; a FP16 K-fused lane (64-bit exact field today)
  has not been built. The speed prediction (`R42-kfuse-speed`) decides whether an FP8-only wide lane is worth an image.

**2026-11-23. Speed prediction for the wide lane (`R42-kfuse-speed`, TLM calibrated on RTL and checked against the ab-int2 board records).**
Report: `evidence/r42/kfuse_speed/REPORT.md`. Model prediction, not a board result.
- A wider lane (E4M3 G=8/16, FP16 G=4/8 timing-only) and lower K-loop instruction overhead (scalar/branch free, or all issue-free)
  move the 113-point geometric mean by -0.5 to +0.7 %, the 37 matrix-engine GEMM points by -1.4 to +2.2 %. The matrix engine is busy
  28-37 % of the time on the single-GEMM board points; the tensor transfer path (A tile 75 + transposed B tile 99 cycles per K step) sets
  the step time. Model error on the GEMM points: median 8-10 %, six families outside 20 % (held constant).
- Decision: no image for lane width or issue-rate work. The K-fused DSP lane (screened in RTL, bit-exact, OOC resources recorded) is kept
  as a screened option; it is E4M3-only and pays only after the preparation overhead of the FP8 Hub kernel is gone.
- xl tier (model): restructuring the Hub kernel's instruction stream (hoisting weight/activation preparation out of the K loop) is worth
  +28 % on the 32 xl points and needs no hardware; the wider lane adds under 2 % on top.
- Next levers, in order of expected gain: software for the FP8 Hub kernel (xl), the tensor transfer path (software first: tile sizes, B
  layout; hardware candidate: plain-tile load slots 8 -> 32, +9.1 % on 30 GEMM points in the model), and the 1.0x families
  (embedding, transpose, cumsum) that the board shows unchanged.

## 4. XL tier registration (2026-11-23)

> **Binding:** [`engineering_discipline.md`](engineering_discipline.md) 2.3. This section is the registration of a new
> ArchBench tier. It is written, frozen (`archbench/suites/xl.json`) and pushed before any xl result exists: no xl point has
> run on a board, an RTL simulator or the SystemC/TLM model. Every number below is labelled with its domain.

**Request.** The author asked on 2026-11-23, as relayed in the brief of worker `xl`: "we need a suite bigger than `large`,
with a higher share of FP8 matrix multiplication and of really AI-practical kernels, but make sure the suite does not blow
the device memory." The 113 original points and their five frozen suites are unchanged (`python -m archbench.suite --check`;
their `suites/*.json` are byte-identical to `origin/R42`).

**What it is.** A tier `xl` of 32 points (`archbench/xl.py`), 18 of them (56%) built on block-wise FP8 matrix
multiplication through the Hub kernels `kernels-community/finegrained-fp8` (v4, kernel commit `fe2bb66`), loaded unchanged
and pinned by file sha256 (`archbench/fp8_hub.py`, `archbench/third_party/finegrained_fp8`: `matmul_2d` with E4M3 weights
and 128 x 128 fp32 scales, activations quantised per row and 128-wide K block inside the kernel, fp16 in and out;
`fp8_act_quant`). Everything else is fp16. All points go through the standard path (`torch.compile`, Inductor, Triton, the
tnca backend, default knobs); nothing in the compiler, runtime or harness recognises a name or a shape.
The shapes are those of the decoder the R41 FP8 work validated, the text decoder of Qwen3-VL-2B-Instruct-FP8: hidden 2048,
MLP 6144, 16 query heads and 8 KV heads of 128, 28 layers, vocabulary 151936, tied embedding and head
(`tools/r41/balance_model.py` `MODELS["vl"]`, checked there against the archived `plan.json` FP8 FLOPs; its KV state of
29 360 128 B is 28 x 2 x 8 x 256 x 128 x 2 B).

### 4.1 The points

| # | point | live MiB | bound Mcycles (binding) | est. device time (eta table) | pessimistic | tolerance | compile-only |
|--:|---|--:|--:|--:|--:|--:|---|
| 1 | `model.fp8_decoder_decode/xl/fp8-b1-p2048-layers28` | 2187 | 283.44 (mem_bytes) | 14.9 s | 40.6 s | 0.2 | compiles, 86 s, 618 launches, 50 kernels |
| 2 | `model.fp8_decoder_prefill/xl/fp8-b1-s2048-layers4` | 1743 | 5,642.52 (fp_lane) | 11.7 min | 24.3 min | 0.02 | compiles, 92 s, 82 launches, 22 kernels |
| 3 | `model.fp8_decoder_prefill/xl/fp8-b1-s512-layers28` | 2034 | 9,298.96 (fp_lane) | 10.9 min | 33.0 min | 0.02 | compiles, 130 s, 562 launches, 22 kernels |
| 4 | `model.fp8_layer_decode/xl/fp8-b1-p2048-layers1` | 80 | 7.34 (mem_bytes) | 0.5 s | 1.4 s | 0.02 | compiles, 37 s, 22 launches, 15 kernels |
| 5 | `model.fp8_layer_prefill/xl/fp8-b1-s512-layers1` | 147 | 331.97 (fp_lane) | 23.2 s | 70.6 s | 0.02 | compiles, 82 s, 23 launches, 17 kernels |
| 6 | `op.argmax/xl/fp16-r16-v151936` | 5 | 0.61 (mem_bytes) | 0.0 s | 0.0 s | 0 | compiles, 3 s, 1 launches, 1 kernels |
| 7 | `op.attention_decode/xl/fp16-b1-h16-kv8-l2048-d128` | 24 | 1.05 (mem_bytes) | 0.1 s | 0.1 s | 0.02 | compiles, 3 s, 3 launches, 3 kernels |
| 8 | `op.attention_decode/xl/fp16-b1-h16-kv8-l4096-d128` | 49 | 2.10 (mem_bytes) | 0.3 s | 0.3 s | 0.02 | compiles, 3 s, 3 launches, 3 kernels |
| 9 | `op.attention_decode/xl/fp16-b1-h16-kv8-l8192-d128` | 98 | 4.20 (mem_bytes) | 0.6 s | 0.6 s | 0.02 | compiles, 3 s, 3 launches, 3 kernels |
| 10 | `op.attention_prefill/xl/fp16-b1-h16-kv8-s1024-d128` | 212 | 68.22 (fp_lane) | 27.5 s | 27.5 s | 0.02 | compiles, 8 s, 7 launches, 7 kernels |
| 11 | `op.attention_prefill/xl/fp16-b1-h16-kv8-s2048-d128` | 808 | 272.76 (fp_lane) | 110.0 s | 110.0 s | 0.02 | compiles, 8 s, 7 launches, 7 kernels |
| 12 | `op.embedding/xl/fp16-v151936-d2048-t2048` | 602 | 2.10 (mem_bytes) | 0.7 s | 0.7 s | 0 | compiles, 3 s, 1 launches, 1 kernels |
| 13 | `op.fp8_act_quant/xl/fp8-m2048-k2048` | 12 | 1.59 (mem_bytes) | 0.1 s | 0.3 s | 0.08 | compiles, 2 s, 1 launches, 1 kernels |
| 14 | `op.fp8_act_quant/xl/fp8-m2048-k6144` | 36 | 4.77 (mem_bytes) | 0.2 s | 0.9 s | 0.08 | compiles, 2 s, 1 launches, 1 kernels |
| 15 | `op.fp8_linear/xl/fp8-m1-k2048-n12288` | 24 | 3.15 (mem_bytes) | 0.2 s | 0.6 s | 0.004 | compiles, 32 s, 1 launches, 1 kernels |
| 16 | `op.fp8_linear/xl/fp8-m1-k2048-n151936` | 297 | 38.94 (mem_bytes) | 1.9 s | 7.6 s | 0.004 | compiles, 32 s, 1 launches, 1 kernels |
| 17 | `op.fp8_linear/xl/fp8-m1-k2048-n4096` | 8 | 1.05 (mem_bytes) | 0.1 s | 0.2 s | 0.004 | compiles, 33 s, 1 launches, 1 kernels |
| 18 | `op.fp8_linear/xl/fp8-m1-k6144-n2048` | 12 | 1.58 (mem_bytes) | 0.1 s | 0.3 s | 0.004 | compiles, 33 s, 1 launches, 1 kernels |
| 19 | `op.fp8_linear/xl/fp8-m16-k2048-n12288` | 24 | 5.07 (fp_lane) | 0.3 s | 1.0 s | 0.004 | compiles, 63 s, 1 launches, 1 kernels |
| 20 | `op.fp8_linear/xl/fp8-m16-k2048-n151936` | 302 | 62.72 (fp_lane) | 3.1 s | 12.3 s | 0.004 | compiles, 65 s, 1 launches, 1 kernels |
| 21 | `op.fp8_linear/xl/fp8-m16-k6144-n2048` | 12 | 2.54 (fp_lane) | 0.1 s | 0.5 s | 0.004 | compiles, 62 s, 1 launches, 1 kernels |
| 22 | `op.fp8_linear/xl/fp8-m2048-k2048-n12288` | 80 | 649.42 (fp_lane) | 32.5 s | 2.1 min | 0.004 | compiles, 60 s, 1 launches, 1 kernels |
| 23 | `op.fp8_linear/xl/fp8-m2048-k2048-n2048` | 20 | 108.32 (fp_lane) | 5.4 s | 21.2 s | 0.004 | compiles, 61 s, 1 launches, 1 kernels |
| 24 | `op.fp8_linear/xl/fp8-m2048-k2048-n4096` | 32 | 216.54 (fp_lane) | 10.8 s | 42.4 s | 0.004 | compiles, 60 s, 1 launches, 1 kernels |
| 25 | `op.fp8_linear/xl/fp8-m2048-k6144-n2048` | 44 | 324.97 (fp_lane) | 16.2 s | 63.6 s | 0.004 | compiles, 61 s, 1 launches, 1 kernels |
| 26 | `op.fp8_linear/xl/fp8-m512-k2048-n12288` | 38 | 162.36 (fp_lane) | 8.1 s | 31.8 s | 0.004 | compiles, 60 s, 1 launches, 1 kernels |
| 27 | `op.fp8_linear/xl/fp8-m512-k6144-n2048` | 20 | 81.24 (fp_lane) | 4.1 s | 15.9 s | 0.004 | compiles, 59 s, 1 launches, 1 kernels |
| 28 | `op.gemv/xl/fp16-k2048-n151936` | 594 | 77.83 (mem_bytes) | 2.2 s | 2.2 s | 0.02 | compiles, 3 s, 1 launches, 1 kernels |
| 29 | `op.linear/xl/fp16-m2048-k2048-n6144-bias0` | 56 | 805.31 (fp_lane) | 12.6 s | 12.6 s | 0.02 | compiles, 3 s, 1 launches, 1 kernels |
| 30 | `op.rmsnorm_residual/xl/fp16-r2048-d2048` | 40 | 4.19 (mem_bytes) | 0.3 s | 0.3 s | 0.02 | compiles, 2 s, 1 launches, 1 kernels |
| 31 | `op.rope/xl/fp16-b1-h16-s2048-d128` | 33 | 2.23 (mem_bytes) | 0.4 s | 0.4 s | 0.02 | compiles, 3 s, 3 launches, 3 kernels |
| 32 | `op.swiglu/xl/fp16-r2048-i6144` | 96 | 9.44 (mem_bytes) | 0.5 s | 0.5 s | 0.02 | compiles, 3 s, 1 launches, 1 kernels |

Total estimated device time 27.2 min (pessimistic 67.2 min); largest point 11.7 min (pessimistic 33.0 min); FP8 matrix points 18/32 = 56%; largest live set 2187 MiB of 3072 MiB.

"Live MiB" is arguments + outputs + scratch as declared by the point (4.3). "Bound" is the strict TNCA lower bound on the
cores of the R41 run-3 image (profile `core-vrf-sync-v5-x8-g2c4-dp`) from the semantic demand. "Est." and "pessimistic" are
planning figures (4.4), not results.

### 4.2 What was shrunk, and what was left out

Shrunk against the real model, stated as the reduction:
- **Prefill at 2048 tokens covers 4 of 28 layers** (1/7): `fp8_decoder_prefill/.../s2048-layers4`. The whole decoder at 2048
  tokens would be 7 x that point, about 82.0 min at the planning eta, over the ~12 minutes a point may take. The whole
  28-layer decoder is registered at 512 tokens.
- **Decode with 16 tokens is registered for the projections and the head only**, not for attention or a KV cache: sixteen
  sequences of 2048 positions across 28 layers are 3.7 GB of cache, past the 3 GiB cap. Decode attention is `b = 1`, with
  caches of 2048, 4096 and 8192 entries.
- The text decoder only (no vision tower, no multimodal RoPE), RoPE with the LLaMA default base, no per-head q/k norm;
  separate q, k, v, gate and up projections as in the checkpoint. Weights and activations come from the point's seed, as
  for every other point (`archbench/README.md`): ArchBench measures time and agreement with the reference, which do not
  need trained values.
- Activations are fp16 (the dtype of every ArchBench point), not the checkpoint's bf16. bf16 compiles with the same kernels
  (checked once on the CPU path) and is not registered.
- The lm_head of the FP8 checkpoint is a bf16 tied matrix; the real head is the fp16 `gemv` point (a 594 MiB weight). The
  FP8 head points (`fp8_linear` with N = 151936) are what a fully quantised deployment would run.

Not defined: the Hub kernels' grouped/batched mixture-of-experts entry points (no model here uses them), FP8 attention or an
FP8 KV cache (no Hub kernel exists for them), MXFP8/MXFP4 weights (the Hub `mxfp_dynamic_matmul` path; the TNCA matrix
engine has E4M3 and E5M2, and block scales that are not UE8M0 are what the checkpoints use).

### 4.3 Memory: at most 3 GiB live, declared and asserted

The board exposes 4 GiB of device memory to a launch. Every point's definition carries `extra.memory` (hashed into the
suite): `args_bytes` (inputs, weights, scales, caches, RoPE tables, embedding table), `out_bytes`, `scratch_bytes` and their
sum `live_bytes`; `xl.memory()` raises at registration above `CAP_BYTES` = 3 GiB, and `python -m archbench.selftest`
recomputes arguments and outputs from the point's own tensors (built on the meta device, so the check costs no memory) and
fails on any difference. Scratch is an upper bound by construction: every intermediate of the largest layer alive at once,
no buffer reuse and no fusion saving, attention scores kept in fp16 and the softmax written out in binary32 (12 bytes per
score). The largest live set is 2187 MiB (`fp8_decoder_decode`, 28 layers: 1.4 GiB of E4M3 weights and scales, the
594 MiB tied table, a 235 MiB KV cache). Not observed: no backend that can hold 3 GiB exists off the board, so these are
analytic bytes verified against tensors, not a `heap_peak_bytes` reading; the first board run records it.

### 4.4 Runtime estimate (planning, domain: analytic from the R41 board baseline; no xl point has run)

Per point, `T = sum over its parts of bound_part / eta_part`, 100 MHz (`archbench/xl_estimate.py`, recorded per point in
`xl.json` with the parts):
- the bound as in 4.5;
- eta of an fp16 part: that of the same family's `large` point on the board in `evidence/r42/baseline/b41_board.json`
  (run-3 image), recomputed by `tools/r42/xl_eta.py` into `archbench/suites/xl_eta.json`: attention prefill 0.025, attention decode 0.074, rmsnorm 0.151, swiglu 0.205, rope 0.057, gemv 0.361, linear 0.638, embedding 0.028, argmax 0.174;
- eta of an FP8 matrix part: **0.2, the figure of the brief**; no FP8 point has run on a board;
- composites are split into FP8 projections, attention, element-wise kernels and the head, each at its own eta, because
  they differ by an order of magnitude (the attention of a layer at 512 tokens is 2 % of its MACs and 30% of its estimated time).

Result: 27.2 min of device time per pass, the largest point 11.7 min (`model.fp8_decoder_prefill/xl/fp8-b1-s2048-layers4`); no point exceeds the ~12 minutes.
Host work is not in it: cold compile of the tier on thor (two points in parallel) totals 23.1 min of process time
(for scale, the 113-point suite spent 6 077 s of process time for 8.2 min of device time, about 49 s of host work per point),
the CPU references take up to 75 s for the 28-layer prefill (thor), and the board-host figures are unknown.
**Sensitivity.** A pessimistic column replaces the 0.2 by the efficiency of the SystemC/TLM model (uncalibrated, domain
`model`) on the four real-layer shapes of `evidence/r41/fp8/kernels/README.md` (eta 0.051, profile without `m.mma.dp`):
67.2 min per pass, the largest point 33.0 min (`model.fp8_decoder_prefill/xl/fp8-b1-s512-layers28`), i.e. past the 12-minute mark for `model.fp8_decoder_prefill/xl/fp8-b1-s2048-layers4`, `model.fp8_decoder_prefill/xl/fp8-b1-s512-layers28`.
If the first board run shows the pessimistic figures, the tier takes that long; nothing in the registration depends on the
estimate.

### 4.5 Bound assumptions

Written in `archbench/PROTOCOL.md` 4.1 before any result: the E4M3 matrix rate is 64 MAC/cycle on a profile with `matrix_dp` and
`matrix_fp8` (16 lanes x `m.mma.dp.async` DP4, ISA 9C.4, `rtl/core/tnca_matrix.v`, `rtl/core/tnca_mac_lane.v`), 16 otherwise;
the vector FPU adds 16 FMA lanes; other work runs on the vector FPU only; the memory term is the core's one 8-byte
port. A point with 16-bit MACs inside an FP8 composite is credited the E4M3 rate for all (a lower, still valid, bound). fp16
points keep the convention of the 113 points (`mma_mac` 16), which on the dp image is loose by up to 1.5x for a compute-bound
fp16 point. The GPU tensor rate for E4M3 is 2 x the fp16 one (`specs/gpu_gb10.json`, additive). Demand per operation: PROTOCOL.md 4.1.

### 4.6 Tolerances (fixed now, from CPU rounding floors and the FP8 rounding floor)

| Points | Tolerance | Derivation |
|---|---|---|
| 13 `fp8_linear` | 4e-3 | four fp16 ulps of the top binade, 4 x 2^-10; the binary32-accumulating CPU twin differs from the binary64 reference by at most 7.7e-4 over 13 points x 3 seeds |
| 2 `fp8_act_quant` | 8e-2 | one E4M3 code of the top binade, 32/448; the faithful (non-IEEE) quotient of `fp8_act_quant` flips about 0.5 % of codes by one ulp |
| 4 `fp8_layer_*` and `fp8_decoder_prefill` | 2e-2 | the registry fp16 value; measured floors 6.6e-4 to 4.0e-3 |
| `fp8_decoder_decode` | 0.2 | 3 x the largest floor, 4.4e-2 in the new K/V of the deepest layers (logits 5e-3), rounded up; detects gross failure only |
| 12 fp16 points | 2e-2, 0 for `embedding` and `argmax` | registry; the argmax data of seed 0 has no tie at its maximum (selftest) |

The reference of an FP8 point is the same module in binary64 with exact block-wise arithmetic (PROTOCOL.md 4.2). The floors
are CPU measurements: `tools/r42/xl_tolerance.py`, `evidence/r42/xl/tolerance/`. The decoder initialisation (depth-scaled
output projections, unit embedding, final norm H^-1/2) was chosen by those measurements, before any device output, because with
unit-variance branches and a 0.02 embedding two correct implementations disagree by 26 % of the largest logit after 28 layers
(`v1_unit_init.log`), with only the output projections depth-scaled by 25 % (`v2_resid_only_scaled_embedding_0.02.log`), and with the
unit embedding as well by 0.5 % (`floors_final.log`, the points as registered); no tolerance is changed after a device output exists.

### 4.7 Verification done on thor (domain: CPU and compile-only; no board, no RTL simulation, no TLM)

All at the tree of the commit that adds this section, on thor (aarch64, 14 cores shared), nice 19, at most 3 processes; PYTHONPATH with `python`, `compiler/python`
and `tools/asm` of the tree, checked to import from it; `evidence/r42/xl/` holds the raw outputs.
- `python -m archbench.selftest`: PASS (tiny, small and xl points: MACs never above the FLOP counter, exact for the dense
  families, bytes, live memory <= 3 GiB, bounds positive on `core-sim`, `core-vrf-sync-v5/hbm`, the dp profile and the GPU spec,
  scoring refusals, suites).
- `python -m archbench.suite --freeze` then `--check`: the six existing suite files (`tiny`, `small`, `medium`, `large`, `hbm`, `r41_membound`) byte-identical, `xl.json` 32 points,
  `sha256` field 2fd48cb3da4817c1129e4fef95e6ea6ef177c6d791da68bc5f4dd0c0cd8779d2 (file sha256 42dd79b5939c72a8eb26deb4ff97d65dee84373deb7f23b97d10dbd060b4bd16).
- `--compile-only` of every point on `core-vrf-sync-v5-x8-g2c4-dp` (`tools/r42/xl_compile_only.sh`, `xl_compile_summary.py`,
  cold caches per point): 32 of 32 compile (none fail). The table above lists compile seconds, launches (equal to the generated wrapper's
  count), distinct compiled kernels and the verdict. The record status of 32 of 32 points is `capacity-exceeded`
  by construction of the CPU-tensor path (a launch's arguments exceed its 384 KiB staging heap); that is not a compile
  failure, and `verdict` says `compiles` only when nothing else is in the record, no host fallback appears and the launch
  count matches. The FP8 projections compile to static 32 x `m.mma.dp.async.k32.e4m3` per 128-deep K block at M = 2048 (the kernel body is a loop over 16-row chunks); the 28-layer decoders compile to 618 launches of 50 distinct kernels (decode) and 562 launches of 22 (prefill at 512 tokens).
- CPU numerical check of the smallest point of each family (`tools/r42/xl_cpu_check.sh`; fp16 families: the module in fp16
  eager against the registry reference; FP8 families: the CPU twin against the binary64 reference): 15 of 15 pass; largest peak RSS 3.53 GiB; largest error / tolerance 0.20 (`model.fp8_decoder_decode/xl/fp8-b1-p2048-layers28`), the two exact points (`embedding`, `argmax`) 0 mismatches.
- The unchanged Hub kernels in Triton's CPU interpreter against the references (`tools/r42/xl_interpreter_check.py`): with
  inputs on which every float8 conversion is exact (the interpreter's own conversion is not faithful), `matmul_2d` is
  bit-equal to the CPU twin and within one fp16 ulp of the binary64 reference on five shapes (M = 1 to 130), and
  `fp8_act_quant` codes and scales are equal. This checks the reference's structure against the real kernel source.

### 4.8 Not done

- No xl point ran on a board, the RTL simulator or the SystemC/TLM model. FP8 efficiency, correctness on TNCA and the device
  memory high-water mark are unknown until the first board pass; the first pass is the measurement, and every point is
  reported.
- The compile-only sweep is on the CPU-tensor path: the native path needs a device with the whole 3 GiB heap, which no host
  except the board offers.
- The `archbench.run` launch-count check counted only `triton_*` kernels; it now also counts user-defined Triton kernels
  (`<name>_<n>.run(`), otherwise every FP8 point would be reported `not-measured` (`1 launches, but the wrapper makes 0`).
  The 113 original points are unaffected in the way that matters: `--compile-only` of the 52 tiny and small points with the changed count gives 52 `not-measured` and 0 others, none `runtime-fault` for a launch-count mismatch (`evidence/r42/xl/nonreg_tiny_small.json`).

### 4.9 Running it

```sh
# on the FPGA host, as the 113 points (evidence/r42/board/RECIPE.md): one process per point, ids from suites/xl.json
python -m archbench.run --platform tnca --backend fpga-u280-multicore --profile core-vrf-sync-v5-x8-g2c4-dp \
    --backend-args '<the run-3 backend arguments>' --point <id> --timeout 28800 --out results/xl.jsonl \
    --set TNCA_ACTIVE_CORES=3 --set TNCA_TORCH_DEVICE=native --set TNCA_TRANSFER_POLICY=resident
```
The Hub kernels need no network: `archbench/third_party/finegrained_fp8` is used when neither `ARCHBENCH_FINEGRAINED_FP8`
nor the `kernels` package provides the pinned build. Report every point: a point that fails stays failed.

**2026-11-24. xl tier on the board (`xl-base` vs `xl-cand2`).** Board, U280, run-3 image `791b8af2` on both sides (one load, 20:24 UTC;
the card was held by another user's image for 3 h 04 min before and the guarded queue waited its 15 idle minutes), 100 MHz,
serial-grid device cycles, default knobs, 32/32 points pass on both sides (`evidence/r42/board/xl-cand2/comparison.json`,
`tools/r42/board_compare_xl.py`). Baseline = `main` 4b61abd8 plus the xl point definitions only (compiler/python/rtl diff empty);
candidate = R42 head 9c795da3 (ab-int2 software) plus the xl definitions, i.e. WITHOUT the later `R42-fp8sw` changes.
- Geometric mean new/old 0.7688 (1.30x); summed device cycles 149.8e9 -> 97.4e9. FP8 matmul kernels (`fp8_linear` 13, `fp8_act_quant` 2):
  0.9992 (unchanged, as expected: round 2 does not touch the Hub kernel); FP8 composites (layers, decoders; 5 points) 0.6925 (the attention,
  norm and pointwise parts); fp16 (12 points) 0.5814. Slower: only `op.linear/xl/fp16-m2048-k2048-n6144-bias0` 1.037 (one sample per side).
- xl-base board figures: 1,498 s of device time, FP8 share 1,358 s; eta geometric mean by family fp8_linear 0.230, fp8_act_quant 0.242,
  fp8_decoder_prefill 0.117, fp8_decoder_decode 0.114, fp8_layer_decode 0.093, fp8_layer_prefill 0.156; all 18 FP8 points inside their
  frozen tolerance (worst error/tolerance 0.893, `op.fp8_act_quant`); heap peak 2.27 GB of the 8 GiB window.
- Next: the `R42-fp8sw` Hub-kernel changes (single-core RTL 1.68x per K block for M >= 16, TLM projection 1.42x on the 18 FP8 points) go
  into the next candidate together with `R42-xfer` and `R42-copy`, measured against these same baselines.

**2026-11-27. Third board round registered (`ab-int3`, `xl-cand3`), before any measured run.** Candidate = R42 `44070eb0`: the merge of
`R42-fp8sw` (Hub FP8 kernel lowering), `R42-copy` (embedding, transpose, cumsum lowering) and `R42-xfer` (N-blocked 16x32x16 GEMM
tile by default) on top of the ab-int2 software; tree `files:aaab5ffc...`, staged on the FPGA host as `~/r42/src_int3`. Same run-3 image
`791b8af2`, same baselines (`b41-run3-base` for the 113 points, `xl-base` for the 32 xl points), default knobs, same guarded recipe (15
idle minutes before any load; the card currently holds another user's image, idle). Gate evidence before the registration (single-core
RTL screen, thor): `make compiler` passes; tiny tier 27/27 pass, S_geo 1.449 against main; the slower-than-2 % points of the three
workers are known: `op.add/tiny/fp32-n256` (R42-red tiled default, +6.5 %), `op.transpose/small` +2.3 % (screen memory port has no
latency, the copy worker isolated the code in `_transposed_rows_load`), `model.mlp/small` +5.2 % (N-blocked tile; the screen cannot show
K-loop gains, rtl-3c shows linear/small -18 %). The board decides; any point slower than 2 % on the board is listed with its cause.
Hardware screen finished meanwhile (`R42-lineelig`, not in this candidate): half-line rows on the tensor engine, +597 LUT/core,
three-core stand-in 0.74-0.81x cycles on GEMM-shaped tiny/small points; model prediction +4 % (2-7 %) on the 113 geometric mean.

**2026-11-27. Yardstick change (author, chat: "你既然已经加入xl了就不要报113点了，应该是113+xl点数，R41镜像板测一次，最新板测一次，算几何平均，我期待的性能提升至少是4x-8x").**
From now on the reported result is the geometric mean over the 145 points = the 113 original points plus the 32 xl points, board, both
sides measured once each: baseline = R41 software on the run-3 image (`b41-run3-base`, reproduces the R41 records at 0.9995, and `xl-base`),
candidate = the latest round (`ab-intN` + `xl-candN`), same image, same harness. Tool: `tools/r42/board_compare_all.py` (combines the two
comparison files, per-tier and per-family, failures listed). The 113-only number stays in the per-round entries as a breakdown, not as the
headline. A clock-frequency gain stays a separate, routed-timing claim and is reported next to the cycle number, not mixed into it.
The author's expectation is 4x-8x. Registered here before the next result: it is an expectation, not a promise; what the evidence says
about it is stated with each result.
- State after round 2 (`ab-int2` + `xl-cand2`, board): **1.556x** over 145 points (113 original 1.638x, xl 1.301x; by tier tiny 1.291,
  small 1.711, medium 1.862, large 1.722, hbm 1.764, xl 1.301); 1 point slower than 2 % (`op.linear/xl/fp16-m2048-k2048-n6144-bias0`, 1.037).
  `evidence/r42/board/combined_round2.json`.
- What 4x-8x means in efficiency terms (board, strict single-core bound of ArchBench): the geometric mean of eta over the 134 points that have a
  recorded bound is 0.141 for the baseline and 0.225 now; 4x needs about 0.9 and 8x about 1.8, i.e. essentially every point at or above the
  single-core roofline of the spec at the same time (today 4 of 134 points are at or above 1, 24 at or above 0.5, 22 below 0.1). Share of the
  remaining sum of ln(1/eta): fp8_linear 9.6 %, attention_decode 9.2 %, attention_prefill 8.1 %, conv2d 6.5 %, resnet_block 6.3 %, softmax 6.1 %,
  rope 5.6 %, argmax 4.1 %, matmul 4.1 %, llama_decode 3.9 %.

**2026-11-27. Iterative hardware design toward the 4x expectation (author, chat: "当然，你要达到4x目标需要迭代设计。剩余3次是完整链接预算，但你可以进行无数次ooc综合，我看不到有什么不够的").**
Budget as stated by the author: 3 full links remain (5 in total for Stage 2, 2 used); out-of-context (OOC) synthesis is not limited. A card load of a new
image still waits for the author's approval of that image (SERVERS.md rule), asked for when a link has passed its gates. Plan, model first:
1. `R42-img` (running): LINE_HALF + MAC_F32 + MTX_PIPE as the first image candidate (link 1 at the earliest after its gates).
2. Design-space exploration on the calibrated TLM (`R42-dse`): which physical levers (core count, clock with memory latency scaled in cycles,
   LSU/SFU/VRF width, outstanding requests, line path) move the 145-point wall-time geometric mean, checked against all board records first.
3. Area and timing iterations by OOC (`R42-area`): DSP-mapped fp32 FMA and matrix lanes (bit-exact to the XLS reference), what bounds the clock in
   the routed run-3 reports, per-core LUT/DSP, and the number of cores each SLR then holds.
4. Images 2 and 3 are built from what steps 2 and 3 support; each is judged by the same board yardstick (113 + xl, cycles and wall time reported
   separately).

**2026-11-27. Board result `ab-int3` (113 original points, run-3 image `791b8af2`, R42 `44070eb0` against `b41-run3-base`).**
Queue 08:41-10:44 UTC (identity 3/3, `original` step 212 runs, `suite_status complete`, no failed check, no missing formal record), card back to
idle on the same image afterwards. `board_compare.py`: 113/113 points pass on both sides, **geometric mean new/old 0.4709 = 2.123x** (median ratio
0.564, ab-int2 was 1.638x); total device cycles 48.18 G -> 31.15 G. **No point is slower than 2 %** (the four candidates listed at registration,
`op.add/tiny/fp32-n256`, `op.transpose/small`, `model.mlp/small`, and the xl linear point, are all faster on the board: 1.41x, 4.7x, 1.17x for the first three;
the xl point is measured in `xl-cand3`). By tier (speedup): tiny 1.529, small 2.179, medium 2.413, large 2.259, hbm 2.854. Largest family gains:
embedding 12.6x, copy 5.7x, transpose 5.1x, bmm 4.8x, rmsnorm 3.1x, attention_prefill 3.0x, add 3.0x, cumsum 2.7x; smallest: mlp 1.15x, linear 1.21x,
resnet_block 1.34x, conv2d 1.34x, matmul 1.35x, gemv 1.36x. Sample spread inside a formal record: median 0.47 %, max 15.8 %. Evidence:
`evidence/r42/board/ab-int3/{records.tgz,logs.tgz,comparison.json}`. The 145-point headline needs `xl-cand3` (launched 10:46 UTC on the already loaded image, same guarded recipe).

**2026-11-27 11:38 UTC. `xl-cand3` stopped by a card change (kept as evidence, not retried silently).** The queue started 10:46 on the loaded run-3 image
(identity 3/3 pass, then the xl step): `model.fp8_decoder_decode/xl/fp8-b1-p2048-layers28` pass, `model.fp8_decoder_prefill/xl/fp8-b1-s2048-layers4` pass
(255.09 s of board wall time), then `model.fp8_decoder_prefill/xl/fp8-b1-s512-layers28` -> runtime-fault `DEPENDENCY_FAILED ... tnca_u280.xclbin is not the image
the device is running`: between 11:35:29 and 11:38:08 UTC another user loaded image `31132a91...` (300 MHz) over ours while the queue was between runs. The registered guards
(check before every run, image identity in the run) refused to drive that image, as designed; no number from that run exists. The card now holds
`31132a91...` and is idle. Records of the stopped attempt: `evidence/r42/board/xl-cand3/stop1_{records,logs}.tgz`. Next step per RECIPE.md: `board_ab.sh resume xl-cand3`
(15 idle minutes, the author-approved run-3 image `791b8af2` is reloaded with `program.sh --check/--go`, completed runs reused, the failed one repeated).

**2026-11-27. `R42-area` milestone M1 (worker report, branch `R42-area` 706538c0; OOC and synthesis numbers, domain: OOC xcu280 routed with registered I/O and ideal clock, not board).**
fp32 FMA rebuilt (`rtl/core/tnca_fmax_fma`), bit-identical to the generated FMA: 13 M-vector stage miters, cycle-level miters at LAT 2 and 3 (9 classes x 1 M),
MAC-lane miters, exact Fraction oracle (516,240 vectors), int<->float converter exhaustive (4.3e10 words), non-equivalent mutants all caught; default parameters keep the
generated RTL. DSP48E2 adders (3 sum adders inferred on DSP): 1,396 LUT / 5 DSP against 1,351 LUT / 2 DSP for the existing XLS LAT-3 FMA, i.e. they save 50-90 LUT
per FMA against the old LAT-2 FMA but are no smaller than the existing LAT-3 instance; the gain is the restructure (-6 % routed, -9 % in kernel-synthesis accounting).
Tile 0 at the run-3 image parameters (synthesis): 253,898 -> 248,890 LUT (-2.0 %), converter lane 504 -> 418 LUT (-1.4k LUT per core). Arithmetic mapping is worth
about 2-2.5 % of a core and does **not** change the cores per SLR (two per SLR needs a core of about 138k LUT, derived). Run-3 routed census: kernel-clock endpoints with slack
< 1 ns: 18,548, < 2 ns: 89,603. Consequence for the plan: DSP mapping of the arithmetic is not the lever for 4x (neither area nor clock); the worker continues with tile/LSU
OOC at 6.67 and 5 ns, the core-run2 regression with the area back end, and the report.

**2026-11-27. `R42-area` merged into `R42` (RTL default-off: `FMA_IMPL`/`BE` default 0 keeps the generated RTL; 90/90 core-run2 PASS with identical cycles at BE 13 + converter). Final report: `evidence/r42/area/REPORT.md`.**
What it says about the 4x expectation (OOC, synthesis and derived figures, no board number): arithmetic restructure and DSP mapping are worth 2-2.5 % of a core (tile 0 253,898 -> about 248-249k LUT);
**cores per SLR stay at 1** (2 per SLR need a core of about 138-141k LUT, i.e. -44 % or more, a different core); the routed run-3 image has 18,548 kernel-clock endpoints below +1 ns and 89,603 below +2 ns in
every unit, so the clock plateau of this netlist is 100-110 MHz and about 120 MHz after fixing the nine path families listed in the report (each costs about one cycle). Together: area/clock iteration of the present
core gives at most about +20 % wall time through clock, which a new image (a full link) would have to pay for; the 4x-8x expectation has to come from cycles or from a different machine organisation (see `R42-dse`).
Not finished by the worker (x86 slots contested): hybrid-LSU OOC at 10/6.67/5 ns, tile-0 screen at 6.67 ns, cycle cost of the latency-adding fixes. A clarification about the worker's reported self-killed shells
(rule: no pattern kills) was requested before closing the item.

**2026-11-27. Rule slip by the `R42-area` worker, recorded.** Asked about its self-killed shells, the worker reported (from its own record) five pattern kills on the shared x86 user `vivado`
(`for p in $(pgrep -f "run_queue.sh"); do kill $p; done` and the same shape with `ps | grep "[r]un_queue.sh queue_..."`, `queue_dcp`, `queue_t2`, `run_ooc.sh lsu_p10`), against the standing rule
(no pattern kills, signal only recorded PIDs). Patterns were its own script names; every `ps` listing it printed showed only its own processes carrying them (the R42-img jobs run as `img_chain.sh` and
`synth_r40_multicore.tcl`); the output of four of the kills was lost with the shell, so it cannot prove nothing foreign matched. No other worker's or user's job is known to have died: the early R42-img synthesis pair
ended with exit 0 (1,212 s and 1,252 s) and the later ones were running when looked at; a check of the R42-img worker's logs for unexplained signals in that window is requested. Also five explicit-PID kills of its own jobs
and one on GB10 (iverilog mutation script and `vvp`, listed by path). Remedy: every job is started with a recorded PID, signals go only to recorded PIDs after `ps -o pid,user,args -p PID`, `ps`/`pgrep` output never feeds a kill loop.

**2026-11-27 13:20 UTC. `xl-cand3` resumed run ended `failed-preserved` with 31 of 32 xl points measured; one-point repeat registered (`xl-cand3r`) before it runs.**
After the guarded reload (idle rule met 12:14:56 UTC on another user's image `f9295d5d...`, our run-3 image loaded 12:15 UTC, 100 MHz) the resumed queue measured 45 further runs in 3,309 s on the same
image and software tree, no further card change; `experiment.py` reuses completed runs and keeps a recorded failure as final, so the step reports `configurations 32, failed [model.fp8_decoder_prefill/xl/fp8-b1-s512-layers28],
missing_formal [same]`. That point's only attempt is the 11:38 UTC card-change refusal (no workload ran, `to("tnca")` was refused by the image-identity guard): a missing measurement, not a result.
Records of this stop: `evidence/r42/board/xl-cand3/stop2_{records,logs}.tgz` (and `stop1_*`). To complete the suite without rewriting anything, `tools/r42/board_ab.py register` got `--only POINT --of NAME`
(xl suite, repeatable): a registration holding just the named point(s), same software commit `44070eb0` and tree, image, board block, knobs, sampling and identity manifest; `coverage` is omitted for the subset because
`board_batch.py` checks full-suite coverage only when it is given (suite file sha256 and the point definition sha256 stay registered and checked); the change is listed in the registration's
`changes_against_run3`. Registered as `xl-cand3r` (one point, identity first) and committed before launch. The xl comparison will combine `xl-cand3` (31 points) and `xl-cand3r` (1 point).

**2026-11-27 13:48 UTC. `xl-cand3r` stopped before any run: the card changed hands again during the guarded 15-minute idle wait.** Queue start 13:28:51 on our image (already loaded), then the queue's own idle wait
(`wait_idle`, 15 consecutive idle minutes before the identity manifest); at about 13:48 another user's image `f9295d5d...` (300 MHz) replaced ours and the queue stopped with
`loaded image f9295d5d... is not the declared image ea1fa1af...`. No identity point and no xl point ran, so no number and no failed record exists for the point. Records: `evidence/r42/board/xl-cand3r/stop1_{records,logs}.tgz`.
Observation: both stops of this series (11:38, 13:48) came while our image sat loaded and idle (between runs, or in the queue's idle wait); the other user's loads follow the same idle rule, so our own mandatory idle
waits (about 30 minutes per queue: before the identity manifest and again before the suite step) are exactly the windows in which the card can be taken. Resumed 13:50 UTC (`board_ab.sh resume xl-cand3r`: fresh 15 idle minutes,
guarded reload of the author-approved run-3 image, then identity and the one xl point).

**2026-11-27. Author's question (chat): why is the gain so small, "不让你开发使用DSP URAM的方法了吗" (was developing DSP/URAM methods not allowed?).** Answer recorded with the evidence:
- Allowed, and only partly done. DSP: the E4M3 K-fused DSP lane (`R42-kfuse-rtl`, merged) and DSP48E2 adders in the fp32 FMA (`R42-area`: no gain over the XLS latency-3 FMA). URAM/BRAM for arrays: **not tried**; the area worker skipped it by judgement (a synchronous read adds a cycle on the slice hit path), without a measurement, although OOC synthesis is unlimited. That was an omission.
- Why DSP alone cannot help: calibrated-TLM screening on the 77 tiny/small/medium points (model domain, `origin/R42-dse:evidence/r42/dse/screen.json`, effect on the 145 points): K-fusion G=8 (wider DSP MAC lane) 1.005x, SFU x2 1.014x, VRF without conflicts 1.002x, LSU x4 1.013x; i.e. arithmetic width is not what the cycles wait for. What moves it: cores 4 / 6: 1.17x / 1.40x, clock 200 MHz with ns-fixed memory latency 1.88x (1.60x with added latency; 250 MHz 2.27x), single-cycle vector issue 1.13x, ideal memory 1.23x, LINE_HALF 1.03x, sets128 1.046x.
- So DSP/URAM/BRAM are useful only as a means to AREA (a tile of about 127-141k LUT instead of 250k lets 2 tiles share an SLR: 4-6 cores) and to TIMING (pipelined, memory-based structures); they do not make the 16-lane arithmetic faster. Today's tile: matrix engine 61.6k, vector FPU 49.9k, NUCA slice 39.5k (9.9k LUTRAM), integer ALU 23.2k, banked VRF 21.3k (+13.8k crossbar), transfer 19.5k, LSU 19.3k.
- Action: worker `shrink` (branch `R42-shrink`, worktree `/home/ubuntu/r42-wt/shrink`): memory-like vs arithmetic census per unit, then OOC-measured URAM/BRAM and DSP candidates (slice array, accumulator file, VRF/crossbar, MSHR/queues, MAC lanes for fp16/fp32, ALU/FPU logic), cumulative tile size by kernel synthesis, cycle cost into the TLM, floorplan arithmetic for 2 tiles per SLR, and the nine clock families; reports predicted 145-point effect per step (model domain).

**2026-11-27. `R42-shrink` milestone M0 (worker report, branch `R42-shrink` 953be1cd, `evidence/r42/shrink/CENSUS.md`; synthesis and simulation domains, tile 0 = 253,898 LUT).**
Array LUTRAM is only 17,020 LUT (6.7 %) of the tile; including the logic that exists only to access arrays held in FF/LUTRAM (valid-bit emulation, bank steering, slice array access) the memory-like part is about
65-75k (26-30 %, estimate), and about 70 % of the tile is arithmetic and datapath mux (MAC lanes 49.5k, FMA 24.7k, converters ~15.6k, integer ALU 23k, address/shift datapaths in LSU and transfer engine ~20k). The
memory-to-hard-block candidates therefore total roughly 35-42k LUT per tile (14-17 %), against the 44-49 % that two tiles per SLR need: URAM/BRAM alone cannot make the tile fit twice per SLR; the rest has to come from the
arithmetic (DSP lanes, fewer converters/FMA) or from fewer lanes. Measured in the unisim URAM288 model (Vivado 2023.2): read latency is 1 + IREG_PRE + OREG = 1/2/2/3 cycles, so URAM at latency 1 is allowed at
100 MHz; the NUCA data array (read issued in S2) then costs no added cycle. First RTL: home pipe `DATA_RAM` 1/2, cycle-exact against the shipped RTL in a miter (one real read-during-write hazard found and fixed). Width, not depth,
sets the block count (a 512-bit line array is 8 URAM or 8 RAMB36 however shallow), so a 256 KiB slice costs the same 8 blocks as a small one. OOC LUT/WNS numbers for the first swap and M1 continue.

**2026-11-27. `R42-dse` merged into `R42` (model keys default-off, 27/27 tiny points cycle-identical to the unpatched binary). Final report: `evidence/r42/dse/REPORT.md` (TLM domain, nothing board).**
- Model check against the board that arrived meanwhile: the model-predicted round 3 (head software `44070eb0`, today's hardware) was S145 central 2.07 (low 1.85), by tier tiny 1.55, small 2.23, medium 2.45, large 2.30, hbm 2.84, xl 1.80; the board
  measured (ab-int3 + 31 of 32 xl points): 2.03 over 144 points, tiny 1.53, small 2.18, medium 2.41, large 2.26, hbm 2.85, xl 1.74 (31 points). The model predicted the software round within 1-3 % per tier.
- Wall-time levers on the 145 points (model, central): clock 200 MHz 1.79 (1.60 with pipelined latencies), 150 MHz 1.46, 250 MHz 2.27; cores 6 1.68, cores 4 1.17; single-cycle vector issue 1.13; LINE_HALF 1.07 (about 1.06 after the RTL-measured 0.84);
  2-wide issue 1.06; hardware loop and zero-cost branch 1.03 each; NUCA 4x 1.05; at or below 0.5 %: K-fusion G=8, VRF bank conflicts, macro-command issue, 6 outlets at 3 cores, 64 MSHR.
- Combinations: 150 MHz pipelined + vi1 2.83; + 2-wide + zero-cost branch 3.29; 4 cores + 150 MHz pipelined + vi1 3.20; 200 MHz pipelined + vi1 + 2-wide + branch 3.85 (low 3.38, about 4.1 with LINE_HALF); 6 cores + 200 MHz pipelined + vi1 5.64;
  6 cores + 200 MHz 6.45; with the 6 cores + 200 MHz + vi1 7.19; 8 cores + 250 MHz + rest 10.8 (unphysical ceiling 14.5). Needed for 4x: 1.93x of hardware on top of round 3 (2.17x in the low software case).
- **Verdict (worker):** 4x is reachable in the model only with about 200 MHz or 6 cores at 200 MHz; no combination run fits the recorded physical evidence (about 100-110 MHz for this netlist; two tiles per SLR need a tile 35-45 % smaller; `R42-area` and `R42-shrink` M0 say DSP/URAM mapping alone gives 2-2.5 % + 14-17 %).
  Consequence for the plan: the 4x expectation needs a new physical design (pipelined LSU/VRF/slice paths for 150-200 MHz and a tile that can be replicated), not more software and not arithmetic mapping; images 1-3 are to be judged by that.
- Model limits (worker): not usable families rope, transpose, copy, silu, swiglu (too fast), attention_prefill, bmm, cumsum, embedding, fp32 matmul (too slow); 6-core and 200 MHz predictions are not validated against any board number.

**2026-11-27 15:08 UTC. Round 3 on the board is complete: headline over the 145 points = 2.032x (R41 software on the run-3 image against R42 `44070eb0` on the same image, both measured once, geometric mean of device cycles, 100 MHz both sides).**
`xl-cand3r` (the one-point repeat of the card-change refusal, `model.fp8_decoder_prefill/xl/fp8-b1-s512-layers28`) ran 14:19-15:08 UTC after a guarded reload on the same image: `suite_status complete`, no failed check, no missing formal record; that point is 60,103,313,196 -> 33,679,912,530 cycles
(0.5604, 1.78x), numerics inside the frozen tolerance. `tools/r42/board_compare_xl.py` got `--new-repeat PATH` (a point that did not pass on the `--new` side takes the row of a repeat of the same image, clock and software tree if that passes; a
point that passed is never replaced; the replaced failure stays in the output): `xl-cand3` + `xl-cand3r` = **CERTIFIED, 32/32 points pass on both sides**, xl geometric mean 1.741x (1.30x in round 2), no point slower than 2 %.
- **145 points: 2.032x** (113 original 2.123x, xl 1.741x); min 1.02x, max 14.53x; **no point slower than 2 %**. By tier: tiny 1.529, small 2.179, medium 2.413, large 2.259, hbm 2.854, xl 1.741. History on the same yardstick: round 2 1.556x, round 3 2.032x.
- Weakest families: fp8_act_quant 1.02x, mlp 1.15x, linear 1.19x, resnet_block 1.34x, conv2d 1.34x, matmul 1.35x, gemv 1.37x, fp8_linear 1.45x, rope 1.53x, attention_decode 1.54x, argmax 1.65x; strongest: embedding 12.9x, copy 5.7x, transpose 5.1x, bmm 4.8x.
- The model predicted 2.07 (low 1.85) for this round; it was within 1-3 % per tier. Wall time equals cycles here (same 100 MHz clock); no clock gain is claimed.
- Evidence: `evidence/r42/board/{ab-int3,xl-cand3,xl-cand3r}/` (records, logs, comparison; `stop1_*`, `stop2_*` = the two card-change stops), `combined_round3.json`. Against the author's expectation of 4x-8x: 2.03x, i.e. half of the lower bound; the remaining factor of 1.97x has to come from hardware (see dse and shrink entries above).

**2026-11-27. `R42-img` final report (branch `R42-img` befa78cf; stand-in simulation, OOC and model domains, nothing board; narrative in `evidence/r42/img/REPORT.md`). Not merged into R42 yet.**
- Built and gated: LINE_HALF (`TENSOR_LINE_HALF`), the binary32 matrix command (`MAC_F32`, `m.mma.f32.async`) and the overlapped matrix sequencer (`MTX_PIPE`) merged on `e2fdfb2f`, all default-off and cycle-identical to R42 at defaults; unit gates, matrix lockstep (10/10 final, 32/32 earlier), r1 checks pass; profiles `core-r42-img` (L+M+F) and `core-r42-img-lf` (L+F).
- rtl-3c stand-in (arm / run-3 image): LF matmul fp16 tiny 0.817, linear tiny 0.837, gemv tiny 0.716, bmm tiny 0.876, matmul fp32 tiny 0.742; LMF matmul fp16 small 0.457, gemv small 0.702, matmul fp32 small 0.618; fp8 Hub proxy 0.947 (LMF). Outputs bit-identical, all inside tolerance.
  OOC tile 0 (10 ns): LF 252,706 LUT (+0.43 % tile, +0.51 % core), WNS +0.909 ns (best of seven); LMF WNS +0.363 ns, MTX_PIPE alone +0.291 ns (its core control cone `x_valu_imm`: 0.29-0.36 ns where every non-MTX_PIPE run is at >= 0.83 ns); the identical-function control scores +0.248 vs base +0.816, so single WNS values do not resolve below about 0.6 ns.
- Predicted board effect (model, relative to ab-int2's 1.638x on the 113 points): LF +5.9 % (`family/2`), +7.9 % (`models`), +8.2 % (`family`), xl +2.9 %; LMF +7.5 / +9.8 / +10.5 %, xl +5.2-5.5 %; uncertainty about +-2-3 points. SLR0 packing about 95.9 % for either (ceiling 96.74 %).
- Worker's recommendation: one image LF (profile `core-r42-img-lf`), without MTX_PIPE (timing signal); stage tree `stage_88890078.tar.gz` (sha256 `67bc6d52...`), XO packaging dry run passed.
- **Decision (lead): no link yet.** Reasons: 3 full links remain and each costs 3 h 40 min plus a load approval; LF alone is worth about +6-8 % on the 113 points (about 2.03x -> 2.15x at the same clock), i.e. 6 % of the 1.97x that is missing against the 4x expectation; screens lose 0.9-1.0 ns from tile to image at 96-97 % packing, so a failed link is the main risk of every image. The first image should carry what the 145-point evidence says is worth a link: LF + MAC_F32 (the safe +6-8 %) together with the clock and tile-size results of `R42-shrink` / `R42-area` if their OOC evidence shows a clock above 100 MHz or a tile that fits twice per SLR. Trigger to link: a candidate whose tile screens show WNS >= +0.6 ns at its target clock against an identical-function control, the default-off identity gates pass, and the model predicts at least +25 % on the 145-point wall time; otherwise LF alone goes first. The author can override this and ask for LF now.
- Open items of the worker: `default_change_audit.py` not run; mlp small and resnet_block on rtl-3c, medium/large/hbm tiers and the full LMF rtl-1c tiny tier not measured; one preserved thor fault (`model.mlp/tiny` L-arm, DEVICE_LOST, cause unknown, passed on two reruns); the x86 pattern-kill question: none of this worker's Vivado or chain jobs died or restarted.

**2026-11-27/28. `R42-shrink` final report merged into R42 (merge `3dfe5014`, branch head `c6b177ec`; OOC, simulation and model domains, nothing board; `evidence/r42/shrink/REPORT.md` and `RESULTS.md`).**
- Built, gated, default-off: home-slice arrays in URAM/BRAM (`DATA_RAM`/`AUX_RAM`, -9.2k LUT per slice at unit level), VRF response crossbar (`XBAR` 2, -7.4k per core, +0.32 ns), `VLD_RAM` (deadlocks the core, off). OOC tile 249,921 -> **230,979 LUT (-7.6 %)** with the area worker's back end; miters 0 mismatches (home 36 runs / 9.0M cycles, VRF 7 runs), `core-run2` 90 PASS with identical cycles, `core-g2c4`, `core-mmadp`, `unit` pass, mutation check 14/17 killed. Zero cycle effect (model 1.000).
- Correction to the figures reported from the draft: the final model table is `sets128` 2.170; + `te32`, `le2`, `hl`, `vi1` 2.984; nine clock fixes 2.032 at 100 MHz, 2.448 at 125 MHz, 2.863 at 150 MHz; area levers + 125 MHz 3.46 (77 light points + inheritance). Cores 4/5/6: 2.41 / 3.01 / 3.57 but the tile needs 143k / 140k / 127k and is 231k (everything built or estimated: 190-200k): **three cores stay**.
- Clock: routed tile alone at 6.67 ns: default WNS -0.521 (3,488 failing endpoints), shrunk -0.066 (150); image derate 1.4-1.6; the netlist is about 100-105 MHz as it is, 120-125 MHz is plausible only with the nine path fixes (cost 1.9 % cycles), none built. 150 MHz: no evidence.
- **Reading for the 4x expectation (lead):** every model combination at or above 4x needs 6 cores or about 200 MHz; the shrink shows neither fits this netlist. The ceiling that the evidence supports on three cores is the area-priced bundle plus a 125 MHz clock: model 3.46 against 2.07 today, i.e. about 1.67x on top of the board's 2.03x if the hardware effects transfer (low-case ratio about 1.2x), about 3.4x. The area levers alone (no clock) are worth 1.44x in the model (2.984/2.072). These are the next builds: **R42-issue** (`vi1` single-cycle vector issue, `hl` hardware loop, `te32`, `sets128` integration; area paid by the shrink) and **R42-clk** (the nine path families at +1 cycle, target an OOC tile at 5.6 ns and the image at 8 ns). Image 1 (LF + whatever of these clears the trigger criteria above) is requested only after the stand-in gates and tile screens; no link and no card load before that.

**2026-11-27 20:00 UTC. R42-img merged into R42 (merge `129f213d`, shell parameter lists/instantiations of area+shrink+img resolved as a union; all new behaviour default-off); joint gates of the merged tree started on GB10 (`~/r42/joint_out/summary.txt`: unit, core-g2c4, core-run2 (+ `R42_VRF_XBAR=2`), core-mmadp, core-abuf16, core-r42, core-mmaf32, core-r42fp32, core-r42img, matrix-ovl, tensor-line32, r41-xpose8-rtl, r38-xpose-rtl, r1-check-generated, r1-profile-tests). Two workers started from `129f213d`:**
- `R42-issue` (worktree `r42-wt/issue`): probe the single-cycle-vector-issue hypothesis on the single-core RTL first (model 1.13x alone; mechanism unverified), then `vi1`, `sets128` (+ maintenance-scan cost the model does not price), `te32`, `hl`, all default-off with identity proofs, stand-in arms, OOC area/WNS at 5.6 ns, and a combination profile LF + passing levers with a staged candidate image tree.
- `R42-clk` (worktree `r42-wt/clk`): the nine path families pipelined behind a parameter (cost -1.9 % cycles in the TLM), iterated against routed OOC tile/unit screens at the target 5.6 ns (the image at 8 ns = 125 MHz; image paths run 1.4-1.6x the OOC ones), stand-in cycle table, honest statement of the clock the netlist reaches, staged candidate tree for an 8 ns link.
- Expectation recorded before the work (model, central, not board): area levers 2.984, area levers + 125 MHz 3.46 against 2.07 today (ratio 1.44x / 1.67x on top of the board's 2.03x); low cases about 1.2x. 4x remains out of reach on three cores unless the clock goes well past 125 MHz. No link and no card load until the stand-in gates and the tile screens of the combination exist; the author's approval is requested then.

**2026-11-27 (issue step 0, RTL probe on the single-core simulator, commit `ba029869` of `R42-issue`, `evidence/r42/issue/probe`): the dse model's `vi1` lever overstates its mechanism about 2x.**
- The "2 cycles per vector instruction" hypothesis is wrong for the run-3 core: with `VRF_PREFETCH` 1 and `VRF_BYPASS` 1 (the image's parameters) independent vector instructions of 20 kinds issue at exactly 1.00 cycle each (134/134 gaps per program); 2.00 appears only with `VRF_PREFETCH` 0, which is what the TLM's `issue_vector_cycles=2` represents.
- What costs is the dependent chain: a consumer waits for the producer's W stage and then reads the bank in R (request + response): back-to-back dependent int op 3 cycles (a single-cycle VRF would give 2), FP 5 (4); a 2-instruction counted loop 6 cycles per iteration (taken-branch refetch + scalar RAW). On 27 tiny points with exclusive counters, `x_vrf` is 7.4 % of the cycles, so even removing all of it bounds the geometric mean at 1.067x (hazard + vrf together 1.143x, hazard includes load-use waits); the TLM's `vi1` gives 1.165 on the same 27 points, so the model's 1.13x at S145 should be read as about 1.03-1.07x.
- Cheapest change: forward the W-stage register into R's operand capture (parameter `VRF_FWD`, default 0 cycle-identical; dependent pair 3 -> 2 int, 5 -> 4 FP; 120 random lockstep runs, 0 mismatches; cycles -5.6 % with 1 context, -2.6 % with 2, -0.6 % with 4).
- Consequence for the expectation: the area-lever bundle (2.984) and bundle + 125 MHz (3.46) both contain the model's `vi1`; with its real value the central figures drop to roughly 2.75 and 3.2 (derived by removing the excess, not rerun). The ceiling on three cores is therefore about 3x board-equivalent even if the clock closes at 125 MHz.

**2026-11-27 22:08 UTC. Joint gates of the merged R42 tree `129f213d` (area + shrink + img + dse; simulation domain, GB10): all 16 pass** (`evidence/r42/joint/gates_129f213d.txt`): `unit`, `core-g2c4`, `core-run2`, `core-mmadp`, `core-abuf16`, `core-r42`, `core-mmaf32`, `core-r42fp32`, `core-r42img`, `matrix-ovl`, `tensor-line32`, `r41-xpose8-rtl`, `r38-xpose-rtl`, `r1-check-generated`, `r1-profile-tests`, and `core-run2` with `R42_VRF_XBAR=2`; default `core-run2` is 90 PASS with the 88 cycle lines identical to the shrink worker's default record, and the `XBAR` 2 run has 88/88 identical cycle lines. Not run: `default_change_audit.py`, the rtl-3c medium/large/hbm arms.

**2026-11-27 (issue milestone 2, `R42-issue` d1679fb7+; single-core RTL, OOC and probe domains, nothing board).**
- `VRF_FWD` (writeback-to-R operand forwarding, the real mechanism behind `vi1`) on real kernels: ArchBench tiny tier, single-core RTL, profile `core-vrf-sync-v5-x8-g2c4-dp`, 27/27 pass, `max_rel_err` identical per point, device-cycle geometric mean **1.021x** (cycle-weighted 1.025x; range 0.999-1.150: rmsnorm 1.150, mlp 1.070, attention_decode 1.058, gpt2_block 1.045; one point 0.1 % slower); the `x_vrf` stall counter about halves. Bound with a behavioural single-cycle VRF: 1.07x on 4 model points; the TLM's `vi1` says 1.17x on the same 27 points. Real worth of single-cycle vector issue: about +2 %, not +13 %.
- Gates at defaults: `core-run2` 88/88 cycle-identical to the base, `core-g2c4`, `core-mmadp`, `unit` exit 0; `core-run2` with `VRF_FWD` 88 PASS; lockstep 120 random runs, 0 mismatches. OOC step-3 tile synthesis: control 229,400 LUT, `VRF_FWD` 231,441 (+2.0k, +0.9 %), FF +51; routed screens at 10 / 5.6 / 6.67 ns queued (control at 10 ns: WNS +1.008, LSU path).
- `hl` (zero-cost branch) is bounded at <= 1.9 % of cycles (6,376 redirects x 4 cycles over 1.34 M cycles) and sits in the path `clk` re-pipelines; `te32` needs a 9-bit port tag = 128 LSU line slots (`TENSOR_TAG_W` <= port tag - 3): `te16` (`TENSOR_TAG_W` 5) works with today's 64; cache maintenance is never issued by the runtime/board path, so the 4x longer `M_SCAN` of `sets128` costs nothing in any measured launch.
- **Revised hardware ceiling on three cores (lead, derived):** LF +6-8 %, `sets128` +4.7 % (model), `VRF_FWD` +2 %, `te16`/`hl` about +1-2 % together: about +15-18 % at 100 MHz, i.e. about 2.4x on the board yardstick; a 125 MHz clock adds the model's 1.20x (2.448/2.032), about 2.85x. The 3.46 of the shrink report contained the overstated `vi1`.

**2026-11-27 (issue finding, software, single-core RTL domain): VRF read-port bank conflicts are the largest VRF stall left after `VRF_FWD`, and the compiler already has an off-by-default fix.**
- Probe: two sources in one VRF bank cost +1 cycle each (2 sources 2 cycles, 3 sources 3; the same register twice, `x*x`, too). Static count over the 25 small-tier kernel dumps: 30 % of vector instructions with >= 2 vector sources read two of them from one bank (index mod 4), 4.5 % the same register.
- Existing knob `TNCA_BANK_ALLOC=1` (bank-aware vector allocator, `compiler/python/tnca_cc/bankcost.py`, default 0): ArchBench tiny tier, single-core RTL, run-3 core: 27/27 pass, device-cycle geometric mean 1.019x (range 0.952 softmax/fp16 to 1.055 conv2d), `x_vrf` stall cycles 14.8k -> 11.9k on gpt2_block, no hardware. Derived effect on the 145-point board mean with the img worker's family rule: +1.1 % central (+1.6 % full family, +0.4 % measured points only). With `VRF_FWD` (+1.3 % central on 145) these are the two issue-side effects the RTL supports.
- Making `TNCA_BANK_ALLOC` the default is a software default change and needs the usual gates (`default_change_audit.py`, `make compiler`, an explanation for softmax/fp16 tiny being 5 % slower); decided together with the next software round, not by the worker. A combined `VRF_FWD` + bank-alloc tiny run is in progress.

**2026-11-28. `R42-issue` final report merged into R42 (merge `55d4042b`, branch head `8a726759`; domains rtl-probe, rtl-1c, rtl-3c stand-in, OOC, TLM, derived; no board number; narrative `evidence/r42/issue/RESULTS.md`, the harness refuses worker-written REPORT.md).**
- Built, default-off, defaults cycle-identical (`core-run2` 88/88 against the base tree, `core-g2c4`, `core-mmadp`, `unit` pass, lockstep 300 runs on the final RTL with 0 mismatches, three mutants detected): `VRF_FWD` (W-register operand forwarding, +887 LUT +1,544 FF per tile), `sets128` wiring (stand-in and image parameters), profiles `core-r42-fwd` and `core-r42-issue`, probe/lockstep/stand-in/predict tools.
- Results (derived board effect on the 113-point mean unless marked): `VRF_FWD` rtl-1c tiny 1.021x, +1.3 %; `TNCA_BANK_ALLOC=1` (software knob, default 0) 1.019x tiny, +1.1 %, together 1.039x; `sets128` rtl-3c 0.938x, +1.8 % (model said +4.7 %), +11.5 k LUT and about -0.4 ns on the slice cone at 5.6 ns; `te32` not buildable (needs 128 LSU line slots), `te16` 0.974x alone and 1.000x with LF; `hl` not built (<= 1.9 % of cycles). Candidate LF + `VRF_FWD` + `sets128`: rtl-3c 0.818x on 15 points, outputs bit-identical, **+5.3 % (113) / +4.4 % (145)**, +13.4 k LUT, tile WNS +0.58 ns at 10 ns, -1.90 against -1.52 (control) at 5.6 ns: **does not meet the +25 % link trigger**. Staged tree `stage_6d3ae693.tar.gz` (sha256 `6fe5094c...0b7f`) and link recipe (RESULTS section 8); no link, no card load.
- Open: `TNCA_BANK_ALLOC` default flip needs `default_change_audit.py`, `make compiler` and the softmax/fp16 explanation (decided with the next software round); two OOC screens (`tscr_i_s3_comb5_p56`, `tscr_i_s3_fwd2_p667`) were left to finish on the x86 host, queue stop file set (`python3 tools/r42/issue/ooc_collect.py ~/r42_issue_out`); medium/large/hbm/xl not measured.
- **Reading (lead):** all area-priced levers of the model together are worth about +5 % on the board mean, not +44 %; with LF (+6-8 %) and `MTX_PIPE` (+1.6-2.3 points) the hardware levers on three cores at 100 MHz add up to about +12-15 % (about 2.3x). What remains is the clock (`clk`, model 1.20x at 125 MHz if the nine fixes close).

**2026-11-28 04:30 UTC. The first `clk` agent hung and was replaced by two workers; baseline 5.6 ns tile screens read (OOC routed domain).**
- `clk` produced nothing after 20:12 UTC on Nov 27 (one tool call that never returned, eight hours; transcript timestamps showed it, the plan was not touched). Stopped by the lead; the queue it had started ran by itself and finished both baseline screens. Its uncommitted LSU `PICK_REG` edit (CLKFIX bit 0) stays in `/home/ubuntu/r42-wt/clk` for the new `clk` to review.
- Baseline at the target, tile 0 in SLR0, 5.6 ns, routed (x86 `~/r42_clk_out/tscr_s{0,3}_p56`): default-RTL tile WNS **-1.642 ns** (worst: transfer engine `t_i2` -> VRF bank `s1_vld`, 22 levels, 7.22 ns, 74 % routing; MAC array operand capture -1.637); shrunk tile WNS **-1.392 ns** (worst: hybrid LSU `fast/done_reg` -> `out_vector_reg`, 21 levels, 6.97 ns). `issue`'s last two screens agree: candidate tile (line-half + VRF_FWD + sets128) at 5.6 ns -1.900 ns with 30,637 failing endpoints (te5 on top: -2.623, 40,483), VRF_FWD at 6.67 ns -0.244 (1,575 failing) vs control -0.161 (1,134), worst path the MAC array in both, `r_fwd` not among the 300 worst.
- Reading (lead): the gap to 5.6 ns is 1.4-1.9 ns on tens of thousands of endpoints, so the list is longer than the nine families and needs a reachability estimate after the first fixes, not a promise. Worth of the clock stays the model's S145 2.032 / 2.448 / 2.863 at 100 / 125 / 150 MHz (memory time fixed in ns).
- Decision: two workers on disjoint families, default-off, own branches and parameters. `clk` (R42-clk, `CLKFIX`): hybrid LSU, NUCA slice, device/control cross-SLR, core control, banked VRF. `clk2` (R42-clk2, `CLKFIX2`, worktree `/home/ubuntu/r42-wt/clk2` from R42 4eb87e73): matrix engine, vector FPU, transfer engine, barrier, reset trees. Brief: scratchpad `clk_state2.md`. x86 shared at two jobs each (one tile screen at most), memory gate, stop files; a foreign `task_worker.tcl` (pid 1370455, 4.5 h, unknown owner) is left alone. Milestone message within 45 minutes, silence over two hours counts as a hang. Image 1 content stays undecided until the first reachability estimate.

**2026-11-28 09:00 UTC. Clock workers: first CLKFIX tile screens at 5.6 ns (OOC routed, shrunk tile, tile 0 in SLR0; nothing board).**
- Baseline s3: WNS -1.392 ns, 31,203 failing endpoints (paths above 6.2 / 6.67 ns: 11,733 / 2,558). `clk` T1 (CLKFIX bits 0,1,2,4): -1.411, 20,030 failing. `clk` c383 (bits 0-6, 8): **-0.894, 10,970 failing**, worst path now in `clk2`'s vFPU. `clk2` T1 (CLKFIX2=127 incl. matrix, vFPU, transfer): -1.312, 17,940 failing, worst path the LSU (`clk`'s family). Each worker's own units shrink; the union (branch `R42-union`, built by `clk2`, `clk`'s stable commit 481d6940 merged) is the thing that has to close.
- Cost side (sim, stand-in / TLM): LSU PICK_REG +0.32 % cycles (TLM said +0.4 %); `clk` home slice S2 split (bit 4) +5.4 % on 7 tiny three-core points (gemv +17.6 %), +1.55 % on 77 TLM points; `clk2` all bits +0.75 % geometric mean on the 88 `core-run2` programs (FP programs +1-5 %, t39_freeze_drop +16 %); LUT +3.6 %, FF +31 % (+21.5k) for `clk2`'s T1 tile. Reading (lead): a 6.2 ns tile is worth about +6 % wall time by the TLM clock curve and the cycle price of the bits that buy it is +2-3 %, so the net of the clock work is a few percent unless the home S2 split can be avoided; both workers were asked for a per-bit net-benefit table.
- Both workers were stopped by the account usage limit 06:45-09:00 UTC and resumed; x86 idle meanwhile (the queues kept running).

**2026-11-28 10:30 UTC. Union tile closes 5.6 ns in the OOC screen (`clk2`, branch `R42-union` = origin/R42 + R42-clk 481d6940 + R42-clk2; OOC routed, one tile alone in SLR0, shrunk parameters; nothing board).**
- Arm A `tscr_u1_p56` (CLKFIX 383, CLKFIX2 255): **WNS +0.001 ns, TNS 0, 0 failing endpoints of 219,316** (shrunk baseline -1.392 / 31,203; `clk` c383 -0.894 / 10,970; `clk2` T1 -1.312 / 17,940). Worst slack by unit: home +0.001, transfer +0.015, core +0.016, vFPU +0.021, LSU +0.050, matrix +0.063, VRF +0.075, barrier +0.295. Routed area 238,441 LUT (+3.2 % over the shrunk 230,979), 92,131 FF (+33 %). Zero margin: it says the optimiser can reach 5.6 ns on this netlist, not that 5.6 ns has slack.
- Cycle side (sim): arm A has FP latency +3, matrix +4, SFU +1 (CLKFIX2=127 on the single-core stand-in tiny tier +7.3 % cycles, TLM +3.2 %; the model prices FP latency at 40 % of the RTL), `clk` bits 0 and 4 +0.32 % / +1.55 % (TLM 77 points), 5.4 % on tiny three-core points. Arm Z (CLKFIX2=967: zero-cycle vFPU bits 8 and 9, no FP latency; matrix +4 only) +0.19 % cycles on the 88 `core-run2` programs, synthesised (237,958 LUT, 80,646 FF), tile screen next. Stand-in tables for A and Z in about 3 h.
- Image mapping (derate 1.39 measured for the default tile, 1.48 for the shrunk one; `clk`'s table assumed 1.3): a tile that closes 5.6 ns maps to an image period of about 7.8-8.3 ns, so an 8.0 or 8.5 ns link is the target if the census of image-level paths (SLR crossings, shell, HBM AXI; asked of `clk`) leaves nothing above 8 ns outside the tile. Gain of 125 MHz by the TLM curve is 1.20x wall time before the cycle price. The link needs the author's approval only for the card load; a link itself costs one of the 3 remaining runs and 3 h 40 min of the x86 host, which must be idle for it.
- Next: arm Z routed result, image-level census and staging recipe (`clk`), stand-in tables (A, Z), then decide image 1 (candidate: shrunk tile + LF + VRF_FWD + union fixes, clock target from the census).

**2026-11-28 16:30 UTC. Union tile screens beyond arm A (OOC routed, one tile alone in SLR0; usage-limit pause 11:05-16:30 left x86 idle from 13:07).**
- Arm A `tscr_u1_p56` +0.001 (0 failing) at 5.6 ns; arm A at **5.0 ns** (`tscr_u1_p50`): WNS -0.698, 7,503 failing, i.e. the tile's longest path is about 5.7 ns. Arm Z (CLKFIX2 967, no FP latency; `tscr_u2_p56`) at 5.6 ns: **-0.405 ns, 4,257 failing** (path about 6.0 ns). `clk` T3 (CLKFIX 4095 = bits 0-11, rst_n input delay 3.5 ns, no CLKFIX2; `tscr_s3_c4095_p56`): -0.681, 6,719 failing (clk-only netlist, clk2's units unfixed). `clk` flow-only directive on c383 (same RTL): WNS -0.894 -> -0.481, failing 10,970 -> 5,906.
- Outlet-control slice (`oc_ctl`) at 5.6 ns: unmodified reproduces the census class (link rptr -> adapter CE, 12 levels) and passes compactly (+0.547); bits 12+13 +0.097 (REQ_REG removes the link -> adapter path, worst now adapter-internal). Home-pipe reset pairs and the SLR-split pair were run by `clk`; results in its RESULTS.md.
- Image mapping with derate 1.4-1.5: arm A tile 5.7 ns -> image about 8.0-8.6 ns; arm Z tile 6.0 ns -> about 8.4-9.0 ns. Clock worth by the TLM curve (elasticity about 0.83): 8.5 ns image about +13 % wall time, 9.0 ns about +9 %, before cycle price (arm Z +0.19 % core-run2, S2 split +1.55 % TLM, atomics +1 cycle, AXI_REQREG +1 per memory request, IDLE_SRC +1 per launch/done; arm A FP latency +3 is +3-7 %). Net of the clock work about +5-12 %.
- Open before a link: the transfer-engine request path (1,648 mesh-input endpoints, `clk2`), outlet adapter/dispatch (`clk`), a union tile with CLKFIX bits 0-13 + CLKFIX2, then a census-style projection of the non-tile classes. The trigger for image 1 stays: model gain on the 145-point wall time, now about LF +6-8 % times clock net +5-12 % times others, about +15-22 %, i.e. below the +25 % set earlier; whether to link anyway (three runs left, nothing else of size in sight) is decided after the next union tile.

**2026-11-28 18:40 UTC. Arm A12 with port delays, bit 12 v2, first candidate gates (`clk2`; OOC routed one tile in SLR0 / sim; nothing board).**
- First screen with 2.5 ns delay on every tile port (new `tile_screen_ports.tcl`, closer to the image than the unconstrained-port screens): A12 (arm A + bit 12 `TREQ_REG`, CLKFIX 383 / CLKFIX2 4351) at 5.6 ns routed **WNS -1.455 ns, 9,048 failing of 256,243** (reg->reg 7,090 at -1.183, port->reg 1,244 at -1.072, reg->port 649 at -1.455, port->port 65 at -0.785). No `u_txf` -> `l_in_flit` / `l_in_valid` endpoint fails: bit 12 removes the transfer-engine request cone (arm A without it arrived at 10.20 ns at 17 levels, 718 bits). The new failures are other units: LSU `slow` -> `l_in_flit` 510 endpoints (-1.07), `tmu_wr_ready` -> home pipe 767 (-0.78), `launch_valid` -> matrix/transfer 224, home pipe -> `mem_req_addr` 29 bits (-1.455; CLKFIX bit 9 not in 383), and `w_sdata` -> `done_epoch`/`pc`/`w_vdata`/MAC `o_*` families (-0.5 to -0.9).
- Reading (lead): not comparable with arm A's +0.001 (ports unconstrained, no bit 12): the port delays put -0.4..-1.5 ns paths into the timing set and the optimiser's effort moves with the worst path, so reg->reg also came out worse (-1.18). It does say the boundary list (LSU/home output select, TMU ready, `launch_valid` fan-out, `w_sdata` fan-out) is the next clock work at image level, which is what the image census predicted. The bit 12 stage's own inputs failed (`t_unit` -> 512-lane data shifter, 315 endpoints at -0.49): v2 moves the lane shift behind the register.
- cand_Z (CLKFIX 16383 / CLKFIX2 8135 = clk bits 0-13 plus clk2 arm Z) re-synthesised on the v2 RTL on x86, chained to the 5.6 ns screen with port delays, 6.2 ns only if 5.6 does not close. clk's s3 c4095b screen (bits 0-11 variant, Explore directives) running beside it.
- Gates on the union head (first bit 12 version, sim GB10): default-off identity 88/88 `core-run2` and 136/136 `core-r42` cycle-identical to the base; cand_Z all programs pass, +3.2 % cycles geometric mean on the directed programs; cand_A all pass, +3.8 %. v2 gates (same plus v1 = v2 cycle equality) running; gated R42-union hash pending, not merged.
- Trigger for image 1 unchanged and not met: every closed-tile figure so far is without port delays.

**2026-11-28 21:30 UTC. Port-delay screens of the union tile: cand_Z, 6.2 ns, U19 (OOC routed one tile in SLR0, 2.5 ns on every tile port; sim/TLM for prices; nothing board).**
- cand_Z (CLKFIX 16383 / CLKFIX2 8135, bit 12 v2) with port delays: 5.6 ns WNS **-1.469**, 17,359 failing of 241,001 (reg->reg 14,931 at -1.26); 6.2 ns WNS **-0.841**, 4,152 failing; longest path 7.07 / 7.04 ns whatever the target (longest reg->reg 6.86 / 6.84). Cones left at 6.2 ns: home pipe -> `mem_req_addr` (29, -0.84; clk bit 9 is in the mask, the cone is the request select), `l_in_ready` -> `u_txf` (348, -0.54), `u_lsu` -> `l_in_flit` (158, -0.55), vFPU multiplier stage (about 640, -0.48), `u_lsu` fast valid -> `pc` (196, -0.43). Bit 12 cone solved (u_txf -> l_in_flit 24 endpoints, A12p 0 only because A12p ran at a different mask); `tmu_wr_ready` 767 -> 49 endpoints.
- U19 (`clk`; CLKFIX 508287 = 383 + bits 14-18, CLKFIX2 4351; 5.6 ns): WNS **-1.178** (A12p -1.455, cand_Z -1.469), 11,244 failing. Reg->port failures 649 -> 31 (LSU -> l_in_flit 510 -> 2, home -> mem_req_* gone, `launch_valid` -> matrix 608 -> 0). New: `l_in_ready` -> `u_lsu` 14 -> 1,300 endpoints (-0.76: bit 14's stage let the port ready reach the queue pop); fixed in R42-clk 9980084a with a two-entry skid stage, re-screen U19B (+ bit 11 core-wide reset copy) synthesising. Port-delay artifacts that do not exist in the image: `host_*` -> `l_in_flit` port-to-port 524 endpoints (-0.54), `imem_data`. Reg->reg left: `w_sdata` -> MAC operand / `w_vdata` 1,134 (-0.95), `x_rctx` -> `pc`/`done_epoch`/`sb_v`, home `wbq_addr` -> `ms_state` 251 (-1.07), `fu_t` -> `dbyp_line`/URAM DIN 559 (-0.93).
- Prices: cand_Z TLM +2.4 % cycles (no RQ_BYPASS credit) / +1.1 % (full credit); three-core stand-in geometric mean vs base: bit 14 1.0069 (3 pts), 15 0.9998, 16 0.9985, 18 1.0013, bits 0-16 **1.0543** (7 pts; bits 0-13 1.0438). Gates: default-off identity 88/88 `core-run2`, 136/136 `core-r42`, bit 12 v1 = v2 cycles, cand_Z / cand_A 88/88 and 136/136; gated R42-union hash still to come.
- Reading (lead): the port-delay screen is a stress test whose tool stops optimising paths once they fail, so its longest failing path is an upper bound and the 7.05 ns cannot be turned into an image period by one rule (x1.0 gives 7.05, x1.4 on the 6.84 reg->reg gives 9.6 ns); what it gives is the list of cones, and each pass removes the biggest (A12p 649 reg->port failures -> 31 in U19). The cycle price is now material: +4-5 % on stand-in tiny points against a clock worth at most +15 % at 8.5 ns (8.5/10 ns, elasticity 0.83), so the net of all bits needs `clk2`'s `net_union.md` (145-point TLM price, 8.0/8.5/9.0 ns, both derate rules). Image 1 trigger unchanged and not met.

**2026-11-29 00:10 UTC. Union tile U19C closes to a 6.08 ns longest path with port delays (`clk`; OOC routed one tile in SLR0, 2.5 ns on every tile port, 5.6 ns target, default flow; sim for prices; nothing board).**
- Sequence at the same script (WNS / failing / longest routed path): A12p -1.455 / 9,048 / 7.06 ns; cand_Z -1.469 / 17,359 / 7.07; U19 (bits 14-18) -1.178 / 11,244; U19B (+ bit 11 core-wide copy, skid stage, bit 16 v2) -1.041 / 8,072 / 6.64; **U19C (CLKFIX 1034623 = 383 + bit 11 + bits 14-19, CLKFIX2 4351) -0.478 / 6,432 / 6.08 ns, nothing above 6.2 ns**. Port->reg 1,244 -> 167, reg->port 649 -> 30. Bit 19 (`SLOW_DIRECT`) removed the structural `l_in_ready` -> fast ready -> slow admit cone in the LSU (cycle-exact).
- Left in U19C: transfer engine 1,986 reg->reg endpoints (`clk2`), core `slice_k` -> `sb_s`/`pc`/`sb_v`/`f_pc` about 700 (-0.4; next cut is a private `slice_k` copy, 0 cycles), LSU `command_reg` -> `mem_req_wdata` 276 (-0.27), home `s3_wb_addr` -> `ms_state` 101 (-0.43), `l_in_ready` -> `u_lsu` 90 (-0.44), `tmu_wr_ready` -> home pipe 74 (`clk2` bit 13). The `host_*` -> `l_in_flit` port-to-port group (508) is an artifact of 2.5 + 2.5 ns port delays.
- Cycle prices (three-core RTL stand-in, geometric mean vs base, numerics pass): bits 0-18 **1.0562** on 7 points (bits 0-13 1.0438; 14-16 +1.0 %, 18 +0.2 %); bit 14 1.0066, 15 0.9998, 16 0.9992, 18 1.0013, 11 0.9988; bits 17 and 19 cycle-exact. Gates: all new bits default-off identical (`core-run2` 90 PASS at CLKFIX 0 / 16384 / 65536 / 524288, hybrid core bench 19, `lsu_hybrid` miter 54, home-pipe miter, g4 81/81).
- Reading (lead): the clock work converges (longest path 7.06 -> 6.08 ns in four iterations, each removing the largest cone), but the screen with ports is still not closed and the cycle price is about +5 % on tiny stand-in points. The next two steps are fixed: `clk2` takes the transfer engine and builds the gated final union candidate (CLKFIX 1048575 + its CLKFIX2) with `net_union.md` (145 points, 8.0/8.5/9.0 ns); `clk` the `slice_k` copy and the home-pipe `ms_state` cone. Image 1 decision after both; no link, no card.

**2026-11-29 03:00 UTC (heading time corrected, written at about 03:00). Union tile U20: longest path 5.97 ns with port delays (`clk`; OOC routed one tile in SLR0, 2.5 ns on every tile port, 5.6 ns target; sim for gates; nothing board).**
- U20 = CLKFIX 8388607 (R42-clk bits 0-22) + CLKFIX2 16327 (clk2 candidate mask), R42-union 92052656 merged locally: WNS **-0.368**, 3,258 failing (U19C -0.478 / 6,432; A12p -1.455 / 9,048), **longest routed path 5.97 ns, nothing above 6.0 ns** (U19C 6.08, A12p 7.06). Port->reg 53, reg->port 23, `host_*` port-to-port artifact 497, reg->reg 2,685.
- New bits, all cycle-exact (R42-clk 1acc6a17): 20 TOKPRE (barrier token-validity compare from launch-time registers: `slice_k` cone 788 endpoints at -0.44 -> 0), 21 MSOH (first-free MSHR/target picks and MSHR read pick as prefix one-hots: home pipe any -> `ms_state` 133 -> 2), 22 REQ_LOAD (line-engine request register loads when free: LSU `command_reg` -> `mem_req_*` 290 -> 0, slack +0.44). Gates: home-pipe miter vs origin/R42 84/84, g4 81/81, hybrid core bench 19 programs +0 cycles, `core-run2` at CLKFIX 5242880 90 PASS cycle-identical; `core-g2c4` running. Bits 20-22 add no cycle price (bits 0-19 price as in the 00:10 entry).
- Left in U20: vFPU 958 (`x_vb_f` -> `g_c1.q`, clk2), core own 662 (`x_sa_fw` -> `command_reg` 338 at -0.19, `tp_hi` -> `done_epoch`/`pc`), transfer engine 305 (clk2), home pipe 290 (`fu_t` -> `fu_amo_q` 190 at -0.33), LSU 215 (`pk_i` -> `out_vector` 49), barrier 155, ports 520 (artifact).
- Reading (lead): with the register->register class below 6.0 ns the two derate rules of `net_union.md` start to agree on 8.5-9.0 ns: x1.0 gives about 6.0 ns, x1.4 / x1.5 on 5.97 gives 8.4 / 9.0 ns, so the 8.5 ns link target is supported at x1.4 and the 9.0 ns fallback at x1.5; the image census of the link decides. Net speed-up from `net_union.md` (cycle price +2.0 % central, bits 20-22 free): +12 % at 8.5 ns, +7 % at 9.0 ns, times LF (+6-8 %) -> about +20 % at 8.5 ns. One more round (core own, home `fu_t` -> `fu_amo_q`, LSU `pk_i`, vFPU and transfer engine from `clk2`), then the gated final union candidate decides image 1; no link, no card yet.

**2026-11-29 03:25 UTC. U21: the tile plateaus near 6.0 ns with port delays; clk stops iterating and stages the image recipe (`clk`; OOC routed one tile in SLR0, 2.5 ns ports, 5.6 ns target; sim gates on thor; nothing board).**
- U21 = CLKFIX 268435455 (bits 0-27) + CLKFIX2 16327: WNS **-0.430**, 3,007 failing, longest 6.03 ns (U20 -0.368 / 3,258 / 5.97; U19C -0.478 / 6.08; cz3 `clk2` -0.483 / 7,675 / 6.08). New bits 23-27 (R42-clk c4fdcc41): 23 AMO_PIPE2 (+1 cycle on a fill-unit atomic), 24 SREP2, 25 TOKTAB, 26 PICK_COPY, 27 STRAD (all 0 cycles). Named families U20 -> U21: `fu_t` -> `fu_amo_q` 190 -> 0, `x_sa_fw` -> `command_reg` 353 -> 0, token/barrier 431 -> 0, `pk_i` -> `out_vector` 113 -> 50. Three cones that were clean in U20 now fail by 0.3-0.4 ns (hit atomic `data_mem_uram` -> `s3_amo_q` 76, VRF claim `r_dsti` -> `s1_vld` 103, `x_func` -> `w_sdata*` 129): the tool moves the worst paths between cones at 5.5-6.0 ns, i.e. a plateau, not a family that a further cut closes. `clk`'s units hold about 550 endpoints at -0.1..-0.4; the rest is `clk2`'s (vFPU 1,204, transfer engine 267) and the `host_*` -> `l_in_flit` port artifact (536).
- Decision (lead): stop the cut rounds on this plateau; the tile with ports is at about 6.0 ns, which maps to an image period of 8.3-9.0 ns by the measured derate 1.375-1.5 (8.5 ns needs the image to reach at most 1.41 times the screen). `clk` stages the recipe for the final candidate (parameter file, source tar with sha256, XO packaging dry run, link settings 118 MHz / 111 MHz, whether the tile-screen flow directives can go through v++, what a timing-failed link produces); `clk2` finishes cz4, the gates (on thor: GB10 has been unreachable since about 02:25 UTC) and the final `net_union.md`. Then image 1 is decided; one link only, not started.

**2026-11-29 12:05 UTC. Gated union merged into R42; final candidate re-staged from R42 (sim gates on thor, XO packaging dry run on x86; nothing linked, nothing board).**
- `clk2` pushed the gated R42-union head `d48fcdfc` (fast-forward from `92052656`; RTL identical to its gated tree `5bea1d1d`, later commits docs/evidence/scripts). Gates on thor (GB10 unreachable since 2026-11-29 02:25 UTC): default-off identity against the merge base `77b63da8` 88/88 `core-run2` and 136/136 `core-r42` cycle-identical; candidates (CLKFIX 268435455, FMA_IMPL 465) CLKFIX2 32711 88/88 + 136/136, CLKFIX2 16327 and fallback 31999 88/88; 2x2 top programs identical at every top-level CLKFIX2 bit (`t10_mesh` 18,591, `t24_amo_mesh` 1,488 / 1,489 with CLKFIX 268435455); DCO bench numerics identical, cycles within -0.9 % .. +0.4 %.
- R42 since `77b63da8` had docs only, so the merge is clean and RTL-wise equal to the union: `2a01eebf` (R42-union `d48fcdfc`) and `ed1ee01b` (R42-clk `a16b861e`: final image parameter files, staging text, stand-in result). Joint gates of the merged tree (unit, core-g2c4, core-run2, core-mmadp, core-r42, core-r42img, core-mmaf32, core-r42fp32, core-abuf16, matrix-ovl, tensor-line32, r41-xpose8-rtl, r38-xpose-rtl, r1-check-generated, r1-profile-tests, core-run2 XBAR 2; base vs default identity of the three MTX/MAC profiles) started on thor in two chains, results below when done.
- Staged source of the final image from R42 `ed1ee01b`: `final_ed1ee01b.tar.gz` sha256 `147e2fff2eb95de059047d345f554fd42a652fe6cea1a4affa2284217720d88a` (local scratchpad; x86 `~/r42clk/stage/src_final_ed1ee01b`, sha verified). `rtl/`, `flow/` and the image parameter files are byte-identical to the previously dry-run tree `src_final_dc2d37dc` (only tools/ scripts differ). XO packaging dry run of `clk_final_Z16_lf.tcl` (CLKFIX 268435455, CLKFIX2 16327, SHRINK 42, FMA_IMPL 465, LINE_HALF 1, MAC_F32 1): exit 0 at 118 MHz (AP_CLK_HZ 118000000, xo sha256 `37b3d36b...9b3d`) and 111 MHz (`e9c0c63e...de2c`), multicore-hbm, 110 files, kernel.xml m_axi 512 bit x3, 0 critical warnings.
- Link plan unchanged: one of the three remaining full links, `TNCA_KERNEL_MHZ=118`, parameter file `evidence/r42/clk/images/clk_final_Z16_lf.tcl`, started when the joint gates pass and the x86 host is free of other Vivado jobs; v++ frequency scaling gives an xclbin at the closed clock if 118 fails. No card load without the author's explicit approval.

**2026-11-29 16:45 UTC. Joint gates of R42 `ed1ee01b` all pass (sim on thor; `evidence/r42/joint_m/gates_summary.txt`).**
- Default gates exit 0: unit, core-g2c4, core-run2, core-mmadp, core-r42fp32, r1-check-generated, core-run2 with R42_VRF_XBAR=2; `gates_joint.sh` (base = merge-base tree `77b63da8`): core-r42, core-r42img, core-mmaf32 default-off cycle-identical to the base (0 differing programs, geometric mean 1.0000), core-abuf16 90 PASS, matrix-ovl 12, tensor-line32 128, r41-xpose8-rtl 7, r38-xpose-rtl 3 all PASS, and the three profiles with FMA_IMPL 465 + CLKFIX2 127 all PASS (+0.1..0.8 % cycles on the directed programs).
- `r1-profile-tests` first run FAILED (CFG-01/03/06): the gates had been built under `BUILD=sim/build_jr_*`, so `sim/build/` did not hold the binaries the profile check reads ("not built"), not a design fault; after building `tb_core_r42/r42fp32/r42img` (sim/build), `build_fwd`, `build_clk2_clk2c`, `build_clk2_clk2` the target exits 0 (23 profiles). Failure kept in the summary.
- Next: the one link of image 1 (`clk_final_Z16_lf.tcl` at 118 MHz) on the x86 host from `~/r42clk/stage/src_final_ed1ee01b`; no card load without the author's explicit approval.

**2026-11-29 16:36 UTC (x86 clock 00:36 CST Nov 30). Link 1 of 3 of Stage 2 (image 1) started: `clk_final_Z16_lf.tcl` at TNCA_KERNEL_MHZ=118, x86 host `~/r42clk/link1b_118` (source `~/r42clk/stage/src_final_ed1ee01b`, R42 `ed1ee01b`; domain: routed link in progress, nothing board).**
- Image: CLKFIX 268435455 + CLKFIX2 16327, SHRINK 42, FMA_IMPL 465, TENSOR_LINE_HALF 1, MAC_F32 1, VRF_FWD off; `--kernel_frequency 0:118` (8.475 ns); `LINK_EXTRA` = the same `PLACE_DESIGN ... SSI_SpreadSLLs` as run-2/run-3 (no extra directives). Block-level synthesis running (141 jobs, 2 at a time), x86 memory 12.5 GB used of 31.8 GB.
- First launch `~/r42clk/link1_118` failed within a minute, before any synthesis: `v++ 84-18 Application not found: 'vitis_hls'` (PATH lacked `$XILINX_HLS/bin` and the `~/r41-codex-t9d-bin` unzip shim that `tools/r41/x86_link_dryrun/run_tiny.sh` adds; the staging text said "PATH as in that README" without the lines). The failed root is kept; relaunched as `link1b_118` with `PATH=$XILINX_HLS/bin:$HOME/r41-codex-t9d-bin:$PATH`. That was an environment failure, not a timing result, and costs none of the three links. `evidence/r42/clk/staging*.txt` should carry the PATH line.
- A timing failure at 118 does not stop v++ when it can rescue the clock: link.sh reports `LINK_FAILED freq-moved` (exit 3) and leaves the xclbin and the routed checkpoint; the closed frequency is then read from the xclbin. About 3 h 40 min expected (x86 free of other jobs, watched). Board load of any result: only on the author's explicit approval.

**2026-11-30 09:30 UTC. Link 1 (`link1b_118`) failed in the placement pre-hook; cause, fix and the author's new direction (3.5x target; image 1 not worth a card load).**
- Result: `LINK_FAILED rc=1` at 01:49 CST after 73 min (141 block-level syntheses done, opt_design done): `ERROR [VPL 101-2] R40 placement: expected one u_system/u_mesh/g_y\[0\].g_x\[0\].u_r, found 0` in `_full_place_pre.tcl`. No placement, no routing, no timing. Cause: R42-clk2 bit 11 had put the router instance in `if (ROUTER_FAST != 0) begin : g_rf ... else begin : g_rb` blocks, so the cell is `g_x[0].g_rf.u_r` (this image) or `g_x[0].g_rb.u_r` (every default image too). Simulation, cycles and OOC tile screens cannot see it; the placement hook names are an RTL interface.
- Fix (`rtl/noc/tnca_mesh.v`): `tnca_router_sel` (module around `tnca_router` / `tnca_router_fast`, generate inside) instantiated as `u_r`; names `g_y[0].g_x[k].u_r` and the mesh link queues are back (elaboration on x86, ROUTER_FAST 0 and 1). The hook with the router name tolerated passes on the synthesized kernel netlist of the failed run (80 R40_PLACEMENT lines, HOOK_OK): nothing else in it was renamed. Gates (thor): `tb_mesh` 3/3 PASS at ROUTER_FAST 0 and 1; 2x2 top programs `t10_mesh` 18,591 / `t24_amo_mesh` 1,488 at CLKFIX 0 for CLKFIX2 0, 2048, 15360, and 18,591 / 1,489 at CLKFIX 268435455 (unchanged). `evidence/r42/joint_m/router_sel_gates.txt`. Counting: the run died before placement, so I count it as not a full P&R run (3 of 5 left for Stage 2 as before); an environment failure at the first launch (`vitis_hls` not on PATH) also cost nothing.
- Author (chat, 2026-11-30): "按照3.5倍的目标继续推进，这版都多余上板". Decision: no card load and no approval request for image 1 (model 2.3-2.5x, [net of price]); target is 3.5x on the 145-point board geometric mean, i.e. +72 % over the measured 2.032x. What the model needs for that (evidence/r42/dse/REPORT.md, derived): clock about 150 MHz (x1.41) with LF (x1.065), `sets128` (+1.8 % measured), `VRF_FWD` (+2 %), `te16`/`hl` (+1-2 %), then 2-wide issue (x1.06) and NUCA 4x (x1.05) to reach about 3.5; at 125 MHz the same bundle is about 2.9-3.1. The open physical question is the image-vs-OOC derate (1.4-1.5 measured on earlier tiles; the port-delay screens reach about 6.0 ns): it decides whether 150 MHz is reachable at all, and only an image census answers it.
- Use of link 1: relink the same image only as a timing census (no card load); the census says which paths limit the image (tile, SLR crossing, shell, NI) and so which of the next levers can move the clock. Requested clock 125 MHz (8.0 ns) so the failing-path report is taken near the needed range and v++ frequency scaling still rescues the clock; `link1c_125`.

**2026-11-30 10:10 UTC. Link 1c (census, `link1c_125`) started; budget table for the 3.5x target (derived from recorded numbers; model domain, nothing board).**
- Started on x86 `~/r42clk/link1c_125` from `~/r42clk/stage/src_final_af72ca31` (R42 `af72ca31` = the staged image 1 plus the `tnca_router_sel` fix; `final_af72ca31.tar.gz` sha256 `36b9a70c5e2745ce9c11160d4deb6aee6a19a0059a1f0cc526e823b638f07656`), `clk_final_Z16_lf.tcl`, `TNCA_KERNEL_MHZ=125`, same `LINK_EXTRA` (SSI_SpreadSLLs). No other Vivado job on the host while it runs (free memory was 23 GB; a foreign xelab of 15 GB had just ended). Purpose: image timing census, no card load. Link count: this is the first full P&R of the three left (2 would remain).
- Needed hardware factor: 3.5 / 2.032 = 1.72 on the 145-point board geometric mean.
- Levers with real values (RTL or board measured, not the TLM's upper bounds): LF 1.065 (model, one tile screen +0.909 ns), `sets128` 1.018 (rtl-3c; the model said 1.047, +11.5k LUT), `VRF_FWD` 1.02 (rtl-1c), `TNCA_BANK_ALLOC` 1.011 (software knob), `te16`/`hl` about 1.015: product about 1.14. Upper bounds not built: 2-wide issue 1.06 (low confidence, a longer R stage), zero-cost branch 1.03 (overlaps `hl`). Cores: 4 need a tile of 143k LUT, halving the lanes leaves 160k (shrink RESULTS section 5): not reachable.
- Clock needed on top of 1.14: 1.72 / 1.14 = **1.51** net of the cycle price, i.e. about 155 MHz requested / **a 6.5 ns image**; with 2-wide and `hl` (about 1.08 more) about 1.40, 143 MHz, 7.0 ns. Today's evidence: tile with ports 6.0 ns OOC (a 1.1 derate would be needed; 1.4-1.5 measured on earlier tiles gives 8.4-9.0 ns). At 8.5 ns (118 MHz) the same bundle gives 2.032 x 1.12 x 1.14 = 2.6x, at 8.0 ns 2.7x, at 7.0 ns about 3.2x.
- Reading (lead): 3.5x on three cores needs the image at about 6.5-7.0 ns; nothing measured supports it yet and the SLR-crossing / shell share of the derate is exactly what the census measures. Decision rule after link 1c: (a) image closes within 1.2 x the tile screen (about 7.2 ns): the remaining cones (vFPU, transfer engine, LSU/VRF claim) and the area levers are the work; (b) image limited by SLR crossings / shell / NI paths (derate above 1.3): pipeline those (response-link stages, `g_cache_handoff`, outlet and TMU crossings, `place_r40_multicore.tcl` guidance) before any other lever, then screen with image-shaped constraints (tile + SLR-crossing stand-in), since the port-delay tile screen is blind to them. Levers that cannot raise the clock are built only after (a) or (b) says where the clock stands.

### 2026-11-30 11:20 UTC -- link 1c in synthesis; why the full-mask top rows were empty

- Link 1c (`~/r42clk/link1c_125`, 125 MHz request, timing census, no card load) is in block synthesis of `my_rm` (1 h 40 min in, x86 load 17, no other job of mine on x86).
- Cause of the EMPTY rows of `evidence/r42/joint_m/router_sel_gates.txt` (CLKFIX2 = 16327 at the 2x2 top bench): not a design bug. `rtl/core/tnca_vector_fpu.v:307` instantiates `tnca_fmax_fma u_bad (.FCUTS_needs_the_area_fma_stages(1'b1))` on purpose when the FPU cut bits are set but FMA_IMPL has no area back end; `tb_tnca_top` runs at FMA_IMPL = 0, so iverilog stops with `port FCUTS_needs_the_area_fma_stages is not a port of u_bad`. The full mask therefore needs the image's FMA_IMPL 465 (and MAC_DP 1, MAC_F32 1, TENSOR_LINE 1, TENSOR_LINE_HALF 1, SHRINK 42).
- Closing the gap: a copy of the top bench with these parameters passed through (`tb_tnca_top_img.v`, scratch) runs t10_mesh and t24_amo_mesh on thor at (a) image parameters with mask 0, (b) + SHRINK 42, (c) CLKFIX 268435455 + CLKFIX2 16327 with SHRINK 42, (d) the same without SHRINK; results to be appended to this log when they finish.

### 2026-11-30 12:05 UTC -- full-mask top gate at the image parameters: PASS

`evidence/r42/joint_m/top_image_gates.txt` (bench `tools/r42/clk2/tb_tnca_top_img.v`, runner `run_top_img.sh`, thor): at FMA_IMPL 465 / MAC_DP 1 / MAC_F32 1 / TENSOR_LINE 1 / TENSOR_LINE_HALF 1 the 2x2 top bench passes t10_mesh (18591 cycles) and t24_amo_mesh in all four configurations: masks 0 (1488), + SHRINK 42 (1488), CLKFIX 268435455 + CLKFIX2 16327 with SHRINK 42 (1489) and without (1489). The mask costs no cycles on t10 and +1 cycle on t24 (the same +1 as the CLKFIX row of the earlier gates). This closes the "empty 16327 rows" caveat of `router_sel_gates.txt`; the link-1c image is the gated one.

### 2026-11-30 17:30 UTC -- LINK 1c RESULT (timing census, 125 MHz request): the three-core image closes at 8.0 ns

`evidence/r42/clk/link1c/` (routed timing summary, utilization, SLR utilization, link.stdout). Source = R42 `af72ca31` (tnca_router_sel fix), parameters = `clk_final_Z16_lf.tcl` (SHRINK 42, FMA_IMPL 465, TENSOR_LINE_HALF 1, MAC_F32 1, CLKFIX 268435455, CLKFIX2 16327, VRF_FWD off). v++ rc 0, `AUTO-FREQ-SCALING-08` only (the compiler kept 125 MHz; its auto-scaled figure for `clk_kernel_00` is 125.9 MHz), xclbin `tnca_u280.xclbin` sha256 `42675fb2...` in `~/r42clk/link1c_125/xo/` (not loaded, no approval requested).

| quantity | value |
|---|---|
| design WNS / TNS / WHS | +0.016 ns / 0 / +0.004 ns, 0 failing endpoints of 1,472,703 setup and 1,470,852 hold |
| `clk_kernel_00` (125 MHz, 8.000 ns) | WNS +0.060 ns, 1,023,138 endpoints, 0 failing |
| CLB LUT / reg / BRAM / URAM / DSP (whole device, shell included) | 916,582 (70.3 %) / 462,104 (17.7 %) / 417 (20.7 %) / 72 (7.5 %) / 818 (9.1 %) |
| SLR crossings | SLR1<->SLR2 9,831 of 23,040 (42.7 %), SLR0<->SLR1 15,798 of 23,040 (68.6 %) |
| wall time | 8.0 h, 2026-11-30 09:24 UTC to 17:24 UTC (the earlier links took about 3 h 40 min; synthesis 2 h 07 min, implementation 5 h 49 min; the longer implementation is not analyzed) |

Reading. (1) The clk / clk2 fixes work at the image level: run-3 closed at 100 MHz, this image closes at 125 MHz with the tool stopping at zero slack (`Skipping all physical synthesis optimizations` at WNS >= 0), so the true floor is below 8.0 ns and is unknown from this run. The tile OOC screen (about 6.0 ns) times a derate of 1.375-1.5 gave 8.4-9.0 ns; the image beat that prediction. (2) On the TLM (S145 2.448 at 125 MHz for the shipped RTL, memory time fixed in ns) this image's own model value is about 2.6x over R41 once LF (1.065) is counted. Board data is the only basis; this is a model number. (3) 3.5x still needs about 150-155 MHz plus the area bundle: this run does not say whether the tool could close 150 MHz; the per-endpoint census below does.

Next: census of the near-critical endpoints (per-endpoint worst setup path with slack < 2.5 ns on the routed checkpoint, grouped by hierarchy) running on x86 (`~/r42clk/census_link1c.tcl`, output `~/r42clk/link1c_125/census/`).

### 2026-11-30 19:00 UTC -- link 1c census read; two clock workers launched (3.5x direction)

Census of the routed link-1c checkpoint (`evidence/r42/clk/link1c/CENSUS.md`, `census_summary1..4`, scripts, `census.tcl`; raw paths.csv 89 MB on x86):
- near-critical kernel endpoints (slack < 2.5 ns, 72,967): 48,880 inside a tile, 17,519 shell/NI/system, 5,611 mesh, only 33 across tiles -- SLR crossings are not the limiter. Endpoints that would fail at period 8.0 - d (current placement, relaxed because Vivado stops at slack >= 0): 1,252 at 7.5 ns, 5,735 at 7.25, 15,319 at 7.0 (143 MHz), 29,859 at 6.75, 52,256 at 6.5 (154 MHz). Of the 15,319: 3,888 reset-rooted, 11,367 with >= 3 logic levels.
- placement-independent floor (cell delay + (levels + 1) x 0.12 / 0.20 ns net): the largest cell delay on any near-critical path is 3.82 ns; at 0.12 ns per net nothing exceeds 6.5 ns, at 0.20 ns per net 803 endpoints exceed 7.0 ns and 3,505 exceed 6.5 ns. They sit in two cones: the vector FPU multiplier stage (`x_vb_f_reg -> g_fma[*].u_fma_x/g_c1.q_reg`, 2,877 endpoints, floor <= 7.11 ns) plus the XLS float converter stage (`u_cvt/p0_* -> dly_v_reg`, ~110, floor <= 7.33), and the transfer engine (`t_mp_reg -> mul_q` DSP at 3.82 ns cell delay, `dl_word -> dl_boxel / box_mul_return2`, `x_q -> vw_lane_en`, ~520, floor <= 7.56). Outside the tile: the HBM outlet adapter enable decode (`q_addr_reg -> bus_address_reg CE`, 3,438 endpoints below 1.5 ns, net-dominated) and the root reset fan-out (`reset_sync_reg`, 5,367 endpoints below 1.5 ns, 7.4 ns of net at zero levels).
- This is the instrument I wanted before spending link 2: the same list as the clk2 worker's section 8 ("not done": FPU multiplier, transfer cones), now with image-level counts, plus two shell-side families the tile screens cannot see.

Decision: two workers on branches off R42 `955e0666`, sparse worktrees `/home/ubuntu/r42-wt/clk3v` (R42-clk3v: vFPU multiplier-stage zero-cycle cut, XLS converter re-stage; CLKFIX2 bits 16-23) and `/home/ubuntu/r42-wt/clk3t` (R42-clk3t: transfer-engine cones, HBM outlet enables, second-tier reset tree; CLKFIX2 bits 24-30), gated, default off bit- and cycle-identical, tile port-delay screens at 5.2 ns on x86 (one Vivado job each; the lead stays off x86). Brief: scratchpad `R42_CLK3_COMMON.md`. Cycle price and the image period they buy are the open questions; the model says 143 MHz is worth about 2.75x for the clock alone (125 MHz about 2.45x, 150 MHz 2.86x) before the area and IPC levers.
- Honest ceiling for three cores: even with every cone removed and a 150 MHz image, 3.5x also needs all of LF 1.065, sets128 1.018, VRF_FWD 1.02, BANK_ALLOC 1.011, te16/hl 1.015, and the two unbuilt levers (2-wide issue <= 1.06, zero-cost branch 1.03). With 143 MHz and only the built levers the model gives about 3.0x. Board numbers only count; nothing here is loaded.
- Link budget: link 1c was the first complete P&R of the five Stage-2 runs (1 and 1b died before placement and are not counted as complete); 2 full links remain by the author's count of 3 remaining less link 1c. Link 2 is not started; it waits for the two workers and for the lever bundle.

## 2026-12-01 01:35 UTC -- clk3t delivered, clk3v at its last gates, both merged into R42, joint tile screen launched
- **clk3t** (R42-clk3t `b7ccdff9`, CLKFIX2 bits 24-30, all default-off): transfer-engine address multiplier (24, 27), box element count (25), transposed write (26), HBM outlet adapter (28), second reset tier (29), link-queue / NI payload registers without reset enable (30). Tile screen, OOC routed, 5.2 ns, 2.5 ns port delays: address multiplier 99 failing (worst -0.189 ns) -> 0 (+0.53 ns); box element count 63 (-0.791 ns) -> 0 (+0.87 ns); transposed lane enables: the multiplier path is gone, the load-window enable stays (13 failing, -0.222 ns, net-dominated). **The tile as a whole did not move**: WNS -0.798 ns against -0.805 ns, 11,370 against 11,394 failing endpoints, because net-dominated walk control and the VRF write-port ready (about 1,000 + 600-900 endpoints) are the next families. Outlet unit screen: slot-array enables +0.642 -> +1.43 ns (9 -> 2 levels), unit WNS +0.642 -> +0.307 ns (new worst: `rsp_valid` -> link `rd_reg` enable, 522 loads over the SLR crossing). Reset root loads (synthesized netlists, before placement): tile `rst_n` 528 -> 1, mesh root 86 -> 6. Cycle price zero for every bit (identity: core-run2 88/88, core-r42 136/136; the 2x2 top bench passes; bit 29 removes one clock of margin for a launch in the first clock after reset release, which the board's first launch (AXI-lite doorbell behind SETTLE 2 and two dispatch stages) cannot be). 13/13 lockstep mutants killed; box-extent product exhaustive over 270 M operand pairs, 0 differences. Area: -4 DSP, about -470 LUT in synthesis.
- **clk3v** (R42-clk3v `9d43bacb`, bits 16-23): X1R (private operand copies, registered decode, parallel exponent chain, clamp behind the shifter), CVTL (private converter operand / mode registers, converter output register), re-staged converter `tnca_cvt2b_xls` (bit 21), shift-amount copies and per-lane `ftz` (iteration 3). Tile screen vC (bits 16, 17, 20, 21 + iteration-3 copies; same screen): WNS -0.689 ns, 8,644 failing endpoints against -0.805 / 11,394; converter cones 0 failing; first FMA stage 675 failing but only reduction paths (`acc_reg` / `red_mod_reg` -> `g_c1.q`, worst -0.49 ns); lane paths clean. Area: -2,841 LUT (-1.2 %), +4,413 FF. Left: reduction flag decode (zero-cycle options exhausted; +4 cycles per FP reduction would remove it), R stage BRAM -> hidden-bit decode -> DSP A register (24 endpoints, -0.37 ns), `red_mod[8]` per-lane copy. Bits 18, 19 (vD, screen `tscr_vD_p52` running on x86) are optional on top. Its frozen-RTL gates (thor lanes `final_gates_G.sh`) are still running; core-run2 at the defaults, the image mask and bits 3358663 passed 90/90, core-r42 at the defaults 139 EXIT 0.
- **Merge:** both branches merged into R42 without conflicts (`8ad51927` clk3t, `1c1b6df9` clk3v). Joint masks: J1 = 16327 + bits 16, 17, 20, 21 + 24..30 = CLKFIX2 **2134065095** (CLKFIX 268435455); J2 = J1 + bits 18, 19 = 2134851527. Joint gates (thor, after clk3v's lanes: default-off identity against 955e0666, J1 / J2 identity against the image-mask base, 2x2 top bench at the image parameters with banked VRF) and the joint tile screen (x86, `j1_syn` then `tscr_j1_p52`, 5.2 ns with 2.5 ns port delays, same script and generics as the workers' references) are launched from `tools/r42/joint2/` (R42 `deb1b910`).
- **Reading, labelled:** both workers removed the cones the census named, with zero cycle cost, and each cone family now passes its screen. The tile-level screen at 5.2 ns still fails (WNS -0.69 to -0.80 ns, plateau about 5.9 ns), i.e. the next families (VRF write-port ready / walk control, the vFPU reductions, the R stage) set the period; the OOC-screen-to-image derate (link 1c: screen plateau 6.0 ns, image closed at 8.0 ns, floor unknown) is unchanged by this evidence. No board number, no link, no card load. Link 2 waits for the joint screen and the lever bundle; 2 complete links remain.

## 2026-12-01 05:35 UTC -- lever screens on the image tile, what the joint plateau predicts for the image, link-2 plan (screens: OOC routed tile, 5.2 ns, 2.5 ns port delays; nothing board)
- **clk3v final (R42-clk3v `38bd2ef1`, merged)**: RTL unchanged since `9d43bacb`; its frozen-RTL gates pass (core-run2 88/88, core-r42 136/136 cycle-identical at defaults, 16327, 3358663, 3620807; top bench; miters). Bits 18+19 (vD) are worse than vC (first FMA stage 922 failing, R stage -0.527 ns against -0.371), so the candidate stays bits 16, 17, 20, 21.
- **Lever screens on the image tile** (`evidence/r42/joint2/README.md`): jI = J1 + TENSOR_LINE_HALF 1 + MAC_F32 1: WNS -0.692, 8,954 failing, longest reg->reg path 5.86 ns (the J1 tile without LF / MAC_F32: 5.79). jIf = jI + VRF_FWD: -0.687, 9,674 failing, 5.82 ns, +650 LUT: neutral. jIs = jI + sets128: -0.855, 11,631 failing, 6.02 ns, +14.5k LUT. With the measured cycle values (VRF_FWD +2 %, sets128 +1.8 %) and 0.16 ns being 2.7 % of the plateau, sets128 is out and VRF_FWD is in. Link-2 candidate image: `evidence/r42/clk/images/clk_joint_J1_lf_fwd.tcl` (differs from the link-1c image only in CLKFIX2 2134065095 and VRF_FWD 1); `TNCA_BANK_ALLOC` stays a software knob.
- **What the plateau predicts (estimate, one data point):** link 1c closed at 8.0 ns with a tile screen plateau of 6.0 ns (ratio 1.33), but v++ stops at slack >= 0, so the ratio is an upper bound of the floor ratio. The joint tile's plateau of 5.86 ns therefore predicts an image at about 7.8 ns (about 128 MHz) or better, not 7.0 ns (143 MHz): twelve cone removals in two worker rounds moved the register-to-register plateau from 6.00 to 5.86 ns, and what is left is not cones but a broad band (about 9,000 endpoints between 5.2 and 5.9 ns spread over home pipe, core, matrix, LSU, VRF, ALU, transfer engine; `wall_lever.md`). Model for about 128 MHz is 2.45-2.5x (TLM S145 2.448 at 125 MHz, 2.863 at 150 MHz) times the measured lever products (VRF_FWD 1.02, BANK_ALLOC 1.011): **about 2.5-2.6x**. 3.5x needs the plateau near 5.2 ns plus the unbuilt levers; no evidence in hand reaches it, and I say so here instead of at the end.
- **Running (labelled):** thor joint identity gates of the merged tree (defaults / J1 / J2 against the base logs, then the 2x2 top bench at the image parameters); x86 `chain3` (kernel-level synthesis of the link-2 candidate at the image parameters, then `hook_dryrun.tcl`: the placement hook's name lookups on that netlist, because link 1b died there); x86 `chain4` (same jI synthesis, screen with phys_opt / route / post-route phys_opt `AggressiveExplore`: does a stronger directive set move the plateau, which would be a free lever for the link).
- **Link 2 plan, not started:** after the gates and the hook dry run pass; request 133 MHz (7.5 ns) so that v++ either closes it or rescues a small miss by lowering the kernel clock (the xclbin then exists at the scaled clock; `link.sh` flags it as failed because the clock moved, the xclbin is read back with xclbinutil); directives chosen after chain4. One of the two remaining complete links. A card load needs the author's explicit approval and is not requested here.
- **2026-12-01 05:25 UTC, joint gates of the merged tree (R42 `1c1b6df9` RTL, thor, simulation domain) all pass** (`evidence/r42/joint2/gates/`): `core-run2` 88/88 and `core-r42` 136/136 PASS and cycle-identical (0 differing programs) at the defaults against the base `955e0666`, and at the image mask FMA_IMPL 465 / CLKFIX 268435455 for CLKFIX2 J1 = 2134065095 and J2 = 2134851527 against the image-mask base. 2x2 top bench at the image parameters with banked VRF: t10_mesh 17,944 cycles PASS and t24_amo_mesh 1,467 cycles PASS identical for masks 16327, J1, J2 (the reference mask 0 gives 1,466 on t24, the known one-cycle step of the clk2 image mask, not of the new bits).

## 2026-12-01 07:20 UTC -- hook dry run caught a rename (fixed), pre-link gates of the link-2 candidate pass, implementation directives move the tile plateau more than the last cone round (screens: OOC routed tile, 5.2 ns, 2.5 ns port delays; nothing board)
- **Hook dry run** (`tools/r42/joint2/hook_dryrun.tcl`, new): kernel-level synthesis of the link-2 candidate (`clk_joint_J1_lf_fwd.tcl`: R42 clk3v + clk3t bits, VRF_FWD 1) with `tools/r42/area/synth_kernel.tcl` (0 errors, 0 critical warnings, 783,793 LUT, 307,447 FF, 802 DSP, 14 min), then the hook `flow/fpga/place_r40_multicore.tcl` run on that netlist with a `dut/` prefix on its name lists. First run FAILED: `missing response pipeline u_system/g_home_link[0].g_pipeline.link/g_stage[0]`. Cause: clk3t bit 30 (RSTD) had put the reply registers `rd` / `rv` of `tnca_line_link` into a generate block `g_rstd`, renaming `g_stage[n].rd_reg` to `g_stage[n].g_rstd.rd_reg`; the hook finds them by the old name. Same class of error as link 1b (`u_r` renamed by a generate block). The simulation gates cannot see it. Fix (R42 `a0f3dd9e`): RSTD is a constant condition inside one `always` block, names unchanged; RSTD 0 is the original logic. Second run: **OK**, 80 `R40_PLACEMENT` lines, response-link guidance pairs 518 (home links) and 520 (outlets), none skipped. `evidence/r42/joint2/hook/HOOK_DRYRUN.txt`.
- **Gates after the fix** (thor, simulation; `evidence/r42/joint2/linkfix/`, `geom/`): `tb_rstd_lock` PASS at 1, 2, 3 stages (200,000 cycles, 204 random reset pulses each); outlet adapter matrix PASS for all eight REQ_REG x LINE_LUTRAM x FREE_WR combinations; 2x2 top bench at the image parameters with banked VRF PASS, 17,944 / 1,466 (mask 0), 1,467 (16327, J1, J2); `image_geometry_tests.py` at the candidate image parameters (board-top RTL, MMIO v2: code upload / readback, two 455-program grids, memory controls, ownership handoff) **PASS** (31 min). Joint identity gates (88/88, 136/136) passed before the fix; the fix changes no logic at RSTD 0 and RSTD 1 is covered by the lockstep above.
- **Implementation directives (new lever, found by running the same screen with a stronger flow):** same synthesis (`jI_syn`: J1 + LF + MAC_F32), screen with `phys_opt_design`, `route_design` and the post-route `phys_opt_design` all at `-directive AggressiveExplore`: WNS -0.692 -> -0.518 ns, failing endpoints 8,954 -> 4,187, TNS -1,964 -> -705, longest register-to-register path 5.86 -> 5.63 ns (-0.23 ns), same area (+360 LUT, +360 FF); wall time 93 min against about 50. That is a bigger plateau move (-4 %) than both worker rounds together (-2.3 %). The link's flow differs (full chip, `SSI_SpreadSLLs`, v++ run properties `run.impl_1.STEPS.<STEP>.ARGS.DIRECTIVE`), so the screen says only that the tool, not the RTL, still has room; the link is the test. Link script: `R42_LINK_EXTRA` now overrides `LINK_EXTRA` (unset: the old line exactly). Two more screens running in parallel (retiming-capable `AlternateFlowWithRetiming` as the post-place phys_opt; `AggressiveFanoutOpt` + opt `Explore`).
- **Estimate:** tile plateau 5.63 ns x the link-1c ratio 1.33 = about 7.5 ns (133 MHz), an upper-bound-style estimate (v++ stopped at slack >= 0 in link 1c). Model at 133 MHz about 2.55-2.6x before the VRF_FWD / BANK_ALLOC products (about 1.03): about 2.6-2.7x. Still not 3.5x.
- **Staged source for link 2:** `~/scratchpad/final_cca41cc0.tar.gz` (R42 `cca41cc0`, RTL = `a0f3dd9e`), sha256 `0236f1092122a70df6d0f3fe5b91854501e39075d97a69e988ffe3fac22847d6`. Link 2 not started; waits for the two screens (directive choice), then request about 133-140 MHz; one of the two remaining complete links; no card load, no approval requested.

## 2026-12-01 09:10 UTC -- directive screens finished; LINK 2 started (R42 `174b18c1` staged, 135 MHz request, AggressiveExplore directives; x86 only per the author's instruction of 12-01 not to use thor / GB10 for two days)
- Directive screens (OOC routed tile, jI synthesis, 5.2 ns, 2.5 ns port delays; `evidence/r42/joint2/compare_dirs.md`): default flow WNS -0.692 / 8,954 failing / reg->reg 5.86 ns; phys_opt + route + post-route phys_opt `AggressiveExplore`: -0.518 / 4,187 / **5.63 ns**; `AlternateFlowWithRetiming` as the post-place phys_opt (rest aggressive): -0.567 / 6,287 / 5.67 ns; opt `Explore` + `AggressiveFanoutOpt` (rest aggressive): -0.665 / 4,272 / 5.73 ns. Plain `AggressiveExplore` is the best set; retiming and fanout optimisation add nothing in the tile (single-run noise of the router is about 0.05 ns).
- **Link 2** (not link 1c's census image: the joint image): source `~/r42link2/stage/src_final_174b18c1` (tarball sha256 `5720360423884ba124d0470aded28de80042fadf979c1a3e797048055de3692c`; R42 `174b18c1`, RTL `a0f3dd9e`, all gates and the hook dry run passed on that RTL), image `clk_joint_J1_lf_fwd.tcl` (SHRINK 42, FMA_IMPL 465, TENSOR_LINE_HALF 1, MAC_F32 1, CLKFIX 268435455, CLKFIX2 2134065095, VRF_FWD 1), `TNCA_KERNEL_MHZ=135` (7.41 ns), `R42_LINK_EXTRA` = `SSI_SpreadSLLs` + phys_opt / route / post-route phys_opt `AggressiveExplore` (`tools/r42/joint2/launch_link2.sh`), build root `~/r42link2/link2_135_aggr`, started 09:07 UTC, XO packaged (sha256 `026b0be4...`). The 135 MHz request is deliberately above the estimate (about 7.5 ns): if v++ cannot close it, it lowers the kernel clock by its auto-scaling and still writes the xclbin (`link.sh` flags that as a moved clock; the figure is read back with xclbinutil). One of the two remaining complete links; the second is kept. No other Vivado job on x86 while it runs. No card load and no approval requested.

## 2026-12-02 03:15 CST / 2026-12-01 19:15 UTC -- LINK 2 RESULT: the joint image closes timing at 135 MHz (routed; not loaded; x86 only)
`evidence/r42/joint2/link2/` (routed timing summary gz, utilization, SLR utilization, link.stdout). Source R42 `174b18c1` (RTL `a0f3dd9e`), image `clk_joint_J1_lf_fwd.tcl`, `TNCA_KERNEL_MHZ=135`, `R42_LINK_EXTRA` = SSI_SpreadSLLs + phys_opt / route / post-route phys_opt `AggressiveExplore` (the properties are in the generated `_vivado_impl_props.tcl`).
- **v++ rc 0, `AUTO-FREQ-SCALING-08` only: timing closed at the requested clock** (the compiler's auto-scaled figure for `clk_kernel_00` is 135.9 MHz, for `hbm_aclk` 454.7 MHz; it kept 135.0 and 450.0). `link.sh: OK`, kernel clock 135 MHz, the three-core device on it undivided. xclbin `~/r42link2/link2_135_aggr/xo/tnca_u280.xclbin` sha256 `7c148168...fbff0` (79.9 MB), not loaded, no approval requested.
- Routed timing (domain: routed Vivado, real image, not board): overall WNS **+0.016 ns**, TNS 0, WHS +0.001 ns, 1,478,945 setup endpoints (same +0.016 as link 1c, v++ stops at slack >= 0); kernel clock intra-clock WNS +0.053 ns (1,029,384 endpoints), the HBM clock +0.025 ns.
- Resources: 906,645 CLB LUT (69.55 %), 474,736 CLB registers (18.21 %), 417 BRAM tiles, 72 URAM; SLR crossings 15,751 of 23,040 (68 %) between SLR1 and SLR0, 9,831 (43 %) between SLR2 and SLR1.
- Implementation time: opt 5 min, place 1 h 54 min, phys_opt 11 min, route 5 h 46 min (peak 28.4 GB of the host's 31.8 GB), post-route phys_opt 2.6 min; whole link 10.1 h (09:07 to 19:11 UTC), 2 h longer than link 1c. The host must be otherwise empty during a link.
- **Effect of the two levers, measured on the image:** 125 MHz (link 1c, default directives) -> 135 MHz (link 2): +8 % clock. The tile screen predicted 5.63 ns x 1.33 = 7.5 ns (133 MHz); the image closed at 7.41 ns, i.e. the screen-to-image ratio is 1.316 or lower. v++ stops at slack >= 0, so 7.41 ns is again a ceiling of the floor, not the floor.
- **Model (derived; the TLM was not rerun, thor / GB10 are off limits to me until about 12-03):** clock factor of the TLM S145 curve at 135 MHz = 2.614 / 2.032 = 1.286; the measured / modelled levers present in this image: LF 1.065 (model), VRF_FWD 1.02 (rtl-1c); `TNCA_BANK_ALLOC` stays a software knob (default off, +1.1 % if switched on after `default_change_audit.py`). So 2.032 x 1.286 x 1.065 x 1.02 = **about 2.84x** if the TLM clock curve does not already contain LF, **about 2.67x** if it does (2.032 x 1.286 x 1.02); I do not know which, and say the range: **2.7-2.85x, derived, not a board number**. This corrects my 12-01 07:20 entry (2.5-2.7x), which dropped LF. Against the 3.5x target the image is 19-30 % short.
- Census of the routed checkpoint running on x86 (`~/r42link2/census_link2.tcl`, output `~/r42link2/link2_135_aggr/census/`).
- **Decision needed from the author, not taken by me:** loading this image on the shared card (board A/B of the 145 points against the stored R41 baseline) is the only way to turn the estimate into a board number. One of the three complete links is left unused (link 3).

### 2026-12-01 20:30 UTC -- census of the link-2 checkpoint (routed, x86; `evidence/r42/joint2/link2/census/`; not board data)
Same method and reading rules as link 1c (`evidence/r42/clk/link1c/CENSUS.md`; period constant in the scripts changed to 7.4074 ns): per-endpoint worst setup path with slack < 2.5 ns, 250,000 paths, 79,010 kernel to kernel.
- Kernel-domain endpoints that would fail at a shorter period (slack < d): **290 at 7.16 ns (140 MHz), 3,705 at 6.91 ns (145 MHz), 8,465 at 6.66 ns (150 MHz), 18,186 at 6.41 ns (156 MHz)**; link 1c at 8.0 ns had 15,319 at 7.0 ns and 52,256 at 6.5 ns. The aggressive flow plus the cone removals cut the near-critical population at 7.0 ns by about 8-10x. The scaling is crude (v++ again stopped at slack >= 0; delays do not scale with the period).
- Placement-independent floor (cell delay + (levels + 1) x net): at 0.12 ns per net nothing exceeds 6.0 ns; at 0.20 ns per net **24 endpoints exceed 7.0 ns (143 MHz; link 1c: 803), 528 exceed 6.5 ns (154 MHz; 3,505), 1,999 exceed 6.0 ns**. The vector FPU and converter cones of link 1c are gone from the list (`u_vfpu` empty); what is left above 6.5 ns is control: `u_core/sb_s_reg`, `sb_v_reg`, `sb_p_reg` (scoreboard, 22-23 levels), `u_core/pc_reg` (22 levels) and `u_core/u_txf` ... `xt_keep` RAM (24 levels, floor <= 6.88 ns).
- Logic-limited endpoints (>= 3 levels, slack < 1.5 ns) are spread over the whole tile: transfer engine 7,921, VRF 4,232, vFPU 4,020, matrix 2,678, LSU 2,618, VALU 2,110, writeback 1,494, home pipe (`s3_amo_q` 933, `ms_state` 716 ...); shell side: outlet adapter `q_wdata` 926 and `bus_address` 875, outlet link request 1 level with a 6.56 ns net (SLR crossing), local TMU 503. No single cone is left to remove; a request of about 140 MHz is within reach of the same RTL and flow, 145 MHz and above needs a broad round (scoreboard / PC cones plus transfer-engine walk control plus the outlet side).
- **Decision (lead, stated with its reason): link 3 is held.** It is the last of the three complete links. Two items of the image have never run on hardware: the second reset tier (CLKFIX2 bit 29, one clock less margin for a launch in the first clock after reset release, argued unreachable on the board's launch sequence but not tested there) and the unreset payload registers (bit 30). If the board shows a functional problem, link 3 is the only way to fix and relink; a +5 % clock request (143 MHz, same RTL) is not worth that risk. Next step is the author's decision on loading the link-2 image for the 145-point board round, and, because the card is reached through the GB10 jump host, on the two-day GB10 restriction.
- Image identity for a possible board round (`evidence/r42/joint2/link2/xclbin_info.txt`, `xclbinutil --info`): xclbin UUID `a87b5665-18d9-44ba-a18f-ffe04363ff7a`, sha256 `7c1481687d2a82c0d4da41619270e62539e980369a0a98c5ce33220f8d0fbff0`, kernel `tnca_u50`, DATA_CLK 135 MHz, KERNEL_CLK 500 MHz, hbm_aclk 450 MHz, platform xilinx_u280_gen3x16_xdma_1_202211_1. `tools/r42/board_ab.py` is hard-wired to the run-3 image (sha, uuid, 100 MHz check, run-3 HBM map and approval record); it is not changed until the author approves the load, because its image gate is the safety check of the card rule.

## 2026-12-02 -- the author approves the card load of the link-2 image and the use of GB10 for it (board round 4 starts; registration before any measured run)
- **Author decision (answer to a question dialog in the session, 2026-12-02; the question: load the link-2 image on the shared U280 for the 145-point board round, given that the card host is reached through GB10 and the author had asked on 12-01 to avoid GB10 and thor for two days), the selected option verbatim: "批准装载，且允许为此用 GB10（推荐）"** = approval to load image `7c1481687d2a82c0d4da41619270e62539e980369a0a98c5ce33220f8d0fbff0` (UUID `a87b5665-18d9-44ba-a18f-ffe04363ff7a`, 135 MHz) on the shared card, and permission to use GB10 for that purpose. Scope kept narrow: thor stays unused; GB10 only as the jump host of the board work; no other image; the shared-card rules of `evidence/r41/SERVERS.md` (15 idle minutes, lease, no retry, no reset) apply unchanged.
- State of the card host at the time (read-only, through the lead's helper): acf3019 reachable, idle, 62 GB RAM, `/home` 2.0 TB free; the card holds another user's image (UUID `88D059F8-3578-4CBA-AC44-CB07428FA68B`), no process of ours; `~/r42/src_int3` (the round-3 tree) is staged.
- **Round 4 design:** candidate software = the round-3 tree `44070eb0` (`~/r42/src_int3`), default knobs, profile `core-vrf-sync-v5-x8-g2c4-dp` unchanged, so the compiled code equals round 3's and the result isolates the hardware (link-2 image: clock 135 MHz, LF, VRF_FWD, clk3v / clk3t cone options); baselines unchanged (`b41-run3-base`, `xl-base`, R41 software on the run-3 image at 100 MHz). The comparison is in device time (cycles / clock_hz); the existing compare tools refuse runs with different clocks and get an explicit, documented two-image mode with a regression test that reproduces round 3's 2.032x. Registered names `ab-int4` (113 points) and `xl-cand4` (32 xl points), committed and pushed before `launch`.
- **What has to change in the harness (hard-wired to the run-3 image, `evidence/r42/board/RECIPE.md` section 3):** a clock qualification for the new image from raw post-route reports (`operating_clock.QUALIFICATIONS`, the candidate clock review, CDC review against the reviewed run-3 platform findings, placement audit; new findings go to the author, no waiver is written by an agent), the per-image constants (sha, UUID, 100 MHz checks) of `board_ab.py`, `auto.py` and the approved list of `acceptance_queue.py` (a new guard tree, nothing removed from a check), the HBM map of the new xclbin, and the compare tools. Worker `R42-board4` (branch and worktree `r42-wt/board4`) does this locally and on x86 without touching GB10, thor, the card host or the card; the lead stages and launches.

### 2026-12-02 07:52 UTC -- round 4 started: the link-2 image is on the card, the board counter reads 135 MHz, the clock evidence is qualified (board; first events of `ab-int4`)
`board_ab.sh launch ab-int4` (runner pid 1188965 on acf3019, guard tree `~/r42/src_guard4` = R42-board4 `01a2b256`, measured tree `~/r42/src_int4` = C4 `d91b692f` = `44070eb0` + `python/tnca/operating_clock.py`): registration verified, `acceptance_queue.py --check-only` prepared-only, static clock review of the staged raw reports passed (clock review equals a fresh review, 56 critical CDC findings covered, three cores in SLR0/1/2, HBM map equals the xclbin's). Idle probe 15 min (07:37 to 07:52, no context, no exec, uuid `88d059f8...` of another user, unchanged), then `program.sh --go` at 07:52:21 (previous image `88d059f8...`), **loaded uuid `a87b5665-18d9-44ba-a18f-ffe04363ff7a`, clock 135 MHz** (the sysfs counter read exactly 135, three samples), `clock-qualified` (evidence sha256 `9ec909ff...`, capture `91fc6aa9...`), `clock-evidence-read` through the measured tree's `operating_clock` (qualification `r42-link2-135mhz`, 135,000,000 Hz), registration preflight pass, queue started: identity manifest first (three points), then the 113 original points. No retry, no reset, no other image touched.

**2026-12-02 09:50 UTC. Round 4 `ab-int4` stopped by a card change (stop1): 199 board runs recorded OK, 1 refused point, no number reported yet.**
Another user loaded image `42d494d5-7f5f-b902-6c9b-ca3cd8da0f39` on the shared card at about 09:46 UTC (our link-2 image `a87b5665-...` ran 07:52-09:46). The guard refused the next point
(`loaded image 42d494d5... is not the declared image a87b5665...`, point `op.matmul__large__fp16-m2048-k2048-n2048-q`, status runtime-fault, DependencyFailed): that point has no measured record, only the refusal.
The queue ended `stopped`, evidence preserved on the host (`~/r42/q/ab-int4/queue`). Records of this stop: `evidence/r42/board/ab-int4/stop1_{records,logs}.tgz`.
Nothing was reloaded or reset; the card holds the other user's image, idle (0 execs). Next: `board_ab.sh resume ab-int4` (same guarded run on the existing output: fresh 15 idle minutes, guarded
`program --go` of the same approved image, completed runs reused), as in round 3 (`xl-cand3` stop1/stop2). Not a new load decision: the approval of 2026-12-02 covers this image for this round.

**2026-12-02 10:45 UTC. Round 4 `ab-int4` (link-2 image, 135 MHz) measured on the board: 112 of 113 original points; device-time geomean vs R41 run 3 = 2.94x (new/old 0.3404). The 145-point figure is pending (xl-cand4 running, one original point to repeat).**
Chronology: stop1 at 09:46 (another user loaded `42d494d5-...`; our run had 199 OK runs and one refused point); `resume` 09:50; another user's job on the card until about 09:57, idle rule met 10:07:42; guarded `program --go` of `a87b5665-...` 10:07:50, counter read 135 MHz again, clock-evidence-read `r42-link2-135mhz`; identity manifest re-run (3 points); suite step resumed 10:2x and ended 10:42:44 with all 113 configurations processed.
Result (board, device-cycles-serial-grid, device time = cycles / clock_hz of each side, `board_compare.py --cross-image`, `evidence/r42/board/ab-int4/comparison.json`): 112 points compared, **geomean new/old 0.3404 = 2.94x**, median 0.393, min ratio 0.0525 (19.0x), max ratio 0.7488 (1.34x, `op.softmax/tiny/fp32-r3-c37`); by tier hbm 0.264 (3.79x, 12), large 0.328 (3.05x, 23), medium 0.294 (3.40x, 25), small 0.325 (3.07x, 25), tiny 0.469 (2.13x, 27).
Missing: `op.matmul/large/fp16-m2048-k2048-n2048` (its only attempt was refused at 09:46 because the image changed; the resumed batch keeps that failed record, status `failed-preserved`, no retry). A one-point repeat registration for the original suite is being built (the harness only had it for xl); until it ran the comparison is labelled INCOMPLETE (112 points). Round 3 on the same 113 points at 100 MHz was 2.123x.
`xl-cand4` launched 10:44 UTC (runner pid 1197415 on acf3019, fresh idle rules). Evidence: `evidence/r42/board/ab-int4/{records,logs}.tgz`, `stop1_*`, `comparison.json`.

**2026-12-02 11:36 UTC. Round 4 `xl-cand4` stopped by a card change before its first xl point (stop1): no xl run, no failed record.**
`xl-cand4` launched 10:44 UTC on our already-loaded link-2 image; its identity manifest (3 points, 83.8 s) passed. Between the identity step and the suite step another user loaded image
`6eedf48e-7e2f-ce6f-1758-3c66631b54bb` (300 MHz) on the card; at 11:31:12 the guard refused the suite step (`loaded image 6eedf48e... is not the declared image a87b5665...`). Nothing of the 32 xl points ran,
so no measured or failed record exists for them. The card holds the other user's image, idle (0 execs). Records: `evidence/r42/board/xl-cand4/stop1_{records,logs}.tgz`.
Also done: board4 follow-up merged (R42 `b388c410`): `board_ab.py register --suite original --only/--of` and `board_compare.py --new-repeat` (36 tests OK, 7 skipped: they need the local xclbin / a branch);
registration `ab-int4r` (one-point repeat of `op.matmul/large/fp16-m2048-k2048-n2048`, R42 `5cb19773`) passed the card-free host check. The runner file `board_ab.py` changed only in its register path
(sha `ee28c3bb...`; `ab-int4` and the launch of `xl-cand4` used `d0926175...`; the run path is byte-identical in behaviour). Next: `board_ab.sh resume xl-cand4` (fresh 15 idle minutes, guarded reload of the same approved image), then `launch ab-int4r`.

**2026-12-02 13:30 UTC. Round 4 `xl-cand4` measured (32 of 32 xl points, CERTIFIED): device-time geomean vs R41 = 2.27x; combined with the 112 measured original points: 144 points 2.774x (NOT CERTIFIED until the one missing original point is repeated; 145-point figure pending `ab-int4r`).**
Chronology: stop1 11:31 (card taken before the suite step, no xl run); `resume` 11:36; idle rule met 11:51:52 on the other user's image `6eedf48e-...`; guarded `program --go` of `a87b5665-...` 11:52, counter 135 MHz, clock evidence `r42-link2-135mhz` read; identity manifest re-run (3 points);
suite step 12:26-13:25:56 (49 board runs OK, 0 failed, suite `complete`, wall 3,824 s). `ab-int4r` (one-point repeat of `op.matmul/large/fp16-m2048-k2048-n2048`, R42 `5cb19773`) launched 13:26 on the still-loaded image (runner pid 1202932).
Result (board, device-cycles-serial-grid, device time = cycles / clock_hz per side, `board_compare_xl.py --cross-image` against `xl-base`, `evidence/r42/board/xl-cand4/comparison.json`): 32 points, **geomean new/old 0.4405 = 2.27x** (round 3: 1.741x at the same cycles-ratio method), median 0.504, min ratio 0.0524 (`op.embedding/xl`, 19.1x), max ratio 0.7415 (`op.fp8_act_quant/xl`, 1.35x = the clock gain only);
fp16 class 12 points 2.94x, fp8-matmul-based class 20 points 1.94x. Combined (`board_compare_all.py`, device time): 144 points **2.774x** (112 original 2.938x, 32 xl 2.270x); no point slower than R41 by more than 2 %. Target 3.5x not reached.

**2026-12-02 14:10 UTC. ROUND 4 RESULT (board, 145 points, CERTIFIED): link-2 image (135 MHz) + round-3 software vs the R41 run-3 image: device-time geomean 2.778x (113 original 2.942x, 32 xl 2.270x). Round 3 was 2.032x; target 3.5x NOT reached.**
`ab-int4r` (one-point repeat of `op.matmul/large/fp16-m2048-k2048-n2048`; queue 13:26:52-13:59:18, suite `complete`, no failed configuration) measured the point the 09:46 card change had refused: 404,323,750 cycles at 100 MHz (R41 run 3) -> 156,769,254 cycles at 135 MHz = 4.043 s -> 1.161 s (3.48x), same `max_rel_err` 2.64e-4 on both sides.
Merged comparison (`board_compare.py --cross-image --new-repeat`, `evidence/r42/board/ab-int4/comparison_merged.json`): 113 points, 0 problems, geomean new/old 0.3399 (2.942x); `board_compare_all.py` -> `evidence/r42/board/combined_round4.json`: **145 points 2.778x**, min 1.34x (`op.softmax/tiny/fp32-r3-c37`), max 19.08x (`op.embedding/xl`), no point slower than R41 by more than 2 %.
By tier: hbm 3.788x (12), large 3.068x (24), medium 3.397x (25), small 3.072x (25), tiny 2.131x (27), xl 2.270x (32). Domain of every number: board, U280, device-cycles-serial-grid, device time = cycles / clock_hz of each side (R41 100 MHz, link 2 135 MHz, both counter-qualified).
Decomposition (94-point interim from the stop1 records, labelled interim): round-3 cycles / round-4 cycles geomean 1.025 on the same points (cycle count did not grow with the 1.35x clock; memory-bound copy/add points lost 15-24 % in cycles because HBM time is fixed in ns, LF + VRF_FWD levers gave the rest), so round 4 ~ 1.35 x 1.025 ~ 1.38x over round 3: 2.032x x 1.37 = 2.778x.
The derived estimate of 2.7-2.85x (2026-12-01) is confirmed by the board at 2.778x; the author's target 3.5x (2026-11-30) needs a further 1.26x on top: about 150+ MHz plus the unbuilt 2-wide issue / zero-cost branch levers; link 3 (the last complete link) is held. Evidence: `evidence/r42/board/{ab-int4,ab-int4r,xl-cand4}/`, `combined_round4.json`.

**2026-12-02 14:30 UTC. Where the remaining 1.26x to the 3.5x target sits (board rows of round 4, 145 points, light analysis of `comparison_merged.json` + xl `comparison.json`; no new measurement).**
Clock-free (cycles-only) geomean over 145 points is 2.058x; the image clock adds 1.35x (2.778x total). The geomean is carried by a few families (embedding 17.0x, bmm 8.6x, transpose 6.4x, copy 5.9x, attention_prefill 4.5x, rmsnorm 3.9x, add 3.6x, cumsum 3.5x), while the arithmetic-bound families are far below target:
fp8_act_quant 1.35x (cycles 1.00x: the clock only), mlp 1.70x, resnet_block 1.71x, conv2d 1.72x, linear 1.80x, rope 1.84x, fp8_linear 1.89x (13 points), attention_decode 1.95x. 45 of 145 points are below 2.0x and 114 below 3.5x; the 27 tiny points average 2.13x.
Reading: the points that are limited by multiply-accumulate throughput gained only the clock plus about 1.1-1.4x in cycles; reaching 3.5x on the geomean needs these families to move (compute width / issue rate, FP8 path, conv lowering), not another clock step alone (a further 1.26x from clock alone would be about 170 MHz, beyond the link-2 closure of 135 MHz).
Blocked until the sim hosts are open again (author: no thor/GB10 until about 12-03): RTL changes cannot be gate-tested on x86 (no simulator there); any new image is link 3 (the last complete link) plus a new author approval for the card load. Next step 12-03: priority list from the TLM on these families, then decide on link 3.

**2026-12-07 07:30 UTC. Round 5 direction: software levers on the link-2 image, found in the round-4 board records (no new measurement; board numbers of round 4 only). The thor/GB10 wait window of 12-01..12-03 has passed (author chose "wait until 12-03" on 12-02).**
MAC per board cycle (3 cores, `demand.macs` or `macs_fp8` over `device-cycles-serial-grid` median, round-4 records) grouped by the Triton kernel template that the point launches:
`triton_tem_fused_mm_0` (NN fp16 matmul) **54.8 / 53.4** (matmul large / hbm; 3 cores), fp32 `mm` 11.4; every transposed-weight template is about 2.3x lower: `addmm_t` (op.linear) **23.4 / 29.1**, `mm_t` (op.linear xl) **23.9**, `addmm_gelu_t` (model.mlp) **22.5**, `w8a8_block_dynamic_fp8_matmul_kernel` (op.fp8_linear, M >= 16) **22-27.5** although the roofline (`bound.peak`) lists an FP8 rate of 64 MAC/cycle per core;
`triton_poi_fused_convolution_0` (op.conv2d / model.resnet_block large) **2.9**; fused flash-attention kernels for prefill **3.7** (attention_prefill) and ~20 inside gpt2/llama blocks; gemv/fp8 M=1 and attention_decode are memory-bound (2.1 and 0.4 MAC/cycle).
Roofline efficiency eta (bound / cycles, from `bound` and `timings`): op.linear / model.mlp 0.70-0.91, op.fp8_linear (M >= 16) 0.30-0.35, conv2d/resnet 0.06-0.09; 46 of 145 points are below 2.0x (21 bound by `fp_lane`, 25 by `mem_bytes`).
Reading: the compute-bound fp16 `matmul` kernels already run near the datapath peak, but kernels whose B operand is the transposed weight (linear, mlp, fp8_linear, the projections inside gpt2/llama blocks) run at less than half that rate, and conv2d runs at 5 % of it. Rough, unmeasured ceiling if the NT kernels reached the NN rate and conv went through the GEMM path: NT (about 19 pure + 14 composite points) ~1.12x, conv/resnet (8 points) up to ~1.1x, prefill attention ~1.05x on the 145-point geomean (these are estimates from the table above, not measurements); with a clock step to 150 MHz (1.11x) the product is above the 1.26x that is still missing to 3.5x, but each item is unbuilt.
Mechanism of the NT slowdown is NOT yet known (candidates: the transposed B tile takes the word path instead of the line path, extra shuffle/transposes in the lowering of `tl.dot(a, tl.trans(b))`, the K-fused dot-product lane `m.mma.dp` not used for the NT form). Workers `nt` (NT GEMM and FP8 w8a8 lowering) and `conv` (conv2d via the GEMM path) investigate on thor with the single-core RTL stand-in and the TLM (usable families: conv2d 0.98, linear 1.03, mlp 1.03, matmul fp16); any lowering change must be a general compiler mechanism with default knobs (engineering discipline), no hardware change, so no link and no new image; a board round 5 on the loaded link-2 image would need the card (shared rules; reload of the same approved image only).

## 2026-12-07 09:50 UTC: round 5, worker `nt` result (merged `a07e0fee`); workers `tiny` and `fp8` launched

Worker `nt` (R42-nt, 9 commits, head `109f3777`) report, all board figures from the round-4 records, nothing measured on the board:
- Mechanism: the NN `mm` and the NT `mm_t/addmm_t/addmm_gelu_t` kernels differ only in `t.ld.async.h.t` (transposed B transfer) versus `t.ld.async.h`. On the link-2 image (TENSOR_LINE_HALF 1) every plain 16x16 tile takes the line path, a transposed transfer never does (`tnca_tensor.v`: `le_elig` and `le_half` require `!t_xpose`), so it runs the word walk. The board shows the gap only at large K (NT 45.2 vs NN 46.6 MAC/cycle at K=320; 23.4 vs 54.8 at K=2048); the split between NUCA set aliasing of K-contiguous rows (TLM: 2.2x misses per MAC, 1.47x time at an aliasing stride; RTL 3-core stand-in +20 % at K=512, +11 % at K=480) and the serial word walk is NOT separated. The gap exists in 7 of the 33 NT-launching points (op.linear large/hbm/xl, model.mlp large, model.gpt2_block large, model.llama_prefill large/hbm), not in 26 (gemv, decode, tiny/small/medium, fp8 decoders). The lead's earlier "NT ceiling ~1.12x" is replaced by the figures below.
- Change: `python/tnca/gemm_prepack.py` (installed from `python/tnca/inductor.py`, default on, `TNCA_GEMM_PREPACK=0` ablation): in the `aten.mm/addmm` lowering a fp16/bf16 GEMM whose weight is K-contiguous (stride_bk 1, stride_bn K) gets a row-major copy of the weight in front of the unchanged NN template when M >= 256, N*K >= 2^20 and the row stride aliases in the NUCA sets (cost gate from the board rates and the image's cache geometry, no operator or shape names); the copy is kept out of prologue fusion with `no_fuse_buffer_names`. Same elements, same K order: TLM `max_rel_err` identical on every digit with and without.
- Estimates (labelled): TLM `l2` ratios NT / (copy + NN) 1.30-1.44 on the proxy classes, op.linear/large 133.84 M -> 104.44 M cycles (1.28x); geomean over 145 points, DSE rule: 1.0141x (copy 0.65 cyc/elem), 1.0125x (copy 1.3). Derived from round-4 board NN/NT rates (not a model, not a measurement of the new code): 1.029x / 1.027x. Per-point: model 1.12-1.47x, board-derived 1.21-2.30x on the 7 points. The copy kernel's cost on the board is unmeasured.
- Gates: `make compiler` pass (195 tests, 67 skipped); static audit of all 145 points pass on vs off: 126 identical assembly, 7 changed (the list above), 11 FP8 points with no dumped kernel in either arm (kernel-cache hits); single-core RTL GEMM-bearing tiny points identical cycles on/off; the full 27-point tiny-tier RTL run was stopped after 3 points (about 4 h; the 27 tiny kernels have byte-identical assembly on/off). Native tnca-device mode exercised through the TLM harness only.
- FP8 `w8a8_block_dynamic_fp8_matmul_kernel` (M >= 16): not a transposed-load problem; 6,435 instructions per 128-wide K block for 32 `m.mma.dp.async.k32.e4m3` (4,096 matrix cycles at 64 MAC/cycle), single-core RTL with zero-latency memory 21.8k cycles per block (12.0 MAC/cycle/core), board 7.4-9.2 MAC/cycle/core: instruction-bound by the Hub kernel's inline activation quantisation and per-block scaling.
- Negative results kept: K32 and N64 tiles slower in the model; an M-blocked 32-row tile loads A by gather; the first pass version was fused back into the template by prologue fusion.

Decision (lead): the pass stays default-on on the strength of the cost gate and the identical numerics; its benefit is certified only by the next board round (round-4 records on the same image are the baseline for the 7 points, no separate ablation run needed). Workers launched on thor from R42 `6feda543`: `tiny` (R42-tiny: where the 27 tiny-tier points lose their cycles; tier 2.131x in device time = 1.58x in cycles) and `fp8` (R42-fp8: instruction count of the FP8 matmul kernel and the cycle-neutral fp8_act_quant points; fp8_linear 13 points 1.89x, fp8_act_quant 2 points 1.35x = clock only). `conv` (R42-conv) is in gates (TLM estimate 1.031x on the 145-point geomean for its 8 points). Summed software estimates so far: nt ~1.03 x conv ~1.03 on top of the certified 2.778x gives about 2.9x, not 3.5x; the rest is unmeasured. A board round 5 would reload the same approved link-2 image.

## 2026-12-07 12:05 UTC: round 5, worker `conv` result (merged `a39e28a2`)

Worker `conv` (R42-conv, head `4a01888f`; code change `e09c09a7`); first run hung 2 h in a tool call (transcript last entry a Bash call without result), stopped and resumed by the lead, finished. The task premise was wrong in one detail: `triton_poi_fused_convolution_0` is only the first of three kernels per conv (NCHW->NHWC copy, weight copy, then Inductor's own Triton conv template `triton_tem_fused_convolution_2`, 98.3 % of conv2d large, 302.8 M of 308.0 M board cycles).
- Mechanism (board per-step cost + compiled loop): 4,023 board cycles per 16x16x16 step per core (sim ~3,170); the compiled loop is ~1,380 instructions per step, 528 of dot plus ~850 of address/mask arithmetic around 32 row gathers, because the pointer derived through `%` and `//` on the tile rows is not affine and `tnca_cc` cannot emit a tensor-engine tile load. The fp32 `mm` step is ~600 instructions / 1,078 board cycles (tiles are `t.ld.async`); ratio ~3.7x is the ceiling.
- Change: `python/tnca/conv_template.py` (registered from `tnca.inductor.configure()`): descriptor implicit GEMM computing the transposed product `acc[cout, ow] += w[cout, cin] @ x[cin, ow]` with a rank-4 NCHW descriptor over the activation (no layout copy; padding and tails are descriptor zeros, ISA sec 9D.3/9E), one weight re-layout copy, flat tiling for widths that are not a tile multiple (lane select drops row-wrapped lanes). Scope: 2-D, ungrouped, non-transposed, fp32/fp16/bf16, stride 1 along the width, any padding/dilation/row stride/bias, more than 1x1; everything else goes to upstream unchanged. Ablation `TNCA_CONV_ROWTILE=0` reproduces the head's kernels byte for byte. Side effects: dilated convolutions now compile (compile-failure on the head), fp16 3x3 5.5x faster.
- Sim (single-core RTL, head `6feda543` vs final, default knobs): conv2d tiny 110,395 -> 47,822 (2.31x), small 501,983 -> 181,096 (2.77x); resnet_block tiny 246,924 -> 118,555 (2.08x), small 1,054,633 -> 440,746 (2.39x); all pass with the head's `max_rel_err`. Medium/large TLM only. TLM (3 cores): 8 touched points ratios 1.82-2.33 (large 1.98 / 1.85), bit-identical numerics. TLM is validated for conv2d (0.98) and resnet_block (1.00) per the DSE report but 1.42-1.47x too slow on fp32 matmul, so the large-point ratio understates an `mm`-like step on the board.
- Estimate for the 145-point geomean (labelled model / derived, not measured): 1.040x (DSE rule, 8 points); about 1.049x with the board's 1,078-cycle `mm` step on the two large points.
- Gates: `make compiler` exit 0 (195 unit tests pass, 67 skipped); default-change audit 105 of 113 original points identical, the 8 changed are exactly the 4 conv2d and 4 resnet_block points; new `test_conv_descriptor.py` 6 OK, `test_depthwise.py` 4 OK; 13 probe points pass at the registry tolerance (stride 2, grouped, 1x1 keep upstream's lowering with identical cycles); six unchanged tiny points identical in cycles. Not run: the full tiny tier (about 2 h per tree), the other 19 tiny points have identical code in the audit.
- Rejected variants (kept in `variants/`): explicit im2col + `bmm` (0.76x on conv2d small), row-masked tile loads (1.33x large only).
- Remaining idea (+0.3 %): share the weight-side `v.permute` across two lane tiles (fp32 N=32 blocking).

Running total of software estimates on the certified 2.778x (labelled, unmeasured on the board): nt ~1.03 x conv ~1.04 = ~2.98x; `tiny` and `fp8` pending. Both nt and conv touch `python/tnca/inductor.py` `configure()` (separate install hooks, merged without conflict); an integration gate of the merged tree (make compiler, conv/linear points) runs once tiny and fp8 are merged.

## 2026-12-07 13:20 UTC: round 5, worker `fp8` result (merged `a731f72b`)

Worker `fp8` (R42-fp8, last commit `7001c308`), all cycles single-core RTL (sim, profile core-vrf-sync-v5-x8-g2c4-dp, issue probe, one program) or TLM (`l2.cfg`: link-2 engine, 135 MHz, 3 cores); nothing measured on the board.
- Mechanism of the FP8 W8A8 kernel (M >= 16), head cost 21,764 cycles per 128-K block (IPC 0.27, matrix time 4,096): A phase 2,970, B/M 15,782, C 3,012. (1) `_mma_into` armed a barrier, issued `m.mma.dp.async.k32.e4m3` and waited at once: a 174-cycle stall x 32 = 5,536 cycles (25 %); (2) per-row scale splats/extracts redone for every column chunk, 128 `v.mov` hand-offs into the A window; (3) Phase C `a.vread/a.vwrite` fully ordered by the scheduler (3.5 cycles per instruction). The kernel runs ONE context per core on the board (16 accumulators, `rctx_spmd` refuses a slice of 8), so single-program latency is what the board sees. `fp8_act_quant` has the same cycles as R41 because its code is identical on both images (issue/latency bound at ~600 core-cycles per 128-element program, memory bound would be 1.59 M vs 6.56 M measured); each program rebuilt ~40 loop-invariant vector instructions and the divisor reciprocal chain 4 times.
- Change (default on, ablation env knobs TNCA_VN_XWIN, TNCA_RCTX_VHOIST, TNCA_SCHED_ADAPT, TNCA_SCHED_ACC_LOCS): software-pipelined `_x8_dot` (MMA wait deferred, next K step staged between commands), row-major staging with loop-carried accumulator update and a scoped splat memo, A fragment loaded straight into the window registers (32 `v.mov` less per block), pure vector values hoisted out of the program loop (at most 24 held, retry rung without them), 64-operation value-numbering reach for expensive vector operations, accumulator rows as independent locations (kept only where the model's estimate improves by >= 10 %), per-block vector slack from the register budget as scheduler rungs. Files: `compiler/python/tnca_cc/{frontend,codegen,optimization,rctx_spmd,schedule}.py`, `python/tnca/aot.py`; 11 new tests `compiler/test/test_fp8_round5.py`.
- Results (sim): K block m16 k256 n128 proxy 21,764 -> 12,108 (-44.4 %, 1.80x; steps: overlap 17,792, row-major + splat memo 17,541, reciprocal splat memo 14,007, window coalescing 13,742, accumulator rows + register-budget slack 12,108), whole proxy run 56,635 -> 37,323; output sha256 identical to the head in every variant. TLM: FP8 matmul M >= 16 N=1536 1.50x (K=512), 1.54x (K=1024), fit 1.57x at K=2048; M=1 1.13x; `fp8_act_quant` proxies 1.145x.
- Estimate for the 145-point geomean (derived/model, DSE rule on the round-4 board cycles with rho 1.575 / 1.157 / 1.145; other kernels' assembly changes not credited): 20 FP8 points average 1.325x, geomean +4.0 % (1.0396x). The TLM caveat from the DSE report (fp8_linear large-M 1.24-1.35) applies; the estimate is a screen, not a result.
- Gates: `make compiler` PASS on thor (206 tests, 67 skipped). Compile audit of all 145 points: no failure; 105 of 134 points comparable with nt's audit change assembly (gemv, linear, bmm, copy, fp16 matmul do not). Single-core RTL tiny tier, changed points: 18 op.* points all pass, geomean head/new 1.0328; model.mlp 1.310x, resnet_block 1.022x. NOT run: gpt2, llama_decode, llama_prefill tiny (hours each). TLM on 16 small points: geomean 1.005, worst 0.986, errors identical.
- Regressions kept in the evidence (sim, tiny): silu 0.937, swiglu 0.935 (1462 -> 1561, 1660 -> 1775; cause: the 64-op value-numbering reach merges a duplicate and the scheduler's next order is 6-7 % worse; with the reach off alone the head's cycles or better), softmax 0.956 (a hoisted `-inf` splat renames the following registers, which moves operands between banks of the 4-bank vector register file; 2 instructions moved, none added; no semantic cause). Another regression found and guarded: with accumulator rows free, bmm and mlp small lost 6-7 % in the TLM; the 10 % estimate-gain guard makes both byte-identical to the head again. Details `evidence/r42/fp8/tiny/slower_than_2pct.txt`.
- Not done: use `tt.divisibility` of N to remove the 8 per-program vector remainder loops (9-11k prologue cycles, 2-5 % of an FP8 matmul point) and the ~450-instruction fallback arm per block (7-8 %); row-streaming quantiser (-15 % instructions); two contexts per core for the FP8 kernel; FMA contraction (about 2.6 % of issue cycles, not bit-identical: decision for the author, since it changes last-bit numerics across all kernels); K-loop tail peeling.
- Process note: the worker used `pkill -f` once on the local host against its own script (the brief forbids pattern kills; it only hit that script). Recorded here as an incident, not repeated.

Running total of software estimates over the certified 2.778x (model/derived, unmeasured on the board, not additive in general): nt ~1.03, conv ~1.04, fp8 ~1.04 -> ~3.1x; `tiny` pending (first candidate 1.030 on 21 light tiny points, `llama_prefill` 1.32x on the stand-in). tiny was told to merge origin/R42 into its branch and re-measure on the merged tree before reporting. Then one integration gate of the merged tree, then ask the author for card time for round 5 (same link-2 image).

## 2026-12-07 15:40 UTC: round 5, worker `tiny` result (merged `0c448caa`); all four software workers are in R42

Worker `tiny` (R42-tiny, head `4afc591b`; two stops/resumes after a hung tool call at 10:29 and the first run); all cycles single-core RTL stand-in (sim, profile core-vrf-sync-v5-x8-g2c4-dp, default knobs) unless labelled; the board was not touched.
- Findings (board records of round 4 + sim): the tiny tier is not a launch floor: the empty-kernel floor on the stand-in is 22 cycles per launch, the smallest board launch is 200 cycles, the 13 single-kernel points run 580-2,500 cycles; host protocol is not in the metric (`device-graph-makespan` is 12-170x the serial-grid time on multi-launch points). Tiny elementwise kernels are bound by the load/store unit (op.add fp32 n256: 57 % of cycles held for the LSU, one access in flight, ~18 cycles per 64-byte vector access): not compiler-fixable; earlier model screens (not measured by the worker) put 4x LSU at 1.013x and ideal memory at 1.23x on the 145-point geomean. A program running alone takes 0.7-1.6x the stand-in time on the board, so compile-side cycle gains should carry over at ~0.65-1.0.
- Changes (defaults on, ablations `TNCA_CONST_RCP=0`, `TNCA_PERSISTENT_REDUCTION=0`): scalar constants in the fewest words (`codegen.const_words`; every constant cost four dependent instructions); constant divisors use a multiply by the exactly rounded reciprocal only where the run-time sequence provably gives the same bits (`mathlib.exact_reciprocal`); one-element broadcast carried as lane-invariant (`wide._track_form`: the 330-instruction lane-wise 64-bit embedding index becomes a scalar plus a contiguous load); persistent whole-row reductions for power-of-two rows of 16-64 elements (`inductor.py`, knob default 64, weight loads through pointers); tests `compiler/test/test_const_lowering.py`.
- Cycle table, baseline = R42 `e5882709` code (nt + conv + fp8) vs candidate = merged tree: all 27 tiny points pass, max_rel_err identical to all digits, geomean 1.053x, no point slower than 2 %: llama_prefill 465,864 -> 308,660 (1.509x; the four embedding RMSNorm launches 175,790 -> 20,973), softmax fp16 1.405x, rmsnorm 1.308x, layernorm 1.132x, gpt2_block 1.054x, gelu 1.040x, llama_decode 1.022x, mlp 1.014x, conv2d 1.003x, resnet_block 1.000x, softmax fp32 0.991x, gemv 0.988x, the other points 1.000-1.026 or identical code. fp8's tiny regressions against `6feda543` (silu 1,462 -> 1,561, swiglu 1,660 -> 1,775, softmax fp16 2,465 -> 2,579): softmax fp16 recovered fully (1,836), silu 1,533 and swiglu 1,747 recovered by ~28 cycles each. Full table `evidence/r42/tiny/sim/table_merged_all27.md`. This also covers the 27-point tiny tier on the merged nt + conv + fp8 + tiny code (the merge `2a134be5` of the worker's tree had R42 `e5882709`), all passing.
- Estimate for the 145-point geomean: +0.97 % if the board shows the stand-in's change (+0.6 to +1.0 % at carry-over 0.65-1.0); tiny-tier 1.3x is not reachable by compiler changes alone (prefill carries most of the gain).
- Gates: `make compiler` on the merged tree PASS (211 tests, 67 skipped; compiler-ir SKIP: tnca-opt not built on thor); small and medium tiers and the TLM were NOT measured after the merge (a compile-only sweep of small and medium on the pre-merge candidate found no failure).
- Failures kept: first reciprocal fold read float bits as an integer (numerics error 358), fixed; persistent RMSNorm kernels with a tensor-descriptor weight load failed to compile (`tt.trans`), fixed; a 37-element row in a 64-lane persistent block was 19 % slower than the loop, so persistence is power-of-two rows only; dropped: divisor-1 test in the GEMM scalar-division preamble (no change, hidden behind the descriptor snapshot), `REDUCTION_MIN_BLOCKS` 1 (worse) and 2 (mixed).
- Remaining ideas: the 2,669-word sdpa pointwise kernel in prefill and decode (~99,600 of 308,660 candidate prefill cycles), kernel-argument load coalescing (<0.1 %), non-power-of-two persistent rows.

Merged tree `0c448caa` = R42 with nt (gemm_prepack), conv (conv_template), fp8 (FP8 pipelining and scheduling), tiny (constants, reciprocal, broadcast index, persistent reductions). Software estimates over the certified 2.778x, model/derived and not additive in general: nt ~1.03, conv ~1.04, fp8 ~1.04, tiny ~1.01 -> ~3.15x. The 3.5x target is not supported by evidence on the link-2 image; only a board round can say what the real figure is. Next: an integration gate of the merged tree (compile-only audit of all 145 points, small-tier sample on the single-core RTL), then the author's approval for the card time of board round 5 (same link-2 image, 145 points, registrations `ab-int5` / `xl-cand5`).

## 2026-12-10 09:40 UTC: round 5 gate passed; author approvals; registration of ab-int5 / xl-cand5

Integration gate of the merged tree (worker `int5`, R42-int5 `f28beb9b`, merged `d7c2ab86`; domains: static / compile-only / sim):
- `make compiler` on the merged tree: exit 0, 211 tests, 67 skipped (compiler-ir skipped: `tnca-opt` not built on thor).
- Environment (thor against the board records): python 3.12.3 vs 3.10.12, torch 2.14.0+cu130 vs 2.14.0+cpu, triton 3.8.0 = 3.8.0, aarch64 vs x86_64: same torch release and triton version (derived from the version strings, not looked at on the board host); the 12 changed product files parse under 3.10 grammar (scan only, nothing run on 3.10). Python 3.10 on the board host remains the one untested difference.
- Compile-only audit of all 145 points on the board's native path (tnca PyTorch device over a host-memory stand-in with a 64 GiB heap, one process per point, `tools/r42/int5/audit145.py`): 145 of 145 compile on the merged tree and on `6feda543`; 140 points change kernel text, 5 identical (op.add hbm/large/medium/small, op.copy hbm); 15 points change launch count (conv template -1 at 4 conv2d + 4 resnet_block points; gemm_prepack +1 pre-copy at op.linear large/hbm/xl; model.mlp large 2->4, gpt2_block large 13->17, llama_prefill hbm 78->94 and large 306->418; all 32 xl points keep their launch counts); summed kernel text 3,750,800 B -> 3,241,800 B (-13.6 %); `schedule_fallback` kernels 33 -> 35, `rctx_spmd_fallback` 15 -> 17. Not covered: real HBM allocator, board runtime, execution, numerics.
- Single-core RTL (sim), merged vs `6feda543`: all points pass at the registered tolerance, `max_rel_err` identical to every digit on every paired point; fp8_linear m16-k512-n128 proxy 100,173 -> 60,881 (1.645x), layernorm small 1.12x, rmsnorm small 1.053x, silu/swiglu/softmax/matmul fp16/gemv small within 1 %; merged-only passes: matmul fp32 small 249,681, attention_decode small 251,296, conv2d small 179,765 (conv worker's final 181,096); all 22 op.* tiny points paired: geomean 1.113x. Slower than 2 %: only op.silu tiny (1,462 -> 1,533, +4.9 %) and op.swiglu tiny (1,660 -> 1,747, +5.2 %), cause per the fp8 worker (value-numbering reach, not re-verified on the merged tree); not slower at small tier. Not run: op.linear / model.mlp / resnet_block / llama small (hours per tree), the `6feda543` arms of three points.
- Verdict: no failure found, nothing bisected. A board run will exercise the real allocator, Python 3.10 and execution.

Author decisions (AskUserQuestion, recorded 2026-12-10, option labels verbatim): "Approve round 5 (Recommended)" for the question "Board round 5 would measure the merged tree on all 145 points on the shared U280, reloading the SAME link-2 image (sha256 7c148168..., UUID a87b5665-..., 135 MHz), with the same shared-card rules as round 4 (15 idle minutes, lease, no retry, no reset) and GB10 only as the jump host to acf3019 ... Do you approve this card load?"; and "No, keep bit-exact (Recommended)" for FMA contraction (not implemented, FP8 kernel results stay bit-identical to today's). Scope of the approval: the link-2 image only, for the round-5 145-point measurement (guarded reloads of that same image after card-change stops included, as in round 4); any other image or other card load needs a new approval.

Round-5 measured commit = R42 head carrying the link-2 `python/tnca/operating_clock.py` (identical to `d91b692f`'s); derived-from software commit = the same tree with the 44070eb0 version of `operating_clock.py` (branch R42-sw5), so that `board_ab.py register` sees exactly the admitted delta. Registrations `ab-int5` (113 original points) and `xl-cand5` (32 xl points), device-time comparison against `b41-run3-base` / `xl-base` and against round 4 (`ab-int4`, `xl-cand4`, same image: same clock, plain per-point cycle ratio).

## 2026-12-11 09:50 UTC: round 6, worker `fp8b` result (merged `9b1bf5ad`); GB10 down, ab-int5 unreadable

State: the round-5 board run `ab-int5` was launched 2026-12-10 09:34 UTC (detached runner on acf3019; the card held another user's context, so the runner waited for its 15 idle minutes); GB10 (143.89.78.224) has been unreachable since about 06:03 UTC on 2026-12-11 (ping 100 % loss, port 22 timeout, thor reachable), so the run cannot be read and `xl-cand5` cannot be launched. The approved path to the FPGA host is GB10 only; no other path is used. The certified board result is still round 4: 2.778x (145 points). Everything below is simulator / TLM / derived, not board.

Worker `fp8b` (R42-fp8b, head `b98e9fab`, frozen product code `73b50e64`), base = the round-5 merged tree `7a6b137b`:
- Findings (sim, single-core RTL, proxy `op.fp8_linear/xl/fp8-m16-k256-n128`): the prologue was the largest cost, 11,114 of 36,989 cycles (30 %) before the K loop: scalar and 16-lane restoring-division loops of 32 iterations each (the pid swizzle plus `offs_am % M` and `offs_bn % N` in eight register chunks); `row_split` emits the whole kernel body inside the stripe loop, so every 16-row stripe repeats it (M=64 proxy: 45.2k of 148.7k cycles). The fallback arm and per-call affine check cost cycles, not only code size (K block -6.5 % in cycles for -20 % instructions). The transfer engine takes one command at a time; the stripe loop refetches the same 16 KB B tile for each of the 8 stripes of a 128-row program (engine busy 5.2k of 7.1k cycles of matrix work per stripe).
- Changes (env knobs restore the old behaviour; with every knob off the proxy kernel assembles byte-identical to the head): `tt.divisibility` read from the kernel signature; `(u + arange) % N` with runtime N divisible by 16 lowered as one scalar remainder per (u, N) plus a one-subtract chain per chunk (assumptions 0 <= u < 2^31, 0 < N checked once, TRAP_USER `0xA5A15` on violation, precedent `0xA5564`); every restoring division starts at bit 31 - clz(dividend) (zero divisor keeps the full walk); `_x8_dot` skips the per-call check, gather arm, lane spill and fallback descriptors for chunks known to be splat + arange; separable 2-D loads/stores fold the constant chunk offset into `[Sa, #imm]`. Files: `compiler/python/tnca_cc/{frontend,separable}.py`, `compiler/test/{test_fp8b_round6,triton_bridge}.py`.
- Sim: proxy 36,989 -> 23,841 cycles (-35.5 %), output sha256 identical, max_rel_err 0.0; stripe loop (M=64, 4 stripes) 148,654 -> 97,892 (-34.2 %), identical sha; extra proxies m16-k128-n640 125,965 -> 67,255, m17-k128-n128 50,573 -> 28,264 (same max_rel_err).
- TLM (`l2.cfg`) head vs frozen tree: M=16 K=512 1.347x, K=1024 1.256x; M=1 K=512 1.343x, K=1024 1.215x; M=48 K=512 1.345x; max_rel_err identical to the digit. DSE-rule estimate (derived/model, over round-4 board cycles): the 20 FP8 points average 1.138x, **+1.8 % on the 145-point geomean (1.0180)**; stacks on the unmeasured round-5 tree.
- Gates: `make compiler` pass (224 tests, 62 skipped, 14 new); RTL value checks of clz start, divisible remainder and signed/unsigned cases match Python, trap probe faults with `0xA5A15` in every violating case and a valid launch works afterwards; compile audit of the 20 FP8 points 20/20 compile on both trees, launch counts unchanged, 18 change; audit of 52 tiny and small points 52/52 compile, 20 change (GEMM/attention templates, +112 to +120 bytes each: clz setup of two grid divisions), 32 byte-identical; sim sweep of 25 points all pass with identical max_rel_err, cycles identical except gemv +0.15 %, linear tiny +0.04 %, matmul small +0.02 %, mlp tiny +0.04 %; TLM on 16 small points of other families geomean 1.0002. No point slower than 2 %.
- Failures kept: trap guard as a forward branch failed compilation ("window reuse requires straight-line code or structured loops"; recast as a loop); marking the remainder contiguous made `_x8_dot` fall back to the scatter form (10.6k instructions), kept opaque; `TNCA_X8_PREFETCH=2` +10 % slower in sim and TLM, early second-transfer issue 0 %, both removed; the scatter FP8 dot is 4.5x slower in TLM.
- Not done / ideas ranked: B-tile reuse across the 8 stripes (loop interchange with running sums in scratch; derived +3-8 % geomean, not measured; board block-stripe ~29.7k cycles at M=2048 vs 10.6k in the sim); phase A (absmax) 2.4k of 10.6k per block; K-tail peel (-2 %, doubles the loop); row-streaming quantiser (~ -2.5 % block time).
- Lead note: the new trap makes an invalid grid (negative swizzled index) fault instead of reading garbage rows; the clz start and immediate offsets also change GEMM/attention template assembly (+112 to +120 bytes), measured neutral in sim and TLM, not on the board. Merged into R42 only; the round-5 registrations name the frozen measured commit `348da550`, which does not move.

Running total of software estimates over the certified 2.778x (model/derived, not additive in general): nt ~1.03, conv ~1.04, fp8 ~1.04, tiny ~1.01, fp8b ~1.018 -> ~3.2x; `sdpa` pending. 3.5x remains unsupported; only board rounds 5 (pending) and 6 can say what is real.
