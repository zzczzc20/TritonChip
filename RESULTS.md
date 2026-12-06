# Measured results on this branch

Branch `decode-tps-r42-u55c`: the decode path (matrix-vector stream kernels, own-outlet reads, launch plan) on R42 at
`6290621b`, linked for the Alveo U280 and the Alveo U55C. Status of 2026-12-04.

Every number on this page was **measured on a card** unless a row says otherwise. The workload is one decode step of
`Qwen/Qwen3-VL-2B-Instruct-FP8` through the compiler, the ISA and three TNCA cores.

## Whole-model decode step

| | before (`gemv4`), U280, 100 MHz | this branch, U280, 120 MHz | this branch, U55C, 100 MHz |
|---|---|---|---|
| **tokens a second** | 2.08 | **2.95** | **2.68** |
| wall time a step | 0.48 s | 0.339 s | 0.373 s |
| device time a step | 0.44 s | 0.305 s | 0.338 s |
| device cycles a step | 43.95 M | 36,560,711 | 33,756,137 |
| outside the device a step | 0.041 s | 0.035 s | 0.036 s |
| measured | 2026-11-29 | 2026-12-04, 07:42-08:36 HKT | 2026-12-04, 13:00-14:12 HKT |

- The prompt is "What is the capital of France? Answer with one word."; the answer is "Paris" on all three. The U280
  and U55C runs of this branch produce the same twelve tokens (the end-of-turn guard is off for timing, so the runs
  continue past the answer).
- One step is 410 launches of 17 kernels; the figures are the mean of 8 timed passes.
- The U55C clock is 1.2 times slower than the U280 image's and the step is 1.11 times slower in device time: the
  memory's latency is nanoseconds, so the memory-bound kernels take fewer cycles at 100 MHz.
- Before either run, the kernel ratios had predicted 2.9-3.0 tokens a second on the U280 and 2.6-2.7 on the U55C.

## The images

| | U280 | U55C |
|---|---|---|
| clock asked | 135 MHz | 100 MHz |
| clock on the card | **120 MHz** (timing missed, scaled by the link) | **100 MHz** (met) |
| signoff WNS | -0.825 ns at 135 MHz | +0.003 ns |
| link wall time | 17 h (x86 workstation) | 5 h 42 min (HPC cluster), 6 h 53 min (x86 workstation) |
| LUTs by SLR (0 / 1 / 2) | 310.6K / 324.7K / 280.1K | 313.5K / 322.2K / 279.2K |
| HBM window, channel size | 8 GiB, 32 x 256 MiB | 8 GiB, lower half of 32 x 512 MiB |
| host XRT | shim API | 2.18, native API through `xrt_compat` |

The U55C was linked on both link hosts from one tree: every phase checksum agrees and the two bitstreams are
byte-identical after the 200-byte header. Both were loaded and measured on the card.

## Correctness on the card

| check | U280, 120 MHz | U55C, 100 MHz (each of the two images) |
|---|---|---|
| six linear-layer kernels against the reference | 6 of 6 bit-exact | 6 of 6 bit-exact |
| ArchBench points, R42's profile and knobs | 12 of 12 pass | 16 of 16 pass |
| cycles against R42's round 4 (link-2 image) | geometric mean 0.988 on the 12 | 0.99 / 0.885 / 1.003 / 0.963 on the four memory-bound points |
| whole-model output | "Paris" | the same twelve tokens as the U280 (x86-linked image) |

On R42's own points this branch keeps R42's cycles. In device time it is behind R42's link-2 image by the clock
alone: 135 / 120 on the U280, 135 / 100 on the U55C.

<details>
<summary>The decode step by kernel (device cycles a step)</summary>

| kernel (launches a step) | U280, 120 MHz | U55C, 100 MHz | cycles | device time | share of the U55C step |
|---|---|---|---|---|---|
| FP8 6144 x 2048 (56) | 10,489,087 | 9,716,214 | 0.926 | 1.11x | 28.8 % |
| FP8 2048 x 6144 (28) | 6,267,636 | 5,881,599 | 0.938 | 1.13x | 17.4 % |
| bfloat16 152064 x 2048, the output layer (1) | 6,169,661 | 5,416,372 | 0.878 | 1.05x | 16.0 % |
| attention, 16 heads, 64 positions (28) | 4,593,594 | 4,200,938 | 0.915 | 1.10x | 12.4 % |
| FP8 2048 x 2048 (56) | 4,378,320 | 4,093,606 | 0.935 | 1.12x | 12.1 % |
| FP8 1024 x 2048 (56) | 3,073,037 | 2,904,608 | 0.945 | 1.13x | 8.6 % |
| RMS norm, 2048 wide (57) | 347,616 | 347,507 | 1.000 | 1.20x | 1.0 % |

These are the seven largest of the step's 17 kernels (96 % of its cycles); the linear layers are 83 % of the step.
The norm, which does not wait for memory, keeps its cycles and pays the
whole clock ratio.

</details>

<details>
<summary>Linear-layer kernels alone (device cycles; three programs, own-outlet layout unless said)</summary>

| kernel | `gemv4`, U280, 100 MHz | this branch, U280, 120 MHz | this branch, U55C, 100 MHz (HPC image / x86 image) |
|---|---|---|---|
| FP8 768 x 2048 | 49,512 | 45,827 | 41,056 / 42,292 |
| FP8 2048 x 2048 | 100,172 | 81,478 | 75,690 / 75,552 |
| FP8 6144 x 2048 | 255,148 | 191,212 | 182,604 / 185,571 |
| FP8 2048 x 6144 | 299,781 | 241,817 | 229,471 / 221,189 |
| bfloat16 2048 x 2048 | 128,486 / 136,040 | 96,300 | 90,069 / 88,803 |
| FP8 768 x 2048, packed layout | 95,206 | 97,335 | 89,665 / 85,629 |

All bit-exact. The two U55C columns are one bitstream loaded twice; they differ by up to 5 %, which is the spread
of this measurement from load to load.

</details>

<details>
<summary>ArchBench points (median device cycles of 3 timed calls)</summary>

Round 4 is R42's link-2 image on the U280 at 135 MHz.

| point | round 4 | this branch, U280 | U55C, HPC image | U55C, x86 image |
|---|---|---|---|---|
| `op.add/tiny/fp16-n1000` | 1,020 | 1,025 | 1,015 | 1,049 |
| `op.matmul/tiny/fp16-m16-k32-n16` | 1,441 | 1,400 | 1,374 | 1,387 |
| `model.llama_decode/tiny/fp16-b1-p16` | 135,302 | 135,616 | 134,375 | 135,410 |
| `op.matmul/medium/fp32-m128-k192-n128` | 298,455 | 298,375 | 296,616 | 297,202 |
| `op.matmul/medium/fp16-m128-k192-n128` | 67,560 | 67,603 | 67,491 | 67,367 |
| `op.gemv/medium/fp16-k320-n448` | 57,264 | 57,453 | 56,155 | 56,426 |
| `op.linear/medium/fp16-m128-k320-n256` | 232,011 | 231,139 | 226,244 | 228,660 |
| `op.softmax/medium/fp16-r80-c512` | 107,758 | 104,572 | 103,876 | 103,723 |
| `op.rmsnorm/medium/fp16-r128-d512` | 59,411 | 58,875 | 58,520 | 58,116 |
| `op.attention_decode/medium/fp16-b1-h8-l256-d32` | 301,364 | 308,423 | 306,630 | 306,482 |
| `op.conv2d/small/fp32-n1-cin16-h16-w16-cout16` | 236,441 | 214,788 | 219,274 | 217,653 |
| `model.gpt2_block/small/fp16-d128-h4-b1-s64` | 823,452 | 816,910 | 818,234 | 807,893 |
| `model.llama_decode/medium/fp16-b1-p256` | 2,368,665 | not run | 2,345,355 | 2,346,784 |
| `op.add/large/fp16-n16777216` | 12,366,844 | not run | 10,938,486 | 10,916,466 |
| `op.embedding/large/fp16-v128256-d2048-t512` | 1,328,047 | not run | 1,332,005 | 1,332,382 |
| `op.transpose/large/fp32-r4096-c4096` | 12,129,670 | not run | 11,680,054 | 11,653,744 |

</details>

## Not measured, not done

- The four memory-bound ArchBench points on the U280 image of this branch (the shared card was taken back before
  they ran); they are measured on the U55C.
- The whole-model step on the U55C's HPC-linked image: its bitstream is the x86 image's, so the run was not repeated.
- Prefill is not a card figure here: 3,073 s (U280 host) and 3,812 s (U55C host) are the cold compile of the graph
  on the host, one thread.
- The U280 image does not meet 135 MHz; no relink at a lower target was tried.
- On the U55C the window is still 8 GiB of the card's 16; the agent harness's LSF link adapter and the backend's
  name (`fpga-u280-multicore`) still say U280.

## Where the rest is

- How it was built and every intermediate result: [`doc/r42_gemv_decode.md`](doc/r42_gemv_decode.md), sections
  "On the R42 link-2 line" and "On a second card: the U55C".
- Records: [`evidence/r42/u55c/`](evidence/r42/u55c/). `plan_x86-plan1.tgz` is the U55C whole-model run,
  `u280_plan2_plan_decode.json` the U280 one, `records.tgz` the kernel and ArchBench runs on the U55C, `kit.tgz` the
  card-side scripts.
- Getting a U55C image from a link host to the card (79.9 MB in 15-17 s instead of about 40 min):
  [`flow/fpga/u55c/`](flow/fpga/u55c/README.md).
- The command of the whole-model run on either card: `tools/models/plan_decode.py --model vl --new-tokens 12
  --prefill-chunk 16` with `TNCA_GEMV=1`, `TNCA_GEMV_STREAM=1`, `TNCA_GEMV_OUTLETS=3`, profile
  `core-vrf-sync-v5-x8-g2c4-dp`, session profile `core-r42-stream`, three cores.
