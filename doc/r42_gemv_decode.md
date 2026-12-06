# Decode weight path: a matrix-vector opcode and packed weights (prototype)

Status: **2026-12-02, moved onto `origin/R42` at `6290621b` (the link-2 line, 135 MHz) as local branch
`decode-tps-r42`, not committed; simulation gates pass; its first image missed 135 MHz and runs at 120 MHz, and on
the card (2026-12-03) the linear-layer kernels are bit-exact at 19-25 % fewer cycles than `gemv4` and 12 sampled
ArchBench points keep R42's cycle counts; the whole-model decode step on it is not measured yet (section
"On the R42 link-2 line"). What follows is the record of the work on its first base,** local branch
`decode-tps` (from `origin/R42` at `44070eb0`). Four images
linked (windowed 97 MHz, stream 95 MHz, the stream with the home changes 91 MHz, and the same with its reset
registers kept apart, `gemv4`, **100 MHz with timing met**). **`gemv4` ran on the card on 2026-11-29: the
whole model answers correctly at 1.05 s of device time a decode step (7.05 s before), five times the 0.2 s
the bench had projected, because the card's memory path moves 16-24 weight bytes a cycle where the bench's
memory moved 177. With every core's weight lines placed to leave by its own memory outlet (software only,
second session the same day) the step is 0.44 s of device time and, from the launch plan, 0.48 s of wall
time: 2.08 tokens/s** (section "On the board"). On 2026-11-30 the bench's memory stand-in was calibrated to
the card and the cause found in the link: the SmartConnect in front of every HBM port allows 16 reads in flight
and sends them to HBM under one ID, because the kernel's HBM interfaces are packaged without
`NUM_READ_OUTSTANDING` (section "The memory stand-in calibrated to the card"). The FP8 layers are still held by
that path: the card takes 1.5-1.9 times the cycles of the bench's unlimited memory on the model's shapes.
Every number names its domain: **board** (U280, image `d6bd7770`, 100 MHz), **rtl-1c** (single-core RTL
device), **rtl-3c** (the three-core board stand-in at the run-2 image geometry, `tb/common/tnca_axi_line_model.v`
behind the outlets), **analytic**, **projection** (arithmetic on a change that has not run end to end).
Nothing below is a board result unless it says board.

## Conclusions

| | Value | Domain |
|---|---:|---|
| FP8 linear layers at M = 1 today (Hub kernel, 3 cores) | 1.88 B/cycle (Qwen3-VL), 2.00 (Qwen3.5) | board |
| Same work with `m.mmv.dp.async` and packed weights, 3 cores | 36.7 B/cycle at K = 2048 (29.6 for the block-scaled layer at K = 512), bit-exact | rtl-3c |
| One core, one Role Context | 11.45 B/cycle | rtl-3c |
| Matrix unit per 1 KiB of weights | 30 cycles (60 before streamed reads) against 272 for `m.mma.dp` at M = 1 | rtl-3c / analytic |
| What binds now | lines in flight: 32 per context at about 90 cycles a line | rtl-3c |
| The matrix stream, 3 cores, memory answering in 23 cycles (2026-11-26) | 133.8 B/cycle as linked; **177.4** with arrival-order home reads and home = line mod 3 (port: 192); block-scaled 95.2 and 110.3 | rtl-3c |
| Decode step, Qwen3-VL (bucket 64), base software | 11.79 s device, 12.83 s wall (0.078 tokens/s) | board |
| Same, R42 software (`44070eb0`) on the same image | 7.05 s device, 7.85 s wall (0.127 tokens/s) | board |
| Same, R42 software and this path for the FP8 layers and the bf16 head | about 1.05 s device, 1.9 s wall (0.5 tokens/s) | projection |
| **Same, image `gemv4` (the matrix stream, attention and norms on the path), 2026-11-29** | **1.05 s device; 1.63 s wall the ordinary way (0.61 tokens/s), 1.08 s wall from the launch plan (0.92 tokens/s); "Paris"** | **board** |
| **Same, every core's weight lines through its own outlet (`TNCA_GEMV_OUTLETS=3`, software only), 2026-11-29** | **0.44 s device; 1.02 s wall the ordinary way (0.98 tokens/s), 0.48 s wall from the launch plan (2.08 tokens/s); the same tokens** | **board** |
| The card's memory path under the stream | 16-24 weight B/cycle (packed layout); own outlet: 30-49 for the FP8 shapes, 62-68 for bfloat16. Still the memory: with the bench's unlimited memory the same FP8 kernels take 0.67 (1024 x 2048), 0.62 (2048 x 2048) and 0.53 (6144 x 2048) of the card's cycles | board against rtl-3c |
| What the path is (2026-11-30) | 28 cycles a read, 13 of them the link's SmartConnect; at most 16 reads in flight a port (so a line every two cycles); answers in request order under one ID, so a read to another HBM pseudo-channel waits about 16 cycles | link netlist in simulation; fitted to the board within 7 % (own outlet) |
| Declaring `NUM_READ_OUTSTANDING 32` on the kernel's HBM interfaces (packaging, a relink) | the SmartConnect then passes 0.99 line a cycle at the card's latency (0.55 as linked); FP8 kernels 0.78-0.79 of today's cycles on the calibrated bench; the step about 35 M cycles, 2.5 tokens/s | netlist simulation; rtl-3c; the step is an estimate |
| Decode step, Qwen3.5-4B, base software (bucket 256) | 25.64 s device, 27.07 s wall (0.037 tokens/s) | board |
| Same, R42 software on the same image (bucket 64) | 17.43 s device, 19.58 s wall (0.051 tokens/s) | board |
| Same, R42 software and this path for the FP8 layers and the bf16 head | about 3.3 s device, 5.5 s wall (0.18 tokens/s) | projection |

On the R42 software the FP8 layers and the vocabulary projection are 95 % of a Qwen3-VL decode step
(523.0 M and 145.6 M of 702.8 M cycles; attention fell from 216.6 M to 30.8 M), so the weight path is what
a step consists of. With it, the host's per-launch cost (0.8 s for 564 launches) is nearly half the step.
openTPU publishes 12.1 tokens/s for Qwen3.5-2B and 5.88 for Qwen3.5-4B, both with 4-bit weights.

## Why M = 1 is slow today

Decode is one token per step: every linear layer is a matrix-vector product and each weight byte is used
once. `m.mma.dp.async` computes `C[16x16] += A[16xK] . B[Kx16]`. With one real token it holds one operand
for sixteen row cycles of which fifteen multiply padding, so it takes at most 64 weight bytes per 17 cycles
(3.8 B/cycle/core), and the Hub kernel's weight tile arrives by a transposed word walk
(`evidence/r41/hbm_bw/BALANCE.md` section 3.5, `evidence/r41/chat/DECODE_PROFILE.md`). On the board the
three cores together move 1.88-2.00 weight bytes per cycle:

| Decode step, board, image `d6bd7770` | Qwen3-VL-2B-FP8, bucket 256 | bucket 64 | Qwen3.5-4B-FP8 |
|---|---:|---:|---:|
| Device time | 18.41 s | 11.79 s | 25.50 s |
| `w8a8_block_dynamic_fp8_matmul_kernel` | 748.7 M cycles (196 launches) | 735.8 M | 1,784.3 M (200) |
| vocabulary projection (bf16) | 216.0 M | 216.0 M | 437.0 M |
| attention | 864.6 M | 216.6 M | 72.9 M |
| linear-attention and other kernels | 11 M | 10 M | 256 M |
| launches | 564 | 564 | 724 |

(`transfers_inside_step.by_kernel` of the last decode step in run `181328-vl-full-fast3`,
`194854-vl-rec`, `173032-q35-full-fast` on the board host.)

### The R42 software on the whole model (board, 2026-11-24)

`chat.py`, Qwen3-VL-2B-FP8, full depth, `--bucket 0` (64 chosen), chunk 16, image `d6bd7770`, profile
`core-vrf-sync-v5-x8-g2c4-dp`, tree = `origin/R42` `44070eb0` plus the host-path changes of
`doc/r41_host_path.md`; answer "Paris", session check passed with bitwise-equal logits
(run `052531-r42-vl-b64`).

| Decode step, M cycles | base software | R42 software |
|---|---:|---:|
| FP8 matmul kernel (196 launches) | 735.8 | 523.0 |
| vocabulary projection | 216.0 | 145.6 |
| attention (two kernels, 28 launches each) | 216.6 | 30.8 |
| everything else | 10 | 3.4 |
| step | 1,178.7 (11.79 s) | 702.8 (7.05 s) |
| wall per step / outside the device | 12.83 s / 1.04 s | 7.85 s / 0.81 s |
| warm prefill, 20 tokens | 37.4 s | 30.5 s |

The cold start took 3,726 s of compilation instead of about 430 s: 24 "out of vector registers" failures
of pointwise kernels, each recovered by the compiler's retry. The author has not run the chat graph on R42.

Qwen3.5-4B-FP8, same tree, image and profile, `--bucket 0` (64 chosen), chunk 16, 4 new tokens; answer
"Paris", status pass; this run had no second-prompt session check
(run `063331-r42-q35`). The base column is the earlier run at bucket 256, chunk 8
(`173032-q35-full-fast`), so the "everything else" row mixes the software and the bucket; the two weight
rows do not depend on the bucket.

| Decode step, M cycles | base software, bucket 256 | R42 software, bucket 64 |
|---|---:|---:|
| FP8 matmul kernel (200 launches) | 1,784.3 | 1,265.3 |
| vocabulary projection | 437 | 310.7 |
| everything else (40 kernels) | about 330 | 167.4 |
| step | 2,564 (25.64 s) | 1,743.4 (17.43 s) |
| wall per step / outside the device | 27.07 s / 1.42 s | 19.58 s / 2.14 s |
| launches per step | 726 | 724 |

The weights are 90 % of the step. The time outside the device rose from 1.42 s to 2.14 s: the R42 binaries
are larger and a step reloads 382 code images (882 KB) where the base software reloaded 121 (193 KB). The
cold start took 5,334 s.

Projection for this model: 3.57 GB of FP8 weight bytes a step (1,784.3 M cycles at 2.00 B/cycle) at
29.6 B/cycle is 121 M cycles; the head at the same ratio is about 43 M; with the 167 M of the other kernels
the step is about 3.3 s of device time and, with the 2.1 s outside the device, 5.5 s of wall time. The
weight stream alone bounds the model at 3.57 GB / (29.6 B/cycle x 100 MHz) = 1.2 s a token on this path.
openTPU's 5.88 tokens/s for the same model with 4-bit weights is 0.17 s a token.

## What was built

**Hardware: `m.mmv.dp.async`** (MATRIX `func 0x03`, image parameter `MTX_GEMV`, capability `matrix_mv`,
profile `core-r42-gemv`). `C[m][n] += sum_k x[k] * W[m][k][n]` for sixteen output rows `m` and sixteen
lanes `n`: the activation group is the operand that is held, and every row cycle reads a fresh register of
weights (64 bytes). Row `m` still returns sixteen cycles later, so the accumulate feedback of the engine is
unchanged, and each element is the same sequence of group sums and roundings as `m.mma.dp.async`
(ISA section 9C.4): the result is bit-identical to what the existing opcode gives for a real row.

- `x`: register `Va`, the command's `K = S * G` elements being chunk `c` of it (`{mod[4], mod[9:7]}`,
  0..15), so one loaded register of activations serves up to sixteen commands;
- `W`: register `Vb + m * S + s` holds group `s` of output row `m`, 16 lanes x `G` elements in the layout of
  an `m.mma.dp` B register; `mod[1:0]` is `S` = 1, 2, 4; there is no source-free event;
- `GEMV_STREAM` (with the banked register file): the reads are issued ahead, one a cycle as the file
  accepts them, and consumed in order, instead of request, wait, consume (three cycles a row).

Files: `rtl/core/tnca_matrix.v` (the mode), `tnca_core.v`, `tnca_decoder.v`, `tnca_defs.vh`; the parameter
is threaded to `rtl/board/tnca_multicore_hbm_xo.v`. Assembler, disassembler, schema and consistency check
know the mnemonic. No resource or timing screen has been run.

**Layout: packed weights.** `Wp[nb][s][j * 16 + n] = W[nb * 16 + n][s * G + j]`: one 64-byte line is one k
group of one block of sixteen outputs. A command's weights are then whole lines in memory order and move
through the line-wide transfer engine as they are (rows of 64 bytes, line-aligned). The host packs a weight
once; the value of the product does not depend on the packing.

**Compiler: a planner at the IR level** (`compiler/python/tnca_cc/gemv.py`, `Builder.mmv_async`, code
generation in `codegen.py`). One command covers 256 outputs and one k group (1 KiB); the K sweep is a
software pipeline over three weight windows, so two loads are in flight while the matrix unit consumes a
third; the grid's x axis splits the outputs between cores. It goes through `aot.compile_aot` and a
`Session` like any kernel, so the same artifact runs on the RTL devices and would run on a board.

## Results

`tools/r42/gemv_bench.py` (E4M3 x E4M3 and BF16 x BF16, binary32 result, exact reference: every output is
compared bit for bit).

| Run | Domain | Cycles | Weight B/cycle | Bit-exact |
|---|---|---:|---:|---|
| 256 x 256, one command at a time, two groups | rtl-3c, 1 core | 9,933 | 6.6 | yes |
| 256 x 768, three-window pipeline | rtl-3c, 1 core | 19,157 | 10.3 | yes |
| 256 x 768, pipeline, streamed register reads | rtl-3c, 1 core | 17,169 | 11.45 | yes |
| 768 x 384, three programs | rtl-3c, 3 cores | 10,053 | 29.3 | yes |
| 768 x 192 BF16 x BF16 (the vocabulary projection's format), three programs | rtl-3c, 3 cores | 10,053 | 29.3 | yes |
| 768 x 2048 (a real layer's K), three programs | rtl-3c, 3 cores | 42,826 | 36.7 | yes |
| 768 x 512 with block scales (the FP8 linear layer), three programs | rtl-3c, 3 cores | 13,302 | 29.6 | yes |
| 512 x 256 with block scales (the FP8 linear layer) | rtl-1c | 21,679 | 6.0 (no line engine in this device) | yes |
| existing run-2 core suite (`make core-run2`) and `make core-mmadp` on the changed RTL | rtl | | | all pass |
| core test `t42_mmvdp`, 9 format pairs, 408 checks | rtl (behavioural, banked, banked + `MTX_VRF_REG`) | | | yes |

Where the cycles go in the pipelined single-core run (`+engtrace`, stage counters): a matrix command is 30
cycles and the engine is busy 34 % of the time; the core port holds 15.6 lines on average for 86 cycles
each (97 with three cores), so a 16-line load completes about 138 cycles after it is issued and two are in
flight. The outlets are busy 14 % of the cycles. The memory model's latency is 25, 44 and 63 cycles on the
three outlets plus up to 30 by ID; the board's is not measured here.

## The first image (linked 2026-11-24, not on a board)

The base image configuration (`d6bd7770`, three cores, 100 MHz) plus `MTX_GEMV 1`, linked by hand on the
Vivado host with the two commands and the environment of the base image's own run
(`20261106T072410Z-45ff9131`); the worktree has no commit, so the source is a tarball
(`gemv1-src.tgz`, sha256 `6baa15a8...`).

| | Base image | With `MTX_GEMV 1` | Domain |
|---|---:|---:|---|
| `tnca_core` out of context, LUTs | 211,156 | 211,906 (+750) | synthesis |
| `tnca_core` out of context, WNS at 10 ns | | +3.75 ns | synthesis |
| Link wall time | 7 h 10 min | 7 h 24 min | flow |
| Kernel clock, routed WNS | +0.111 ns | **-0.234 ns** (TNS -1,078.8 ns, 9,715 of 1,146,464 endpoints) | routed |
| `DATA_CLK` in the xclbin | 100 MHz | **97 MHz** (scaled by the flow; exit `freq-moved`) | xclbin |

The image exists (`tnca_u280.xclbin`, 79.6 MB) and is clean at 97 MHz: three per cent of device time.
It does not close at 100 MHz, and the reason is not the new datapath. Of the 9,715 failing endpoints
(one worst path each, `timing_tally.tcl` on the routed checkpoint):

| Start point | Failing endpoints | Worst slack |
|---|---:|---:|
| `reset_sync_reg[1]` of the board top (one flop, fan-out 1,571 after replication, in SLR of `X192Y190`) | 9,370 | -0.234 ns |
| transfer engine `u_txf/t_i2` to the banked register file's write stage | 130 | -0.212 ns |
| home slice pipeline (`s1_addr`, `ms_state`, `s3_index`, ...) | 141 | |
| memory-port links, mesh, load unit, core write-back | 66 | |
| matrix unit (`r_bdt`, `r_dp`) | 8 | |

The base met timing with 0.111 ns to spare, so any growth was going to cost the margin: the first thing
that gives is the synchronous reset that one flop drives into all three tiles across the SLRs. A
registered reset per tile (or per unit) removes 96 % of the failing endpoints; the remaining paths are
within 0.21 ns and are the ones a different placement moves. Not done: no second link has been run.

## Beyond the first image: what the model says (2026-11-25)

Domain: **model prediction** (the SystemC event model of this tree, configuration `cal_line` of
`evidence/r42/xfer/tlm_cfg`, "the model of the R41 run-3 image"), with one opcode added to it and three
what-ifs. Nothing here is RTL or board. Every run is checked bit for bit against the exact reference.

**The model against the RTL bench, first.** `m.mmv.dp.async` is in the model (`mtx_mv`, 30 cycles a command,
as the RTL). On the six points measured in RTL the model's cycles are 0.59-0.66 of the RTL's (256 x 768 on one
core: 10,898 against 17,169; the loads alone: 10,173 against 17,345): its line path is about 1.6 times faster
than the RTL bench's. The RTL bench's memory stand-in answers after 25, 44 and 63 cycles on ports 0, 1, 2 plus
0-30 of jitter (`LATENCY(25+p*19)`); the model has `hbm_latency_cycles` 23. With 60-70 the model reproduces the
one-core RTL figure within 5 %. Neither is a board measurement: the line latency of the card is not known, and
the tables below give both.

**Why the windowed form stops at a fifth of the port** (the author's own finding for vector loads,
evidence/r41/hbm_bw/G4_DESIGN.md sec 8.5): a line takes 50-90 cycles, so one line a cycle needs that many
lines in flight per core, and a line in flight holds a vector register of a context that names 64.

**The matrix stream** (profile `core-r42-stream`, capability `matrix_stream`; in the model, the assembler and
the compiler, and since 2026-11-26 in RTL: section "The matrix stream in RTL" below): `t.ld.async` with layout 1 (`.m`) sends its lines in issue order to the matrix
unit, and `m.mmv.dp.async.sx` takes its weights from them, one line a cycle, with 1 to 8 registers of
activations (the Vb field). A line in flight holds an engine line buffer and no register. The weights are
packed in consumption order (`pack_weights_stream`: step, k group, row), so a 256-output step is one
sequential run. Planner `tnca_cc.gemv.build_gemv_stream`, bench `gemv_bench.py --stream`.

| 768 x 2048, three cores, weight bytes per cycle (chip) | plain (the vocabulary projection's form) | block-scaled FP8 layer |
|---|---:|---:|
| Hub kernel on the board today, R42 software | 3.2 | 2.6 |
| windowed `m.mmv.dp` as linked: RTL bench | 36.7 | 29.6 (K = 512) |
| the same in the model | 61.1 | 44.5 (K = 512) |
| matrix stream | 89.9 | 76.6 |
| + stream reads do not occupy the home slice on the way back (`tl_slice_fill_occupancy` 0) | 127.4 | |
| + 128 line buffers, 64 outstanding per outlet | 142.7 | 101.9 |
| + a block's scaling overlaps the next command (`acc_read_free`: a second accumulator read port) | | 114.7 |
| the last row at a line latency like the RTL bench's (`hbm_latency_cycles` 85, 256 buffers) | 120.0 | 83.9 |
| the port: 3 x 64 B/cycle | 192 | 192 |

What binds at each step, from the model's counters: the windowed form, registers; the stream, the home slice
(each line takes a miss slot and a fill slot of a home that serves one a cycle, and every weight line read
once is installed in the cache and evicts another: a stream read wants to bypass it); then the engine's 64
line buffers; for the block-scaled layer, the sixteen-row scaling after every 128-wide block of K (issued
stage by stage across the rows it costs a quarter less than row by row; 64 % of the time the matrix unit is
busy in the best row above, so there is more to take).

**Decode step, projected** (weights: 1.38 GB FP8 + 0.47 GB head for Qwen3-VL-2B, 3.57 + 1.27 GB for
Qwen3.5-4B, from board cycles and rates; the other kernels and the time outside the device as measured on the
board with the R42 software; the range is the two line latencies):

| tokens/s | Qwen3-VL-2B | Qwen3.5-4B | domain |
|---|---:|---:|---|
| today, R42 software | 0.127 | 0.051 | board |
| windowed `m.mmv.dp` (the image being linked) | 0.56 | 0.18 | projection from the RTL bench |
| matrix stream with the three what-ifs | 0.74-0.76 | 0.24 | model |
| + the device runs a token's launches from a queue (host about 20 ms a token) | 1.8-1.9 | 0.46-0.48 | model + assumption |
| + the kernels that are not weights at a fifth of today's cycles | 3.4-4.1 | 1.15-1.35 | model + assumption |
| weights alone at the port (FP8) | 10.4 | 4.0 | arithmetic |
| openTPU, 4-bit weights, 133 MHz (published) | 12.1 (Qwen3.5-2B) | 5.88 | |

After the weight path, the time outside the device (0.8 s and 2.1 s a token: 564 and 724 launches, each with
the device idle 1.4-3 ms) and the kernels that are not weights (0.34 s and 1.67 s) are most of a token; the
two assumption rows are not yet modelled. Not explored: 4-bit weights (half the bytes), a higher clock.

## The whole model on the SystemC model (2026-11-25)

Domain: **model prediction**, the same model and configuration as above with `mtx_mv=1`, three cores,
8 GiB window; the chat driver itself (`tools/models/chat.py`, `plan_decode.py`) on backend
`systemc-tlm-grid`, Qwen3-VL-2B-FP8 at **one decoder layer** (`--layers 1`, bucket 64, the driver's
reduced-depth mode: the tokens mean nothing, the launches are the real ones). Runner: `c.sh` on the Vivado
host (transformers 5.20.2 and kernels 0.17.2 in our root filesystem there, the checkpoint copied from the
board host).

**The integration holds in the whole graph.** With `TNCA_GEMV=1` the chat passes its own status rules
(full graph, no host fallback, no host read in steady decode) and generates the same tokens as the Hub-kernel
path (38205, 13601, 13601).

| One decode step, one layer, cycles | Hub kernels (R42 software) | `TNCA_GEMV=1` | launches |
|---|---:|---:|---:|
| vocabulary projection (152,064 x 2048 bf16; fused with the final norm on the left) | 83,151,124 | 9,994,004 | 1 |
| FP8 linear layers (q, k, v, o, gate, up, down) | 16,516,980 | 1,323,938 | 7 |
| attention (two kernels) | 790,205 | 776,408 | 2 |
| argmax over the vocabulary | 741,018 | 741,115 | 1 |
| thirteen small kernels (norms, cache writes, rotary, mask, SiLU) | 227,581 | 181,947 | 13 |
| **step** | **101,426,908** | **13,017,412** | 24 |

Weight rates in the whole graph (model): 62.3 B/cycle for the projection and 38.0 for the FP8 layers
(quantisation and scaling in the kernel, layers as small as 1024 x 2048), against 7.5 and 3.0 for the Hub
kernels. The board has the Hub kernels at 3.2 and 2.6 (the model is 0.82 of the board on the whole step).

**28 layers, by multiplication** (projection and argmax once, the rest per layer; an upper bound for the
small kernels, three of which run once a step): 574.9 M cycles with the Hub kernels (board: 705 M) and
**74.6 M with the matrix-vector path** (0.75 s at 100 MHz): projection 10.0 M, FP8 37.1 M, attention
21.7 M, small kernels 5.1 M, argmax 0.7 M. The weights of a token are 2.03 GB (0.623 GB projection, 28 x
50.3 MB of FP8), not the 1.85 GB estimated above from board rates: the port bounds FP8 weights at 9.4
tokens/s.

**What is left after the weights, and what it would take** (model):

| Kernel | Now, 28 layers | Strategy | Estimate | Basis |
|---|---:|---|---:|---|
| attention | 21.7 M | at one query row both products are matrix-vector products: scores = K cache . q, output = V cache . p; the caches kept in the packed layout | **built: 1.42 M** (section below) | one-layer chat on the model; the estimate here had been about 1 M from `gemv_bench` at equivalent shapes |
| small kernels | 5.1 M | a norm of 2048 elements takes 24-37 k cycles and a cache write 27 k; not analysed | 1.7-5.1 M | assumption (a third) to none |
| argmax | 0.74 M | 4.9 cycles an element on one core; a running maximum in the projection kernel as rows leave the accumulator, or three cores | about 0.02 M | arithmetic |
| weights | 47.1 M | the matrix stream and its what-ifs (above): 142.7 and 114.7 B/cycle | 16.7 M (22 M at the RTL bench's line latency) | model |

| Qwen3-VL-2B decode, tokens/s | device, s | outside, s | tokens/s | domain |
|---|---:|---:|---:|---|
| today, R42 software | 7.05 | 0.81 | 0.127 | board |
| windowed `m.mmv.dp` image | 0.75-1.12 | 0.81 | 0.52-0.64 | model, and the model scaled by its error against the RTL bench |
| + launch plan | 0.75-1.12 | about 0.1 | 0.82-1.2 | + arithmetic on measured host costs |
| + attention on the same path (**built**; no code rewritten a token any more) | 0.51-0.76 | about 0.02 | **1.3-1.9** | model at one and three layers, same scaling |
| + matrix stream and the RMS norm kernel (**built**, RTL checked; image being linked) | 0.34-0.50 | about 0.02 | **1.9-2.8** | model at one layer (33.7 M cycles), same scaling |
| + stream reads past the home slice, 128 line buffers (not built) | 0.21-0.26 | about 0.02 | 3.6-4.3 | model what-ifs for the weights (16.7-22 M) |
| + norms at a third, argmax in the projection | 0.19-0.24 | about 0.02 | 3.8-4.8 | + assumptions |
| FP8 weights alone at the port | 0.106 | | 9.4 | arithmetic |
| openTPU Qwen3.5-2B, 4-bit weights, 133 MHz (published) | | | 12.1 | |

The rows up to and including the attention row are what is built: they need no hardware beyond the image
already linked (at its 97 MHz the device times are 3 % longer). Half the bytes
(4-bit weights, as openTPU uses) would halve the weight term of the last rows; it is a different
quantisation and is not explored here.

## Attention on the matrix-vector path (2026-11-25)

Domain: RTL simulation for the kernel, **model prediction** for cycles in the whole graph. Not on a board.

| Qwen3-VL-2B, one decode step, bucket 64 | before (`TNCA_GEMV` linear layers only) | with attention on the path | domain |
|---|---:|---:|---|
| attention of one layer: query and key norms, rotary, cache write, mask, scores, softmax, output | 845,188 cycles in 9 launches | **50,655 cycles in 1 launch** (and the position's rotary tables once a step: 1,054 cycles, 2 launches) | model, whole graph |
| the same kernel alone, three cores | | 82,378 (model: 51,907) | rtl-3c |
| launches a step, one layer | 24 | 18 | model |
| step, one layer | 13,017,412 | 12,225,222 | model |
| step, three layers (launch plan) | 65 launches | 43 launches, 15.11 M cycles | model |
| step, 28 layers (from the one- and three-layer steps: 1.42 M a layer) | 74.6 M | **50.6 M** (0.51 s at 100 MHz) | model |
| code of a three-layer step's kernels | 26 kernels, 173 KB: 83 KB rewritten a token | 19 kernels, 110 KB: fits the 128 KiB store, **none rewritten** | model |
| tokens of the one-layer chat | 38205, 13601, 13601 | the same | model |

**What it is.** With one query row both products of attention are matrix-vector products: the scores are
the key cache against the query, the output is the value cache, transposed, against the probabilities. The
caches are kept packed the way the weights are (`AttentionPlan`, `compiler/python/tnca_cc/gemv.py`): for the
keys, line (t // 16, d // 2) holds K[t][d]; for the values, line (d // 16, t // 2) holds V[t][d]. A new row
of values is eight half lines (plain stores); a new row of keys is 128 halfwords scattered over 64 lines
(`v.st.scatter.h`, eight of them). `build_attention` is one grid kernel for a layer: per key/value head it
normalises the key (RMS norm, times the norm's weight) and rotates it by the position, writes the row into
the model's cache and both packed caches, does the same for the head's two queries, then per head runs the
scores on the matrix unit, their softmax in the vector unit (binary32, positions past the token set to
-inf), and the output on the matrix unit. The eight key/value heads are split 3/3/2 between the cores, and a
core reads only the cache rows of its own heads, so no core waits for another's stores.

The work follows the token's position, not the cache size: only the 256-position steps of the scores and the
64-position bodies of the output sweep that hold positions up to the token are run.

| One layer, three cores, cycles (model) | bucket 64 | bucket 256 | bucket 1024 |
|---|---:|---:|---:|
| token at position 9 / 40 / 255 | 52,135 | 56,394 | 94,468 |
| token at position 64 / 200 / 300 | | 68,989 / 94,792 | 135,668 |

**Integration** (`python/tnca/gemv_attention.py`, `tools/models/qwen_fp8_lib.py`). A custom operator,
`tnca_gemv::attention`, one launch; `install_gemv_attention` replaces the forward of `Qwen3VLTextAttention`
for one row on the device: the three projections as before (already on this path), then the operator. The
packed caches are extra buffers beside each layer of the `StaticCache`
(`make_cache(..., packed_attention=True)`; 0.77 MB a layer at bucket 64, 6 MB at 1024). A prefill of several
rows keeps the original kernels and writes only the model's caches, so the packed ones are then stale: the
chat session keeps a flag on the cache (set by every prefill, reset, rewind and restore) and runs
`build_attention_pack` (one launch a layer, about 2,400 cycles a row in the model) before the next
token-by-token step. `TNCA_GEMV_LAYERS` now takes a comma-separated subset of `fp8`, `head`, `attention`
(`all`, the default, is the three; `linear` is the former `all`).

**Checked.**

- Kernel, `tools/r42/gemv_attention_bench.py`: the packed caches after the pack kernel and after each step
  bit for bit; the normalised and rotated queries and key against binary64 (0 of 3,072 elements differ); the
  output of the last head of each core bit for bit from the probabilities it left in memory (the oracle of
  ISA sec 9C.4); every head within 0.2 % relative L2 of binary64 (the probabilities are rounded to
  bfloat16). Passed on rtl-1c (4 heads, including a step across a sweep-body boundary), on rtl-3c at the
  model's shape (16 heads of 128) at bucket 64 and at bucket 256 across a body boundary (positions 63 and
  64: 87,794 and 107,250 cycles, the model 56,101 and 68,989), and on the model at buckets 32, 64, 96, 256
  and 1024 including positions 0, 63/64 and 255/256.
- Whole graph, one layer on the model: status pass (full graph, no host fallback, no host read in steady
  decode), the tokens of the original path.
- Not bit-identical to the original attention kernels, by construction: this kernel keeps the scores in
  binary32 until the softmax. The logits of the two paths differ by 1.4 % and 2.0 % relative L2 at the two
  decode steps; against the CPU reference of the same one-layer model the original path is at 2.35 % and
  3.24 % and this one at 2.36 % and 3.27 % (the chat's fixed limit is 5 %). The position is the one the
  model uses: the launch that advances a layer's length is queued after the layer's attention.

**With the launch plan** (`plan_decode.py --compare`, one and three layers on the model): the tokens of
the planned passes equal the ordinary path's; 19 and 43 launches a pass, so 12 a layer and about 343 at 28
layers (565 before). The attention kernel is 13 KB of code where the kernels it replaces were the largest of
the step (the cache write alone 56 KB), so the step's code is 102 KB at one layer and 110 KB at three, under
the 128 KiB store, and a pass writes no code. The time outside the device is then the launches themselves,
about 0.01-0.02 s a token by the measured unit costs (it was about 0.1 s with 96 KB of code rewritten a
token). This holds at 28 layers if the middle layers reuse the three-layer step's kernels, as assumed for the
layout before.

**Where a 28-layer step is now** (model, by multiplication from the one-layer step, 51.1 M; 50.6 M from
the two measured depths): projection 9.99 M, FP8 layers 37.14 M, attention 1.42 M (was 21.7 M), small
kernels 1.79 M (was 5.1 M: the key norm, cache write and mask kernels are gone), argmax 0.74 M. What is left besides the weights is the two RMS norms of a layer
(24-30 k cycles each for 2,048 elements, 1.5 M a token) and the argmax.

**Not done.** Qwen3.5 (its attention class is not in `GEMV_ATTENTION_CLASSES`; its linear-attention layers
are a different operator). A pack that copies only the rows written since the last one. The attention
kernel processes a head at about 24 cycles a matrix command, the windowed weight path's rate; the matrix
stream would lift it with the linear layers.

## The matrix stream in RTL, and the RMS norm (2026-11-26)

Domain: RTL simulation for the kernels, **model prediction** for cycles in the whole graph, out-of-context
synthesis for the resource and timing screen. Not on a board; the image is being linked.

| | Before | Now | Domain |
|---|---:|---:|---|
| 768 x 2048 E4M3, three cores, weight bytes per cycle | 36.7 (windowed) | **65.6** (23,975 cycles, bit-exact) | rtl-3c |
| the same with block scales (the FP8 layer's form) | 29.6 (K = 512) | **58.3** (26,963 cycles, bit-exact) | rtl-3c |
| 256 x 512 on one core | 11.45 | **30.3** (4,325 cycles, bit-exact) | rtl-3c, 1 core |
| the model on the same three points | | 89.9, 75.3, 53.9: its cycles are 0.73, 0.77, 0.56 of the RTL's | model |
| the model's linear kernels on the stream (FP8 1280 x 256 in an uneven split, bf16 768 x 512) | | every output equal to the reference | rtl-3c |
| RMS norm of 2048 bfloat16, one launch | 24-37 k cycles (compiled reduction) | **8,027** (model 6,421), 0 of 2,048 elements differ | rtl-3c |
| one decode step, one layer (bucket 64) | 12,225,222 cycles, 18 launches | **9,874,962**, 21 launches, same tokens, status pass | model |
| `tnca_core` out of context: LUTs / flip-flops / WNS at 10 ns | 211,906 / 63,594 / +3.75 ns | 212,004 / 64,109 / +3.752 ns | synthesis |

**The stream, as built** (image parameter `MTX_GEMV 2`, capability `matrix_stream`, profile
`core-r42-stream`; sim image `tools/r42/images/r42_stream_sim.tcl`):

- `rtl/core/tnca_tensor.v` (`MTX_STREAM`): a load with layout 1 (`t.ld.async....m`, `mod[4:3] = 1`) has no
  window. Its lines take line buffers like any line load; the buffers' numbers go into a queue in issue order,
  and the oldest line, once it is back, moves to one output register (`ms_valid`, `ms_data`, `ms_take`). The
  command completes when its last line has left the buffers. It must be a load of whole lines inside its
  tensor, not transposed and not predicated off; anything else is refused before any access (illegal
  instruction or descriptor fault). The box is bounded by the block dimensions (256 each), not by a window.
- `rtl/core/tnca_matrix.v` (`GEMV >= 2`): `m.mmv.dp.async` with `mod[1:0] = 3`. The Vb field counts the
  registers of x (1 to 8, sixteen k groups each), read into the activation buffer first; then one row cycle
  for each line of the stream, group outer and row inner, which is the order the windowed form already used.
  The arithmetic is the windowed form's: only the source of a row cycle's 64 bytes differs.
- `tnca_decoder.v` lets layout 1 through on a load and the count through as the Vb field; `tnca_core.v`
  refuses the stream form where the image does not have it.
- `MTX_GEMV` is one parameter with two levels, so nothing new is threaded through the tile and board tops.

Compiler and host: `tnca_cc.gemv.build_linear` takes a `StreamPlan` (`stream_plan(n, k, dtype)`: one command
per 128-wide block for the FP8 layer, eight registers of x for bfloat16); the runtime block carries a second
pair of staging-area maps with a command's box. `TNCA_GEMV_STREAM=1` makes `tnca.gemv_linear` pack weights in
the stream's order and build the `_sx` kernels (profile `core-r42-stream` by default). The attention kernel
keeps the windowed form: its matrices are the caches, a few lines each.

**The RMS norm** (`tnca_cc.gemv.build_rms_norm`, `tnca.gemv_norm`, operator `tnca_gemv::rms_norm`,
`TNCA_GEMV_LAYERS` name `norm`, on by default): `install_gemv_norm` replaces the forward of
`Qwen3VLTextRMSNorm` for one row as wide as its weight. The first version read the row with vector loads and
took 19,397 cycles in the model: a vector load is about 38 cycles and one or two are in flight. The kernel now
moves x, w and out as whole lines through the transfer engine (windows of eight lines) and works a line's two
halves of the lanes as two vectors (bfloat16 is the upper half of binary32, so the even elements are
`lane << 16` and the odd ones `lane & 0xffff0000`). The kernel writes the three bases of a launch into
TensorMaps kept on the device. Tensors of the torch device start on 64-byte lines, which is the line path;
at another address the engine walks words and the result is the same (18,888 cycles at an offset of 8,
rtl-3c). The residual additions that the compiled norm used to carry are now three small kernels of their
own (7,037 cycles together at one layer), hence 21 launches.

**One decode step at one layer, by kernel** (model; `out/w6` against `out/w5`):

| Kernel | Before | Now |
|---|---:|---:|
| vocabulary projection | 9,992,635 | 8,227,830 (75.7 B/cycle) |
| FP8 linear layers (7 launches) | 1,326,499 | 806,747 |
| argmax | 741,084 | 741,081 |
| attention | 50,655 | 50,488 |
| norms and the residual additions | 91,318 | 25,833 |
| rotary tables, SiLU, the rest | 23,031 | 22,983 |

28 layers by multiplication: **33.7 M cycles** (projection 8.23 M, FP8 22.6 M, attention 1.41 M, argmax
0.74 M, norms and small kernels 0.75 M), 0.34 s at 100 MHz, against 50.6 M before.

**The launch plan with it** (`plan_decode.py --compare` on the model, `out/p5` at one layer and `out/p6` at
three): the planned passes give the same tokens as the ordinary path at both depths. A pass is 22 and 50
launches (14 a layer, so about 400 at 28 layers against 343: the residual additions), and the step's code is
16 kernels and 91.8 KB at both depths (the same kernel set; it was 109.8 KB with the compiled norms), so no
code is rewritten per token. The device time of a steady step is 0.0988 s and 0.1164 s: 8.8 ms a layer,
**0.336 s at 28 layers**, the figure of the multiplication.

**What binds now** (the model's counters, as in the what-ifs above): the home slice. A stream line still
takes a miss slot and a fill slot of a home that serves one line a cycle, and is installed in the cache it
will never be read from again. That is why the projection gains 18 % and the FP8 layers 39 %, not the 2.3
times of the what-if rows: those rows also had the bypass of the home slice and 128 line buffers, which are
not built. The norm kernel spends most of its 6.4 k cycles waiting for one command at a time (eight round
trips of about 250 cycles for loads and stores); issuing the next window's loads under the current one's
arithmetic would bring it near 2 k, 0.25 M cycles a token.

**The image.** Source snapshot `gemv2-src.tgz` (sha256 `e82a5508...`), configuration = the first image's with
`MTX_GEMV 2`, same two commands; started 2026-11-25 16:14 UTC on the Vivado host (`gemv2/`). It also carries
a three-stage registered reset in the board top (`rtl/board/tnca_multicore_hbm_xo.v`), aimed at the 9,370
endpoints of the first link that failed from the one reset flop. Whether it closes at 100 MHz is not known
until the link ends.

**Checks.** `tools/r42/gemv_bench.py --stream` on rtl-3c (the four rows above and 768 x 256 bfloat16);
`gemv_linear_bench.py --stream`; `gemv_norm_bench.py` on the model and rtl-3c at offsets 0 and 8 and two
input scales; unit tests `tnca.test_gemv_attention_cpu` (nine: the stream kernels compile, the host packing
equals `pack_weights_stream`, the norm compiles in under 800 words); the one-layer chat on the model.

## The stream against a memory like the board's (RTL bench, 2026-11-26)

Domain: RTL simulation, three-core bench. Not a board: the card's line latency is still not measured.

The bench's memory stand-in (`tb/common/tnca_axi_line_model.v`) is a stress model: it answers after 25, 44 and
63 cycles on the three ports plus up to 30 by ID, and its address channel is ready only 69 % of the cycles
(`m_arready <= draw > 30`). Every RTL figure above was taken against it. Four bench parameters now set it
(defaults unchanged: `TB_AXI_LATENCY`, `TB_AXI_LATENCY_STEP`, `TB_AXI_JITTER`, `TB_AXI_AR_READY_ABOVE`;
image variants `tools/r42/images/r42_stream_sim_lat*.tcl`).

| 768 x 2048 E4M3 on the stream, three cores, weight bytes per cycle (all bit-exact) | plain | block-scaled |
|---|---:|---:|
| the bench as it was | 65.6 | 58.3 |
| 23 cycles on every port, no jitter, the bench's address stalls kept | 108.3 | 81.0 |
| 40 cycles, address stalls kept | 98.4 | |
| **23 cycles, address channel always ready** | **133.1** | **95.6** |
| 40 cycles, always ready | 118.3 | |
| 23 cycles, always ready, 128 line buffers a core (`LINE_SLOTS 128`) | 134.5 | |
| 23 cycles, always ready, activations loaded a command ahead | 133.8 | |
| one core alone, 256 x 2048, 23 cycles, always ready | 59.2 (92 % of its port) | |
| the port: 3 x 64 | 192 | 192 |

What this says:

- The earlier 65.6 was the bench's slowest port: 32 outstanding reads over 78 cycles, with the stream taking
  lines in order. With a memory that answers in 23 cycles and takes an address every cycle the same RTL moves
  133 bytes a cycle, which is more than the model predicted for the stream (89.9).
- One core alone runs at 92 % of its port: a 1,024-line command takes 1,046 cycles. With three cores each
  falls to about 0.70 line a cycle. It is not the address channel, not the line buffers (128 change nothing)
  and not visible backpressure (the request, home and memory stalls are near zero); a three-core command
  takes about 1,430 cycles, of which the walk of its weight load is 1,220. Where the three cores hold one
  another back was not located here; the next section locates it.
- The home slice is not what binds. In `tnca_home_pipe.v` a read miss's allocation (no response, no data
  write) and the fill unit run in the same cycle; the model charges both to one server
  (`tl_slice_fill_occupancy 1`), so its "stream reads past the home slice" what-if (89.9 to 127.4) mostly
  removed a cost the RTL does not have. That change is not built and should not be built on this evidence.
- `tnca_core.v` now keeps the line LSU at seven tag bits (`LTAG_W`), so `LINE_SLOTS 128` gives the transfer
  engine 128 buffers; it brought nothing here and is not in the image being linked.
- A trap in the planner, found and fixed: a transfer issued between a weight load and its matrix command
  deadlocks (the core waits for the engine's walk, the walk for the matrix unit, the matrix command is never
  issued). Activations go before the weights in program order, always.

If the card's memory behaves like the fourth row, a decode step is about 24 M cycles (projection 4.7 M, FP8
layers about 16 M, the rest 3 M): about 4 tokens/s. That is an RTL figure under an assumed latency; the
model's 33.6 M and the old bench's scaling stand beside it until the card's `R_AXI_LAT / R_AXI_RD` is read.

## Three cores at the port: what held them, and the third image (2026-11-26)

Domain: RTL simulation, three-core bench, memory answering in 23 cycles with its address channel always
ready (the fourth row above) unless a row says otherwise. Not a board.

**The stream image is linked and is not on a board.** `gemv2` (`MTX_GEMV 2`) linked in 7 h 25 min at
**95 MHz** (WNS -0.445 ns at 10 ns, 3,735 failing endpoints; xclbin sha256 `76a9917e...`). 1,647 of them start
at the top reset register, whose replicas sit in SLR0 while their loads are in SLR1 and SLR2 (10.2 ns of
routing, no logic: the two-stage pipeline in the board top did not move them); the others are real paths at
-0.3 to -0.44 ns: the home pipe's arbiter into its tag read (tile 0, 16 levels), the hybrid LSU's command into
its slow unit (tile 1, 17 levels), the matrix unit into the register file's valid read (tile 1, 22 levels). The
image and the software are staged on the card host; the card was not programmed, because another account had
jobs queued for it (see "What it does not do yet").

**Why three cores ran at 0.7 of a line a cycle each.** Counters in the bench (`tb/fpga/
tnca_multicore_board_regs.v`, `g_stage_stream`, printed as `ENG P` lines and kept by `--engtrace`) split the
cycles of a stream walk into a line issued, no free line buffer and port not ready, and count the cycles the
stream's head is still in flight while later lines have arrived. One core alone: 8,273 walk cycles for 8,192
lines, the matrix unit starved 22 cycles. Three cores: 10,243 to 11,154 walk cycles, the head late for about
2,000 of them with 28 later lines waiting behind it on average, and the line buffers full for 1,200 to 1,900.
The stream is consumed in order at one line a cycle, so a late head is never made up. Two causes:

1. `tnca_home_pipe` picked the next memory read to issue and the next returned line to fill by **lowest MSHR
   index**, so a line in a high MSHR waited behind every later one while the slice was busy.
2. The home of a line is `(xor of the line number's bytes) mod 3`. Over consecutive lines that is not a
   rotation: where the low byte meets a set bit of the fold, two lines running go to one slice. Three in-order
   streams then pile on a slice two requests at a time, its router port and the middle tile's injection queue
   back up, and the heads arrive late.

| 768 x 2048 E4M3 on the stream, three cores (all bit-exact) | bytes/cycle | block-scaled |
|---|---:|---:|
| the stream image as linked (`HOME_LINE_PIPE 2`) | 133.8 | 95.2 |
| reads and fills in arrival order (`HOME_LINE_PIPE 3`, `tnca_home_pipe` `MSHR_FIFO`) | 145.9 | 102.6 |
| the same with 128 line buffers a core | 140.0 | |
| **arrival order and home = line number mod 3 (`HOME_HASH 1`)** | **177.4** | **110.3** |
| the same, bfloat16 768 x 512 | 173.5 | |
| tried and dropped: each program's weights on its own tile's slice (lines three apart) | 177.3 | 110.1 |
| tried and dropped: a hash stepping by 2 at every fourth line (no stride stays on one slice) | 148.9 | 101.1 |
| every core on its own slice only (an experiment, not a design: 178.5 is what locality could give) | 178.5 | |
| the port: 3 x 64 | 192 | 192 |

- With the rotation, three cores run at 92 % of the port, the same as one core alone. The gain is the
  rotation, not locality: the weights laid out so that a program reads only its own tile's slice and nothing
  crosses the mesh gave 177.3 against 177.4, so that layout (a per-program TensorMap of every third line, and
  the host packing for it) was taken out again. 128 line buffers lose: more requests in flight, more waiting
  at the middle tile's router.
- The cost of `HOME_HASH 1`: a fixed stride of a multiple of three lines stays on one slice (a transposed
  load down a tensor whose rows are 192, 384, ... bytes apart; the 6144-wide intermediate of this model is
  96 lines a row in FP8 and 192 in bfloat16). Placement only, never what a line holds. The hash that avoids
  it (second "dropped" row) gives up most of the gain, because every fourth step is irregular. The kernel
  prefill uses was run on RTL with both home functions and is not slower with this one (see "The prefill
  kernel under the new home function" below); the 6144-wide shape itself and a board are not run.
- The block-scaled layer is now held by its scaling, not by memory: of 14,254 cycles the matrix unit waits
  about 4,200 for the kernel to scale the sixteen row sums of each block (sixteen accumulator reads and 48
  vector operations a command, about 260 cycles against 512 of products). An accumulator read that does not
  wait for the matrix unit (the planner's `overlap`) is the next change; it is not built.
- `TILE_RESET_STAGES 2`: each tile registers its own copy of the reset twice and fans the last register out
  itself (`tnca_tile.v`), so the long reset net has one load a tile. Same cycles, bit-exact (11,753). As first
  written it did the opposite on the card (the third image, below).
- Checked: `tools/r41/g4_home_pipe_tests.py --fill-chain 1 --mshr-fifo 1` 189 of 189; the three options
  together (`tools/r42/images/r42_stream3_sim*.tcl`) on the bench's stress memory and on the 23-cycle memory
  (table below); the core regression (`make core-run2 core-mmadp`: 95 pass, `t42_mmvdp` at `MTX_GEMV` 1 and
  2); elaboration of the board top at the image parameters. The image (`gemv3`) is the stream image with these
  three options (link `gemv3`, source sha256 `829d6276...`).

| the three options together | cycles | result |
|---|---:|---|
| 768 x 2048 E4M3, 23-cycle memory | 8,868 (177.4 B/cycle) | bit-exact |
| the same on the bench's stress memory (65.6 before) | 21,675 (72.6) | bit-exact |
| block-scaled, stress memory (58.3 before) | 25,677 (61.3) | bit-exact |
| linear kernel FP8 1280 x 256, stress memory | 9,618 | product exact, 0 mismatches |
| linear kernel bfloat16 768 x 512, stress memory (15,607 before) | 14,335 | product exact, 0 mismatches |

If the card's memory behaves like the 23-cycle row, a decode step is about 20 M cycles (projection 623 MB at
177 = 3.5 M, FP8 layers 1.41 GB at 110 plus their quantisation = about 13.8 M, the rest 3 M): about 5
tokens/s at 100 MHz, against 24 M for the image as linked. With overlapped scaling the FP8 layers would
approach the plain rate and the step 16 M. These are RTL figures under an assumed latency, as before.

### The third image linked at 91 MHz: the tiles' reset registers had become one

`gemv3` (xclbin sha256 `08f598d1...`, UUID `ccaa9bb0-...`): kernel clock 91 MHz (scaled 91.9), `hbm_aclk` 426
MHz, WNS -0.879 ns, 14,798 failing endpoints; the stream image had 3,735 at -0.445. Unlike the stream image,
which placed at +0.004 ns and lost in the route, this one was already at -0.98 ns after placement.

- The three tiles' reset pipes are the same function of the same net, and synthesis kept one of them (the
  synthesized netlist holds one `g_tile_reset.pipe_reg[0]` and one `[1]`, tile 2's, in SLR2). Its replicas
  drove tiles 0 and 1 across one and two SLR boundaries: about 950 endpoints at 10 ns of route and no logic.
- The worst group (8,557 endpoints, -0.879 ns) is a tile-0 path that leaves SLR0 and comes back: line engine
  `ls_v` -> `tile_idle` -> `tile_launch` (SLR0) -> a LUT2 that folds the launch into a reset, placed beside
  the one reset pipe in SLR2 (3.0 ns there, 3.0 ns back) -> the engine's clock enables. Eleven levels, 0.9 ns
  of logic, 9.8 ns of route.
- The top reset register still reaches the memory outlets' adapters directly: 2,100 endpoints, SLR1 to
  SLR0, 10.5 ns of route. The stream image's reset failures were of this kind.
- Beneath these, logic paths of their own remain (hybrid LSU `fast/done` -> `out_vector`, 24 to 25 levels,
  about 1,100 endpoints; home pipe `s1_addr` -> `ms_addr`, 20 levels; outlet link read pointer -> adapter
  address, 10 levels and 9.6 ns of route; the matrix unit into its products, 19 to 21 levels). How many of
  them are the placement's answer to the reset is not known until an image without it is placed.

The fix (`gemv4`):
`dont_touch` on the tile's reset pipe so that each tile keeps its own, and the same pipe for each memory
outlet's link and adapter under the same parameter (`tnca_multicore_axi.v`), which leave reset in the tiles'
cycle. Bench with it: 768 x 2048 on the 23-cycle memory 8,868 cycles, as before; on the stress memory the
block-scaled case 25,705 (25,677 before) and the bfloat16 linear kernel 14,372 (14,335); all exact. A second
run of the block-scaled case on the same RTL gave 25,527: the stress-memory bench is not the same cycle for
cycle from run to run (0.7 % here), so its figures carry that much and the 23-cycle memory is the one that
repeats. The synthesized netlist of `gemv4` holds three tile pipes and three outlet pipes.

**`gemv4` met 100 MHz**: WNS +0.016 ns, no failing endpoint, `hbm_aclk` 450 MHz, linked in 5 h 07 min
(2026-11-26 16:28 UTC; xclbin sha256 `3388a352...`, UUID `96ab9850-...`). The logic paths listed above did not
need a change of their own: they were the placement's answer to the reset. It is the image to board; at 100 MHz
the pilot's own driver accepts it too.

## On the board (2026-11-29)

Domain: **board**, U280, image `gemv4` (UUID `96ab9850-...`, kernel clock counter 100 MHz), software
tree `tree-decode-tps-20261126`, kernels of profile `core-vrf-sync-v5-x8-g2c4-dp` on the machine
`core-r42-stream` (`TNCA_SESSION_PROFILE`, backend `image_profile`), `TNCA_GEMV=1 TNCA_GEMV_STREAM=1`. The
card had been idle 902 s with no client; it held another account's image (`ecc542e9-...`, 300 MHz), which
cannot be restored from here. The runs are kept on the card host.

| Qwen3-VL-2B-FP8, bucket 64, chunk 16 | base image, R42 software (2026-11-24) | `gemv4` (`184351-full`) |
|---|---:|---:|
| answer, status | "Paris", pass | "Paris", pass |
| decode step, device | 702.8 M cycles (7.05 s) | **105.2 M cycles (1.05 s)** |
| decode step, wall / outside the device | 7.85 s / 0.81 s | 1.63 s / 0.57 s (409 launches) |
| decode tokens/s, wall | 0.127 | **0.61** |
| FP8 linear layers | 523.0 M (Hub kernel, 196 launches) | 67.8 M (196 launches) |
| vocabulary projection | 145.6 M | 31.8 M |
| attention | 30.8 M | 3.9 M (28 launches) |
| argmax / norms / the rest | 3.4 M together | 0.7 M / 0.4 M / 0.5 M |
| prefill of the 20-token prompt as its own step | 30.5 s wall (warm) | 2,010 M cycles (20.1 s), 32.7 s wall; Hub FP8 kernel 1,802 M |

One layer (`173221-l1`): pass, the tokens of the model run `out/p5`, 35.0 M cycles a step (the projection
alone 31.5 M). Every chat start took about 46 minutes before the first token, with warm caches as well: a
set of pointwise kernels is refused ("a block wider than 128 lanes") and retried, and a refusal is not cached.

**The projection of 20 M cycles a step was wrong by five, in the memory.** The kernels alone on the card
(`hostopt/kb.sh`: `gemv_linear_bench.py` with the board backend; `hostopt/kb2.py`: the FP8 kernel with a
chosen weight layout; all results bit-exact):

| FP8 linear kernel, three programs unless said | weight B/cycle |
|---|---:|
| RTL bench, memory answering in 23 cycles, 768 x 2048 (`out/x1`; bfloat16 `out/x2`: 105.4) | 45.7 |
| card, packed layout, 768 x 2048 (eight runs) | 15.6-18.9 |
| card, packed layout, 1536 / 3072 x 2048, 6144 x 512 | 19.6 / 20.9 / 21.4 |
| card, bfloat16 768 x 2048 | 18.2-20.8 |
| outstanding reads an outlet 16 / 8 / 4 / 1 (of 32) | 16.6 / 17.1 / 15.4 / 5.6 |
| one outlet instead of three | 11.3 |
| one program (one core) | 24.0; with 2 / 1 outstanding 9.6 / 5.4 |

With one read outstanding a line takes about 35 cycles to come back, close to the bench's 23; what the bench
did not have is a limit on throughput. The link's block design shows each outlet entering HBM at one port
(`S01_AXI -> SAXI_12`, `S02 -> SAXI_14`, `S03 -> SAXI_16`; the host at `SAXI_18`) and reaching the 32
pseudo-channels through the HBM core's own switch; `tnca_line_axi` stripes 4 KiB pages over the channels
(channel = page number mod 32). Laying the same weights out differently (the TensorMap is affine, so a
layout is a choice of strides):

| layout of the weights, 768 x 2048, three programs | B/cycle |
|---|---:|
| packed (the channel changes every 64 lines, three programs interleaved at every outlet) | 16.8-18.1 |
| every k group on one channel, all programs the same channel (group stride 128 KiB; sparse) | 32.7-33.8 |
| the same at 1536 / 3072 x 2048 and 6144 x 512 | 43 / 47 / 52-53 |
| every program on its own fixed channel | 13.6-17.7 |
| the channel changing every k group (group stride 4 or 8 KiB) | 15.6-16.9 |
| one program on one channel, whichever (0, 12, 16, 28) | 24.2-24.5 (packed: 24.0) |
| **every program's lines through its own outlet** (line = program mod 3: row stride three lines, the steps one line apart; dense) | **33.9-34.0**; 768 x 8192: 34.2 (packed 16.9-18.4, one channel 33.6-35.2) |

So an outlet is fast only while the reads it has in flight go to one channel, and the home function of the
third image (line mod 3) hands every outlet the lines of all three programs. The per-program layout that
was tried and taken out on 2026-11-26, because the bench showed 177.3 against 177.4, is what the card wants:
it doubles the rate with no change to the image. `kb2.py` gets it from the strides, which only works at one
output step a program; the kernels have had it since the second session of the day (next section).

The bench's memory as it was (`tb/common/tnca_axi_line_model.v`, a fixed latency, always ready, any number
in flight) should not be used to project a memory-bound kernel onto this card; since 2026-11-30 it has the
card's behaviour as options (`tools/r42/images/r42_stream3_sim_card.tcl`, section "The memory stand-in
calibrated to the card").

**The launch plan on the card** (`193936-plan`, `plan_decode.py --compare`, 12 tokens, its first run on
hardware): eight passes of 410 launches in one task, tokens equal to the ordinary path's ("Paris", end of
turn, then the steps past it). A step takes **1.083 s of wall time, 1.043 s of it on the device and 0.040 s
outside** (the ordinary path in the same run: 1.565 s, 1.047 s on the device); 17 kernels, 92.9 KB of code,
none rewritten per token. That is **0.92 tokens/s** against 0.64 the ordinary way and 0.127 before this work.

After the runs the card holds the harness's base image again (`e629d274-...`, counters 100 MHz, 04:27 HKT)
and the lease is free.

### Each core's lines through its own outlet, in the kernels (2026-11-29, second session)

Domain: **board** unless said. The layout is now the stream plan's (`StreamPlan(outlets=3)`,
`TNCA_GEMV_OUTLETS=3` for a model): a step's lines are three lines apart, two steps start `step_lines`
apart (the lines of a step, raised to the next number prime to three), so every line of step s leaves by
outlet (s * step_lines) mod 3; the programs take the steps in rotation (program p the steps p, p + 3, ...)
instead of in runs. The three programs' lines interleave, so the weights grow by at most two steps (1.08x
at 24 steps, 1.25x at 8, 1.5x at 4; 1.003x for the vocabulary projection). Software only: the host places
the lines (`place_stream`), the TensorMap takes the strides, the step loop takes a stride. Layers of fewer
than three steps keep the packed layout.

Checked on the three-core RTL bench first (`out/o1`-`o4`, the fourth image's options, bit-exact: FP8
1280 x 256 and 768 x 768, bfloat16 1024 x 512, and `gemv_model_check.py` through `tnca.gemv_linear`). The
simulated memory shows no gain, as before (50.1 B/cycle at 1280 x 256).

| linear kernel on the card, three programs, the model's shapes (`hostopt/kb3.sh`, all bit-exact) | packed, cycles (B/cycle) | own outlet, cycles (B/cycle) | |
|---|---:|---:|---:|
| FP8 768 x 2048 | 95,206 (16.5) | 49,512 (31.8) | 1.92x |
| FP8 2048 x 2048 (query, output projection) | 224,458 (18.7) | 100,172 (41.9) | 2.24x |
| FP8 1024 x 2048 (key, value: four steps, so one program takes two) | 109,344 (19.2) | 70,514 (29.7) | 1.55x |
| FP8 2048 x 6144 (down projection) | 622,757 (20.2) | 299,781 (42.0) | 2.08x |
| FP8 6144 x 2048 (gate, up projection) | 595,813 (21.1) | 255,148 (49.3) | 2.34x |
| bfloat16 4096 x 2048 (a slice of the vocabulary projection) | 812,929 (20.6) | 247,409 (67.8) | 3.29x |

**The whole model** (`152517-plan3`: `plan_decode.py --compare`, `TNCA_GEMV_OUTLETS=3`, 12 tokens; the
twelve tokens of `193936-plan`, "Paris" first):

| a decode step, Qwen3-VL-2B-FP8, bucket 64 | packed layout (`193936-plan`; by kernel `184351-full`) | own outlet (`152517-plan3`) |
|---|---:|---:|
| device | 104.3 M cycles (1.043 s) | **43.95 M cycles (0.440 s)** |
| wall from the launch plan / outside the device | 1.083 s / 0.040 s | **0.481 s** / 0.041 s |
| tokens/s from the launch plan | 0.92 | **2.08** |
| wall the ordinary way (409 launches) | 1.565 s (0.64 tokens/s) | 1.017 s (0.98 tokens/s) |
| FP8 linear layers, 196 launches | 67.8 M | 30.6 M (6144 x 2048: 13.4, 2048 x 6144: 7.8, 2048 x 2048: 5.5, 1024 x 2048: 3.9) |
| vocabulary projection (bfloat16 152064 x 2048) | 31.8 M | 7.8 M |
| attention / argmax / norms / the rest | 3.9 / 0.7 / 0.4 / 0.5 M | 3.9 / 0.7 / 0.4 / 0.5 M |

Prefill is not on this path and was not measured again (the run's start, compile included, took 50 minutes
as before).

**What binds after the layout.** At fewer reads in flight an outlet (`KB_OUTSTANDING`, 2048 x 2048, own
outlet): bfloat16 61.7 B/cycle at 32, 65.3 at 16, 39.6 at 8 (eight reads over a 39-cycle line); FP8 41.7 at
16 (41.9 at 32), 28.2 at 8. So sixteen reads an outlet are enough and more change nothing: the link's
SmartConnect holds no more than sixteen (next section). Both kernels are still held by the memory path. The
first reading of these numbers, on the day, said the FP8 kernel had reached the bench's figure (45.7 B/cycle
at 768 x 2048) and was held by its own block scaling; that compared two shapes. Like for like, the bench with
its unlimited memory takes 47,035 cycles at 1024 x 2048, 62,232 at 2048 x 2048 and 134,767 at 6144 x 2048,
against the card's 70,514, 100,172 and 255,148: the card needs 1.5, 1.6 and 1.9 times the cycles. The FP8
layers are 70 % of the step that is left.

After the runs the card holds the harness's base image again (`e629d274-...`, 00:27 HKT on 2026-11-30) and
the lease is free; before them it held another account's image (`9e60eed3-...`, 300 MHz; idle 902 s, no
client), which cannot be restored from here. 76 minutes on the card, 52 of them the model run.

## The memory stand-in calibrated to the card (2026-11-30)

Domain: **rtl-3c** (the three-core bench with the fourth image's options) fitted to **board** figures of the
section above; the SmartConnect figures are a simulation of the link's own netlist. No card time was used.

### What the link built

Every memory outlet reaches its HBM port through a SmartConnect (512-bit AXI4 at the kernel clock to 256-bit
AXI3 at the HBM clock, 450 MHz) and a register slice. The link's block design
(`.../bd/ulp/ip/ulp_hmss_0_0/bd_0/bd_85ad.bd`) gives the kernel's interfaces `NUM_READ_OUTSTANDING 2` and
`NUM_READ_THREADS 1`: `flow/fpga/package_xo.tcl` sets neither, and 2 and 1 are the packaging defaults. The
SmartConnect built from that has **no ID signals on its HBM side** (the thirty-two IDs of an outlet become one
thread), so HBM answers a port's reads in request order.

The SmartConnect alone (`tools/r42/hbm_path/tb_sc.sv`: the link's netlist of `interconnect1_12`, a read
generator like `tnca_line_axi` at 100 MHz, a responder that takes every address at once and answers in order
after D cycles of the HBM clock):

| SmartConnect, full-line reads | lines a kernel cycle | round trip, kernel cycles |
|---|---:|---:|
| as linked, one read in flight, responder at once | | **13** |
| as linked, 32 offered, responder at once | 1.00 | 13 |
| as linked, 32 offered, responder after 40 HBM cycles (9 kernel cycles) | 0.67 | 22.6 |
| as linked, 32 offered, responder after 90 (20 kernel cycles) | **0.45** | 35.3 (so **16 in flight**) |
| as linked, 16 / 8 offered, responder after 90 | 0.45 / 0.23 | 33 |
| regenerated with `NUM_READ_OUTSTANDING 32` (`scgen.tcl`), responder after 90 | **0.90** | 33 |
| the same, responder after 68 (15 kernel cycles: the card's 28-cycle round trip) | **0.99** | 28 |
| regenerated with 16 read threads as well, with or without an ID on the HBM side | still no ID towards HBM | |

So the SmartConnect passes a line a cycle and adds 13 cycles, but as linked it keeps at most sixteen reads in
flight. With the card's round trip that is a line every two cycles a port: the card's "sixteen reads are
enough", and half of what the outlet's thirty-two IDs could carry.

The HBM core itself did not run in simulation: the linked netlist carries the hardware initialisation
(milliseconds; 160 us simulated in an hour), and with the core's behavioural source and its simulation init
files 120 us passed without `init_seq_complete`. What HBM does with one port's reads to two pseudo-channels
is therefore taken from the card, not from a model of HBM.

### The stand-in's options and the fit

`tb/common/tnca_axi_line_model.v` has, off by default (the three-core bench passes `TB_AXI_ORDERED`,
`TB_AXI_GAP_X16`, `TB_AXI_CHANNEL_GAP_X16`, `TB_AXI_CHANNEL_DRAIN`, `TB_AXI_CHANNEL_BYTES`; with the defaults
the earlier runs repeat to the cycle, `out/cal_r0a`: 6,542): answers in request order; a least distance
between two reads the memory takes; another, longer one before a read to another pseudo-channel (channel =
4 KiB page number modulo 32, as `tnca_line_axi` stripes). `gemv_linear_bench.py` takes `--bench NAME=VALUE`,
`--outstanding`, `--ports`, and `--strides`/`--channel` for the layouts `kb2.py` made on the card.

The latency comes from one read in flight: the bench at 23 cycles takes 29.1 cycles a line an outlet
(`out/cal_w1k256`, `w1k512`), the card 34.3-35.6, so 28. The other two from a grid of 40 runs at 768 x 2048
and 2048 x 2048 (`out/cal_p*`, `q*`, `s*`, `t*`): the own-outlet cases move 11.5 % for every half cycle between
reads and 6 % from 16 to 20 cycles at a channel change; the packed case wants 16 at the change and hardly
moves with the distance. A full wait for the earlier reads at a channel change (`CHANNEL_DRAIN`) is too much:
the packed case comes out 28-55 % slow.

**Chosen: latency 28, in order, 2.0 cycles between reads, 16 cycles at a channel change**
(`tools/r42/images/r42_stream3_sim_card.tcl`). The three numbers are what the link says: 28 less the
SmartConnect's 13 leaves about 15 for HBM, which is the wait at a channel change (the read to another
pseudo-channel is held until the one before it has left HBM); and sixteen in flight over a round trip of
about 33 cycles is a read every two cycles.

| three programs unless said | calibrated bench, cycles | card, cycles | bench / card |
|---|---:|---:|---:|
| *fitted:* FP8 768 x 2048, own outlet | 48,657 | 49,512 | 0.98 |
| FP8 768 x 2048, packed | 103,516 | 95,206 (83.2 k-100.8 k over eight runs) | 1.09 |
| FP8 2048 x 2048, own outlet | 104,173 | 100,172 | 1.04 |
| bfloat16 2048 x 2048, own outlet | 144,816 | 135,952 (128,455 at 16 in flight) | 1.07 |
| *not in the fit:* FP8 1024 x 2048, own outlet | 74,568 | 70,514 | 1.06 |
| FP8 2048 x 2048, own outlet, 8 reads in flight | 139,529 | 148,735 | 0.94 |
| FP8 6144 x 2048, own outlet | 246,471 | 255,148 | 0.97 |
| FP8 2048 x 6144, own outlet | 313,525 | 299,781 | 1.05 |
| FP8 768 x 2048, packed, one program | 64,314 | 65,536 | 0.98 |
| FP8 768 x 2048, packed, 4 reads in flight | 110,764 | 102,134 | 1.08 |
| FP8 768 x 2048, packed, one outlet | 161,646 | 139,192 | 1.16 |
| bfloat16 768 x 2048, packed | 190,154 | 151 k-173 k | 1.10-1.26 |
| *the stand-in as it was (23 cycles, no limit):* FP8 768 / 1024 / 2048 / 6144 x 2048, own outlet | 34,403 / 47,035 / 62,232 / 134,767 | 49,512 / 70,514 / 100,172 / 255,148 | 0.69 / 0.67 / 0.62 / 0.53 |

Within 7 % for the own-outlet layout (0.94-1.07 over eight cases, the two largest shapes among them), which is what the model runs; 8-26 % slow for the packed layout, where
three programs' lines interleave at every outlet. Use it for the first, not the second.

### What changing the path would give

On the calibrated bench (`out/cal_o*`), cycles and the ratio to the calibrated figure:

| | FP8 1024 x 2048 | FP8 2048 x 2048 | FP8 6144 x 2048 | FP8 2048 x 6144 | bfloat16 2048 x 2048 | what it takes |
|---|---:|---:|---:|---:|---:|---|
| calibrated (the card) | 74,568 | 104,173 | 246,471 | 313,525 | 144,816 | |
| an outlet's run 64 lines on a channel instead of 21 (emulated by a 12 KiB stripe) | 67,528 (0.91) | 93,654 (0.90) | 218,293 (0.89) | | 123,982 (0.86) | software: lines of a step 2,049 lines apart (32 pages and a line), the steps a line apart; not written, not on the card |
| 32 reads in flight a port (a read a cycle) | 59,053 (0.79) | 80,948 (0.78) | 184,419 (0.75) | 243,832 (0.78) | 97,911 (0.68) | `NUM_READ_OUTSTANDING 32` on the kernel's HBM interfaces in `package_xo.tcl`, a relink; the SmartConnect part is shown above, HBM's side is not |
| the same and no wait at a channel change (emulated by a 2 MiB stripe) | 48,053 (0.64) | | | | | the IDs kept to HBM, which the SmartConnect does not do under any property tried, or a coarser stripe in `tnca_line_axi`; a relink |
| unlimited memory, 23 cycles | 47,035 (0.63) | 62,232 (0.60) | 134,767 (0.55) | 185,082 (0.59) | 61,017 (0.42) | |

**The decode step under each (estimate).** The card's step of `152517-plan3` by kernel, with each FP8 kernel
and the vocabulary projection moved by the share of its own gap to the unlimited memory that the option closes
on the two shapes above (the layout 26 %, 32 in flight 56 %, with no channel wait 96 %); attention and the rest
unchanged; the gap of 2048 x 6144 taken as that of 2048 x 2048, the vocabulary projection's as 0.65. The long
runs of the three larger shapes (`cal_wave7.sh`, 2026-12-01, the last three columns above) give the same
shares, the layout 25 % and 32 in flight 54-56 % of each shape's gap, and 2048 x 6144 the gap of 2048 x 2048
(1.69 against 1.67 times the unlimited figure), so the table below stands as written.

| a decode step, Qwen3-VL-2B-FP8 | device cycles | tokens/s from the launch plan |
|---|---:|---:|
| the card today (measured) | 43.9 M | 2.08 |
| the layout with 64-line runs | about 40 M | about 2.3 |
| 32 reads in flight a port | about 35 M | about 2.5 |
| the same and no wait at a channel change | about 29 M | about 3.0 |
| unlimited memory | about 28.5 M | about 3.1 |

So the whole of the memory path is worth 1.5 times, and more than half of that is one packaging property.
Past it the kernels themselves hold: with unlimited memory an FP8 kernel takes about 32,000 cycles and then a
cycle for every 138 weight bytes (from the two smaller shapes; the third lies 9 % above that line), so the
196 launches of a step spend 6 M cycles, a fifth of that step, before the first weight line counts. Every
launch quantises its input again, in each of its three programs, and a layer has four distinct inputs for
its seven linear kernels; what share of the 32,000 cycles the quantisation is has not been measured.

## Prefill, measured on the model (2026-11-26)

Domain: **model prediction** (same model, `out/pf1` and `out/pf3`: the chat at one and three layers with
`TNCA_REUSE_WARM_PREFILL=0`, so the prefill chunk is a step of its own). One chunk of 16 rows (a prompt of 15
tokens), bucket 64. Nothing of this work changes prefill: several rows take the Hub kernels as before.

| One prefill chunk of 16 rows, cycles | 1 layer | 3 layers | 28 layers (from the two) |
|---|---:|---:|---:|
| FP8 linear layers, Hub kernel (`w8a8_block_dynamic_fp8_matmul_kernel`), 7 launches a layer | 28,623,697 | 86,319,247 | about 806 M |
| vocabulary projection (the last row only; matrix stream) | 8,227,045 | 8,224,995 | 8.2 M |
| attention, cache writes, norms, rotary, argmax | 5,198,815 | 12,367,960 | about 104 M |
| **chunk** | **42,049,557** (29 launches) | **106,912,202** (77) | **about 918 M** (9.2 s at 100 MHz) |

So prefill is about 0.57 s a token on the model (1.7 tokens/s; 1.4 with the model's 0.82 against the board on
Hub kernels), **slower per token than decode is now** (0.34 s), and the first token of a 15-token prompt is
9-11 s away. The FP8 kernel is 88 % of it.

Arithmetic bound: at 16 rows a weight line is used sixteen times, so memory is not the limit; the matrix
units are, at 64 products a cycle a core. A layer's 50.3 MB of FP8 weights against 16 rows is 805 M products,
4.2 M cycles on three cores; the Hub kernel takes 28.8 M, 15 % of the multiply rate (1.75 weight bytes a
cycle). At the bound prefill would be 13.6 tokens/s. The gap is the same kind the decode path had: a compiled
general kernel with small commands and few lines in flight, where a planner with packed weights for sixteen
rows (and the stream as the B operand of `m.mma.dp`) is not written.

### The prefill kernel under the new home function (RTL, 2026-11-27)

Domain: **RTL simulation**, three-core bench, memory answering in 23 cycles (an assumption; the board's line
latency is not measured). The Hub kernel prefill uses (`matmul_2d`, block-dynamic, bfloat16 in and out,
blocks of 128 x 128), 16 rows, through `tools/r41/fp8_hub_rtl.py`; one launch a case, device cycles, both
results bit-exact (4,096 elements, 0 mismatches). The two images differ in the home changes and the reset
stages together, as the linked images do.

| 16 rows x N x K | as `gemv2` (`HOME_LINE_PIPE 2`, `HOME_HASH 0`) | as `gemv4` (`HOME_LINE_PIPE 3`, `HOME_HASH 1`, reset stages 2) | change |
|---|---:|---:|---:|
| 16 x 256 x 768 (a weight row is 12 lines, a multiple of three) | 165,792 | 163,135 | -1.6 % |
| 16 x 256 x 1024 (16 lines a row) | 212,392 | 212,588 | +0.1 % |

So the stride that keeps a column block of the weights on two of the three slices costs nothing here: this
kernel is held by its commands and the matrix units (1.2 weight bytes a cycle), not by where its lines live.
The 6144-wide layer has the same residues (96 lines a row) but was not run (about 5 h of simulation at 256
outputs); the fixed-latency bench repeats exactly, so the differences above are the images'. The file
`fp8_hub_rtl.py` refuses image parameters the RTL defaults do not have; the runs passed the image through
`link_budget_rtl.backend_args` from a wrapper outside the tree.

## The time outside the device: a launch plan (2026-11-25)

Software only: no image, compiler or ISA change, and it applies to today's image.

**Where a decode step's 0.8 s goes** (board, Qwen3-VL, R42 software, 564 launches, `tnca/hostpath.py` timers):
the worker spends 0.42 s writing argument blocks (0.74 ms a launch: an ownership handoff request and a DMA of
seven 4 KiB stripes), 0.18 s in launch requests beyond device time, 0.12 s in bookkeeping and waits. The
submitting thread spends 1.3 s a step in the compiled wrapper, the launcher and admission (1.8 ms + 0.46 ms a
launch); today that overlaps 7 s of device time, but it is a floor of its own once the device is fast. Both
have to go, and neither needs the device to change: a launch request is 24 bus accesses of 1.2 us.

**`tnca.plan.Plan`.** From one token to the next a decode step is the same kernels on the same buffers with
the same argument blocks. One step is run under the existing graph capture and made into a plan:

- every launch is checked as `Session.submit` checks it, and its argument block is written once to an
  allocation the plan keeps;
- a pass of the plan is the same requests the per-launch path makes, in the same order, each checked before
  the next, from one foreign call (`backends/fastio.c` `tnca_run_list`); `Session.run_plan(plan, n)` queues
  n passes as one task behind everything already submitted;
- a block with scratch is handed over and written again before each of its launches, because a kernel is
  promised its scratch zeroed (`TNCA_PLAN_SCRATCH=reuse` leaves it, as a measurement: right if what a kernel
  leaves there depends only on its arguments, which nothing checks);
- the kernels of a step do not fit the 128 KiB code store together, so each pass follows a code schedule
  worked out from the plan's own list (a kernel not where its launch expects it is written there first); the
  store is brought to the state a pass ends in before the first pass and given back as the session knows it
  after the last, inside the same task.
- `tnca.plan.decode_feedback` is a small kernel appended to the step: the chosen token becomes the next
  input, is appended to a record, and the position advances, on the device. A plan pass is then a whole
  token, and n tokens are one task with no Python and no host transfer between launches or tokens.

`tnca.gemv_linear` launches are captured like Triton launches. `tools/models/plan_decode.py` measures a
prompt this way and, with `--compare`, checks the tokens against the ordinary path.

**Checked so far.** On a register model of the device (`python/tnca/test_fastio_cpu.py`), a list with a code
write, a rewritten argument block and a second launch, two passes: the native call and the per-launch path
return the same statuses, cycles and timestamps, make the same number of requests and leave the same code
store and memory; 24 bus accesses a launch against 36. The code schedule has its own tests
(`test_plan_schedule.py`). On the three-core RTL bench (`tools/r42/plan_check.py`), a step of a matrix-vector
layer and a fused normalisation that writes its result back into its own input, captured once and run as two
plan passes, leaves the same bits as three ordinary calls. Not yet run on the board (the card is held by the
F6 run), so the whole-model tool and the native path on real XRT are untested.

**Expected** (arithmetic on measured costs, not a measurement): 565 launches x about 30 us, plus the code
written per step (94 KB today: about 70 ms at five bus accesses a word), plus the blocks with scratch: about
0.1 s a Qwen3-VL token against 0.81 s. For Qwen3.5 the code store is the larger part (882 KB a step today,
about 0.55 s): it needs the matrix-vector kernels in place of the 83-110 KB FP8 kernels, and a larger code
store in the next image.

**Checked on the whole model, on the SystemC model (2026-11-25).** `plan_decode.py --compare` at one and at
three decoder layers with the matrix-vector path: three planned passes (25 and 65 launches a pass, the last
one the device-side feedback) give the same tokens as the same steps submitted one launch at a time
(`tokens_equal`), and the same device cycles a step. Wall time there is simulation time and says nothing
about a host.

**The code store, found there.** The kernels of a three-layer step are 173 KB of code (26 kernels; 108 KB
of them are the fifteen a layer repeats, 81 KB the eleven a step uses once) against a store of 128 KiB.
With every kernel where the session had put it a pass rewrote 119 KB. Code is position independent, so the
plan now lays the store out itself (`tnca.plan.layout`): kernels ranked by launches a pass x bytes stay
resident while the largest one left out still fits beside them, and the rest share a swap area at the end
(`TNCA_PLAN_LAYOUT=session` keeps the session's placement). Three layers: 83 KB a pass, tokens equal. At
28 layers the same kernels give 96 KB a pass by the layout's own arithmetic (`layout28.py`, the per-layer
set stays resident), about 0.07 s of bus accesses a token: now the largest part of the time outside the
device, and what a 256 KiB store in the next image would remove. Two kernels are 94 KB of the 173 (a cache
write of 56 KB, a position expansion of 38 KB): unrolled code for trivial work.
With attention on the matrix-vector path the step's code is 110 KB and no code is written in a pass
(section above); the layout matters again only if a step outgrows the store.

## What it does not do yet

- **No tails.** N must be a multiple of 256 and K of the activation register (64 E4M3 elements, 32
  bfloat16); a model's layer is padded to 256 outputs when its weight is packed.
- **One image on a board, twice.** `gemv4` ran on the card on 2026-11-29 (above); the first three images
  never did. The kernels alone, the whole model, the launch plan and the own-outlet weight layout are
  measured there. Prefill was measured in the first session only.
- **The own-outlet layout** is for as many programs as outlets on an image whose home is the line number
  modulo the outlets. A layer of four steps (the key and value projections) gives one program two of them
  and gains 1.55x instead of 2.1-2.3x; a layer of fewer than three steps stays packed.
- **The memory path.** The calibration, the SmartConnect's limit and what lifting it gives are simulation and
  a fit (section "The memory stand-in calibrated to the card"); no image with `NUM_READ_OUTSTANDING 32` is
  linked, the 64-line layout is not written, and HBM's own behaviour under more reads in flight is not known.
- **One Role Context.** Three windows of sixteen registers are what one context's 64 registers hold beside
  the activations, which caps the lines in flight at 32. Two contexts (the barrier budget of a slice, four,
  fits: one for the activations, two for the loads, one for the matrix commands) or contexts of 128 registers
  would double it; the direct-IR compile path does not apply the context split today.
- **Qwen3.5.** Its attention is not on the path (above), and its packed weights beside the original ones do
  not fit the 8 GiB of the card.
- **The matrix stream** is in RTL and checked on the three-core bench. Its reads still pass through the
  home slice and are installed in the cache, and a block's scaling still waits for the matrix unit (no second
  accumulator read port): that wait was a quarter of an FP8 layer on the bench's unlimited memory. The core bench has no line engine, so
  the stream form has no core-level test of its own.
- **Timing.** The fourth image meets 100 MHz with 0.016 ns to spare, so the next addition to the design has
  no margin to draw on.
- **The norm kernel** is not pipelined (one transfer command at a time), and only `Qwen3VLTextRMSNorm` is
  replaced.

## The author's R42 line

`origin/R42` and its branches (`R42-xfer`, `R42-fp8sw`, `R42-lineelig`, `R42-mtx`) target the ArchBench
geometric mean, whose FP8 points are mostly M >= 16: half-line rows in the line engine, K-wide fragment
transfers, the Hub kernel's instruction stream, the overlapped matrix sequencer. `doc/r42_plan.md` leaves
out of that round, by name, offline weight pre-packing, a device-side decode loop and a command ring. This
work is on the M = 1 side of that line and builds on the R42 head.

## On the R42 link-2 line (2026-12-02)

`origin/R42` moved 345 commits while this work stood on `44070eb0`: clock fixes behind the `CLKFIX` / `CLKFIX2`
masks, home arrays in URAM (`SHRINK`), the DSP back end of the FMA (`FMA_IMPL 465`), half-line rows, forwarding in
the vector file, `m.mma.f32.async`, and an image that closed at 135 MHz and measured 2.778x on the 145 points
(`doc/r42_plan.md`). This work was applied on its head; 28 files conflicted.

| what met | resolution |
|---|---|
| `m.mmv.dp.async` and `m.mma.f32.async` both at MATRIX function 3 | `m.mmv.dp.async` is function **4**; images and kernels built before are not this ISA |
| two reset trees for the same paths | R42's (`CLKFIX[11]`, `CLKFIX2[29]`); `TILE_RESET_STAGES` and the reset pipe of the board top are gone |
| `tnca_matrix.v` restructured around the overlapped sequencer | R42's file, the matrix-vector form ported into its `OVL = 0` sequencer; `kk` is ten bits only with the stream form |
| `CLKFIX[21]` picks a home's next memory read as a prefix one-hot over all MSHRs | not with `MSHR_FIFO`: the head of the allocation queue is the pick (the merge compiled and ran without this, in the wrong order: 6,531 against 6,437 cycles on the small stream kernel) |
| parameter lists | the union: `MTX_GEMV`, `HOME_HASH` beside R42's |

The image is R42's link-2 image plus `MTX_GEMV 2`, `HOME_LINE_PIPE 3`, `HOME_HASH 1`
(`tools/r42/images/r42_decode_link.tcl`; on the bench `r42_decode_sim.tcl`, and `r42_decode_sim_card.tcl` with the
memory stand-in as calibrated at 100 MHz, not re-calibrated for another clock).

| gate (RTL simulation unless said) | result |
|---|---|
| R42's 40 core programs on both benches at the defaults, against pristine `6290621b` | 80 of 80 cycle-identical |
| `t42_mmvdp`, `t42_mmaf32`, `t41_mmadp` with each other's options on, and `CLKFIX2 = 7` | 7 of 7 pass |
| home pipe regressions: defaults, `MSHR_FIFO`, R42's mask with URAM arrays, both | 5 x 189 pass |
| ISA consistency; python unit tests; compiler tests without RTL | pass; 23; 194 |
| three cores, the merged image, own-outlet layout: FP8 1280 x 256 / 2048 x 2048 (23-cycle memory) | 6,437 / 61,725 cycles, bit-exact (6,542 / 62,232 on the old base) |
| the same with the card's memory: FP8 768 x 2048, bfloat16 768 x 2048 | 47,648 (48,657 before), 55,593; bit-exact |
| register form 768 x 384, stream 768 x 2048, RMS norm 2048 | 10,955, 8,898, 6,167; exact |
| kernel synthesis at the link image (not a link) | 791,432 LUT, 309,745 FF, 802 DSP, 72 URAM (R42's link-2 candidate: 783,793 / 307,447 / 802); placement hook dry run OK |

**The link.** `flow/fpga/package_xo.tcl` now declares `NUM_READ_OUTSTANDING` on the three HBM interfaces when
`TNCA_HBM_READ_OUTSTANDING` is set (unset: as before). Link 1 of this tree (x86, 2026-12-02 15:22 UTC, R42's
link-2 recipe at 135 MHz, 32 declared) shows 32 on `S01_AXI`-`S03_AXI` and on the three SmartConnects of the
memory subsystem's block design, where every earlier link, R42's included, has 2. It finished on 2026-12-03 08:19 UTC
after 17 h (R42's link 2: about 9 h) and **missed 135 MHz**: -0.892 ns after routing, -0.825 ns after the
post-route optimisation (16,648 failing endpoints), and v++ scaled the kernel clock to 121.4 MHz (`link.sh` reports
`LINK_FAILED freq-moved`, as it is written to). The worst paths are routing, not logic: one LUT level and 8.26 ns of
net delay inside tile 0's `u_vfpu`, ten levels and 7.17 ns of net in a home pipe, and they are in R42's logic as
much as in ours. Placement had estimated +0.016 ns for both links; per-SLR use is the same within 0.5 % (SLR0 96 % of
its CLBs in both), so this is a design at the edge of what routes at 135 MHz, which 1.0 % more LUTs tipped over,
and not one path that an RTL edit would shorten. Image: sha256 `00855e85...`, UUID `21da2154-ff4a-f519-86fa-b396a2f5ddfa`,
`DATA_CLK` 121 MHz declared; the board's clock counter reads **120 MHz**, the value used below.

### On the card (2026-12-03, board)

Loaded on the U280 at 16:29 HKT after 902 s of continuous idle with no client and the lease free (the card held
another account's image, `9ce7827d...`). At 16:39 that account's own benchmark loaded its image again; our runs
stopped at their guard (the loaded UUID is checked before every run), the lease was dropped and nothing was
loaded again. Measured before that:

**Linear-layer kernels** (three programs, own-outlet layout unless said, `tools/r42/gemv_linear_bench.py` on the
board backend; the record's `evidence` field still says `rtl-simulation`, it is the bench's label):

| kernel | `gemv4`, 100 MHz (11-29) | merged image, 120 MHz | cycles | device time |
|---|---|---|---|---|
| FP8 768 x 2048 | 49,512 | 45,827 | 0.93 | 0.495 -> 0.382 ms (1.30x) |
| FP8 2048 x 2048 | 100,172 | 81,478 | 0.81 | 1.002 -> 0.679 ms (1.48x) |
| FP8 6144 x 2048 | 255,148 | 191,212 | 0.75 | 2.551 -> 1.593 ms (1.60x) |
| FP8 2048 x 6144 | 299,781 | 241,817 | 0.81 | 2.998 -> 2.015 ms (1.49x) |
| bfloat16 2048 x 2048 | 128,486 / 136,040 | 96,300 | 0.73 | 1.32 -> 0.80 ms (1.65x) |
| FP8 768 x 2048, packed layout | 95,206 | 97,335 | 1.02 | 0.952 -> 0.811 ms (1.17x) |

All six bit-exact. The calibrated stand-in had put 32 reads in flight at 0.75 of the cycles for 6144 x 2048 and
0.78 for 2048 x 6144 at 100 MHz (section "What changing the path would give"); the card gives 0.75 and 0.81 at 120
MHz, where the same nanoseconds of memory are 20 % more cycles. The packed layout does not move: one outlet's
channels are the limit there, not the reads in flight.

**R42's ArchBench points** (sample of the 113; R42's profile, knobs and 3 timed calls, `core-vrf-sync-v5-x8-g2c4-dp`;
round 4 on the link-2 image at 135 MHz against this image at 120 MHz, median device cycles):

| point | round 4 | merged | ratio |
|---|---|---|---|
| `op.add/tiny/fp16-n1000` | 1,020 | 1,025 | 1.005 |
| `op.matmul/tiny/fp16-m16-k32-n16` | 1,441 | 1,400 | 0.972 |
| `model.llama_decode/tiny/fp16-b1-p16` | 135,302 | 135,616 | 1.002 |
| `op.matmul/medium/fp32-m128-k192-n128` | 298,455 | 298,375 | 1.000 |
| `op.matmul/medium/fp16-m128-k192-n128` | 67,560 | 67,603 | 1.001 |
| `op.gemv/medium/fp16-k320-n448` | 57,264 | 57,453 | 1.003 |
| `op.linear/medium/fp16-m128-k320-n256` | 232,011 | 231,139 | 0.996 |
| `op.softmax/medium/fp16-r80-c512` | 107,758 | 104,572 | 0.970 |
| `op.rmsnorm/medium/fp16-r128-d512` | 59,411 | 58,875 | 0.991 |
| `op.attention_decode/medium/fp16-b1-h8-l256-d32` | 301,364 | 308,423 | 1.023 |
| `op.conv2d/small/fp32-n1-cin16-h16-w16-cout16` | 236,441 | 214,788 | 0.908 |
| `model.gpt2_block/small/fp16-d128-h4-b1-s64` | 823,452 | 816,910 | 0.992 |

12 of 12 pass, geometric mean of the cycle ratios 0.988 (0.908 to 1.023); the two `AUDIT: eta > 1` notes are on
the same two points as in round 4. In device time this image is 135 / 120 = 1.125 times slower a cycle, so on
R42's own yardstick the sample is about 11 % behind the link-2 image, all of it the clock. Not measured (the card
was taken back first): `model.llama_decode/medium`, `op.embedding/large`, `op.add/large`, `op.transpose/large`,
that is every memory-bound point of the sample, and the whole-model decode step.

**The decode step, estimated here and measured the next day (next section).** `gemv4`'s step by kernel (board, 11-29: 43.95 M cycles) with each
linear shape scaled by its ratio above (1024 x 2048 taken as 0.90, the 152064 x 2048 head as the bfloat16 0.73,
attention and the rest unchanged) is 35.6 M cycles: 0.296 s at 120 MHz, 0.34 s a step with the launch plan's 0.041
s outside the device, **about 2.9-3.0 tokens a second against the 2.08 measured on `gemv4`**. It needs about an
hour of the card without interruption to measure.

Records are kept on the U280 host (`r42d/`: `kb_results.txt`, `kb_a*.log`, `watch.log`; `r42d1-20261203/program.json`;
`r42d1-archbench-20261203/`) and the link on the x86 link host (`link1/build135/`).

### The decode step on the card (2026-12-04, board)

Measured on the U280 with the merged image at 120 MHz, 07:42-08:36 HKT, after 30 minutes of continuous idle (a
first load at 04:19 was replaced by another account's job 67 s later, while the weights were still being placed;
that run stopped at its guard). `plan_decode`, 12 new tokens, prefill chunk 16, `TNCA_GEMV_OUTLETS=3`, 8 timed
passes of the 410-launch plan:

| | `gemv4`, 100 MHz (11-29) | merged image, 120 MHz |
|---|---|---|
| device time a step | 0.44 s | **0.305 s** (36.6 M cycles) |
| outside the device a step | 0.041 s | 0.035 s |
| wall a step | 0.48 s | **0.339 s** |
| tokens a second | 2.08 | **2.95** |

The estimate above had said 35.6 M cycles and 2.9-3.0 tokens a second. The text is right ("Paris"). The four
memory-bound ArchBench points did not run on this card: it held another account's image and client a second after the step ended
(they are measured on the U55C, below). Record: run `234256-plan2` on the U280 host, summary in
`evidence/r42/u55c/u280_plan2_plan_decode.json`.

## On a second card: the U55C (2026-12-04)

The U280 is shared and was taken back twice in two days, so the same kernel was linked for the Alveo U55C
(`xcu55c-fsvh2892-2L-e`, shell `xilinx_u55c_gen3x16_xdma_base_3`, four cards on a lab host). That host only
loads and measures; both links ran on the link hosts.

### What had to change

**The flow.** A board in `flow/fpga/boards.sh` is a part, a platform, an interface UUID and a BDF, and now the
size of one HBM channel (`BOARD_HBM_PC_BITS`: 28 on the U50 and U280, 29 on the U55C). `TNCA_BOARD=u55c` selects
it; `link.sh` accepts the multicore-HBM variant on `u280|u55c` with `fpga/<board>_multicore_hbm.cfg`;
`run_r40_attempt01.sh` takes the part and `VPP_JOBS` from the board and the environment. The placement hook names
SLRs by number and needed nothing.

**The HBM address layout.** The striped layout sends logical page `p` to channel `p % 32`, page `p / 32` in it,
and had the U280's 256 MiB channel written into the RTL permutation, the host layout and the topology check. The
U55C has 32 channels of 512 MiB: channel 1 starts at `0x2000_0000`, not `0x1000_0000`, so the old permutation
would address the wrong channel. The channel size is now a property of the image:

- `HBM_STRIPED` 1 is the 256 MiB layout, bit-identical to before; a value `n` of 29 to 40 is the same layout over
  channels of `2^n` bytes (`rtl/fpga/tnca_line_axi.v`: `(channel << n) | page_in_channel`; any other value does not
  elaborate). `package_xo.tcl` sets it from the board when the image config asks for a striped layout.
- The signature register `0x120` says which: `0x5234315300010C05` for version 1, `0x52343153_<n>_02_0C05` for
  version 2 (`0x523431531D020C05` on the U55C). The host reads it and takes its layout class from it
  (`StripedHBMLayout.for_pc_bits`), so one software tree drives both cards.
- The logical window stays 8 GiB on every card. On the U55C that is the lower half of each of the 32 channels, both
  stacks in use; the buffer covers the whole 16 GiB group so that buffer offsets are bus addresses. Using the
  U55C's 16 GiB as the window is a separate step (it touches the software memory map) and was not taken.
- `tools/r41/hbm_layout_tests.py`: 12 of 12, with the RTL permutation and the MMIO signature simulated at both
  channel sizes.

**The host's XRT.** The card host runs XRT 2.18.179, whose `libxrt_core.so` no longer exports the shim calls the backend
makes (`xclOpen`, `xclOpenContext`, `xclAllocBO`, ...; only `xclRegRead` and `xclRegWrite` remain), and whose
Python module binds no register access. `python/tnca/backends/xrt_compat.cpp` gives the same thirteen calls on
`xrt::device`, `xrt::ip` and `xrt::bo`; `xrt_compat.py` builds it on the host and hands it to `u50.py` under the
names it already uses when the shim is absent (`TNCA_XRT_API=shim|native` forces one). The native API reads an
IP's layout from an image file this process has named to the device, so there is one call with no shim
counterpart, `register_xclbin` (metadata only, never a load; refused when the file is not the loaded image).
`flow/fpga/program.sh` learned that release's ruled thermal table and tool name. Checked on a card before our
image existed, with the platform's stock `bandwidth.xclbin`: context and register read, one 16 GiB buffer at base
0, 32 channels of 512 MiB in order, 24 pages at both halves of six channels read back exactly, DMA 1012 MiB/s in
and 420 out.

### The links

100 MHz asked (74 % of the 135 MHz target of the U280 link, 83 % of the 120 it runs at), 32 reads in flight,
`SSI_SpreadSLLs` placement, post-place `phys_opt` Explore, default route; one tree on both hosts, Vivado 2023.2.

| | HPC cluster (LSF, 16 slots, 8 jobs) | x86 workstation (2 jobs) |
|---|---|---|
| wall time | 5 h 42 min | 6 h 53 min |
| `place_design` / `route_design` | 1 h 35 / 1 h 56 | 2 h 07 / 2 h 50 |
| signoff WNS / TNS / failing endpoints | +0.003 ns / 0 / 0 of 1,500,453 | the same |
| WHS | +0.001 ns | the same |
| LUTs by SLR (0 / 1 / 2) | 313,495 / 322,183 / 279,205 | the same |
| CLBs used by SLR | 96.3 / 95.4 / 89.0 % | the same |
| route checksum | `24790b758` | `24790b758` |
| xclbin sha256 | `69f6e6ba...` | `4b84eb26...` |
| xclbin UUID | `a966a1c9-48c1-78d1-e55f-987ae48001b5` | `0b34fd07-3843-a4f6-9cbc-e4f6571683e9` |

Both closed at 100 MHz without frequency scaling (the router's own estimate was -0.010 ns; signoff found the
kernel clock good for 101.9 MHz). Every phase checksum agrees between the hosts, and the two bitstreams are
byte-identical after the 200-byte header that carries the build time: the hosts differ in hours, not in result.
Congestion was estimated at level 6 before rip-up; SLR0 and SLR1 are both above 95 % of their CLBs.

### Getting the image to the card

The card host can open connections to the link hosts but not the other way round, and an upload through the lab's
VPN runs at about 16 KB/s: the first image took about 40 minutes, compressed. Since 2026-12-05 the card host pulls
the image from a link host's outbox with a key that can do nothing else (`flow/fpga/u55c/`, README there): 79.9 MB
in 15.0 s and 16.6 s, sha256 as on the link host.

### On the card

Card `0000:5a:00.1` (it held no image), loaded by `program.sh` with every gate passing, clock counter 100
MHz, no other client at any point. Cycles are device cycles; the U280 column is the merged image at 120 MHz.

**Linear-layer kernels** (three programs, own-outlet layout unless said; all bit-exact on both images):

| kernel | U280, 120 MHz | U55C, HPC image | U55C, x86 image | cycles (HPC) | device time (HPC) |
|---|---|---|---|---|---|
| FP8 768 x 2048 | 45,827 | 41,056 | 42,292 | 0.90 | 0.382 -> 0.411 ms (1.08x) |
| FP8 2048 x 2048 | 81,478 | 75,690 | 75,552 | 0.93 | 0.679 -> 0.757 ms (1.11x) |
| FP8 6144 x 2048 | 191,212 | 182,604 | 185,571 | 0.95 | 1.593 -> 1.826 ms (1.15x) |
| FP8 2048 x 6144 | 241,817 | 229,471 | 221,189 | 0.95 | 2.015 -> 2.295 ms (1.14x) |
| bfloat16 2048 x 2048 | 96,300 | 90,069 | 88,803 | 0.94 | 0.802 -> 0.901 ms (1.12x) |
| FP8 768 x 2048, packed layout | 97,335 | 89,665 | 85,629 | 0.92 | 0.811 -> 0.897 ms (1.11x) |

The clock is 1.2 times slower and the kernels 1.08 to 1.15 times: the memory's latency is nanoseconds, and at 100
MHz the same nanoseconds are fewer cycles. The two U55C columns are one bitstream loaded twice; they differ by up
to 5 %, which is the spread of this measurement from load to load, not a difference between hosts.

**ArchBench points** (R42's profile and knobs, 3 timed calls, median device cycles; round 4 is R42's link-2 image
on the U280 at 135 MHz):

| point | round 4 | U280 merged | U55C, HPC image | U55C, x86 image |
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

16 of 16 pass on each image. The twelve points measured on both cards keep their cycles (geometric mean 0.993 of
the U280's on the HPC image); the four memory-bound points, which read and write large parts of the window across
all 32 channels, are at 0.99, 0.885, 1.003 and 0.963 of round 4's cycles. In device time against round 4 the
U55C image is 1.19 to 1.35 times slower on those four: its clock is 100 MHz against 135.

**The whole-model decode step** (x86 image, 13:00-14:12 HKT; the command, prompt and knobs of the U280 run above:
`plan_decode`, 12 new tokens, prefill chunk 16, `TNCA_GEMV_OUTLETS=3`, 8 timed passes of the 410-launch plan):

| | U280, merged image, 120 MHz | U55C, 100 MHz |
|---|---|---|
| device cycles a step | 36,560,711 | 33,756,137 (0.923) |
| device time a step | 0.305 s | **0.338 s** (1.11x) |
| outside the device a step | 0.035 s | 0.036 s |
| wall a step | 0.339 s | **0.373 s** |
| tokens a second | 2.95 | **2.68** |

The twelve tokens are the U280 run's twelve ("Paris", then the same continuation). The estimate from the kernel
ratios had been 0.33-0.35 s of device time and 2.6-2.7 tokens a second. By kernel, cycles against the U280 run:

| kernel (launches a step) | U280 | U55C | cycles | device time | share on the U55C |
|---|---|---|---|---|---|
| FP8 6144 x 2048 (56) | 10,489,087 | 9,716,214 | 0.926 | 1.11x | 28.8 % |
| FP8 2048 x 6144 (28) | 6,267,636 | 5,881,599 | 0.938 | 1.13x | 17.4 % |
| bfloat16 152064 x 2048, the output layer (1) | 6,169,661 | 5,416,372 | 0.878 | 1.05x | 16.0 % |
| attention, 16 heads, 64 positions (28) | 4,593,594 | 4,200,938 | 0.915 | 1.10x | 12.4 % |
| FP8 2048 x 2048 (56) | 4,378,320 | 4,093,606 | 0.935 | 1.12x | 12.1 % |
| FP8 1024 x 2048 (56) | 3,073,037 | 2,904,608 | 0.945 | 1.13x | 8.6 % |
| RMS norm, 2048 wide (57) | 347,616 | 347,507 | 1.000 | 1.20x | 1.0 % |

The kernels that wait for memory keep their nanoseconds and lose cycles; the norm keeps its cycles and pays the
whole clock ratio (it is not memory-bound, by that reading). The longer a kernel streams, the more it gains: the output
layer reads 594 MiB a step and is only 1.05 times slower at a clock 1.2 times slower.

The prefill took 3,812 s here against 3,073 s on the U280 host: it is the cold compile of the graph on the host,
one thread, on a shared host that was fully loaded. It says nothing about the card.

What the model run needed on the card host, all under our directory: the pinned snapshot
`Qwen/Qwen3-VL-2B-Instruct-FP8@46485250` (3.47 GB; `huggingface.co` is not reachable from that host, so it came
from `hf-mirror.com` and every file was checked against the hash of the U280 host's copy from the official hub:
git blob sha1 for the small files, sha256 `da14428e...e57c` for the weights); the FP8 kernel package copied from
the U280 host's cache; and the packages of that host's environment at its versions (`transformers` 5.20.2,
`kernels` 0.17.2, ...). The host has no `venv` module, so Python starts with `-S` and our directories on
`PYTHONPATH`: with the system's packages visible, `accelerate` imports the system's `boto3`, which fails against
the newer `urllib3`.

Not done: the window is still 8 GiB on the U55C; the agent harness's LSF link adapter still names the U280; the
backend's name is still `fpga-u280-multicore` on either card.

The four cards are a pool: a card is in use when its `kdsstat` shows a context, an outstanding exec or a client
pid, not when it holds an image. `BDF=...` (flow) and `U55C_BDF=...` (kit) pick the card; at 13:21 the other three
had no client and no exec counted. Only 5a has run our image.

Records: [`evidence/r42/u55c/`](../evidence/r42/u55c/) (`records.tgz`: `kb/results.txt`, `ab/`, `hpc-1/`, `x86-1/`,
`stock-bandwidth/`; `plan_x86-plan1.tgz`), with the card host's directory written as `$U55C_ROOT`. The links'
build directories (`build100/`) stay on the two link hosts.

## Commands

```sh
# core test (iverilog)
python3 tb/core/progs/gen_t42_mmvdp.py
python3 tools/asm/tnca_asm.py tb/core/progs/t42_mmvdp.s -o sim/build/t42_mmvdp.hex --size 16384
iverilog -g2005 -I rtl/common -y rtl/core -y rtl/common -y rtl/gen -y tb/common -P tb_tnca_core.MAC_DP=1 \
    -P tb_tnca_core.MAC_CUTS=29 -P tb_tnca_core.MTX_GEMV=1 -P tb_tnca_core.MTX_ABUF=1 \
    -P tb_tnca_core.USE_BANKED_VRF=1 -P tb_tnca_core.MTX_VRF_REG=1 -o sim/build/tb_core_gv.vvp tb/core/tb_tnca_core.v
vvp sim/build/tb_core_gv.vvp +hex=sim/build/t42_mmvdp.hex +maxcycles=3000000

# kernel through the compiler and a Session (needs the pinned Triton; the toolchain container has it)
python tools/r42/gemv_bench.py --n 256 --k 128                              # rtl-1c
python tools/r42/gemv_bench.py --n 768 --k 384 --programs 3 --three-core    # rtl-3c
python tools/r42/gemv_bench.py --n 256 --k 96 --dtype bf16

# attention at one query row: pack kernel, then two tokens (rtl-1c fits 4 heads; the model's shape needs rtl-3c)
python tools/r42/gemv_attention_bench.py --heads 4 --kv-heads 2 --dim 64 --bucket 128 --length 63 --steps 2
python tools/r42/gemv_attention_bench.py --bucket 64 --length 9 --steps 2 --programs 3 --three-core
python -m unittest tnca.test_gemv_attention_cpu        # from python/: layouts, refusals, the kernels compile

# the matrix stream (profile core-r42-stream, MTX_GEMV 2) and the RMS norm
python tools/r42/gemv_bench.py --n 768 --k 2048 --stream [--scales] --programs 3 --three-core
python tools/r42/gemv_linear_bench.py --kind fp8 --n 1280 --k 256 --programs 3 --three-core --stream
python tools/r42/gemv_norm_bench.py --width 2048 --three-core [--offset 8]
python tools/r42/gemv_linear_bench.py --kind fp8 --n 1280 --k 256 --programs 3 --three-core --stream --outlets 3
# whole model: TNCA_GEMV=1 TNCA_GEMV_STREAM=1 TNCA_SESSION_PROFILE=core-r42-stream (model key dma_matrix_stream=1);
# on an image with HOME_HASH 1 and three outlets also TNCA_GEMV_OUTLETS=3 (each core's weight lines by its own outlet)

# the memory stand-in as the card behaves (r42_stream3_sim_card.tcl), and one of its options changed
python tools/r42/gemv_linear_bench.py --kind fp8 --n 2048 --k 2048 --programs 3 --three-core --stream --outlets 3 \
    --image tools/r42/images/r42_stream3_sim_card.tcl [--bench TB_AXI_GAP_X16=16] [--outstanding 8]
# the link's SmartConnect alone: tools/r42/hbm_path/README.md

# the third image's options on the bench (23-cycle memory; r42_stream3_sim.tcl is the stress memory), with the
# stream counters, and the home pipe's own tests with arrival order
python tools/r42/gemv_bench.py --n 768 --k 2048 --stream --programs 3 --three-core \
    --image tools/r42/images/r42_stream3_sim_lat23_rdy.tcl --engtrace /tmp/eng.txt
python3 tools/r41/g4_home_pipe_tests.py --fill-chain 1 --mshr-fifo 1
```
