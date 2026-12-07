# R42 round 5, worker `conv`: conv2d / resnet_block lowering (branch R42-conv, from R42 6feda543)

## First findings (2026-12-07 15:25 HKT)

**The task premise is wrong in one detail: the conv does NOT run in `triton_poi_fused_convolution_0`.** That kernel is only the first entry of the launch map.
Every conv2d / resnet_block point launches three kernels per convolution (board round-4 records, `board_table.txt`, domain: board, 3 cores):
1. `triton_poi_fused_convolution_0`: input NCHW -> padded-free NHWC copy (transposing pointwise kernel; 1.6 % of the large conv2d),
2. `triton_poi_fused_convolution_1`: weight [O,I,3,3] -> [O,3,3,I] copy (0.1 %),
3. `triton_tem_fused_convolution_2` (resnet: `..._native_batch_norm_legit_no_training[_add]_convolution_relu_{2,3}`): **Inductor's own Triton convolution template** (`torch/_inductor/kernel/conv.py`, one 16x16x16 config registered in `python/tnca/inductor.py`), **98.3 % of conv2d large (302.8 M of 308.0 M cycles) and 89-92 % of the small tiers**.

Mechanism of the 2.9 MAC/cycle (large) with evidence:
- The template is an implicit GEMM: per program a loop of KH*KW*ceil(Cin/16) steps (9 x 4 = 36 for the large point), each step one 16x16x16 `tl.dot`. Board: 6272 programs (grid 1568 x 4) x 36 steps = 225,792 steps in 302.75 M cycles on 3 cores = **4,023 cycles per step per core** (4,096 MAC) = 1.0 MAC/cycle/core.
- Single-core RTL stand-in, conv2d tiny (4 programs x 9 steps): template 114,245 of 120,608 cycles (R41-era table `int3_tiny`) = 3,170 cycles per step; the same tree as this branch: 110,395 total (sim, 2026-12-07).
- Compiled loop body of the template (`TNCA_KERNEL_DUMP=1`, conv2d tiny, `evidence/r42/conv/loop_histogram.txt`): **1,380 instructions per step, of which the dot is 528 (256 `vf.fma` + 256 `v.permute` + 16 `vf.add`) and ~850 are address/mask arithmetic around 32 row gathers (`v.ld.gather.w`)**, with 96 `a.vread` / 48 `a.vwrite`, 85 `v.splat`, 48 `v.extract` and 121 `v.movi`. The A tile's rows are `(n, oh, ow)` obtained by `%` and `//` of the program's pixel index, so the pointer is not affine in the tile coordinates and `tnca_cc/frontend.py` (`_op_tt_load`) falls back from a tensor-engine tile load (`t.ld.async.w`) to one gather per row, with per-row index and mask arithmetic.
- The fp32 `mm` template loop body is 528 + ~60 instructions: its A and B tiles are two `t.ld.async.w` tile loads (affine pointers). That is why fp32 `mm` reaches 11.4 MAC/cycle on 3 cores (3.8 per core, 1,078 cycles per 16x16x16 step) and the conv template 2.9 (1.0 per core): the ratio of steps is **3.7-3.9x**, which is the ceiling for any lowering that reaches the `mm` template's step cost without more instructions around it.
- The roofline `bound.peak` of these points lists fp_lane 32 per cycle, so eta 0.06-0.09 at 2.9 MAC/cycle and 0.24-0.36 at the `mm` rate.

Baseline per-launch table, R42 head `6feda543` (domain: board for 3 cores; single-core RTL stand-in 'sim' filled in below as runs finish):
see `board_table.txt` (board). Sim, conv2d tiny: 110,395 cycles (pass, err 2.3e-7).

Plan as of 15:25 (superseded below): (a) lower `aten.convolution` through the matrix path (explicit im2col + mm/addmm, a TNCA decomposition `python/tnca/conv_decomp.py`, same pattern as `linalg_decomp.py`); first experiment found that Inductor's prologue fusion inlines the im2col gather into the mm template (`triton_tem_fused_convolution_1` reads `in_ptr0` through `xindex // 12 % 3 ...`), which defeats the tile load again, so the im2col buffer must stay a separate kernel; (b) measure in sim (tiny/small) and TLM (all four tiers) against the unchanged head; (c) gates.

## Update 2026-12-07 16:15 HKT: variants measured (TLM, 3 cores, `dse_base.cfg`, default knobs, domain: SystemC/TLM model) and the mechanism fix found

Baseline per-point TLM cycles on the unchanged R42 head (`6feda543`), `evidence/r42/conv/tlm_base8.txt`:
conv2d tiny 53,673 / small 194,066 / medium 662,809 / large 242,437,142; resnet_block tiny 120,345 / small 418,596 / medium 1,388,736 / large 496,283,462
(model/board 0.87, 0.81, 0.83, 0.79 for conv2d; the template is 98 % of the large conv2d in the model as on the board).
Single-core RTL stand-in (sim) on the same tree: conv2d tiny 110,395 (3,095 + 3,268 + 104,032), resnet_block tiny 246,924; small tier runs are in progress (about 40 and 100 minutes of wall time).

Three lowerings tried, each against the same 4 conv2d points (TLM cycles; kernels in launch order):
- **A. explicit im2col + `bmm`** (`variants/conv_decomp_im2col_bmm.py.txt`, an `aten.convolution` decomposition; the `mm` template would inline the im2col gather as a prologue and lose its tile loads, `bmm` has no prologue fusion): tiny 34,410 (1.56x), small 256,963 (**0.76x, slower**), medium 657,891 (1.01x). The pad/NHWC copy and the im2col gather are pointwise kernels that cost 7-9 cycles per element per core here (small: 33.9 k + 87.8 k cycles next to a 117.7 k GEMM): the explicit A matrix costs more than it saves unless Cout is large. Rejected.
- **B. upstream template re-tiled with scalar (n, oh) per program, masked tile loads** (V_B): tiny 87,307, small 126,451, medium 592,183, large 182,085,729 (1.33x). The row-masked A tile compiles to 16 predicated loads with ~13 instructions of mask arithmetic each (`_masked_rows_load`); the B tile of the channels-last weight is a transposed fp32 tile, which `tnca_cc` reads as 16 gathers (`_transposed_tile_load` is 16-bit only). Not enough.
- **C. descriptor implicit GEMM** (`python/tnca/conv_template.py`): the ISA's transfer engine takes rank-1..5 descriptors with signed coordinates and zero for out-of-bounds elements (ISA sec 9D.3, 9E), so one rank-4 box [1, 1, BLOCK_M, BLOCK_K] over the NHWC input at (n, oh*stride + kh*dilation - pad, ow0 + kw*dilation - pad, c0) is the A tile of a tap, padding and row tails included; the weight is read through a rank-4 descriptor over [KH, KW, Cin, Cout] (Cout contiguous). The compiled loop body is now **256 `vf.fma` + 256 `v.permute` + 2 `t.ld.async.w` + ~190 scalar/movi instructions, the `mm` template's loop** (710 lines against 1,380 for upstream's conv template; `evidence/r42/conv/loop_histogram.txt`). Results (first version, 4 launches because the weight was copied twice): tiny 51,324 (1.05x), small 102,009 (1.90x), medium 345,833 (1.92x), **large 133,111,707 (1.82x)**; numerics identical to the baseline (same max_rel_err on all four points). TLM per-step cost of the new template on the large point is 1,494 cycles/step/core, which is the TLM's value for the fp32 `mm` step too (the model is 1.42-1.47x too slow on fp32 matmul against the board's 1,078, so the DSE rule understates the gain of any `mm`-like kernel).
Next: single weight copy through an explicit lowering (done in the tree, being measured), sim runs for the new tiny/small points, numerics probes (`tools/r42/conv/conv_points.py`: bias, ragged width/channels, stride, dilation, 5x5, fp16, grouped, 1x1), resnet_block, hash gate on the tiny tier.

## Update 2026-12-07 16:50 HKT: the NCHW-native descriptor template (v2) is the candidate; gates running

`python/tnca/conv_template.py` (new), registered by `tnca.inductor.configure()`; one `aten.convolution` lowering for TNCA device types that takes the supported convolutions (2-D, ungrouped, non-transposed, fp32/fp16/bf16, stride 1 along the width, bias, any padding/dilation/height stride, more than 1x1) and returns every other one to upstream's lowering unchanged. It computes the transposed product acc[cout, ow] += w[cout, cin] @ x[cin, ow] so that each tile is a run of contiguous memory the engine moves as it lies: the activation is read through a rank-4 descriptor over NCHW as it is (box [1, BLOCK_K, 1, BLOCK_M]), the weight through a rank-4 descriptor over [KH, KW, Cout, Cin] (the one layout kernel left), and the epilogue stores contiguous rows. Padding, the row tail and the channel tail are the descriptor's out-of-bounds zeros. Launches per convolution: 2 (weight re-layout, template) instead of 3; the activation NCHW to NHWC copy is gone.

TLM, 3 cores (domain: model), all 8 points, bit-identical numerics (`max_rel_err` equal to the baseline's on every point; `tlm_tables.txt`):
| point | base | v1 (NHWC boxes) | v2 (NCHW boxes) | v2 ratio |
|---|---:|---:|---:|---:|
| conv2d tiny | 53,673 | 48,822 | 46,489 | 1.155 |
| conv2d small | 194,066 | 89,255 | 83,287 | 2.330 |
| conv2d medium | 662,809 | 309,981 | 294,960 | 2.247 |
| conv2d large | 242,437,142 | 132,889,723 | 132,722,316 | 1.827 |
| resnet_block tiny | 120,345 | 115,337 | 116,892 | 1.030 |
| resnet_block small | 418,596 | 211,212 | 208,349 | 2.009 |
| resnet_block medium | 1,388,736 | 683,009 | 661,865 | 2.098 |
| resnet_block large | 496,283,462 | 282,202,935 | 288,773,674 | 1.719 |
DSE rule on the 8 touched points (`dse_effect_v2.txt`, model): geometric mean TLM ratio 1.736, **factor on the 145-point geomean 1.0309** (v1 1.0296). Per-step cost of the template in the model, large conv2d: 128.4 M cycles x 3 cores / (7,168 programs x 36 steps) = 1,494 cycles per 16x16x16 step, the TLM's own value for the fp32 `mm` step (the model is 1.42-1.47x slower than the board on fp32 matmul: board mm 1,078 per step), so the DSE ratio (1.83x on the large points) understates a board effect of an `mm`-like kernel; a derived board estimate with the board's 1,078 cycles per step would be about 3.2x on the two large points (not a measurement).
Probes (`tools/r42/conv/conv_points.py`, 13 points, TLM, 3 cores; base = unchanged head): all 13 pass at the registry tolerance (fp32 2e-4, fp16 2e-2; errors 1e-7..5e-7, fp16 3.6e-4); bias 194,701 -> 85,733, ragged (n2 c20 w20) 1,092,797 -> 746,084, odd channels 81,835 -> 46,702, narrow 5x5 image 56,130 -> 26,496, row stride 78,266 -> 35,569, 5x5 215,586 -> 122,584, valid 145,037 -> 58,923, 1x3 116,805 -> 81,975, fp16 3x3 207,722 -> 38,348; **dilation 2: compile-failure on the unchanged head** (upstream's template has no dilation; the descriptor template adds it: 107,972, pass); stride 2 (81,990), grouped (106,706) and 1x1 (10,015) keep upstream's lowering and their cycles are identical to the base.
`make compiler` on the synced tree: exit 0 (compiler-unit 195 tests PASS, 67 skipped; compiler-ir SKIP, tnca-opt not built on thor), `make_compiler_new.log`.
Running: sim (single-core RTL) of the touched tiny/small points, the default-change audit (113 original points compiled with both trees, kernel text and launch structure compared), then the tiny tier.

## Final status 2026-12-07 (all gates of the plan finished; template = `python/tnca/conv_template.py` at e09c09a7)

Template choice: row tiling (lanes = consecutive output columns of one row) where the width is a multiple of the 16-lane tile, **flat tiling** (lanes = consecutive output pixels of the image plane, a lane select drops the lanes whose tap wrapped across a row end) for stride 1 and output width = input width with a width that is not a tile multiple (conv2d/resnet tiny W=8 and large W=56). Final TLM numbers: `tlm_tables.txt` (`tlm/tlm_fin8b.json`), flat only: tiny 26,338 (2.04x), large 122.7 M (1.98x); resnet tiny 66,169 (1.82x), large 268.1 M (1.85x).

**Single-core RTL stand-in (sim), `core-vrf-sync-v5-x8-g2c4-dp`, default knobs, unchanged R42 head `6feda543` vs final (`sim/*.jsonl.gz`, per-launch cycles inside):**
| point | head | final | ratio |
|---|---:|---:|---:|
| conv2d tiny | 110,395 (3,095 + 3,268 + 104,032) | 47,822 (2,006 + 45,816) | 2.31 |
| conv2d small | 501,983 (17,716 + 26,224 + 458,043) | 181,096 (16,048 + 165,048) | 2.77 |
| resnet_block tiny | 246,924 | 118,555 | 2.08 |
| resnet_block small | 1,054,633 | 440,746 | 2.39 |
All four pass at the registry tolerance with the same max_rel_err as the head (2.26e-7, 4.39e-7, 1.28e-7, 2.06e-7). The conv2d small and medium sim of the final code was run on the v2 tree, whose row-tiling kernel is byte-identical to the final one for the small point (`.s` md5 equal, `d_conv_small_v2` / `d_conv_small_v4` on thor). Medium and large: TLM only.
Default-change audit (113 original points compiled with the head tree and the final tree, native device path, kernel code text and launch structure compared; `audit/`): **105 unchanged, 8 changed = exactly the 4 conv2d and 4 resnet_block points**. `make compiler`: exit 0 (`make_compiler_new.log`). New test `tools/performance_harness/test_conv_descriptor.py` (native device against the TLM): 6 tests OK, 29 s (`test_conv_descriptor.log.gz`); existing conv test `test_depthwise.py`: 4 tests OK on both the head and the final tree (`test_depthwise_fin_base.log.gz`). `TNCA_CONV_ROWTILE=0` reproduces the head's three conv kernels byte for byte (checked by `.s` md5 on the tiny point).
Tiny tier: not the whole tier (about 2 h of single-core wall time per tree, 4 h for both). Run: the two touched tiny points plus a sample of six unchanged tiny points on both trees (see the last lines below); every other tiny point has identical kernel code text and launch structure in the audit, so the same instructions run on the same simulator.
DSE rule (model), 8 points: geometric mean TLM ratio 2.039; factor on the 145-point geomean **1.040** (`dse_effect_final.txt`). Derived (not measured) upper reading with the board's 1,078 cycles per fp32 `mm` step instead of the TLM's 1,494 on the two large points: about 1.049.
Not done: stride > 1 along the width (falls to upstream's template, unchanged), grouped, transposed; no board measurement.
Tiny-tier sample (sim, head vs final, `tiny_sample_cmp.txt`, `sim/smp_*.jsonl.gz`): add fp32 n256 825/825, attention_decode 9,181/9,181, layernorm 2,043/2,043, matmul fp32 3,184/3,184, softmax fp32 1,340/1,340, transpose 2,268/2,268: 6/6 pass, cycles identical, 0 slower. Together with the two touched tiny points above (conv2d 2.31x, resnet_block 2.08x), 8 of 27 tiny points were run; the other 19 have identical code in the audit and were not re-run.
