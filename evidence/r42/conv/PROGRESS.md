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

Plan: (a) lower `aten.convolution` through the matrix path (explicit im2col + mm/addmm, a TNCA decomposition `python/tnca/conv_decomp.py`, same pattern as `linalg_decomp.py`); first experiment found that Inductor's prologue fusion inlines the im2col gather into the mm template (`triton_tem_fused_convolution_1` reads `in_ptr0` through `xindex // 12 % 3 ...`), which defeats the tile load again, so the im2col buffer must stay a separate kernel; (b) measure in sim (tiny/small) and TLM (all four tiers) against the unchanged head; (c) gates.
