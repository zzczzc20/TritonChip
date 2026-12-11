# R42 round 6, worker `sdpa` (branch R42-sdpa): attention path. Progress log (newest last)

Domains: board = round-4 records only (device-cycles-serial-grid, 3 cores, 135 MHz); sim = single-core RTL stand-in,
profile core-vrf-sync-v5-x8-g2c4-dp, default knobs; static = compiler output; nothing here is measured on the board.
Hosts: edits local, runs on thor `~/r42/sdpa` (candidate tree), `~/r42/sdpa_base` (unchanged R42 `7a6b137b`), outputs `~/r42/sdpa_out`.

## 2026-12-11 ~14:50 HKT (06:50 UTC) -- milestone 1: where the attention cycles go, and the mechanism of the GEMM share

### 1. Board split per kernel (round-4 records; tool `tools/r42/sdpa/board_split.py`; full table `board_split_round4.txt`, 32 attention-bearing points of the 145)
| point (board, 3 cores) | cycles | share of the point |
|---|---|---|
| op.attention_prefill large (h32 s512 d64) | 196.8 M | QK template 27.7 %, PV template 25.0 %, softmax reduction (16,384 rows x 512) 44.4 %, copies/transposes 3 % |
| op.attention_prefill small / medium | 258.8 k / 737.7 k | templates 47 % / 34 %, softmax reduction 35 % / 56 %, copies 17 % / 10 % |
| op.attention_prefill xl s1024 / s2048 (kv8 h16 d128) | 580 M / 2,297 M | templates 68-69 %, softmax 30-31 %, copies 1-2 % |
| op.attention_decode large / xl | 20.5 M / 21-82 M | 100 %: QK reduction (one program per score) 37-43 %, PV reduction (one program per output element, V column walked with row stride) 55-61 %, the softmax 1-2 % |
| model.llama_decode tiny / small / medium / hbm / large | 135 k ... 733 M | the two decode-attention reductions per layer = 21 / 40 / 48 / 22 / 13 % of the point |
| model.llama_prefill small / medium | 3.88 M / 6.13 M | attention kernels (QK/PV templates, softmax, the RoPE+K^T pointwise) about 45 % |
| model.gpt2_block tiny / small / medium / large | 85 k ... 341 M | attention 13-24 % |
| model.fp8_layer_decode / fp8_decoder_decode (xl) | 47 M / 1,591 M | decode attention reductions 44 % / 37 % |

MAC per board cycle of the attention GEMM templates: op.attention_prefill large 1.07 G MAC (the template computes the full s x s matrix, the mask is applied afterwards) / 103.7 M cycles = **10.3 MAC/cycle**, against **54.8** for the fp16 `mm` template of op.matmul and **11.4** for the binary32 `mm` (nt worker's table, same records).

### 2. Mechanism of the GEMM share (static, post-grad graph of Inductor on thor, `graph_pf_small.txt`)
Upstream's decomposition of `_scaled_dot_product_flash_attention_for_cpu` (`_scaled_dot_product_attention_math`, used by `_decompose_cpu_attention`) first converts q, k, v of an fp16 point to
**binary32** (`prims.convert_element_type ... torch.float32` on all three, scale folded into q and k in binary32), so both `aten.bmm` of attention are **binary32 GEMMs**: the QK^T and PV templates run on the binary32
`mm` rate (about 11 MAC/cycle) although the operands are fp16 (matrix peak 64 MAC/cycle/core). The scores and the probabilities are binary32 [b h l s] tensors (33.5 MB each at the large point), K^T is a separate binary32 copy kernel, and
the final `where(any(...))` for fully masked rows costs a third reduction in the softmax kernel although a causal row always has a key.
The pointwise sdpa kernel of the tiny worker's finding (`triton_poi_fused__scaled_dot_product_flash_attention_for_cpu__unsafe_view_add_clone_expand_mul_transpose_unsqueeze_view_7`, llama, 2,669 words): static histogram
`v.ld.w` 368, `v.st.w` 256, `v.add` 226, `v.cmp.lt` 177, `v.splat` 175, `p.and` 128, `v.mul` 113 ...: it is the RoPE'd K written TRANSPOSED (K^T for the QK GEMM): one gather-style 16x16 tile with word-granular
loads and stores of every element and lane-wise 2-D address math (5 input tiles); it costs 222.7 k board cycles per layer at llama_prefill/medium (14.5 % of the point over 4 layers). It exists only because the decomposition
materialises `k^T * scale` (a pointwise op on a transposed view) as the bmm operand.

### 3. Plan (evidence-ordered)
1. fp16/bf16 operands for the two attention GEMMs (binary32 accumulate in the template as for every fp16 GEMM, scale/mask/softmax in binary32, probabilities rounded to fp16 for PV): `python/tnca/attention_decomp.py`
   (knob `TNCA_SDPA_MIXED`, default on after the gates; `=0` is the ablation). Eager numerics check: `tools/r42/sdpa/numeric_check.py`.
2. No K^T copy (the template reads the K tile transposed, as a transposed weight; the nt worker's row-stride rule says no aliasing at head-dim strides).
3. Causal block skipping (queries in blocks, keys up to the block end), drop the all-masked-row reduction when the mask is only `is_causal`.
4. Decode: grouped-query fold (G query heads share a K/V head: M = G rows) so the QK/PV products can use the matrix engine instead of one reduction program per score / output element.

## 2026-12-11 ~15:00 HKT -- milestone 2: three mechanisms confirmed on the stand-in (domain: sim = single-core RTL, profile core-vrf-sync-v5-x8-g2c4-dp, default knobs; baseline = unchanged R42 `7a6b137b` tree `~/r42/sdpa_base`)

Code (uncommitted until the gates below ran; defaults ON, ablation knobs): `python/tnca/attention_decomp.py` (new) installed by `_decompose_cpu_attention` in `python/tnca/inductor.py`.
Unit test `python/tnca/test_attention_decomp_cpu.py` (5 tests OK on thor); eager numerics check `tools/r42/sdpa/numeric_check.py` (stress data q,k x3: max_rel_err 1.0e-3 .. 4.4e-3 against the binary32 reference; upstream 2.4e-4 .. 3.7e-4; the ArchBench tolerance is 2e-2).

1. fp16 GEMM operands (the mechanism of the 47-69 % GEMM share, section 2 above): `op.attention_prefill/tiny` 21,993 -> 14,681 (first version, sim), max_rel_err 2.36e-4 -> 4.42e-4 (tol 2e-2).
2. Mask in int32 (second mechanism, found in the first chunked-prefill compile dump, static): `torch.arange` is int64, so `cols <= rows + i0` compares two sign-extended i32 values; the importer's `_narrow_compare` peephole handles only a COMPARE WITH A CONSTANT, otherwise the 64-bit block is built lane by lane
   (`v.extract` 518, `v.insert` 384, `s.shli` 260, `s.or` 258, `s.cmp.le` 128 in a 1,889-word softmax kernel of the 512-column causal chunk, 13 instructions per score). With int32 index tensors the same kernel is 311 words. On the tiny point the persistent softmax launch is 9,217 cycles
   with the int64 compare in my first version (the base's own mask has a constant on one side: 7,868) and 4,506 with int32. So the first version was slower than the base in this kernel; this is a failure of the first version that is kept here.
3. `op.attention_prefill/tiny` with all three (fp16 GEMMs, int32 mask, no K^T copy / scale copies): **21,993 -> 9,970 cycles (2.206x)**, max_rel_err 4.42e-4. Launches 7 -> 4 (QK template 1,884 / softmax 4,506 / PV template 1,838 / output permute copy 1,742).
4. `op.attention_decode/tiny`: 7,263 -> 5,963 (first version, reductions kept) and 6,678 with the rows padded to the 16-row fragment for the matrix engine (two pad kernels of 1,163 each + two templates of 1,884 / 1,838 at this size, l = 16); whether the padded form wins at l = 256 .. 8192 is the open question of the decode work (small-tier runs in progress).
5. Failures kept: (a) the N-blocked 16x32x16 tile for `bmm` (extend `_gemm_blocking`): the bmm template has no descriptor variant, the blocked tile compiles to pointer loads (`v.ld.w` x160 in a 1,040-word template against 376) -> reverted. (b) `F.pad` for the zero rows lowers to a pointwise kernel that tests the row index as int64 (2,013 words, 512 `v.extract`); `torch.cat` with zeros is 195 words. (c) Inductor's scaled-softmax rewrite (`joint_graph.mul_softmax_pattern`) turns `softmax(x * c)` without a mask into a second maximum plus a finiteness test (477 words vs 317): the scale is applied to q when there is no mask.

## 2026-12-11 ~15:50 HKT -- milestone 3: the template K / N multiple, late normalisation, extension rows; first sim tables (domain: sim, single-core RTL, default knobs; head = unchanged R42 `7a6b137b`)
Commit `b63e5b8c` (code, defaults on, ablation knobs `TNCA_SDPA_MIXED / _CAUSAL_CHUNK / _FOLD / _PAD_ROWS / _LATE_NORM / _KEY_TAIL / _PAD_VIEW`).

Findings of this stretch (evidence = static dumps + the runs below):
- The base binary32 attention GEMMs do not use the matrix engine at all: the base QK template of `op.attention_prefill/tiny` is `t.ld.async.w` + 256 `vf.fma` (vector FMA loop), the fp16 ones are `m.mma.dp.async.k16.f16` + `t.ld.async.h` (`.h.t` for the transposed K). That is the whole of the 10.3-11.4 MAC/cycle against 54 on the board.
- A template whose K (PV product) or N (QK^T product) is not a multiple of 16 masks EVERY load of its K loop / B tile (`tt.load ... %mask` in the K loop: element-wise `v.ld.w`; a decode cache of p + 1 keys is never a multiple of 16: llama_decode p16 has 17 keys, a 891-word template instead of 326). `product` / `scores_of` in `attention_decomp.py` give the template the whole 16-key tiles and the last `c % 16` keys a multiply and a sum (`TNCA_SDPA_KEY_TAIL=0` = the ablation).
- Late normalisation (flash-attention's form: P = exp(s - max) in fp16, the row sum divides the PV result): the softmax kernel is two passes instead of three; the permute copy and the division fuse into the PV template epilogue: `op.attention_prefill/tiny` softmax launch 4,506 -> 3,636, copy kernel gone (PV template 1,838 -> 2,812 including the copy that was 1,742): **8,332 cycles** (head 21,993 = 2.64x).
- Prologue fusion into a template (Inductor fuses a single-user pointwise producer into the A/B operand loads) gives pointer loads with index arithmetic instead of descriptor transfers: in the first version the O-projection `mm_t` of llama_prefill/tiny absorbed the attention output's permute copy (1,899 words, 24,562 cycles per layer against about 9,200 + a copy kernel); with the permute copy now an epilogue of the PV template that template is not generated (kernel list of v5; to be confirmed by the final run below).
- Sim vs native path: `archbench.run` (the sim path) uses CPU tensors, the board uses the `tnca` device. They differ in Inductor's `tuned_bmm`: the CPU branch makes a stride-0 view contiguous (a copy kernel), the native path hands it to the template as it is (`tools/r42/int5/audit145.py` compile-only, native env). `TNCA_SDPA_PAD_VIEW=1` (stride-0 rows instead of the zero-filled copy of P) therefore cannot be measured on the stand-in; it is left off (default) and untested on RTL.
Numbers so far (sim cycles, `max_rel_err` all digits):
| point | head | candidate | ratio | max_rel_err head / cand |
|---|---|---|---|---|
| op.attention_prefill/tiny | 21,993 | 8,332 | 2.640 | 2.356e-4 / 4.580e-4 |
| op.attention_decode/tiny | 7,263 | 6,690 (v5) | 1.086 | 2.162e-4 / 4.126e-4 |
| op.attention_decode/small | 251,296 (own run) | 118,274 (v5) | 2.125 | 9.641e-5 / 2.970e-4 |
| model.llama_prefill/tiny | 308,660 (tiny worker's merged table = head) | 245,916 (first version) | 1.255 | 2.257e-4 / 2.324e-4 |
decode small per launch (v5): QK template 50,756 (64 programs), PV template 26,932, softmax 4,446, **P padded to 16 rows 30,908** (60 programs: the stores of 16x the data), q pad/slice 5,000; head: QK reduction 110,965, softmax 15,783, PV reduction 116,260 + 8,288.
Failures kept: stride-0 `expand` rows (v6) are materialised on the stand-in (124,165 cycles, worse than the zero-fill cat 118,274); N-blocked bmm tile (pointer loads); the first llama_prefill run's prologue-fused 24.5k-cycle template.

## 2026-12-11 ~16:35 HKT -- milestone 4: model decode regression found by the TLM, fixed by a lowering-time choice (`tnca::skinny_bmm`); more sim numbers (commit `afb41f7d`)
- TLM (dse_base config of the nt worker, 3 cores; llama_decode is a usable family, DSE report 0.86): with the padded matrix-engine form for EVERY decode product (first version) `model.llama_decode` small 1,075,390 -> 1,107,242 (0.971x),
  medium 1,963,602 -> 2,222,935 (**0.883x**): the model expands and concatenates K and V before attention (`repeat_kv`, `torch.cat` with the cache); the GEMM template needs them as buffers, so each layer first copies the whole cache
  (`triton_poi_fused_clone_expand_unsqueeze`, 8 launches = 537,392 TLM cycles of the 2.22 M) where the base's multiply-and-reduce reads them through the fusion (537k of copies against 398k saved in the two templates).
- Fix: `tnca::skinny_bmm(a, a_padded, b)` (new in `attention_decomp.py`, lowering registered with Inductor's `register_lowering`): for an operand `b` that is an input / realised buffer (an `op.attention_decode` cache) the lowering takes the 16-row template; when `b` is still an unrealised
  pointwise producer (`ir.Pointwise` / `ir.Reduction` under the views: the cat + expand of a model) it keeps Inductor's own multiply-and-reduce, the base form. Not a shape or name rule: it is the cost rule "do not make a buffer of a fusible producer for a product that does not need it".
  TLM with the fix: llama_decode small 1,075,390 -> **1,009,833 (1.065x)**, medium 1,963,602 -> **1,935,179 (1.015x)** (`evidence/r42/sdpa/tlm/`). Sim: `op.attention_decode/small` 251,296 -> 118,274 (2.125x, same cycles as before the change: the template form is still taken for an input cache).
- Ablation identity (compile-only, native board path, `TNCA_SDPA_MIXED=0`): the kernel texts (sha256 of every kernel) of llama_decode/tiny (24 kernels), op.attention_decode/small (3), op.attention_prefill/small (7) are identical to the unchanged head's.
- Sim, final prefill-class code (sdpa_fin): `model.gpt2_block/tiny` 143,773 -> 111,654 (1.288x), max_rel_err 2.8864731984040254e-04 on both sides.
- Failures kept: `slice_scatter` into `empty` instead of a zero-filled cat (the pad becomes a 2,036-word masked select, i64 compares) ; `cat` with an `empty_strided` piece (a Nop buffer: Inductor then does not form the in-place `ConcatKernel` but a 2,811-word masked pointwise kernel); a lowering-built q pad (2,013 words, same cause) -> the q pad stays in the decomposition, the (large) probability pad is built by the lowering only on the template branch.

## 2026-12-11 ~17:30 HKT -- gates (code = `afb41f7d` + proxy points; tree on thor `~/r42/sdpa_fin2`, prefill-class points measured on the equivalent `sdpa_fin` = `b63e5b8c`: for products of 16 or more rows the two trees emit the same graph)
1. `make compiler` on thor, synced tree: **exit 0**, `compiler-unit PASS 211 tests, 67 skipped`, ISA / target / consistency checks PASS, `compiler-ir SKIP` (tnca-opt not built on thor, as for every worker) (`make_compiler_sdpa_fin2.log`, tail in `make_compiler_fin2_tail.txt`). New unit test `python/tnca/test_attention_decomp_cpu.py` (6 tests, eager CPU, OK) is not part of that target; `tools/r42/sdpa/numeric_check.py` (15 shapes / masks / GQA, chunk bit-identity) OK.
2. Compile audit, board native path, **all 32 attention-bearing points of the 145: 32 of 32 compile** (`audit32_fin2_summary.txt`; launches per point: op.attention_prefill tiny 3 / small 3 / medium 3 / large 16 / xl 34 and 66 (16 chunks at s2048); op.attention_decode 5-7; gpt2_block tiny 9 (13 in the board record of the head) ... fp8_decoder_prefill s2048 322); no host fallback; no `schedule_fallback`, `rctx_spmd_fallback` or `window_reuse_fallback` in any attention-path kernel (the only ones are the FP8 Hub kernel of the 5 fp8 model points, present before this change). Ablation `TNCA_SDPA_MIXED=0`: kernel texts identical to the head's (sha256, 3 points).
3. Single-core RTL (sim), merged head vs candidate, default knobs, tolerance of each point unchanged (`sim/table_tiny_small.md`; head arms of llama_decode / llama_prefill = the tiny worker's table of the merged tree, same code as the head: its numbers for prefill / decode / gpt2 tiny equal my own head runs to the cycle):
