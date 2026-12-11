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

## 2026-12-11 ~18:15 HKT -- FINAL REPORT OF THE WORKER (code `afb41f7d`; every number is labelled sim = single-core RTL stand-in, TLM = SystemC model, board = round-4 records, derived)

### Findings (mechanism with evidence)
1. Where the cycles of the 32 attention-bearing points of the 145 go (board, round 4; `board_split_round4.txt`, `attention_share_round4.txt`): the attention path is 100 % of the 13 `op.attention_*` points and 13-52 % of the 19 model points.
   op.attention_prefill large (196.8 M board cycles): QK template 27.7 %, PV template 25.0 %, softmax reduction 44.4 %, copies 3 %.
2. The two attention GEMMs run on the VECTOR unit, not the matrix engine: upstream's decomposition converts q, k, v of an fp16 point to binary32, so Inductor generates `bmm` in binary32, and a binary32 template is `t.ld.async.w` + `vf.fma` loops (static: 256 `vf.fma` in the tiny QK template, no `m.mma`).
   Board MAC per cycle of those templates (`template_rates_round4.txt`): 9.8 (QK) / 10.9 (PV) at large, 10.7 / 11.1 at xl, 8.6-10.3 at small / medium; the fp16 `mm` template of op.matmul runs at 54.8 and the binary32 `mm` at 11.4 (nt worker, same records).
3. The 2,669-word pointwise sdpa kernel of the tiny worker's finding (`..._unsafe_view_add_clone_expand_mul_transpose_unsqueeze_view_7` of llama_prefill) is the RoPE'd K written TRANSPOSED (K^T for the binary32 QK product, scaled and converted to binary32): static histogram `v.ld.w` 368, `v.st.w` 256 (word-granular loads and stores of every element), `v.add` 226, `v.cmp.lt` 177, `v.splat` 175, `p.and` 128, `v.mul` 113: it is load/store-unit bound by element-wise accesses.
   Sim: 42,292 of the 154,330 cycles of one layer of llama_prefill/tiny (2 layers: 27 % of the point; head 308,660). It exists only because the decomposition made `k^T * scale` a pointwise op; with K handed to the template as it is (the template reads the K tile transposed, `t.ld.async.h.t`; board NT = NN at non-aliasing strides, nt worker) it is a 301-word contiguous RoPE kernel (8,676 cycles).
4. The softmax kernel of a causal prefill at the first version of this work was 13 instructions per score because of a 64-bit lane-wise compare (see milestone 2); int32 index tensors give 311 words instead of 1,889 for the 512-column block.
5. A GEMM template with K (PV) or N (QK^T) not a multiple of 16 masks every load of its loop; a decode cache of p + 1 keys is never a multiple.
6. Padding a decode product to the matrix engine's 16 rows wins for a KV cache that is an input (op.attention_decode: sim 251,296 -> 118,274) and LOSES for a model's concatenated + expanded K/V (a copy of the cache per layer; TLM llama_decode medium 0.883x before `tnca::skinny_bmm`).

### What changed (files; defaults on, ablations `TNCA_SDPA_MIXED=0` (everything: kernel texts identical to the head, 3 points) and the per-feature knobs listed in the docstring)
- `python/tnca/attention_decomp.py` (new): fp16 / bf16 operands for QK^T and PV (binary32 accumulate in the template, binary32 scale / mask / softmax), causal query blocks of 128 rows (bit-identical to one block), int32 mask indices, GQA fold (no K/V copies for `enable_gqa`), late normalisation (P = exp(s - max) rounded to the operand dtype, the row sum divides the PV result; the division and the token-major copy fuse into the PV template epilogue), the keys past the last whole 16 through multiply-and-sum, the scale applied to q when no mask separates it from the softmax (Inductor's scaled-softmax rewrite adds a second max and a finiteness test otherwise), `tnca::skinny_bmm` for products of fewer than 16 rows (lowering: template for a buffer operand, Inductor's multiply-and-reduce for a fusible producer). binary32 inputs keep the upstream decomposition.
- `python/tnca/inductor.py`: the hook in `_decompose_cpu_attention` (8 lines).
- `python/tnca/test_attention_decomp_cpu.py` (new, 6 tests); `tools/r42/sdpa/` (board_split, attn_share, template_rates, numeric_check, cmp_table, proxy_points, run_with_proxies, make_gains, estimate145); `evidence/r42/sdpa/`.
- Numerics: the products are fp16 x fp16 with binary32 accumulation, probabilities rounded to fp16 (flash-attention's precision): `max_rel_err` of the op points (sim) 9.6e-5 .. 3.1e-4 at the head -> 3.0e-4 .. 4.6e-4 (tolerance 2e-2; TLM proxies up to 5.3e-4); model points identical to the head to all digits (gpt2_block tiny, llama_prefill tiny) or +1.5 % (llama_decode tiny 2.503e-4 -> 2.542e-4; tolerance 5e-2); eager stress test (q, k times 3) worst 4.1e-3. No tolerance changed.

### Gate results
- `make compiler` (thor, synced tree): exit 0, `compiler-unit PASS 211 tests, 67 skipped` (`make_compiler_fin2_tail.txt`).
- Compile audit of the 32 attention-bearing points (native board path): 32 of 32 compile, no host fallback, no schedule / rctx / window fallback in an attention kernel (`audit32_fin2_summary.txt`).
- Single-core RTL (sim), `sim/table_tiny_small.md` (7 points; tolerance of each point unchanged; head arms of llama_decode / llama_prefill tiny = the tiny worker's table of the merged tree, same code):
| point | status base/cand | base cycles | cand cycles | base/cand | max_rel_err base | max_rel_err cand | tol |
|---|---|---|---|---|---|---|---|
| model.gpt2_block/tiny/fp16-d64-h4-b1-s16 | pass/pass | 143773 | 111654 | 1.288 | 0.00028864731984040254 | 0.00028864731984040254 | 0.05 |
| model.llama_decode/tiny/fp16-b1-p16 | pass/pass | 166814 | 169290 | 0.985 | 0.0002503395080566406 | 0.00025419890880584717 | 0.05 |
| model.llama_prefill/tiny/fp16-b1-s16 | pass/pass | 308660 | 206618 | 1.494 | 0.0002256929874420166 | 0.0002256929874420166 | 0.05 |
| op.attention_decode/small/fp16-b1-h4-l256-d32 | pass/pass | 251296 | 118274 | 2.125 | 9.641051292419434e-05 | 0.0002969503402709961 | 0.02 |
| op.attention_decode/tiny/fp16-b1-h2-l16-d16 | pass/pass | 7263 | 6690 | 1.086 | 0.0002162456512451172 | 0.0004126429557800293 | 0.02 |
| op.attention_prefill/small/fp16-b1-h4-s64-d32 | pass/pass | 579755 | 212219 | 2.732 | 0.00030923458085006274 | 0.00043023275760664995 | 0.02 |
| op.attention_prefill/tiny/fp16-b1-h2-s16-d16 | pass/pass | 21993 | 8332 | 2.640 | 0.0002356018538251215 | 0.0004580165973911657 | 0.02 |

points compared 7; geomean base/cand 1.6372; slower by more than 2 %: none

Per-launch (sim): `op.attention_prefill/small` head 579,755 = QK template 142,732 + softmax reduction 201,168 + PV template 134,612 + five copy / pad / transpose kernels 101,243; candidate 212,219 = QK 50,788 + softmax (persistent, 256 rows) 110,107 + PV 51,324 (the K^T copy, the scale / convert kernels and the permute copy are gone: 7 launches -> 3).
`op.attention_decode/small` head 251,296 = QK reduction 110,965 + softmax 15,783 + PV reduction 116,260 + 8,288; candidate 118,274 = QK template 50,756 + PV template 26,932 + zero-filled probability pad 30,908 + softmax 4,446 + small kernels (the pad is the next thing to remove).

- Slower than the head by more than 2 % (sim, TLM): none. Slower by less: `model.llama_decode/tiny` +1.5 % in the sim (166,814 -> 169,290): the product of a model's concatenated K/V keeps the multiply-and-reduce form (persistent PV reduction 20,496 -> 19,208, softmax -446) but the padded-q concatenation that the template branch would use is built before the lowering chooses and is executed although unused: +4,218 cycles for two launches of that pad kernel; TLM (dse_base): llama_decode small 1.065x, medium 1.015x faster; link-2-like config 1.082x / 1.020x.
- TLM (model; usable families gpt2_block, llama_decode, llama_prefill) `tlm/table_tlm.md`, dse_base configuration (the validated model) and link-2-like configuration `l2`:
  gpt2_block small 1.322 / 1.370, medium 1.292; llama_prefill small 1.404 / 1.513; llama_decode small 1.065 / 1.082, medium 1.015 / 1.020 (head / candidate). attention_decode (borderline family) small 1.198 / 2.077, medium 1.307; attention_prefill (NOT a usable family: the model is 1.35x too slow) small 2.778 / 3.262, medium 3.993. The stand-in says decode small 2.125 and prefill small 2.732.
  Proxy and real shapes (not usable families; the numbers say what the structure does, not what the board shows): prefill h2 s256 d64 5.00x, h2 s512 d64 6.14x (l2: 7.93x), GQA h4 kv2 s512 d128 5.48x; **real `op.attention_prefill/large`: head 271,318,644 -> candidate 43,796,142 = 6.195x** (the board head is 196,803,432: the model is 1.38x too slow); decode h4 l1024 d64 1.79x, h8 l2048 d64 1.95x (l2: 4.01x), GQA h8 kv4 l2048 d128 4.37x (l2: 9.67x); **real `op.attention_decode/large`: 14,797,386 -> 7,719,417 = 1.917x** (board head 20,463,367: the model is 0.72x, too fast).

### Estimate for the 145-point geometric mean (derived / model, NOT a measurement; `estimate145_output.txt`, `gains_central.json`, `gains_low.json`, tools `make_gains.py`, `estimate145.py`)
Method: the 32 attention-bearing points get a per-point gain (cycles old / new) from the nearest evidence: sim ratio (tiny), TLM ratio of the same point (small / medium; usable families directly, the others labelled), attention share of the point (board kernels named `scaled_dot_product_flash_attention`) combined with the gain of the same attention shape for the large / hbm / xl points (prefill: TLM real large 6.195x and the GQA proxy 5.48x divided by the model's 1.378 slowness on that family = 4.5x; decode large: TLM real 1.917x; **xl decode: TLM real 1.028x** (l2048: 14,007,943 -> 13,626,695; l8192 cand 53.9 M), because the xl points and the models hand K and V to the attention ALREADY REPEATED to the query heads (`archbench.xl.GQA`, transformers' `repeat_kv`): the operand of the decode product is then a fusible producer and keeps the multiply-and-reduce form; the unrepeated GQA proxy (grouped K/V, `enable_gqa`) is 4.37x (l2: 9.67x) in the same model; model decode with fusible K/V: 1.0). The 113 other points have gain 1.
Round-4 board geomean 2.7785 (145 points, device time); **central: 3.025x (factor 1.089), low (log-gains of the derived / TLM points halved, stand-in points x 0.65, the tiny worker's carry-over range): 2.904x (factor 1.045)**. These factors are relative to the round-4 board numbers; they are not additive with the other round-5 workers' estimates (nt, conv, fp8, tiny), whose changes touch other kernels of the same points only for the model blocks.
The prefill / decode ops at tiny / small tiers are the only stand-in measurements; every large / hbm / xl entry is a model extrapolation (the prefill attention family is not usable in the TLM: the factor above is a correction by the model's own bias, not a validation).

### Not done and why
- No board, no three-core stand-in (a 3-core RTL run of an attention point is hours). No sim of medium / large (hours); `op.attention_decode/medium` and the models at small / medium only in the TLM.
- The probability pad of a decode product (30,908 of 118,274 cycles at small, sim; the cost is the stores of 16x the data): a stride-0 view of the single row (`TNCA_SDPA_PAD_VIEW=1`) is accepted by the native path (compiles to the template without a pad kernel) but the stand-in path copies it, so it is untested on RTL and left off. `slice_scatter` into `empty`, an `empty_strided` piece in the concatenation and a lowering-built q pad all produce 2,000-word masked-select kernels (Inductor forms the in-place `ConcatKernel` only for realised buffers).
- A persistent softmax for rows of 128 (the first causal block) and a multi-row softmax program: the softmax is now the largest kernel of prefill small (110 k of 212 k).
- The importer's `_narrow_compare` peephole handles only `x.to(int64) <cmp> constant`; the compare of two sign-extended int32 values (any mask built from int64 `arange` with a row-dependent bound) is still scalarised lane by lane: general compiler fix, no benchmark point needs it after this change.

### Ablation knobs
Every per-feature knob at 0 (`TNCA_SDPA_CAUSAL_CHUNK`, `_FOLD`, `_PAD_ROWS`, `_LATE_NORM`, `_KEY_TAIL`) compiles llama_decode/tiny, op.attention_decode/small, op.attention_prefill/small and llama_prefill/tiny in the native path (compile-only, `ablate.log` in the run directory: 4 of 4 each); `TNCA_SDPA_MIXED=0` reproduces the head's kernel texts exactly (3 points). The knobs are part of the compile-cache identity (every `TNCA_*` variable is).
Not measured: cycles of the individual ablations (each is one run of the same points; only the three-way "head / candidate" tables above were run).

### Remaining ideas, ranked by expected gain on the 145-point geomean (derived)
0. (largest, found last) Recognise the `repeat_kv` pattern (`expand` + `reshape` of K and V to the query heads, feeding the attention) and hand the grouped K/V to the decomposition (`enable_gqa` form): the xl decode points (3), the llama / fp8 model decodes (7) and the xl prefill all give K/V already repeated, so the fold of this change and the template form of the decode product do not apply to them; TLM, same model: real xl decode 1.03x, unrepeated GQA proxy 4.37x (l2 config 9.67x).
1. Remove the zero-filled probability pad of the decode product (30,908 of 118,274 sim cycles at op.attention_decode/small; about a quarter of every template-form decode point: 7 `op.attention_decode` points, ~+1 % on the geomean if the decode points gain 1.3x more): a GEMM template with M = 1 (descriptor out-of-bounds rows are zero) instead of a padded A, or the single row broadcast (stride 0) once the native path is exercised on RTL.
2. Per-program template overhead (descriptor build, scalar division preamble, fences: ~450 cycles of every GEMM program, `evidence/r42/tiny/PROGRESS.md` for the matmul tiny split): the QK template of prefill / decode runs 2-4 MMA steps per program, so it is overhead bound (decode small: 793 cycles per program in the sim). A persistent program loop that builds the descriptors once per context would help every short-K GEMM.
3. Softmax kernel of the prefill (now the largest kernel of attention_prefill small: 110 k of 212 k sim cycles): persistent rows of 128 (the first causal block), several rows per program to overlap the reduction latencies.
4. The scaled-dot-product on the K/V of a model (decode, `repeat_kv` + `cat`): a decode product with fusible K/V keeps the reduce form; the template form with the cache as a buffer would win if the model passed `enable_gqa` and kept the cache in a buffer (the audit shows the fold works for that call form).
5. binary32 scores (`out_dtype`) from the QK template for accuracy headroom; the `_narrow_compare` peephole for two sign-extended operands.

### Decisions for the author
- The default numerics of fp16 / bf16 attention change from "binary32 matrix products" to flash-attention's precision (fp16 operands and fp16-rounded probabilities, binary32 accumulation and softmax), inside every point's frozen tolerance (op: 2e-2 against 3.0e-4 .. 4.6e-4 measured); `TNCA_SDPA_MIXED=0` restores the head. The author may prefer to keep binary32 scores (idea 5) before a board round.
- Whether the board round 5 should include this branch (derived estimate 2.90x .. 3.03x on the round-4 basis, alone; none of it measured on the board).

### Addendum (18:40 HKT): the repeat_kv diagnosis, measured
TLM (dse_base) with the xl module (`archbench.xl.GQA`: K / V repeated to the query heads before the attention) at reduced size: prefill h4 kv2 s512 d128 49,812,827 -> 9,311,889 = **5.35x** (the unrepeated proxy 5.48x: the prefill gain does not depend on the fold); decode h8 kv4 l2048 d128 7,052,042 -> 6,822,495 = **1.034x** (unrepeated: 4.37x). The real `op.attention_decode/xl` l2048 gives 1.028x. So the prefill estimate stands and the decode-xl / model-decode entries are about 1.0x until the `repeat_kv` pattern is recognised.
