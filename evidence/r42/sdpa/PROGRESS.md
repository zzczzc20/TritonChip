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
