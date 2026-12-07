# R42 round 5 integration gate (worker int5): merged tree e29087c5 against 6feda543

Branch R42-int5 (worktree at R42 e29087c5). Domains: compile-only / static = kernels compiled, none run; sim = single-core RTL stand-in; board = round-4 records only (nothing measured on the board here).

## Milestone 1 (2026-12-08 00:05 HKT, thor tmp232)

### 1. Environment (thor ~/tc_env/torchenv against the round-4 board records, env.* fields of ab-int4 and xl-cand4 formal.jsonl)
| | board (acf3019, records) | thor (tmp232) |
|---|---|---|
| python | 3.10.12 (GCC 11.4.0) | 3.12.3 (GCC 13.3.0) |
| torch | 2.14.0+cpu | 2.14.0+cu130 (git 08187d9e, CUDA 13.0 build; CUDA_VISIBLE_DEVICES='' in every run) |
| triton | 3.8.0 | 3.8.0 |
| machine | x86_64 | aarch64 |
| numpy | not in the records | 2.5.3 |

Same torch release number and same triton: the Python sources of Inductor (the internals that gemm_prepack.py, conv_template.py and tiny's inductor.py changes use: `V.graph.no_fuse_buffer_names`, `ir.ExternKernel.require_contiguous`, `ir.ExternKernel.require_stride_order`, `select_algorithm.realize_inputs`, `lowering.lowerings`, `kernel.conv`, `triton_heuristics.triton_config_reduction`) are the same release; every one of them is present and works on thor (the whole audit compiles through them). That the board's +cpu build has the same Python-level Inductor is derived from the version string (the board's torch git hash is not in the records); it was not looked at (the board host is not allowed).
Risks named, none fixed: (a) python 3.10 on the board against 3.12 here: the 12 product files changed since 6feda543 (compiler/python/tnca_cc/{codegen,frontend,mathlib,optimization,rctx_spmd,schedule,wide}.py, python/tnca/{aot,conv_template,gemm_prepack,inductor}.py) parse with `ast.parse(feature_version=(3,10))`, contain no f-string that needs 3.12 quoting, and no 3.11/3.12-only stdlib name (scan: `py310scan.py`; the hits are MLIR op names and prose, not Python API) - a syntax/name scan, not a run on 3.10; (b) aarch64 against x86: CPU reference results and host constant folding (Inductor folds constants with CPU torch) can differ in the last bit between the two builds, so a max_rel_err measured here is not bit-equal to one on the board and the kernel text hash of a point with host-folded constants could differ between thor and the board host (the two trees are compared on the same host, so the comparison below is unaffected); (c) the +cu130 build on thor against +cpu: `torch.backends.cudnn.fp32_precision`, read by the conv template for ALLOW_TF32, is the same expression the upstream convolution template reads.

### 2. make compiler (thor, ~/r42/int5, merged tree): exit 0
`compiler-unit PASS 211 tests, 67 skipped`; ISA/target/consistency checks PASS; `compiler-ir SKIP` (tnca-opt not built on thor, the same for every worker). Log: `make_compiler.log`. (Workers' own counts: nt 195, fp8 206, tiny ?, merged 211.)

### 3. Compile-only audit of the 145 points (started)
Tool `tools/r42/int5/audit145.py` (new, measurement only): board environment (TNCA_ACTIVE_CORES=3, TNCA_TORCH_DEVICE=native, TNCA_TRANSFER_POLICY=resident, TNCA_BACKEND=fpga-u280-multicore, profile core-vrf-sync-v5-x8-g2c4-dp, every compiler knob at its default), tnca PyTorch device over a host-memory stand-in session (64 GiB heap), one fresh process and private caches per point, `default_change_audit.py child` for the per-kernel record. This path has no 384 KiB simulator heap: the 68 `capacity-exceeded` points of the earlier `archbench.run --compile-only` audits are compiled like the others. Runs: merged tree `~/r42/int5_out/audit_merged`, 6feda543 tree `~/r42/int5_out/audit_base` (git archive of the commit, `~/r42/int5_out/base`), points ordered tiny -> xl.
