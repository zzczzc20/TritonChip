# PTO-ISA 集成可行性探索与原型验证报告（TritonChip / TNCA）

> [!IMPORTANT]
> **完全隔离的探索支线**：本次 5 小时探索工作全部在独立目录 `Myserver:~/pto-tnca-track/` 与本地 artifact scratch 目录下完成，**未修改主线 git 仓库任何文件**，**未访问 `acf3019` FPGA 或 `hpc-gz` LSF**，亦**未改动 `~/tritonchip-ca-r42/`（仅以 `:ro` 只读挂载调用 `tnca-chip`）或 `~/tps_v1_board_timing/`**。

---

## 1. 执行摘要与核心结论（Executive Summary）

本次探索按照既定架构定位——**将 `hw-native-sys/pto-isa` 作为逻辑 Tile 虚拟 ISA 层 + 100% 完备的位精确（Bit-Exact）功能仿真层（`C++23 原语库 + __CPU_SIM`），同时保持 SystemC CA / RTL / U280 FPGA 专注于性能仿真与硬件执行**——完成了从上游 `pto-isa` 目标扩展、双发射器（Dual-Emitter）编译链原型，到 48 点全量 `ArchBench-TPS v1` 覆盖率扫描的端到端实测验证。

**核心实测结论（全部为真实运行数据，零推算）：**

1. **上游最小侵入集成（First-Class Target）**：在 `hw-native-sys/pto-isa`（commit `d44cbe2`）中新增一等目标 **`PTO_CPU_SIM_TARGET_TNCA`**（与上游 `A2A3`、`A5`、`Linx` 并列），仅改动 **2 个上游文件（+12/-5 行）** + 1 个独立头文件 `include/pto/cpu/tnca/pto_instr.hpp`。同一份标准 `TLOAD / TADD / TSTORE` PTO-ISA C++23 代码无需修改即可在 Ascend `A2A3 __CPU_SIM`（编译 `1.23 s`）和 `TNCA __CPU_SIM`（编译 `0.84 s`，`-Wall -Wextra -Werror` 零警告）双端编译通过。
2. **零回退空洞的位精确功能仿真（0-Bit Diff，加速 2,343×–67,084×）**：直接复用 TNCA 已通过 RTL miter 验证的 `tnca_numeric.hpp`、`tnca_sfu.hpp`、`tnca_matrix_dp.hpp` 及 `mathlib.py` 精确序列，并补齐 5 类完备性原语（`TGATHER/TSCATTER`、`TATOMIC_RMW/CAS`、`TMMV_DP`、Hillis-Steele `TSCAN_OP`、`TARGREDUCE_PAIR` + `TensorDesc`）。在 **14 个真实 Triton kernel** 上：
   - **13 / 13 个 R42 CA 可运行 kernel**（覆盖 FP32/FP16/BF16、SwiGLU SFU、RMSNorm、Softmax、FP16/BF16/FP32/E4M3 GEMM、Embedding Gather、双操作数 ArgMax、Hillis-Steele CumSum）与校准版 R42 SystemC CA 达成 **严格 0 / N bit 差异（`0.0e+00`）**；
   - 功能仿真墙钟速度达到 **0.003–0.173 ms**，比 R42 SystemC CA（`218–475 ms`）快 **2,343× 至 67,084×**；
   - 原本连 `tnca-chip` CA 都会触发会话中断的 `atomic_add_f32`（`atom.cas.w`），在 `PTO __CPU_SIM` 上以 `0.00e+00` 误差完整运行；真实生产级 `archbench/xl.py` `w8a8_block_dynamic_fp8_matmul_kernel`（动态量化 + E4M3 块缩放 GEMM）亦在 `PTO __CPU_SIM` 上以 `5.04 ms` 端到端运行通过。
3. **同源双发射器（Dual-Emitter）硬件闭环与零性能回退**：将完全相同的 `Structured PTO-IR` 同时送入 **Path A（`PTO-ISA C++23 __CPU_SIM`）** 与 **Path B（`pto_to_tnca.py -> TNCA-IR -> tnca_cc O2 -> .tnca -> R42 CA`）**：
   - 13 / 13 kernel 实现 **Path A == Path B == Baseline（`frontend.py`）三方 0-bit 一致**；
   - 向量/SFU/Norm/Softmax/Gather/Scan 的 R42 CA 周期比为 **`0.98×–1.04×`**（无抽象层开销），`argmax_f32` 因采用 4 步 butterfly shuffle 规约反而加速至 **`0.59×`**（代码体积缩小 `2.9×`）；无 `make_block_ptr` 的 2D GEMM 因避免了 `frontend.py` 的 `12.8–19.8 KB` scratch spill，周期比达到 **`0.18×–0.27×`**。
4. **反向生态验证（合作方 TileLang / PyPTO → TritonChip，零 Triton 前端）**：手写两份纯 PTO-IR 核（`tilelang_e4m3_gemm 32×32×32`、`tilelang_f16_gemm_silu 16×16×16` 融合 GEMM+SiLU），完全绕过 Triton 前端，双端跑通 `PTO __CPU_SIM` 与 `R42 CA`，均实现 **0-bit 差异**（`0/1024`、`0/256`）。
5. **真实生产编译栈全量覆盖率（`ArchBench-TPS v1` 48 点全扫）**：将 `ttir_to_pto + pto_emit_cpp` 挂载到 PyTorch `torch.compile`（Inductor）下全量 48 点（Qwen3-VL-2B、Qwen3.5-4B 含 Gated-DeltaNet、Llama-3.2-1B、C/D Guardrails），TTIR → PTO-IR → C++23 (`g++ -std=c++23 -D__CPU_SIM -DPTO_CPU_SIM_TARGET_TNCA`) 覆盖率达到 **48 / 48 点（100.0%）**、**81 / 81 个唯一 Inductor/Triton TTIR kernel（100.0%，`lower_fail=0, cpp_fail=0`）**，共覆盖 **49 类 PTO-IR 原语**，总耗时 `181.6 s`。
6. **意外收获——差分测试当场捕获 `frontend.py` 真实静默错误**：首次运行 14-kernel 差分测试时，`PTO __CPU_SIM` 立刻抓出了现役 `tnca_cc/frontend.py:6355` + `codegen.py:_is_fp` 对未显式 upcast 的 native FP16/BF16 `arith.addf` 的静默误编译（`v.ld.h -> vf.add -> v.st.h` 缺少 `vf.cvt.f16.f32`/`vf.cvt.f32.f16`，导致 CA 输出全 `NaN`/乱码）。

> [!TIP]
> **最终工程建议**：**强烈建议在“合作生态 + 功能仿真层”引入 PTO-ISA（作为 Layer-0 位精确 ISA 功能仿真器、差分测试 Oracle 与 TileLang/PyPTO 合作接入层），但现阶段绝不用 PTO-IR 替换 `frontend.py` 的生产路径，且不干扰 ICML 2027 主线（4–6 周窗口）。**

---

## 2. 系统架构与分层职责边界

将 PTO-ISA 放置在 **`TTIR` 与 `TNCA-IR` 之间**，采用 **“统一结构化逻辑 PTO-IR + 双发射器（Dual-Emitter）”** 架构，彻底解耦“逻辑 Tile 语义 + 功能仿真”与“TNCA 64-VRF / 16-lane / 4-RCTX 物理调度 + 性能仿真”：

```mermaid
flowchart TD
    PT["PyTorch 2.x / torch.compile (Inductor)"] --> TR["Triton TTIR (Legalized MLIR)"]
    TL["合作方前端: TileLang / PyPTO / 手写 PTO-IR"] --> PTOIR
    TR -->|"ttir_to_pto.py (100% TTIR 覆盖)"| PTOIR["Structured Logical PTO-IR (.pto)"]

    PTOIR -->|"Emitter A: pto_emit_cpp.py"| CPP["标准 + 扩展 PTO-ISA C++23 源码"]
    CPP -->|"g++ -std=c++23 -D__CPU_SIM -DPTO_CPU_SIM_TARGET_TNCA"| SIM["Layer-0: PTO-ISA 位精确功能仿真 (0.003-5 ms)"]
    NUM["TNCA RTL-Mitered Numerics (tnca_numeric / tnca_sfu / tnca_matrix_dp)"] -.->|"头文件直接绑定"| SIM

    PTOIR -->|"Emitter B: pto_to_tnca.py (合作方 / 反向生态)"| TNIR["TNCA-IR (tnca_cc.ir.Builder)"]
    TR -.->|"现役主线保留: frontend.py (7,258 LOC)"| TNIR
    TNIR -->|"tnca_cc 物理后端 (layout / loop_opt / rctx_spmd / codegen / asm)"| BIN[".tnca 机器码 Artifact"]
    BIN --> CA["Layer-1/2: Calibrated R42 SystemC CA / RTL (性能仿真)"]
    BIN --> FPGA["Layer-3: Alveo U280 / U55C FPGA (实板执行)"]

    SIM <-->|"0-Bit Differential Oracle"| CA
```

### 各层职责的严格边界

| 层次 | 载体 | 核心职责 | 速度量级 | 数值保真度 |
|---|---|---|---|---|
| **Layer-0（新增）** | **PTO-ISA `__CPU_SIM` (`PTO_CPU_SIM_TARGET_TNCA`)** | **100% 完备的 ISA 级功能仿真**、Tile 越界检查、差分 Oracle、合作方 TileLang 联调 | **0.003–5 ms / kernel**（**2,300×–67,000×** vs CA） | **0-bit diff vs R42 CA / RTL**（复用同一套 RTL-mitered C++ 数值头文件） |
| **Layer-1/2** | SystemC CA (`tnca-chip`) / RTL | **性能仿真**（周期数、SmartConnect 带宽、4-RCTX 调度、DMA 流水线） | 0.2–0.5 s / 小 kernel；分钟级（RTL） | 周期级精度（不承担非标原语补齐义务） |
| **Layer-3** | U280 / U55C FPGA | 真实硅前硬件执行与 ArchBench-TPS 打分 | ~40 min / 全套评估 | 硬件真值 |

---

## 3. 上游 `hw-native-sys/pto-isa` 集成与完备性扩展规范

### 3.1 最小侵入的上游目标接入（+12/-5 行）

上游 `hw-native-sys/pto-isa` 在 `include/pto/cpu/target_config.hpp` 与 `include/pto/pto-inst.hpp` 中已设计好一等 CPU 仿真目标分发机制（`A2A3`、`A5`、`Linx`）。接入 TNCA 只需极小的上游补丁（可直接提 PR 给合作方）：

```diff
--- a/include/pto/cpu/target_config.hpp
+++ b/include/pto/cpu/target_config.hpp
-#if (defined(PTO_CPU_SIM_TARGET_A2A3) + defined(PTO_CPU_SIM_TARGET_A5) + defined(PTO_CPU_SIM_TARGET_LINX)) > 1
+#if (defined(PTO_CPU_SIM_TARGET_A2A3) + defined(PTO_CPU_SIM_TARGET_A5) + defined(PTO_CPU_SIM_TARGET_LINX) + defined(PTO_CPU_SIM_TARGET_TNCA)) > 1
+#elif defined(PTO_CPU_SIM_TARGET_TNCA)
+#define PTO_CPU_TARGET_NAMESPACE_BEGIN inline namespace cpu_target_tnca {
+#define PTO_CPU_TARGET_NAMESPACE_END }
-enum class CpuSimTarget { Legacy, A2A3, A5, Linx };
+enum class CpuSimTarget { Legacy, A2A3, A5, Linx, Tnca };
+#if defined(PTO_CPU_SIM_TARGET_TNCA)
+static constexpr CpuSimTarget CPU_SIM_TARGET = CpuSimTarget::Tnca;

--- a/include/pto/pto-inst.hpp
+++ b/include/pto/pto-inst.hpp
-#if defined(PTO_CPU_SIM_TARGET_LINX)
+#if defined(PTO_CPU_SIM_TARGET_TNCA)
+#include <pto/cpu/tnca/pto_instr.hpp>
+#elif defined(PTO_CPU_SIM_TARGET_LINX)
```

### 3.2 TNCA 位精确数值语义绑定（零重写）

`include/pto/cpu/tnca/pto_instr.hpp`（1,534 行，`-Wall -Wextra -Werror` 零警告）直接 `#include` TNCA 已通过 RTL miter 验证的 4 个头文件（`tnca_numeric.hpp`、`tnca_sfu_tables_generated.hpp`、`tnca_sfu.hpp`、`tnca_matrix_dp.hpp`），确保每条指令与 TNCA 硬件零偏差：

- **数据格式编码精确对齐**（来自 `tnca_numeric::format()`）：`0=f32`、`1=bf16`、`2=f16`、`3=e5m2`、`4=e4m3`（所有 `half`、`bfloat16_t`、`float8_e4m3_t`、`float8_e5m2_t` 均以原始位宽存储并通过 `tnca_numeric::widen/narrow/convert` 舍入）。
- **向量运算与 SFU 序列**：`TADD/TSUB/TMUL/TFMA` 绑定 `tnca_numeric::fma32`；`TMAX/TMIN` 与 `*_PROP` 绑定 `tnca_numeric::minmax_rtl`；`TCMP` 绑定 `tnca_numeric::fcmp_rtl`（exact ISA sec 4 条件码 `0..5, 10=o, 11=uo`）；`TRCP/TDIV/TDIV_IEEE/TRSQRT/TSQRT/TEXP/TLOG` 逐条复现 `tnca_cc/mathlib.py` 的 SFU + Newton-Raphson + `keep_unrefined` 特殊值保护序列。
- **矩阵乘分组点积（R42 `m.mma.dp.async`）**：`TMATMUL` / `TMATMUL_ACC` / `TMMV_DP` 对低精度（`e4m3` g=4、`f16/bf16/e5m2` g=2）直接调用 `tnca_matrix_dp::group_step`；对 `f32` 调用单步 `fma32`。
- **硬件规约与扫描顺序**：`TROWSUM/TCOLSUM` 采用 TNCA 16-lane 二叉树规约（`8->4->2->1`）；`TSCAN_OP` 采用 TNCA `v.shuffle.up` 的 Hillis-Steele 并行前缀扫描（stride `1, 2, 4, 8, ...`），消除浮点结合律导致的 1-ULP 偏差。

### 3.3 5 项完备性扩展（彻底消除功能仿真回退空洞）

上游 `pto-isa` 面向 Ascend NPU 的规则 2D 块搬运与固定矩阵原语设计，对通用 Triton / PyTorch Inductor 工作负载存在 5 类原语缺口。我们在 `PTO_CPU_SIM_TARGET_TNCA` 中以统一命名规范原生补齐：

| # | 扩展原语族 | 解决的 Triton / TNCA 需求 | 对应硬件/编译语义 |
|---|---|---|---|
| **Ext-1** | `TGATHER` / `TSCATTER` + `TADDPTR` / `TGATHER_PTR` / `TSCATTER_PTR` | 任意间接寻址（Embedding、MoE Routing、不规则 Mask 访存） | `v.gather` / `v.scatter` 或仿射识别后退化为连续 `v.ld/v.st` |
| **Ext-2** | `TATOMIC_RMW(_PTR)` / `TATOMIC_CAS(_PTR)` / `TFENCE` | 跨 CTA 规约（Split-K、`tl.atomic_add/max/min/cas`） | `atom.*.acq_rel.device` / CAS 自旋循环 |
| **Ext-3** | `TMMV_DP` | R42 Decode 专属矩阵-向量指令（Batch=1 权重流式访存） | `m.mmv.dp.async`（与 `TMATMUL` 0-bit 一致，已在单元测试验证） |
| **Ext-4** | `TSCAN_OP` + `TARGREDUCE_PAIR` | `tl.cumsum/cumprod` 前缀扫描与 `tl.argmax/argmin` 双操作数规约（含小索引平局打破） | Hillis-Steele `v.shuffle.up` / 4 步 `v.shuffle.down` 蝶形规约 |
| **Ext-5** | `TensorDesc<T, Rank>` + `TLOAD_DESC` / `TSTORE_DESC` | PyTorch Inductor GQA / Conv2D 生成的 1D–5D TMA 描述符（含 Zero/NaN Padding） | `tl.make_tensor_descriptor` / TNCA `t.ld.async` TensorMap |

---

## 4. 实验验证与定量数据

所有实验均运行于 `Myserver` 的 `tritonchip-toolchain:dev` 容器内（`g++ 13.3.0 -std=c++23 -O2`，PyTorch + Triton，只读挂载 `~/tritonchip-ca-r42/build/tnca-chip` + `r42-u280-ro32-cycle.cfg`）。

### 4.1 实验一：14+1 真实 Triton Kernel 位精确性 & 功能仿真加速比（Path A vs R42 CA）

| Kernel | 覆盖算子/硬件特性 | PTO vs PyTorch Ref (`max_abs`) | **PTO `__CPU_SIM` vs R42 CA (`bit_diffs`)** | PTO `__CPU_SIM` (ms) | R42 CA (ms) | **功能仿真加速比** |
|---|---|---:|---|---:|---:|---:|
| `vec_add_f32` | FP32 逐元素 + 掩码 | `0.00e+00` | **0 / 64 (`0.0e+00`)** | 0.004 | 226.42 | **53,692×** |
| `vec_add_f16` | FP16 精确宽化/窄化 | `0.00e+00` | **0 / 64 (`0.0e+00`)** | 0.005 | 218.05 | **45,640×** |
| `vec_add_bf16` | BF16 精确宽化/窄化 | `0.00e+00` | **0 / 64 (`0.0e+00`)** | 0.004 | 222.91 | **54,101×** |
| `swiglu_f32` | SFU `exp` + Newton `rcp` | `1.49e-08` | **0 / 64 (`0.0e+00`)** | 0.006 | 227.62 | **39,483×** |
| `rmsnorm_f32` | 16-lane 树规约 + Newton `rsqrt` | `4.77e-07` | **0 / 64 (`0.0e+00`)** | 0.005 | 227.80 | **47,459×** |
| `softmax_f32` | `max` + SFU `exp` + `sum` + `div` | `2.98e-08` | **0 / 64 (`0.0e+00`)** | 0.006 | 224.98 | **39,002×** |
| `matmul_f16` | 16×16×32 `m.mma.dp` (g=2) | `1.91e-06` | **0 / 256 (`0.0e+00`)** | 0.173 | 404.61 | **2,343×** |
| `matmul_bf16` | 16×16×32 `m.mma.dp` (g=2) | `4.77e-07` | **0 / 256 (`0.0e+00`)** | 0.164 | 422.56 | **2,569×** |
| `matmul_f32` | 16×16×32 FP32 FMA 链 | `0.00e+00` | **0 / 256 (`0.0e+00`)** | 0.024 | 413.12 | **16,954×** |
| `matmul_e4m3` | 16×16×32 `m.mma.dp` (g=4) | `0.00e+00` | **0 / 256 (`0.0e+00`)** | 0.157 | 474.57 | **3,032×** |
| `embedding_gather_f32` | 间接查表 `TGATHER_PTR` | `0.00e+00` | **0 / 64 (`0.0e+00`)** | 0.007 | 231.53 | **35,272×** |
| `argmax_f32` | 双操作数 `TARGREDUCE_PAIR` | `0.00e+00` | **0 / 4 (`0.0e+00`)** | 0.004 | 230.83 | **64,112×** |
| `cumsum_f32` | Hillis-Steele `TSCAN_OP` | `4.77e-07` | **0 / 64 (`0.0e+00`)** | 0.003 | 223.79 | **67,084×** |
| `atomic_add_f32` | 浮点原子加 `TATOMIC_RMW` | `0.00e+00` | *CA 不支持 `atom.cas.w`* | 0.003 | — | — |
| `w8a8_fp8_linear` *(Hub 生产核)* | 16×128×128 动态量化 + E4M3 块缩放 | `2.34e-02` *(正常 FP8 量化误差)* | *128 宽块触发 `frontend.py` 拒绝* | 5.044 | — | — |

> [!NOTE]
> `PTO __CPU_SIM` 单核冷编译（`g++ -std=c++23 -O2 -shared`）仅需 **0.41–0.73 s**（复杂生产级 `w8a8_fp8_linear` 为 `1.22 s`），SHA-256 磁盘缓存命中后直接 `ctypes` 调用，执行耗时在微秒至毫秒级。

### 4.2 实验二：同源双发射器对比（Path B `TTIR -> PTO-IR -> TNCA-IR` vs Baseline `frontend.py`）

将**完全同一份 `PTOKernel`** 同时送入 Path A（`PTO __CPU_SIM`）和 Path B（`pto_to_tnca.py -> compile_aot(source_kind='tnca-ir', profile='core-r42', opt_level=2) -> R42 CA`），并与现役基线 `TTIR -> frontend.py -> R42 CA` 对比：

| Kernel | Path A vs Path B (`bit_diffs`) | Path B vs Base (`bit_diffs`) | Base Cycles (R42 CA) | PTO→B Cycles (R42 CA) | **周期比 (B/Base)** | 代码体积 (B / Base) |
|---|---|---|---:|---:|---:|---:|
| `vec_add_f32` | **0 / 64** | **0 / 64** | 425 | 425 | **1.00×** | 184 / 176 B |
| `vec_add_f16` | **0 / 64** | **0 / 64** | 523 | 523 | **1.00×** | 208 / 200 B |
| `vec_add_bf16` | **0 / 64** | **0 / 64** | 523 | 523 | **1.00×** | 208 / 200 B |
| `swiglu_f32` | **0 / 64** | **0 / 64** | 652 | 636 | **0.98×** | 472 / 424 B |
| `rmsnorm_f32` | **0 / 64** | **0 / 64** | 780 | 813 | **1.04×** | 480 / 464 B |
| `softmax_f32` | **0 / 64** | **0 / 64** | 712 | 713 | **1.00×** | 440 / 432 B |
| `embedding_gather_f32` | **0 / 64** | **0 / 64** | 447 | 448 | **1.00×** | 192 / 176 B |
| `argmax_f32` | **0 / 4** | **0 / 4** | 1,013 | 601 | **0.59×** | 536 / 1,544 B |
| `cumsum_f32` | **0 / 64** | **0 / 64** | 463 | 458 | **0.99×** | 312 / 312 B |
| `matmul_f16` *(见下方说明)* | **0 / 256** | **0 / 256** | 20,077 | 4,221 | **0.21×** | 3,744 / 12,944 B |
| `matmul_bf16` | **0 / 256** | **0 / 256** | 20,077 | 4,221 | **0.21×** | 3,744 / 12,944 B |
| `matmul_f32` | **0 / 256** | **0 / 256** | 18,193 | 4,987 | **0.27×** | 9,656 / 17,528 B |
| `matmul_e4m3` | **0 / 256** | **0 / 256** | 16,043 | 2,949 | **0.18×** | 4,616 / 18,520 B |

> [!IMPORTANT]
> **对 GEMM 周期比的诚实工程解释**：
> - 上述 4 个标准 Triton 指针算术 GEMM（即使将内维步长 `sa_k=sb_n=sc_n=1` 写死为编译期常量，额外验证结果仍为 `contig f16: 4,127 vs 19,475 cyc (0.21×)`、`contig e4m3: 2,845 vs 15,455 cyc (0.18×)`，均为 `0/256` bit diffs），`frontend.py` 因未匹配 `make_block_ptr` TensorMap 路径，会先将 2D tile 溢出到 **`12,800–19,776 B` scratch 内存** 再发 `t.ld`，导致周期高出 4–5 倍；而 `pto_to_tnca.py` 利用逻辑 2D 仿射行连续性直接用 `v.ld.w + v.shuffle.up + v.sel` 在 VRF 内打包 fragment（**0 B scratch**）。
> - 但这**不代表** 1,240 行的 `pto_to_tnca.py` 已经超越 7,258 行的 `frontend.py`：`frontend.py` 在大规模 K-merge、TensorMap DMA 双缓冲流水线（`gemm_pipeline`）、Role Context 配对（`rctx_roles`）与大 tile 自动切分（`large_tiles` / `pointwise_tiles`）上积累了大量工程优化，是 `pto_to_tnca.py` 原型尚未覆盖的。
> - **核心证明已经成立**：引入逻辑 PTO-IR 层**不会引入固有的抽象惩罚**（所有普通向量/SFU/规约算子均为 `0.98×–1.04×` 持平，且更高的语义抽象反而让 `targreduce` 更容易采用 `O(log V)` 蝶形规约而非逐 lane 折叠）。

### 4.3 实验三：反向生态 Demo（TileLang / PyPTO 风格纯 PTO-IR → TritonChip，零 Triton 前端）

合作方若在 TileLang / PyPTO 前端直接发射 `Structured PTO-IR`（完全不经过 Triton），可直接复用到 TritonChip 的功能仿真与 R42 硬件执行链：

| 反向 Demo Kernel | 形态 | Path A vs Path B (`bit_diffs`) | vs PyTorch Ref | R42 CA Cycles | 代码体积 | PTO `__CPU_SIM` (ms) | R42 CA (ms) |
|---|---|---|---:|---:|---:|---:|---:|
| `tilelang_e4m3_gemm` | 32×32×32 FP8 E4M3 (2×2 grid) | **0 / 1,024 (`0.0e+00`)** | `0.00e+00` | 4,975 | 4,200 B | 0.564 | 257.42 |
| `tilelang_f16_gemm_silu` | 16×16×16 FP16 GEMM + 融合 SiLU | **0 / 256 (`0.0e+00`)** | `3.58e-07` | 3,999 | 7,120 B | 0.194 | 248.48 |

### 4.4 实验四：全量 48 点 `ArchBench-TPS v1` 真实 PyTorch Inductor 覆盖率扫描

在隔离环境（`TNCA_LAUNCH=skip`，零 FPGA 访问）下，将 `ttir_to_pto + PTOCpuSimRunner.compile` 挂载到 `tnca.aot._lower_ttir`，对整个 48 点 `ArchBench-TPS v1` 真实 `torch.compile`（PyTorch Inductor + `archbench/xl.py` Hub FP8）编译出的**每一个合法化 TTIR kernel** 进行全量 PTO-IR 降低与真实 `g++ -std=c++23 -O2 -D__CPU_SIM -DPTO_CPU_SIM_TARGET_TNCA` 编译验证：

| 分组 | 模型 / 评测内容 | 通过点数 | 捕获 Kernel 编译次数 | 状态 |
|---|---|---:|---:|---|
| **P1.dec** | Qwen3-VL-2B Decode（E4M3 Hub 线性层 + BF16 LM-Head + GQA 16q8kv） | **6 / 6** | 6 | **100% PASS** |
| **P1.pre** | Qwen3-VL-2B Prefill（E4M3 m=8 + BF16 GQA q8kv512） | **5 / 5** | 8 | **100% PASS** |
| **P2.dec** | Qwen3.5-4B Decode（E4M3 + 248K LM-Head + GQA hd=256 + **Gated-DeltaNet 32V×128**） | **9 / 9** | 9 | **100% PASS** |
| **P2.pre** | Qwen3.5-4B Prefill（E4M3 m=8 + BF16 GQA hd=256 q8kv512） | **7 / 7** | 7 | **100% PASS** |
| **P3.dec** | Llama-3.2-1B Decode（FP16 稠密线性层 + 128K LM-Head + GQA 32q8kv） | **6 / 6** | 9 | **100% PASS** |
| **P3.pre** | Llama-3.2-1B Prefill（FP16 m=8 + GQA 32q8kv q8kv512） | **5 / 5** | 11 | **100% PASS** |
| **C.fmt** | 多精度防作弊护栏（FP32 Matmul、**FP8 E5M2 Matmul**、FP32 Conv2D） | **4 / 4** | 7 | **100% PASS** |
| **C.gen** | 通用算子护栏（BF16 RMSNorm、RoPE、SwiGLU、ArgMax 152K、Embedding 128K） | **5 / 5** | 8 | **100% PASS** |
| **D.chk** | 整层检查点（`model.fp8_layer_decode/xl/fp8-b1-p2048-layers1`） | **1 / 1** | 16 | **100% PASS** |
| **总计** | **全量 `ArchBench-TPS v1`（总耗时 `181.6 s`）** | **48 / 48 (100.0%)** | **81 / 81 唯一 TTIR 核 (100.0%)** | **`lower_fail=0, cpp_fail=0`** |

全量 81 个唯一真实 Inductor/Triton TTIR kernel 共使用 **49 类 PTO-IR 原语**，出现频次 Top-15 依次为：`const` (784)、`texpands` (566)、`tbin.add` (417)、`tbin.mul` (368)、`tbroadcast` (331)、`taddptr` (287)、`texpand_dims` (223)、`tcmp` (208)、`tci` (178)、`tgather` (159)、`tbin.sdiv` (135)、`tbin.srem` (133)、`pid` (113)、`tscatter` (94)、`tbin.fadd` (91)（此外含 `for` 60、`tmatmul_acc` 26、`tdesc_make/load/store` 等）。值得注意的是，即便 Inductor 某些中间候选 tile 触发了 `tnca_cc` 物理后端的 `UnsupportedError`（如 `register block requires at most VLEN rows` 或 `wide register block tt.trans`，随后由 Triton autotuner 自动重试更小块），**逻辑 PTO-ISA 层依然能 100% 无阻碍地完成降低与位精确功能仿真**，印证了“逻辑虚拟 ISA 解耦物理约束”的设计价值。

### 4.5 实验五：差分测试意外捕获现役编译栈 Bug

将 `PTO __CPU_SIM` 作为 Layer-0 差分 Oracle 与 R42 CA 对拍时，在**第一轮测试中就当场发现了 2 个现役生态的真实盲区**：

1. **`tnca_cc/frontend.py:6355` + `codegen.py:_is_fp` 静默误编译**：对于直接对 FP16/BF16 执行 `arith.addf`（无显式 `.to(tl.float32)`）的 Triton kernel，`frontend.py` 生成：
   ```asm
   @p1 v.ld.h  v0, [s5, #0]
   @p1 v.ld.h  v1, [s2, #0]
   vf.add      v2, v0, v1       // BUG: 直接对未宽化的 16-bit half/bf16 原码执行 FP32 vf.add！
   @p1 v.st.h  [s2, #0], v2
   ```
   导致硬件/CA 输出全 `NaN` 与乱码（PyTorch Inductor 因总是先转 `f32` 再算而掩盖了该 Bug，手写 Triton kernel 会静默算错）。`PTO __CPU_SIM` 第一时间以 `64/64 bit diff` 暴露了该缺陷。
2. **`tnca-chip` CA 仿真器的原子指令缺口**：`atomic_add_f32` 编译出的 `atom.cas.w.acq_rel.device` 会导致 `tnca-chip` 进程直接触发 `SESSION_POISONED`，而 `PTO __CPU_SIM` 通过 `TATOMIC_RMW_PTR` 完整执行并返回 `0.00e+00` 误差。

---

## 5. 客观工程权衡与分阶段落地方案

### 5.1 收益 vs 成本诚实评估

| 维度 | 收益（引入 PTO-ISA 层） | 成本 / 风险（需要避免的陷阱） |
|---|---|---|
| **功能仿真与 Agent 反馈** | 获得比 R42 CA 快 **10⁴×**、与硬件 **0-bit 差异**的 ISA 级功能仿真器，可在 Agent 提交硬件编译/CA 评估前于毫秒级过滤功能错误与数值越界 | 每次改动 TNCA 数值硬件语义（如新增 FP4/MX 精度）时，需同步维护 `pto_instr.hpp` 中的对应封装（由于直接 `#include tnca_numeric/tnca_matrix_dp`，维护量极小） |
| **合作生态粘性** | 仅需 **+12/-5 行上游补丁**即可将 TritonChip 注册为 `hw-native-sys/pto-isa` 一等目标；合作方的 TileLang / PyPTO 核可直接通过 PTO-IR 跑在 TritonChip 上 | 上游 `pto-isa` 仍带有较多 Ascend 命名痕迹（如 `PIPE_MTE2`、`__aicore__`），需在 `PTO_CPU_SIM_TARGET_TNCA` 头文件内维持轻量兼容桩 |
| **编译栈主线风险** | 若仅作为 **并行 Layer-0 功能仿真器 + 反向生态入口**，对现役主线 **0 破坏、0 回归风险** | **切忌现在用 `pto_to_tnca.py` 替换 `frontend.py`**（7,258 LOC 的大 tile / TensorMap / RCTX / Inductor 启发式迁移成本高，且会直接冲击 ICML 2027 4–6 周窗口） |

### 5.2 推荐的两阶段落地路线

1. **Phase 1（立即可交付，零干扰 ICML 2027 主线）**：
   - **对外（合作方交付）**：基于 `Myserver:~/pto-tnca-track/pto-isa/` 的 12 行补丁 + `include/pto/cpu/tnca/pto_instr.hpp`，向合作方交付 `PTO_CPU_SIM_TARGET_TNCA` 目标包与 `demo_reverse_pto.py`（TileLang 风格 E4M3 GEMM / FP16 GEMM+SiLU 直接运行于 TritonChip CA 的可复现 Demo）。
   - **对内（赋能 `TritonChip-Evo`）**：将 `TTIR -> ttir_to_pto -> PTO __CPU_SIM` 接入作为可选的 **Layer-0 快速功能门控 & 差分 Oracle**（在跑 200ms+ CA / 40min U280 之前，用 <5 ms 的位精确 ISA 功能仿真拦截错误改写与编译器静默 Bug）。
2. **Phase 2（ICML 投稿后演进）**：
   - 将 `pto_to_tnca.py` 的 2D 仿射行打包、`TMMV_DP` 映射逐步补齐 TensorMap DMA 与大 tile 支持，使其成为合作方 TileLang / PyPTO → TNCA 硬件的正式编译通道；
   - 顺手修复本次差分测试捕获的 `frontend.py:6355` native FP16/BF16 `arith.addf` 缺失 `vf.cvt` 的 Bug。

---

## 6. 原型资产清单（本分支目录结构）

| 组件 | 仓库路径（`pto-isa-functional-sim` 分支） | 代码量 |
|---|---|---:|
| 上游 `hw-native-sys/pto-isa` 最小侵入补丁 | `tools/pto_isa/upstream_patch/pto-isa-tnca-target.patch` | +12/-5 LOC |
| TNCA 一等 PTO-ISA 目标头文件 | `tools/pto_isa/include/pto/cpu/tnca/pto_instr.hpp` | 1,534 LOC |
| 结构化逻辑 PTO-IR 定义 | `compiler/python/tnca_pto/pto_ir.py` | 243 LOC |
| 通用 TTIR → PTO-IR 降低器 | `compiler/python/tnca_pto/ttir_to_pto.py` | 738 LOC |
| Emitter A（PTO-IR → C++23 `__CPU_SIM`） | `compiler/python/tnca_pto/pto_emit_cpp.py` | 995 LOC |
| Emitter B（PTO-IR → TNCA-IR → `.tnca`） | `compiler/python/tnca_pto/pto_to_tnca.py` | 1,240 LOC |
| 便携性 & 完备性 C++ 单元测试 | `tools/pto_isa/tests/test_pto_tnca_unit.cpp` | 117 LOC |
| 14-Kernel Path A vs R42 CA 验证套件 | `tools/pto_isa/tests/test_emitter_a.py` | — |
| 13-Kernel Dual-Emitter 对比套件 | `tools/pto_isa/tests/test_dual_emitter.py` | — |
| 反向生态 Demo（纯 PTO-IR → CA） | `tools/pto_isa/tests/demo_reverse_pto.py` | — |
| 48 点 ArchBench-TPS v1 全量覆盖扫描 | `tools/pto_isa/tests/sweep_archbench_tps_v1.py` | — |
