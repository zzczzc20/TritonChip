# PTO-ISA Integration for TritonChip / TNCA (`PTO_CPU_SIM_TARGET_TNCA`)

This directory contains TritonChip's experimental integration of [`hw-native-sys/pto-isa`](https://github.com/hw-native-sys/pto-isa) as a **Logical Tile Virtual ISA & Complete Bit-Exact Functional Simulation Layer** (`C++23 + __CPU_SIM`), paired with the `compiler/python/tnca_pto` dual-emitter stack.

For full architectural rationale, bit-exact verification tables against calibrated R42 SystemC CA, and the 48-point `ArchBench-TPS v1` coverage sweep, see [`doc/pto_isa_exploration_report.md`](../../doc/pto_isa_exploration_report.md).

## Directory Layout

- `upstream_patch/pto-isa-tnca-target.patch`: Minimal `+12 / -5` line patch against `hw-native-sys/pto-isa` (commit `d44cbe2`) registering `PTO_CPU_SIM_TARGET_TNCA` alongside upstream `A2A3`, `A5`, and `Linx`.
- `include/pto/cpu/tnca/pto_instr.hpp`: First-class TNCA bit-exact functional target header (`-Wall -Wextra -Werror` clean), binding directly to TNCA's RTL-mitered numeric headers (`tools/performance_harness/systemc/include/tnca_{numeric,sfu,matrix_dp}*.hpp`) plus 5 completeness extensions (`TGATHER/TSCATTER`, `TATOMIC_RMW/CAS`, `TMMV_DP`, Hillis-Steele `TSCAN_OP`, `TARGREDUCE_PAIR`, and 1D–5D `TensorDesc`).
- `tests/test_pto_tnca_unit.cpp`: Portability & completeness C++23 unit test (same standard `TLOAD/TADD/TSTORE` code compiles on both upstream Ascend `A2A3` and `TNCA`).
- `tests/test_emitter_a.py`: 14 real Triton kernels verified on `PTO __CPU_SIM` vs calibrated R42 SystemC CA (`13/13` CA-runnable kernels = `0/N` bit diffs, `2,343x–67,084x` faster).
- `tests/test_dual_emitter.py`: 13 real Triton kernels comparing **Path A (`PTO __CPU_SIM`) == Path B (`TTIR -> PTO-IR -> TNCA-IR -> R42 CA`) == Baseline (`frontend.py -> R42 CA`)**.
- `tests/demo_reverse_pto.py`: Reverse Ecosystem Demo — hand-authored TileLang-style PTO-IR kernels (`tilelang_e4m3_gemm 32x32x32`, `tilelang_f16_gemm_silu 16x16x16`) compiled with **zero Triton frontend** to both `PTO __CPU_SIM` and `R42 CA` (`0` bit diffs).
- `tests/sweep_archbench_tps_v1.py`: Full 48-point `ArchBench-TPS v1` PyTorch `torch.compile` (Inductor) TTIR -> PTO-IR -> C++23 coverage sweep (`48/48` points, `81/81` unique TTIR kernels passing).

## Quick Start (Inside `tritonchip-toolchain:dev` with `g++ 13+`)

```bash
# 1. Clone upstream pto-isa and apply the minimal TNCA target patch
git clone https://github.com/hw-native-sys/pto-isa.git /tmp/pto-isa
cd /tmp/pto-isa && git apply /path/to/TritonChip/tools/pto_isa/upstream_patch/pto-isa-tnca-target.patch
cp -r /path/to/TritonChip/tools/pto_isa/include/pto/cpu/tnca include/pto/cpu/

# 2. Run C++23 portability & bit-exactness unit test
g++ -std=c++23 -O2 -Wall -Wextra -Werror -D__CPU_SIM -DPTO_CPU_SIM_TARGET_TNCA \
    -I/tmp/pto-isa/include \
    -I/path/to/TritonChip/tools/performance_harness/systemc/include \
    /path/to/TritonChip/tools/pto_isa/tests/test_pto_tnca_unit.cpp -o /tmp/test_pto_tnca_unit
/tmp/test_pto_tnca_unit

# 3. Run Python dual-emitter & reverse PTO->TNCA demos (requires tnca-chip CA binary for CA checks)
export PTO_ISA_INCLUDE=/tmp/pto-isa/include
export TNCA_INC=/path/to/TritonChip/tools/performance_harness/systemc/include
export PYTHONPATH=/path/to/TritonChip/compiler/python:/path/to/TritonChip/python:/path/to/TritonChip/tools/performance_harness/systemc
/opt/torchenv/bin/python /path/to/TritonChip/tools/pto_isa/tests/test_dual_emitter.py
/opt/torchenv/bin/python /path/to/TritonChip/tools/pto_isa/tests/demo_reverse_pto.py
```
