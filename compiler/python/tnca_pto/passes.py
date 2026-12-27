"""Co-Evolving PTO-IR Pass Manager & Subgraph Tile-ISA Lifting Framework.

This module sits between frontend lowering (`ttir_to_pto.py` / `.pto` builders)
and BOTH PTO backends:
  - Path A (`pto_emit_cpp.py` -> L0 PTO-ISA C++23 `__CPU_SIM` functional oracle)
  - Path B (`pto_to_tnca.py`  -> L1 R42 SystemC CA / L2 RTL / L3 FPGA `.tnca` binary)

Because both Path A and Path B consume the EXACT post-pass `PTOKernel` returned by
`run_pto_passes(kernel)`, any newly proposed Tile-Level ISA primitive (`pto.<new_op>`)
lifted here is automatically verified for bit-exact equivalence (`L0 == L1 == L2`) by
`tools/pto_isa/pto_isa_miter.py`.

How to add a Tile-Level ISA Co-Evolution Pass:
  1. Register the new Tile-ISA op metadata in `spec/pto_isa_extensions.json`.
  2. Define its bit-exact L0 functional semantics in
     `tools/pto_isa/include/pto/cpu/tnca/pto_instr.hpp` and C++ emission in `pto_emit_cpp.py`.
  3. Define its physical TNCA lowering in `pto_to_tnca.py` (either a micro-coded
     Accumulator/Window/VRF/RCTX sequence, or a new hardware instruction in `isa/` + `rtl/`).
  4. Register a subgraph rewrite pass below via `@register_pass("my_pass_name")`
     that matches `PTOOp` patterns and emits `PTOOp(op="<new_op>", ...)`!
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from .pto_ir import (
        PTOBuilder, PTOForOp, PTOIfOp, PTOKernel, PTOOp, PTOType, PTOValue,
        PTOWhileOp, Stmt,
    )
except ImportError:
    from pto_ir import (
        PTOBuilder, PTOForOp, PTOIfOp, PTOKernel, PTOOp, PTOType, PTOValue,
        PTOWhileOp, Stmt,
    )


PassFn = Callable[[PTOKernel], bool]
REGISTERED_PASSES: List[Tuple[str, PassFn]] = []


def register_pass(name: str) -> Callable[[PassFn], PassFn]:
    """Decorator to register a PTO-IR transformation / Tile-ISA lifting pass.

    A pass mutates `kernel` (or its `body` statements) in place and returns `True`
    if at least one rewrite was applied, or `False` if the kernel was unchanged.
    """
    def _wrap(fn: PassFn) -> PassFn:
        for idx, (existing, _) in enumerate(REGISTERED_PASSES):
            if existing == name:
                REGISTERED_PASSES[idx] = (name, fn)
                return fn
        REGISTERED_PASSES.append((name, fn))
        return fn
    return _wrap


# -----------------------------------------------------------------------------
# Reusable SSA / Block Rewrite Utilities for PTO-IR Subgraph Pattern Matching
# -----------------------------------------------------------------------------
def build_use_counts(stmts: List[Stmt]) -> Dict[str, int]:
    """Count total SSA uses of every `PTOValue.name` across nested control flow."""
    counts: Dict[str, int] = {}

    def bump(v: PTOValue):
        counts[v.name] = counts.get(v.name, 0) + 1

    def walk(body: List[Stmt]):
        for st in body:
            if isinstance(st, PTOOp):
                for opnd in st.operands:
                    bump(opnd)
            elif isinstance(st, PTOForOp):
                for v in (st.lb, st.ub, st.step, *st.init_vals):
                    bump(v)
                walk(st.body)
                for yv in st.yield_vals:
                    bump(yv)
            elif isinstance(st, PTOIfOp):
                bump(st.cond)
                walk(st.then_body)
                walk(st.else_body)
                for yv in (*st.then_yield, *st.else_yield):
                    bump(yv)
            elif isinstance(st, PTOWhileOp):
                for iv in st.init_vals:
                    bump(iv)
                walk(st.before_body)
                bump(st.cond)
                for cv in st.cond_args:
                    bump(cv)
                walk(st.after_body)
                for yv in st.after_yield:
                    bump(yv)

    walk(stmts)
    return counts


def build_block_defs(block: List[Stmt]) -> Dict[str, Tuple[int, PTOOp]]:
    """Map `result_name -> (stmt_index, PTOOp)` within a single flat statement list."""
    defs: Dict[str, Tuple[int, PTOOp]] = {}
    for idx, st in enumerate(block):
        if isinstance(st, PTOOp):
            for r in st.results:
                defs[r.name] = (idx, st)
    return defs


def rewrite_blocks(
    stmts: List[Stmt],
    block_fn: Callable[[List[Stmt], Dict[str, int]], Tuple[List[Stmt], bool]],
    use_counts: Optional[Dict[str, int]] = None,
) -> Tuple[List[Stmt], bool]:
    """Apply `block_fn(flat_block, use_counts)` bottom-up to every region in `stmts`."""
    if use_counts is None:
        use_counts = build_use_counts(stmts)
    changed_any = False
    out: List[Stmt] = []
    for st in stmts:
        if isinstance(st, PTOForOp):
            new_body, ch = rewrite_blocks(st.body, block_fn, use_counts)
            if ch:
                st = copy.copy(st)
                st.body = new_body
                changed_any = True
            out.append(st)
        elif isinstance(st, PTOIfOp):
            tb, c1 = rewrite_blocks(st.then_body, block_fn, use_counts)
            eb, c2 = rewrite_blocks(st.else_body, block_fn, use_counts)
            if c1 or c2:
                st = copy.copy(st)
                st.then_body = tb
                st.else_body = eb
                changed_any = True
            out.append(st)
        elif isinstance(st, PTOWhileOp):
            bb, c1 = rewrite_blocks(st.before_body, block_fn, use_counts)
            ab, c2 = rewrite_blocks(st.after_body, block_fn, use_counts)
            if c1 or c2:
                st = copy.copy(st)
                st.before_body = bb
                st.after_body = ab
                changed_any = True
            out.append(st)
        else:
            out.append(st)
    out, ch_top = block_fn(out, use_counts)
    return out, (changed_any or ch_top)


def prune_dead_pure_ops(stmts: List[Stmt]) -> Tuple[List[Stmt], int]:
    """Eliminate dead side-effect-free `PTOOp`s after subgraph fusion."""
    SIDE_EFFECT_OPS = {
        "tstore", "tstore_scalar", "tscatter", "tdesc_store",
        "tatomic_rmw", "tatomic_cas", "tfence",
    }
    total_removed = 0
    cur = stmts
    for _ in range(8):
        uses = build_use_counts(cur)
        removed_pass = 0

        def _clean(block: List[Stmt], umap: Dict[str, int]) -> Tuple[List[Stmt], bool]:
            nonlocal removed_pass
            kept: List[Stmt] = []
            ch = False
            for st in block:
                if (
                    isinstance(st, PTOOp)
                    and st.op not in SIDE_EFFECT_OPS
                    and st.results
                    and all(umap.get(r.name, 0) == 0 for r in st.results)
                ):
                    removed_pass += 1
                    ch = True
                    continue
                kept.append(st)
            return kept, ch

        cur, ch = rewrite_blocks(cur, _clean, uses)
        total_removed += removed_pass
        if not ch:
            break
    return cur, total_removed


# -----------------------------------------------------------------------------
# Main Entry Points Called by Both Emitters and `tnca.aot`
# -----------------------------------------------------------------------------
def run_pto_passes(kernel: PTOKernel, *, inplace: bool = False) -> Tuple[PTOKernel, Dict[str, Any]]:
    """Run all registered PTO-IR optimization & Tile-ISA lifting passes.

    Returns `(transformed_kernel, report_dict)`.
    """
    work = kernel if inplace else copy.deepcopy(kernel)
    ops_before = work.op_histogram()
    applied: List[str] = []

    for pname, pfn in REGISTERED_PASSES:
        if pfn(work):
            applied.append(pname)

    dead_removed = 0
    if applied:
        work.body, dead_removed = prune_dead_pure_ops(work.body)

    ops_after = work.op_histogram()
    report = {
        "rewritten": bool(applied),
        "applied_passes": applied,
        "dead_ops_removed": dead_removed,
        "ops_before": ops_before,
        "ops_after": ops_after,
    }
    work.meta["pto_pass_report"] = report
    return work, report


def should_route_ttir(
    module_text: str,
    kernel_name: str,
    pto_kernel: PTOKernel,
    pass_report: Dict[str, Any],
) -> bool:
    """Policy hook deciding whether a Triton `TTIR` kernel routes through `pto_to_tnca`
    in `TNCA_PTO_PIPELINE=auto` mode.

    By default, routes through `pto_to_tnca` whenever a registered PTO-IR pass
    actively rewrote/lifted the kernel (`pass_report['rewritten'] == True`), leaving
    untouched kernels on `frontend.py`. Agents may also route specific kernel patterns
    here once verified with `pto_isa_miter.py`.
    """
    _ = (module_text, kernel_name, pto_kernel)
    return bool(pass_report.get("rewritten", False))
