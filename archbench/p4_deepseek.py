"""P4 Model-Family & Megakernel Subgraph Points: DeepSeek MLA + Sparse MoE + PyPTO PagedAttention.

Registered as standard PyTorch `nn.Module` ArchBench points so they execute identically across:
  - Eager PyTorch FP32 CPU reference
  - `torch.compile -> Inductor -> Triton -> tnca._lower_ttir -> (PTO-IR co-evolution) -> R42 RTL / CA / FPGA`
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import Demand, Point, TORCH_DTYPE, register


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _randn(g: torch.Generator, shape, dtype: str, scale: float = 0.5) -> torch.Tensor:
    return (torch.randn(shape, generator=g) * scale).to(getattr(torch, TORCH_DTYPE[dtype]))


class DeepSeekMLAKVPrep(nn.Module):
    """Fused KV Latent RMSNorm + Decoupled Neox-RoPE Preparation."""

    def __init__(self, d_c: int, g: torch.Generator, dtype: str = 'bf16'):
        super().__init__()
        self.weight = nn.Parameter(1.0 + _randn(g, (d_c,), dtype, 0.1))
        self.eps = 1e-6

    def forward(self, kv_lat: torch.Tensor, k_pe: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        c_kv = F.rms_norm(kv_lat, (kv_lat.shape[-1],), self.weight, self.eps)
        half = k_pe.shape[-1] // 2
        ke, ko = k_pe[..., :half], k_pe[..., half:]
        k_rot = torch.cat([ke * cos - ko * sin, ko * cos + ke * sin], dim=-1)
        return c_kv, k_rot


class DeepSeekMLAAbsorbedDecode(nn.Module):
    """Matrix-Absorbed Multi-Head Latent Attention Decode (16 query heads sharing 1 compressed KV head)."""

    def __init__(self, d_c: int, d_r: int):
        super().__init__()
        self.scale = 1.0 / math.sqrt(float(d_c + d_r))

    def forward(self, q_nope: torch.Tensor, q_pe: torch.Tensor, c_kv: torch.Tensor, k_pe: torch.Tensor):
        # q_nope: [B, H, d_c], q_pe: [B, H, d_r], c_kv: [B, S, d_c], k_pe: [B, S, d_r]
        scores = (torch.matmul(q_nope, c_kv.transpose(-1, -2))
                  + torch.matmul(q_pe, k_pe.transpose(-1, -2))) * self.scale
        probs = torch.softmax(scores.float(), dim=-1).to(q_nope.dtype)
        return torch.matmul(probs, c_kv)


class PyPTOPagedAttention(nn.Module):
    """Block-Table Non-Contiguous PagedAttention Decode (PyPTO 01_basic pattern)."""

    def __init__(self, head_dim: int):
        super().__init__()
        self.scale = 1.0 / math.sqrt(float(head_dim))

    def forward(self, q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, block_table: torch.Tensor):
        # q: [H, D], k_pool/v_pool: [Pages, PageSize, D], block_table: [NumBlocks]
        P_n, B_sz, D = k_pool.shape
        k_seq = k_pool.index_select(0, block_table).reshape(-1, D)
        v_seq = v_pool.index_select(0, block_table).reshape(-1, D)
        scores = torch.matmul(q, k_seq.transpose(0, 1)) * self.scale
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        return torch.matmul(probs, v_seq)


class DeepSeekMoERouterTop2(nn.Module):
    """DeepSeek MoE Softmax Router + Top-2 Selection & Weight Renormalization."""

    def forward(self, logits: torch.Tensor):
        probs = torch.softmax(logits, dim=-1)
        p1, idx1 = torch.max(probs, dim=-1, keepdim=True)
        cols = torch.arange(probs.shape[-1], device=probs.device).unsqueeze(0)
        masked = torch.where(cols == idx1, torch.full_like(probs, -1.0), probs)
        p2, idx2 = torch.max(masked, dim=-1, keepdim=True)
        denom = p1 + p2
        return p1 / denom, p2 / denom, idx1, idx2


class DeepSeekMoESwiGLUDynQuantFFN(nn.Module):
    """Expert SwiGLU + Per-Row Dynamic FP8-Range Scaling + Down Projection."""

    def forward(self, x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor):
        g = torch.matmul(x, w_gate)
        u = torch.matmul(x, w_up)
        h = F.silu(g.float()) * u.float()
        amax = torch.clamp(torch.amax(torch.abs(h), dim=-1, keepdim=True), min=1e-5)
        scale = amax / 448.0
        h_scaled = (h / scale).to(x.dtype)
        return (torch.matmul(h_scaled, w_down).float() * scale).to(x.dtype)


def _register_p4():
    # 1. MLA KV Prep (tiny: 16 tokens, d_c=64, d_r=32 -> fast on RTL & CA)
    def make_mla_prep(seed: int):
        g = _gen(seed)
        mod = DeepSeekMLAKVPrep(64, g, 'bf16')
        kv_lat = _randn(g, (16, 64), 'bf16')
        k_pe = _randn(g, (16, 32), 'bf16')
        ang = _randn(g, (16, 16), 'bf16', 1.0)
        return mod, (kv_lat, k_pe, torch.cos(ang.float()).to(torch.bfloat16), torch.sin(ang.float()).to(torch.bfloat16))

    register(Point(
        'model.deepseek_mla_prep/tiny/bf16-t16-dc64-dr32', 'model', 'deepseek_mla_prep', 'tiny', 'bf16',
        dict(t=16, dc=64, dr=32), make_mla_prep,
        Demand(fp_ops=16 * (64 * 4 + 16 * 6), sfu_ops=16, read_bytes=16 * (64 + 32 + 32) * 2 + 64 * 2, write_bytes=16 * (64 + 32) * 2),
        note='DeepSeek MLA fused KV latent RMSNorm + decoupled Neox-RoPE',
    ))

    # 2. MLA Matrix-Absorbed Decode (tiny: B=1, H=16, S_kv=64, d_c=64, d_r=32)
    def make_mla_dec(seed: int):
        g = _gen(seed)
        return DeepSeekMLAAbsorbedDecode(64, 32), (
            _randn(g, (1, 16, 64), 'bf16', 0.4),
            _randn(g, (1, 16, 32), 'bf16', 0.4),
            _randn(g, (1, 64, 64), 'bf16', 0.4),
            _randn(g, (1, 64, 32), 'bf16', 0.4),
        )

    register(Point(
        'model.deepseek_mla_decode/tiny/bf16-b1-h16-s64-dc64-dr32', 'model', 'deepseek_mla_decode', 'tiny', 'bf16',
        dict(b=1, h=16, s=64, dc=64, dr=32), make_mla_dec,
        Demand(macs=16 * 64 * (96 + 64), fp_ops=16 * 64 * 4, sfu_ops=16 * 64,
               read_bytes=(16 * 96 + 64 * 96) * 2, write_bytes=16 * 64 * 2),
        note='DeepSeek MLA matrix-absorbed 16-head shared-latent decode',
    ))

    # 3. PyPTO Block-Table PagedAttention (tiny: H=16, 4 pages x 16 tokens = 64 KV tokens out of 16-page pool, D=64)
    def make_paged_attn(seed: int):
        g = _gen(seed)
        bt = torch.tensor([11, 3, 14, 6], dtype=torch.int64)
        return PyPTOPagedAttention(64), (
            _randn(g, (16, 64), 'bf16', 0.4),
            _randn(g, (16, 16, 64), 'bf16', 0.4),
            _randn(g, (16, 16, 64), 'bf16', 0.4),
            bt,
        )

    register(Point(
        'model.pypto_paged_attn/tiny/bf16-h16-p4-d64', 'model', 'pypto_paged_attn', 'tiny', 'bf16',
        dict(h=16, pages=4, page_size=16, d=64), make_paged_attn,
        Demand(macs=16 * 64 * 128, fp_ops=16 * 64 * 4, sfu_ops=16 * 64,
               read_bytes=(16 * 64 + 64 * 128) * 2 + 4 * 8, write_bytes=16 * 64 * 2),
        note='PyPTO non-contiguous block-table PagedAttention decode',
    ))

    # 4. DeepSeek MoE Top-2 Softmax Router (tiny: 16 tokens, 16 experts)
    def make_moe_router(seed: int):
        g = _gen(seed)
        return DeepSeekMoERouterTop2(), (_randn(g, (16, 16), 'fp32', 1.5),)

    register(Point(
        'model.deepseek_moe_router/tiny/fp32-t16-e16', 'model', 'deepseek_moe_router', 'tiny', 'fp32',
        dict(t=16, e=16, topk=2), make_moe_router,
        Demand(fp_ops=16 * 16 * 5, sfu_ops=16 * 16, read_bytes=16 * 16 * 4, write_bytes=16 * 4 * 4),
        note='DeepSeek MoE Softmax + Top-2 expert selection & weight renorm',
    ))

    # 5. DeepSeek MoE SwiGLU + Per-Row Dynamic Scaling FFN (tiny: 16 tokens, H=64, I=32)
    def make_moe_ffn(seed: int):
        g = _gen(seed)
        return DeepSeekMoESwiGLUDynQuantFFN(), (
            _randn(g, (16, 64), 'fp16', 0.4),
            _randn(g, (64, 32), 'fp16', 0.35),
            _randn(g, (64, 32), 'fp16', 0.35),
            _randn(g, (32, 64), 'fp16', 0.35),
        )

    register(Point(
        'model.deepseek_moe_ffn/tiny/fp16-t16-h64-i32', 'model', 'deepseek_moe_ffn', 'tiny', 'fp16',
        dict(t=16, h=64, i=32), make_moe_ffn,
        Demand(macs=16 * 64 * 32 * 3, fp_ops=16 * 32 * 5, sfu_ops=16 * 32,
               read_bytes=(16 * 64 + 3 * 64 * 32) * 2, write_bytes=16 * 64 * 2),
        note='DeepSeek MoE expert SwiGLU + per-row dynamic amax scaling FFN',
    ))


_register_p4()
