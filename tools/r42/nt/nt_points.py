"""Matched-shape GEMM probes of the R42 `nt` study (measurement probes, not registered in any suite).

Loaded as a points module (kfuse_speed_tlm_run.py --points-module) or imported by nt_run.py before archbench.run.
Same M, N, K in three forms, so that only the form of the B operand differs:
  op.matmul/large/fp16-m{m}-k{k}-n{n}      a @ b, b is [K, N]             (Inductor template mm,     B tile row-contiguous in N)
  op.linear/large/fp16-m{m}-k{k}-n{n}      F.linear(x, W, bias), W [N, K] (template addmm_t,        B tile row-contiguous in K)
  op.linearnb/large/fp16-m{m}-k{k}-n{n}    F.linear(x, W),       W [N, K] (template mm_t)
The 'large' tier label only places a probe in the registry; nothing here is in a frozen suite.
"""
import archbench.ops as O
from archbench.registry import Demand

DONE = set()


def nn(m, k, n):
    pid = f'op.matmul/large/fp16-m{m}-k{k}-n{n}'
    if pid in DONE:
        return pid
    DONE.add(pid)
    O.op('matmul', 'large', 'fp16', dict(m=m, k=k, n=n),
         lambda seed, m=m, k=k, n=n: (O.MatMul(), (O.randn(O.gen(seed), (m, k), 'fp16'),
                                                    O.randn(O.gen(seed + 1), (k, n), 'fp16'))),
         Demand(macs=m * k * n, read_bytes=(m * k + k * n) * 2, write_bytes=m * n * 2), note='nt probe')
    return pid


def nt_bias(m, k, n):
    pid = f'op.linear/large/fp16-m{m}-k{k}-n{n}'
    if pid in DONE:
        return pid
    DONE.add(pid)

    def mk(seed, m=m, k=k, n=n):
        g = O.gen(seed)
        return O._linear(k, n, 'fp16', g, True), (O.randn(g, (m, k), 'fp16'),)
    O.op('linear', 'large', 'fp16', dict(m=m, k=k, n=n), mk,
         Demand(macs=m * k * n, fp_ops=m * n, read_bytes=(m * k + k * n + n) * 2, write_bytes=m * n * 2), note='nt probe')
    return pid


def nt_nobias(m, k, n):
    pid = f'op.linearnb/large/fp16-m{m}-k{k}-n{n}'
    if pid in DONE:
        return pid
    DONE.add(pid)

    def mk(seed, m=m, k=k, n=n):
        g = O.gen(seed)
        return O._linear(k, n, 'fp16', g, False), (O.randn(g, (m, k), 'fp16'),)
    O.op('linearnb', 'large', 'fp16', dict(m=m, k=k, n=n), mk,
         Demand(macs=m * k * n, read_bytes=(m * k + k * n) * 2, write_bytes=m * n * 2), note='nt probe')
    return pid


# the shapes of the study: (m, k, n)
SHAPES = [
    (16, 64, 64), (16, 128, 64), (16, 256, 64), (16, 512, 64),       # K ladder at one tile row
    (32, 64, 64), (64, 256, 64), (64, 256, 256), (128, 320, 256),
    (64, 512, 128), (64, 1024, 128), (64, 2048, 128), (64, 2048, 256),
    (32, 2048, 256), (128, 2048, 512),
    (64, 2000, 128),                                                  # K not a power of two, row stride 4000 bytes
]
# K ladder at m128 n256 (64 programs of a 16x32 tile): power-of-two and neighbouring row strides
SHAPES += [(128, k, 256) for k in (320, 512, 1000, 1024, 1536, 2000, 2048, 4096)]
# three-core RTL stand-in shapes: M16 (4 programs), K with aliasing row stride (1024: 2048 B) and without (960: 1920 B)
# DSE-rule proxies of the big NT GEMM classes: M and K of the point, N reduced so that N*K stays at the gate's 2^20 (copy cost per MAC unchanged)
SHAPES += [(512, 1024, 1024), (512, 2048, 512), (512, 4096, 256), (512, 8192, 128), (2048, 2048, 512)]
# prepack gate shapes (M >= 64, N*K >= 2^20, K*2 a multiple of 1 KiB)
SHAPES += [(64, 1024, 1024), (128, 2048, 512), (64, 1024, 512)]
SHAPES += [(16, 1024, 128), (16, 960, 128), (16, 2048, 128), (16, 512, 128), (16, 480, 128)]
for _s in SHAPES:
    nn(*_s)
    nt_bias(*_s)
    nt_nobias(*_s)
