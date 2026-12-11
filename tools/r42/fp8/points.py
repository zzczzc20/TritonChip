"""Extra single-program proxies of the Hub FP8 kernel for the fp8sw study and the R42 round-5 fp8 worker (extra shapes: several programs per core) (measurement proxies, not registered in any suite).

N = 128 is one column block, so with M <= 16 the grid is one program: a clean instruction-level profile. K = 256 and 512
give the cost of one K block by difference. Registered next to the kfuse-speed proxies (tools/r42/kfuse_speed_xl_points.py).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kfuse_speed_xl_points as P  # noqa: E402

for _m, _n, _k in ((16, 128, 256), (16, 128, 512), (1, 128, 256), (1, 128, 512), (16, 256, 512), (1, 256, 512),
                   (32, 128, 256), (64, 128, 256), (16, 256, 256), (16, 512, 256), (16, 384, 256),
                   (16, 1536, 512), (16, 1536, 1024), (48, 1536, 512), (48, 1536, 1024), (1, 1536, 512), (1, 1536, 1024)):
    try:
        P._add(_m, _n, _k)
    except Exception:   # already registered
        pass


# R42 round 6 (fp8b): shapes that exercise the grid arithmetic and the divisible remainder: several programs on both axes (swizzle,
# `offs_am % M`, `offs_bn % N` with pid_n > 0), an M that is not a multiple of 16 (no tt.divisibility on M: the general remainder),
# and a stripe loop (M >= 32 per program).
for _m, _n, _k in ((40, 128, 256), (48, 384, 256), (100, 256, 128), (16, 640, 128), (17, 128, 128)):
    try:
        P._add(_m, _n, _k)
    except Exception:
        pass


# fp8_act_quant proxies (the Hub kernel `_fp8_act_quant_kernel`, one program per 128-element block): small grids for the TLM / the simulator.
import archbench.xl as X  # noqa: E402


def _add_aq(m, k):
    def make(seed, device='cpu', m=m, k=k):
        return X.ActQuant(device), (X._randn(X.gen(seed), (m, k), 1.0, X.FP16, device),)
    X.xl('op', 'fp8_act_quant', 'fp8', dict(m=m, k=k), make, X.act_quant_demand(m, k), tol=8e-2, tol_basis=X.TOL_ACTQ,
         mem=X.memory(m * k * 2, m * k + m * (k // X.BLOCK) * 4), fp8=True, reference=X.xl_reference,
         note='fp8-worker proxy of the act-quant kernel')


for _m, _k in ((16, 512), (64, 2048), (128, 2048)):
    try:
        _add_aq(_m, _k)
    except Exception:
        pass
