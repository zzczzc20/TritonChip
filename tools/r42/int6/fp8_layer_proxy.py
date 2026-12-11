"""Reduced-size proxies of the xl FP8 layer points (measurement proxies of the int6 gate, not in any suite).

The xl points model.fp8_layer_prefill / fp8_layer_decode run ONE layer of the real decoder (hidden 2048, 16 query heads, 8 KV heads,
head dim 128): its weights are tens of MB and a single-core simulator holds 384 KiB. The module code is the registry's own
(`archbench.xl.Fp8LayerPrefill` / `Fp8LayerDecode`, byte-identical in both trees); only the module-level dimensions it reads at call
time are reduced (hidden 128 = one FP8 K block, intermediate 128, 2 query heads, 1 KV head so that repeat_kv still expands
K / V by 2, head dim 128), so the compiled program contains the same pieces as the real layer: block-wise FP8 projections (Hub kernel,
the fp8b lever), RMSNorm, RoPE, repeat_kv + scaled_dot_product_attention (the sdpa lever) and SwiGLU, in ONE compile.
Ids: model.fp8_layer_prefill/xl/fp8-b1-s16-layers1-h128 and model.fp8_layer_decode/xl/fp8-b1-p16-layers1-h128 (the extra parameter h marks the proxy).
The reference and the tolerance (2e-2) are the real points' (binary64 module, stage rounding, `xl_reference`).
Used through tools/r42/int6/run_with_layer_proxies.py (archbench.run with this module imported, also in the child process).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import archbench.xl as X  # noqa: E402

DIMS = dict(H=128, INTER=128, NQ=2, NKV=1, HD=128)
for _k, _v in DIMS.items():
    setattr(X, _k, _v)
X.LAYER_LINEARS = ((X.NQ * X.HD, X.H), (X.NKV * X.HD, X.H), (X.NKV * X.HD, X.H), (X.H, X.NQ * X.HD), (X.INTER, X.H),
                   (X.INTER, X.H), (X.H, X.INTER))
X.FINAL_NORM = X.H ** -0.5


def _prefill(s):
    def make(seed, device='cpu', s=s):
        g = X.gen(seed)
        return X.Fp8LayerPrefill(g, s, device), (X._randn(g, (1, s, X.H), 1.0, X.FP16, device),)
    mem = X.memory(X.layer_weight_bytes() + s * X.H * 2 + 2 * s * X.HD * 2, s * X.H * 2 + 2 * X.NKV * s * X.HD * 2,
                   X.layer_scratch(s, s, False))
    X.xl('model', 'fp8_layer_prefill', 'fp8', dict(b=1, s=s, layers=1, h=X.H), make, X.layer_demand(s, None, boundary=True),
         tol=2e-2, tol_basis=X.TOL_COMPOSITE, mem=mem, fp8=True, reference=X.xl_reference,
         components=X.layer_components(s, None, boundary=True), note='int6 proxy: reduced-dimension layer (hidden 128)')


def _decode(p):
    def make(seed, device='cpu', p=p):
        g = X.gen(seed)
        m = X.Fp8LayerDecode(g, p, device)
        return m, (X._randn(g, (1, 1, X.H), 1.0, X.FP16, device), X._randn(g, (1, X.NKV, p, X.HD), 1.0, X.FP16, device),
                   X._randn(g, (1, X.NKV, p, X.HD), 1.0, X.FP16, device))
    mem = X.memory(X.layer_weight_bytes() + X.H * 2 + 2 * X.HD * 2 + 2 * X.NKV * p * X.HD * 2,
                   X.H * 2 + 2 * X.NKV * X.HD * 2, X.layer_scratch(1, p + 1, True))
    X.xl('model', 'fp8_layer_decode', 'fp8', dict(b=1, p=p, layers=1, h=X.H), make, X.layer_demand(1, p, boundary=True),
         tol=2e-2, tol_basis=X.TOL_COMPOSITE, mem=mem, fp8=True, reference=X.xl_reference,
         components=X.layer_components(1, p, boundary=True), note='int6 proxy: reduced-dimension layer (hidden 128)')


for _f, _a in ((_prefill, 16), (_decode, 16)):
    try:
        _f(_a)
    except Exception as e:      # an id already registered
        print('fp8_layer_proxy: not registered:', e, file=sys.stderr)
