"""Extra attention PROXY points (module imported for its registrations) (measurement proxies of the R42 sdpa study, not in any suite).

used by run_with_proxies.py (archbench.run) and by the TLM runner (--points-module).
Proxies: causal prefill and decode attention at shapes between the registered tiers, grouped-query variants; ids
`op.attention_prefill/<tier>/fp16-...` with parameters that no registered point has.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from archbench import ops as O  # noqa: E402
from archbench.registry import Demand  # noqa: E402


class GQAPrefill(torch.nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)


class GQADecode(torch.nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


def _prefill(b, h, s, d, tier, hk=None):
    hk = hk or h
    tri = s * (s + 1) // 2
    mod = O.CausalAttention if hk == h else GQAPrefill
    params = dict(b=b, h=h, s=s, d=d) if hk == h else dict(b=b, h=h, kv=hk, s=s, d=d)
    O.op('attention_prefill', tier, 'fp16', params,
         lambda seed, b=b, h=h, hk=hk, s=s, d=d, mod=mod: (mod(), (
             O.randn(O.gen(seed), (b, h, s, d), 'fp16'), O.randn(O.gen(seed + 1), (b, hk, s, d), 'fp16'),
             O.randn(O.gen(seed + 2), (b, hk, s, d), 'fp16'))),
         Demand(macs=2 * b * h * d * tri, fp_ops=3 * b * h * tri, sfu_ops=b * h * tri,
                read_bytes=(b * h + 2 * b * hk) * s * d * 2, write_bytes=b * h * s * d * 2),
         note='sdpa-worker proxy')


def _decode(b, h, l, d, tier, hk=None):
    hk = hk or h
    mod = O.DecodeAttention if hk == h else GQADecode
    params = dict(b=b, h=h, l=l, d=d) if hk == h else dict(b=b, h=h, kv=hk, l=l, d=d)
    O.op('attention_decode', tier, 'fp16', params,
         lambda seed, b=b, h=h, hk=hk, l=l, d=d, mod=mod: (mod(), (
             O.randn(O.gen(seed), (b, h, 1, d), 'fp16'), O.randn(O.gen(seed + 1), (b, hk, l, d), 'fp16'),
             O.randn(O.gen(seed + 2), (b, hk, l, d), 'fp16'))),
         Demand(macs=2 * b * h * l * d, fp_ops=3 * b * h * l, sfu_ops=b * h * l,
                read_bytes=(b * h * d + 2 * b * hk * l * d) * 2, write_bytes=b * h * d * 2),
         note='sdpa-worker proxy')


for spec in ((1, 2, 256, 64), (1, 1, 512, 64), (1, 2, 384, 32), (1, 2, 512, 64)):
    try:
        _prefill(*spec, 'small')
    except Exception:
        pass
for spec in ((1, 4, 2, 128, 32), (1, 4, 2, 256, 64), (1, 4, 2, 512, 128)):     # b, h, kv, s, d
    try:
        _prefill(spec[0], spec[1], spec[3], spec[4], 'small', hk=spec[2])
    except Exception:
        pass
for spec in ((1, 4, 1024, 64), (1, 8, 512, 64), (1, 2, 256, 32), (1, 8, 2048, 64)):
    try:
        _decode(*spec, 'small')
    except Exception:
        pass
for spec in ((1, 8, 2, 256, 64), (1, 4, 2, 128, 32), (1, 8, 4, 2048, 128)):     # b, h, kv, l, d
    try:
        _decode(spec[0], spec[1], spec[3], spec[4], 'small', hk=spec[2])
    except Exception:
        pass



# the xl attention points expand K / V to the query heads BEFORE scaled_dot_product_attention (transformers' repeat_kv: archbench.xl.GQA);
# the proxies above hand the grouped K / V to it with enable_gqa. These use the xl module at a reduced size.
try:
    import archbench.xl as X

    def _xl_gqa(kind, b, h, hk, s, d):
        causal = kind == 'prefill'
        tri = s * (s + 1) // 2 if causal else s
        params = dict(b=b, h=h, kv=hk, s=s, d=d, repeat='kv') if causal else dict(b=b, h=h, kv=hk, l=s, d=d, repeat='kv')
        qlen = s if causal else 1
        O.op('attention_%s' % kind, 'small', 'fp16', params,
             lambda seed, b=b, h=h, hk=hk, s=s, d=d, qlen=qlen, causal=causal: (X.GQA(causal), (
                 O.randn(O.gen(seed), (b, h, qlen, d), 'fp16'), O.randn(O.gen(seed + 1), (b, hk, s, d), 'fp16'),
                 O.randn(O.gen(seed + 2), (b, hk, s, d), 'fp16'))),
             Demand(macs=2 * b * h * d * (tri if causal else s), fp_ops=3 * b * h * (tri if causal else s),
                    sfu_ops=b * h * (tri if causal else s), read_bytes=(b * h * qlen + 2 * b * hk * s) * d * 2,
                    write_bytes=b * h * qlen * d * 2),
             note='sdpa-worker proxy: the xl module (K / V repeated before the attention)')
    _xl_gqa('prefill', 1, 4, 2, 512, 128)
    _xl_gqa('decode', 1, 8, 4, 2048, 128)
except Exception:
    pass
