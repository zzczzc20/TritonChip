#!/usr/bin/env python3
"""Eager check of tnca.attention_decomp against binary32 scaled_dot_product_attention: max |err| / max(max|ref|, 1)
(the ArchBench metric) for causal / non-causal / masks / GQA shapes, and equality of the upstream rule on fp32."""
import sys, math
import torch
import torch.nn.functional as F
from torch._decomp import decomposition_table
from tnca import attention_decomp

op = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default
up = decomposition_table[op]
mixed = attention_decomp.make(up)
g = torch.Generator().manual_seed(0)
def rn(*s): return torch.randn(*s, generator=g).half()
worst = 0.0
cases = [
    dict(b=1, h=2, l=16, s=16, e=16, causal=True),
    dict(b=1, h=4, l=64, s=64, e=32, causal=True),
    dict(b=1, h=4, l=96, s=96, e=32, causal=True),
    dict(b=1, h=4, l=1, s=256, e=32, causal=False),
    dict(b=2, h=8, hk=2, l=40, s=40, e=64, causal=True),
    dict(b=1, h=4, l=8, s=24, e=32, causal=True),
    dict(b=1, h=4, l=24, s=8, e=32, causal=True),
    dict(b=1, h=2, l=16, s=16, e=16, causal=False, mask='bool'),
    dict(b=1, h=2, l=16, s=16, e=16, causal=False, mask='float'),
    dict(b=1, h=2, l=16, s=16, e=16, causal=False, mask='bool_dead'),
    dict(b=1, h=8, hk=2, l=1, s=40, e=32, causal=False),
    dict(b=2, h=8, hk=2, l=24, s=24, e=32, causal=True),
    dict(b=1, h=4, l=3, s=40, e=32, causal=False),
    dict(b=1, h=4, l=40, s=40, e=32, causal=False, mask='float'),
    dict(b=2, h=8, hk=2, l=40, s=40, e=32, causal=False, mask='float'),
]
for c in cases:
    b, h, l, s, e = c['b'], c['h'], c['l'], c['s'], c['e']
    hk = c.get('hk', h)
    q, k, v = rn(b, h, l, e) * 3, rn(b, hk, s, e) * 3, rn(b, hk, s, e)
    mask = None
    if c.get('mask') == 'bool':
        mask = torch.rand(l, s, generator=g) > 0.4
        mask[:, 0] = True
    elif c.get('mask') == 'float':
        mask = torch.randn(l, s, generator=g)
        if c.get('hk', h) != h: mask = mask.expand(b, h, l, s)
    elif c.get('mask') == 'bool_dead':
        mask = torch.rand(l, s, generator=g) > 0.4
        mask[3, :] = False
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=None if mask is None else (mask.float() if mask.dtype != torch.bool else mask),
                                         is_causal=c['causal'], enable_gqa=hk != h)
    if c.get('mask') == 'bool_dead':
        ref = torch.nan_to_num(ref, nan=0.0)
    got = mixed(q, k, v, 0.0, c['causal'], attn_mask=mask)[0].float()
    base = up(q, k, v, 0.0, c['causal'], attn_mask=mask)[0].float()
    err = (got - ref).abs().max().item() / max(ref.abs().max().item(), 1.0)
    errb = (base - ref).abs().max().item() / max(ref.abs().max().item(), 1.0)
    print(c, 'mixed %.3e upstream %.3e' % (err, errb), 'nan' if torch.isnan(got).any() else '')
    worst = max(worst, err)
q, k, v = (torch.randn(1, 2, 16, 16) for _ in range(3))
r = mixed(q, k, v, 0.0, True)[0]; u = up(q, k, v, 0.0, True)[0]
import os
for (l, s_, chunk) in ((64, 64, 16), (96, 96, 32), (40, 40, 16), (130, 130, 32)):
    q, k, v = rn(1, 4, l, 32), rn(1, 4, s_, 32), rn(1, 4, s_, 32)
    os.environ['TNCA_SDPA_CAUSAL_CHUNK'] = '0'
    a = mixed(q, k, v, 0.0, True)[0]
    os.environ['TNCA_SDPA_CAUSAL_CHUNK'] = str(chunk)
    b = mixed(q, k, v, 0.0, True)[0]
    print('chunk', chunk, 'L', l, 'bit-identical to unchunked:', torch.equal(a, b))
print('fp32 passes to upstream: identical', torch.equal(r, u))
print('worst', worst)
