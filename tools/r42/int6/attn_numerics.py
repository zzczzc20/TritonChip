#!/usr/bin/env python3
"""int6 gate: attention numerics on the points' OWN inputs and references (eager CPU emulation of the two decompositions; no device).

    attn_numerics.py --out FILE.json [--point ID ...]

For every attention-bearing point of the 145 that fits an eager CPU run (all op.attention_* points, model.gpt2_block, model.llama_prefill /
llama_decode up to the medium tier, the two xl FP8 layer points in `emu` mode), the module is run eagerly with
`torch.nn.functional.scaled_dot_product_attention` replaced by
  base: upstream's decomposition of `_scaled_dot_product_flash_attention_for_cpu` (what C5 348da550 compiles: q, k, v to binary32, math form),
  cand: tnca.attention_decomp.make(upstream) (the merged tree: fp16 / bf16 operands, binary32 accumulation and softmax, probabilities rounded
        to the operand dtype, late normalisation, causal blocks, GQA fold, skinny products),
and compared with the registry's own reference (`archbench.platforms.common.reference`: the same module in binary32, or the xl point's
binary64 reference) by `compare` against the point's frozen tolerance. Domain: CPU eager emulation of the decompositions at the points' shapes;
NOT a device run (the template's accumulation order and the device's fp16 rounding are not reproduced).
"""
import argparse
import json
import os
import resource
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, ROOT)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch._decomp import decomposition_table  # noqa: E402

torch.set_num_threads(int(os.environ.get('NUM_THREADS', '4')))
from archbench import registry, xl  # noqa: E402,F401
from archbench.platforms.common import compare, reference  # noqa: E402

OP = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default
UP = decomposition_table[OP]


def emu_sdpa(fn):
    def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        assert attn_mask is None and scale is None and not enable_gqa and dropout_p == 0.0
        return fn(q, k, v, 0.0, is_causal, attn_mask=None, scale=None)[0]
    return sdpa


def want(p):
    t = p.tier
    if p.family.startswith('attention_'):
        return True
    if p.family in ('gpt2_block',):
        return True
    if p.family in ('llama_prefill', 'llama_decode'):
        return t in ('tiny', 'small', 'medium')
    if p.family in ('fp8_layer_prefill', 'fp8_layer_decode'):
        return t == 'xl' and 'h128' not in p.id
    return False


def run_module(p, fn):
    m, ins = p.make(0)
    m.eval()
    real = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = emu_sdpa(fn)
    try:
        with torch.no_grad(), (xl.mode('emu') if p.reference else xl.mode('device')):
            return m(*ins)
    finally:
        F.scaled_dot_product_attention = real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--point', nargs='+')
    ap.add_argument('--out')
    a = ap.parse_args()
    from tnca import attention_decomp
    cand_fn = attention_decomp.make(UP)
    pts = [registry.get(i) for i in a.point] if a.point else [p for p in registry.points() if want(p)]
    order = {'tiny': 0, 'small': 1, 'medium': 2, 'large': 3, 'hbm': 4, 'xl': 5}
    pts.sort(key=lambda p: (order[p.tier], p.id))
    rows = []
    for p in pts:
        t0 = time.monotonic()
        row = dict(point=p.id, tier=p.tier, tolerance=p.tolerance)
        try:
            ref = reference(p, 0)
            row['reference_s'] = round(time.monotonic() - t0, 1)
            for name, fn in (('base', UP), ('cand', cand_fn)):
                t1 = time.monotonic()
                got = run_module(p, fn)
                c = compare(got, ref, p.tolerance)
                row[name] = dict(ok=c['ok'], max_rel_err=c['max_rel_err'], detail=c['detail'], seconds=round(time.monotonic() - t1, 1))
            print('%-4s %-62s tol %-6s base %.4e cand %.4e (%s)' % (
                'PASS' if row['base']['ok'] and row['cand']['ok'] else 'FAIL', p.id, p.tolerance, row['base']['max_rel_err'],
                row['cand']['max_rel_err'], row['cand']['detail']), flush=True)
        except Exception as e:      # noqa: BLE001
            row['error'] = repr(e)[:300]
            print('ERR ', p.id, row['error'], flush=True)
        row['peak_rss_gib'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
        rows.append(row)
        if a.out:
            json.dump(rows, open(a.out, 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
