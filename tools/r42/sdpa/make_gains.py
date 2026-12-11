#!/usr/bin/env python3
"""Per-point gain table of the sdpa change for estimate145.py (derived / model / sim, NOT board).

    make_gains.py [--decode-large G] [--prefill-large G] ... > gains.json

Gains are cycles_old / cycles_new on the board record of round 4. Sources, per point:
  sim     single-core RTL stand-in ratio of the same point (tiny, small tiers)
  TLM     SystemC/TLM model ratio of the same point (dse_base configuration): usable family or labelled not usable
  derived model points whose attention share (board kernels named scaled_dot_product_flash_attention, evidence/r42/sdpa/attention_share_round4.txt)
          is combined with the gain of the same attention shape: gain = 1 / (1 - share + share / g_attention)
  none    1.0 (code unchanged for the point: a fallback form, or an fp8 decode)
"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument('--attn-share', default='evidence/r42/sdpa/attention_share_round4.txt')
ap.add_argument('--sim-decode-small', type=float, default=2.125)
ap.add_argument('--tlm-decode-small', type=float, default=1.198)
ap.add_argument('--g', nargs='*', default=[], help='name=value overrides for the derived classes')
ap.add_argument('--scale', type=float, default=1.0, help='scale the log-gain of every point that is not a plain stand-in measurement (0.5 = half)')
ap.add_argument('--sim-scale', type=float, default=1.0, help='scale the log-gain of the stand-in measurements (carry-over to the board: 0.65 .. 1.0 per the tiny worker)')
a = ap.parse_args()
share = {}
for l in open(a.attn_share):
    if l.startswith(('op.', 'model.')):
        p = l.split()[0]
        share[p] = float(l.split('%')[0].split()[-1]) / 100.0

G = dict(
    # attention-class gains of the shapes that only the TLM reaches (evidence/r42/sdpa/tlm/, dse_base configuration):
    # real op.attention_prefill/large 271,318,644 -> 43,796,142 = 6.195x, divided by the model's slowness on that family
    # (model / board of the head = 271.3 M / 196.8 M = 1.378); GQA prefill proxy h4 kv2 s512 d128 5.48x / 1.378, +10 % for the
    # larger causal saving of s1024 / s2048 (8 / 16 blocks instead of 4); real op.attention_decode/large 14,797,386 -> 7,719,417
    # = 1.917x; the xl decode points hand K / V to the attention already repeated to the query heads (archbench.xl.GQA, transformers'
    # repeat_kv): the product's operand is then a fusible producer and keeps the multiply-and-reduce form: real
    # op.attention_decode/xl l2048 14,007,943 -> 13,626,695 = 1.028x in the TLM (the unrepeated GQA proxy, h8 kv4 l2048 d128, is 4.37x:
    # that form needs the grouped K / V as the call argument, which the xl points do not give).
    prefill_large=6.195 / 1.378, prefill_xl=5.475 / 1.378 * 1.1, decode_large=1.917, decode_xl=14007943 / 13626695,
)
for kv in a.g:
    k, v = kv.split('=')
    G[k] = float(v)

gains = {}


def put(p, g, basis):
    gains[p] = dict(gain=round(g, 4), basis=basis)


def derived(p, g_att, basis):
    s = share[p]
    put(p, 1.0 / (1.0 - s + s / g_att), 'derived: attention share %.1f %% of the round-4 board cycles, attention gain %.2f (%s)' % (100 * s, g_att, basis))


# measured on the stand-in (single core RTL)
put('op.attention_prefill/tiny/fp16-b1-h2-s16-d16', 21993 / 8332, 'sim')
put('op.attention_decode/tiny/fp16-b1-h2-l16-d16', 7263 / 6690, 'sim')
put('op.attention_decode/small/fp16-b1-h4-l256-d32', a.tlm_decode_small, 'TLM (borderline family; the stand-in says %.3f)' % a.sim_decode_small)
put('model.gpt2_block/tiny/fp16-d64-h4-b1-s16', 143773 / 111654, 'sim')
put('model.llama_prefill/tiny/fp16-b1-s16', 308660 / 206618, 'sim')
put('model.llama_decode/tiny/fp16-b1-p16', 166814 / 169290, 'sim')
# TLM
put('model.gpt2_block/small/fp16-d128-h4-b1-s64', 938472 / 709837, 'TLM (usable family)')
put('model.gpt2_block/medium/fp16-d160-h5-b1-s64', 1269613 / 982374, 'TLM (usable family)')
put('model.llama_prefill/small/fp16-b1-s64', 3820242 / 2721462, 'TLM (usable family)')
put('model.llama_decode/small/fp16-b1-p128', 1075390 / 1009833, 'TLM (usable family)')
put('model.llama_decode/medium/fp16-b1-p256', 1963602 / 1935179, 'TLM (usable family)')
put('op.attention_decode/medium/fp16-b1-h8-l256-d32', 237269 / 181598, 'TLM (borderline family)')
put('op.attention_prefill/small/fp16-b1-h4-s64-d32', 314066 / 113043, 'TLM (NOT a usable family: model 1.35x too slow); direction only')
put('op.attention_prefill/medium/fp16-b1-h4-s96-d32', 1003393 / 251292, 'TLM (NOT a usable family)')
# derived from the attention share
put('model.llama_prefill/medium/fp16-b1-s64', gains['model.llama_prefill/small/fp16-b1-s64']['gain'], 'TLM of the small tier carried to medium')
put('op.attention_prefill/large/fp16-b1-h32-s512-d64', G['prefill_large'], 'derived/model: see PROGRESS.md')
put('op.attention_prefill/xl/fp16-b1-h16-kv8-s1024-d128', G['prefill_xl'], 'derived/model')
put('op.attention_prefill/xl/fp16-b1-h16-kv8-s2048-d128', G['prefill_xl'], 'derived/model')
put('op.attention_decode/large/fp16-b1-h32-l2048-d64', G['decode_large'], 'derived/model')
for l in (2048, 4096, 8192):
    put('op.attention_decode/xl/fp16-b1-h16-kv8-l%d-d128' % l, G['decode_xl'], 'derived/model')
derived('model.gpt2_block/large/fp16-d1024-h16-b1-s512', G['prefill_large'], 'prefill large')
derived('model.llama_prefill/hbm/fp16-b1-s512', G['prefill_large'], 'prefill large')
derived('model.llama_prefill/large/fp16-b1-s512', G['prefill_large'], 'prefill large')
derived('model.fp8_decoder_prefill/xl/fp8-b1-s2048-layers4', G['prefill_xl'], 'prefill xl')
derived('model.fp8_decoder_prefill/xl/fp8-b1-s512-layers28', G['prefill_large'], 'prefill large (s512)')
derived('model.fp8_layer_prefill/xl/fp8-b1-s512-layers1', G['prefill_large'], 'prefill large (s512)')
for p in ('model.llama_decode/hbm/fp16-b1-p512', 'model.llama_decode/large/fp16-b1-p512', 'model.fp8_decoder_decode/xl/fp8-b1-p2048-layers28', 'model.fp8_layer_decode/xl/fp8-b1-p2048-layers1'):
    put(p, 1.0, 'none: the decode product of a model keeps the multiply-and-reduce form (fusible K/V); measured 1.0 .. 1.07 on the smaller tiers')
assert len(gains) == 32, len(gains)
if a.scale != 1.0:
    import math
    pass
if a.scale != 1.0 or a.sim_scale != 1.0:
    import math
    for p, g in gains.items():
        f = a.sim_scale if g['basis'].startswith('sim') else a.scale
        if f != 1.0:
            g['gain'] = round(math.exp(f * math.log(g['gain'])), 4)
            g['basis'] += ' [log-gain x %.2f]' % f
print(json.dumps(gains, indent=1))
