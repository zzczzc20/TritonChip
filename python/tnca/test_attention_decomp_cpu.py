"""CPU checks of the mixed-precision attention decomposition (R42 sdpa, tnca.attention_decomp)."""
import os
from unittest import TestCase, main

import torch
import torch.nn.functional as F
from torch._decomp import decomposition_table

from tnca import attention_decomp

OP = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default


def _rn(g, *shape):
    return torch.randn(*shape, generator=g).half()


class _Env:
    def __init__(self, **kw):
        self.kw, self.old = kw, {}

    def __enter__(self):
        for k, v in self.kw.items():
            self.old[k] = os.environ.get(k)
            os.environ[k] = v

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class AttentionDecompTests(TestCase):
    def setUp(self):
        self.up = decomposition_table[OP]
        self.rule = attention_decomp.make(self.up)
        self.g = torch.Generator().manual_seed(0)

    def _err(self, got, ref):
        return (got.float() - ref).abs().max().item() / max(ref.abs().max().item(), 1.0)

    def test_matches_the_binary32_reference_within_the_fp16_tolerance(self):
        for b, h, hk, l, s, e, causal in ((1, 2, 2, 16, 16, 16, True), (1, 4, 4, 64, 64, 32, True),
                                          (1, 4, 4, 1, 256, 32, False), (2, 8, 2, 24, 24, 32, True),
                                          (1, 8, 2, 1, 40, 32, False), (1, 4, 4, 3, 40, 32, False)):
            q, k, v = _rn(self.g, b, h, l, e), _rn(self.g, b, hk, s, e), _rn(self.g, b, hk, s, e)
            ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal, enable_gqa=hk != h)
            got = self.rule(q, k, v, 0.0, causal)[0]
            self.assertLess(self._err(got, ref), 2e-2, (b, h, hk, l, s, e, causal))

    def test_masks(self):
        q, k, v = (_rn(self.g, 1, 2, 16, 16) for _ in range(3))
        mask = torch.rand(16, 16, generator=self.g) > 0.4
        mask[:, 0] = True
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=mask)
        self.assertLess(self._err(self.rule(q, k, v, 0.0, False, attn_mask=mask)[0], ref), 2e-2)
        fmask = torch.randn(16, 16, generator=self.g)
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=fmask)
        self.assertLess(self._err(self.rule(q, k, v, 0.0, False, attn_mask=fmask)[0], ref), 2e-2)
        dead = mask.clone()
        dead[3, :] = False                  # a row with no admissible key gives 0, not NaN
        out = self.rule(q, k, v, 0.0, False, attn_mask=dead)[0]
        self.assertFalse(torch.isnan(out).any())
        self.assertEqual(out.permute(0, 1, 2, 3)[0, :, 3].abs().max().item(), 0.0)

    def test_causal_blocks_are_bit_identical_to_one_block(self):
        for l, chunk in ((64, 16), (96, 32), (40, 16), (130, 32)):
            q, k, v = (_rn(self.g, 1, 4, l, 32) for _ in range(3))
            with _Env(TNCA_SDPA_CAUSAL_CHUNK='0'):
                a = self.rule(q, k, v, 0.0, True)[0]
            with _Env(TNCA_SDPA_CAUSAL_CHUNK=str(chunk)):
                b = self.rule(q, k, v, 0.0, True)[0]
            self.assertTrue(torch.equal(a, b), (l, chunk))

    def test_knobs_do_not_change_values_beyond_rounding(self):
        q, k, v = _rn(self.g, 1, 8, 1, 32), _rn(self.g, 1, 2, 40, 32), _rn(self.g, 1, 2, 40, 32)
        base = self.rule(q, k, v, 0.0, False)[0].float()
        for env in (dict(TNCA_SDPA_FOLD='0', TNCA_SDPA_PAD_ROWS='0'), dict(TNCA_SDPA_LATE_NORM='0'),
                    dict(TNCA_SDPA_KEY_TAIL='0')):
            with _Env(**env):
                other = self.rule(q, k, v, 0.0, False)[0].float()
            self.assertLess((base - other).abs().max().item(), 2e-2, env)

    def test_key_tail_lengths(self):
        for kv in (1, 5, 15, 16, 17, 33, 129):
            q, k, v = _rn(self.g, 1, 2, 1, 32), _rn(self.g, 1, 2, kv, 32), _rn(self.g, 1, 2, kv, 32)
            ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
            self.assertLess(self._err(self.rule(q, k, v, 0.0, False)[0], ref), 2e-2, kv)
            q = _rn(self.g, 1, 2, kv, 32)
            ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)
            self.assertLess(self._err(self.rule(q, k, v, 0.0, True)[0], ref), 2e-2, ('causal', kv))

    def test_binary32_keeps_the_upstream_rule(self):
        q, k, v = (torch.randn(1, 2, 16, 16) for _ in range(3))
        self.assertTrue(torch.equal(self.rule(q, k, v, 0.0, True)[0], self.up(q, k, v, 0.0, True)[0]))


if __name__ == '__main__':
    main()
