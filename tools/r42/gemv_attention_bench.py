#!/usr/bin/env python3
"""Attention at one query row on the matrix-vector path, as tnca_cc.gemv.build_attention emits it.

    gemv_attention_bench.py --bucket 64 --length 9 --steps 2                  single-core RTL device
    gemv_attention_bench.py --bucket 64 --length 9 --three-core --programs 3
    gemv_attention_bench.py --bucket 256 --length 40 --programs 3 --tlm-config CFG --tlm-binary BIN

The model's caches hold `length` rows (random beyond them, which the kernel must not read into a result); the
pack kernel (build_attention_pack) copies them into the packed caches, then `steps` tokens run one launch each,
the host advancing the length between them as the model's graph does. Checked:

  pack      the packed caches after the pack kernel, bit for bit, rows 0 .. length - 1
  norm      the normalised and rotated queries (read back from the staging areas) and key (from its row of the
            model's cache) against the same arithmetic in binary64: distance in bfloat16 steps
  rows      after each step, the token's row in the model's caches and in the packed ones, bit for bit (the key
            as the device computed it)
  output    every head against the same arithmetic in binary64 from the bfloat16 inputs (probabilities rounded
            to bfloat16): relative L2 error, and the largest distance in bfloat16 steps
  product   for the last head of each program, whose probabilities are still in the staging area: the output
            bit for bit from those probabilities (the grouped sums of ISA sec 9C.4, one rounding to bfloat16)

RTL simulation, or with --tlm-config a model prediction; never board.
"""
import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / 'tools/r41', ROOT / 'tools/model', ROOT / 'tools/asm', ROOT / 'compiler/python', ROOT / 'python',
          ROOT / 'tools/r42'):
    sys.path.insert(0, str(p))

import gemv_bench as G                                                    # noqa: E402
from gemv_linear_bench import from_bf16, to_bf16                           # noqa: E402


def program_groups(groups, programs):
    """The key/value heads of each program, as tnca_cc.gemv._program_steps splits them."""
    each, extra = divmod(groups, programs)
    out, first = [], 0
    for p in range(programs):
        count = each + (p < extra)
        out.append(list(range(first, first + count)))
        first += count
    return out


def ordered(codes):
    """bfloat16 patterns as integers in value order: a difference of one is one representable step."""
    c = np.asarray(codes).astype(np.int64)
    return np.where(c & 0x8000, -(c & 0x7FFF), c)


def norm_rotate(x, weight, cos, sin, eps):
    """tnca_cc.gemv._norm_rotate in binary64 from bfloat16 patterns [.., D]: the patterns of the result."""
    xf, wf, cf, sf = (from_bf16(v).astype(np.float64) for v in (x, weight, cos, sin))
    n = xf / np.sqrt((xf * xf).mean(axis=-1, keepdims=True) + eps)
    a = from_bf16(to_bf16(n.astype(np.float32))).astype(np.float64) * wf
    half = a.shape[-1] // 2
    rotated = np.concatenate([-a[..., half:], a[..., :half]], axis=-1)
    return to_bf16((a * cf + rotated * sf).astype(np.float32)).reshape(x.shape)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eps', type=float, default=1e-6)
    ap.add_argument('--heads', type=int, default=16)
    ap.add_argument('--kv-heads', type=int, default=8)
    ap.add_argument('--dim', type=int, default=128)
    ap.add_argument('--bucket', type=int, default=64)
    ap.add_argument('--length', type=int, default=9, help='rows in the caches before the first token')
    ap.add_argument('--steps', type=int, default=1)
    ap.add_argument('--programs', type=int, default=1)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--profile', default='core-r42-gemv')
    ap.add_argument('--three-core', action='store_true')
    ap.add_argument('--image', default=str(ROOT / 'tools/r42/images/r42_gemv_sim.tcl'))
    ap.add_argument('--memory-bytes', type=int, default=1 << 24)
    ap.add_argument('--tlm-config')
    ap.add_argument('--tlm-binary', default=os.environ.get('TNCA_TLM_BINARY'))
    ap.add_argument('--tlm-set', action='append', default=[], metavar='KEY=VALUE')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--keep')
    a = ap.parse_args()

    from tnca import aot, device
    from tnca.runtime import Session
    from tnca_cc import gemv as GV

    plan = GV.AttentionPlan(a.heads, a.kv_heads, a.dim, a.bucket)
    H, KV, D, T = a.heads, a.kv_heads, a.dim, a.bucket
    per = plan.per_group
    if a.length + a.steps > T:
        raise SystemExit('length + steps is past the bucket')
    rng = np.random.default_rng(a.seed)

    def normal(*shape):
        return to_bf16(rng.standard_normal(shape).astype(np.float32)).reshape(shape)

    keys = normal(KV, T, D)                 # rows past `length` are noise the kernel must mask or overwrite
    values = normal(KV, T, D)

    if a.tlm_config:
        sys.path.insert(0, str(ROOT / 'tools/performance_harness/systemc'))
        import tlm_backend
        tlm_backend.register()
        cfg_values = dict(line.split('=', 1) for line in Path(a.tlm_config).read_text().split() if '=' in line)
        cfg_values.update(mtx_mv='1')
        cfg_values.update(dict(item.split('=', 1) for item in a.tlm_set))
        cfg = Path(f'/tmp/gemv-att-tlm-{os.getpid()}.cfg')
        cfg.write_text(''.join(f'{key}={value}\n' for key, value in cfg_values.items()))
        os.environ.setdefault('TNCA_TLM_MEMORY_BYTES', str(a.memory_bytes))
        session = dict(profile=a.profile, backend='systemc-tlm-grid', config=str(cfg), binary=a.tlm_binary,
                       deadline_cycles=10 ** 11, host_timeout=86400)
        backend = 'systemc-tlm-grid'
    elif a.three_core:
        import link_budget_rtl
        args, _identity = link_budget_rtl.backend_args(a.memory_bytes, a.image, a.profile)
        session = dict(profile=a.profile, backend='fpga-multicore-sim', deadline_cycles=200_000_000_000,
                       **{key: value for key, value in args.items() if key != 'host_timeout'}, host_timeout=86400)
        backend = 'fpga-multicore-sim'
    else:
        device.prepare(a.profile, verbose=False)
        session = dict(profile=a.profile, deadline_cycles=50_000_000, host_timeout=86400)
        backend = 'sim-file'

    q_weight = to_bf16((1.0 + 0.3 * rng.standard_normal(D)).astype(np.float32))
    k_weight = to_bf16((1.0 + 0.3 * rng.standard_normal(D)).astype(np.float32))

    def compile_kernel(name, build, signature, **options):
        def program(b, target):
            build(b, plan, programs=a.programs, **options)
            b.exit()
        return aot.compile_aot(program, kernel_name=name, signature=dict(signature), source_kind='tnca-ir',
                               profile=a.profile, options={'opt_level': 2}, output=f'/tmp/{name}-{os.getpid()}.tnca')

    started = time.time()
    steps = []
    with Session(**session) as s:
        rt = s.allocate(GV.RT_BYTES + 64, name='gemv runtime block')
        rt_off = -rt.addr % 64
        pk = s.allocate(KV * plan.key_bytes + 64, name='packed keys')
        pk_off = -pk.addr % 64
        pv = s.allocate(KV * plan.value_bytes + 64, name='packed values')
        pv_off = -pv.addr % 64
        maps = s.allocate(2 * KV * 256, name='cache maps')
        k_cache = s.allocate(KV * T * D * 2, name='keys')
        v_cache = s.allocate(KV * T * D * 2, name='values')
        length = s.allocate(8, name='length')
        q_buf = s.allocate(H * D * 2 + 16, name='q')                      # deliberately not on a line
        q_off = 8 if (q_buf.addr + 8) % 64 else 16
        k_buf = s.allocate(KV * D * 2 + 16, name='k')
        v_buf = s.allocate(KV * D * 2 + 16, name='v')
        out = s.allocate((H * D + 16) * 2, name='out')
        qw_buf = s.allocate(D * 2 + 16, name='q norm weight')
        kw_buf = s.allocate(D * 2 + 16, name='k norm weight')
        cos_buf = s.allocate(D * 2 + 16, name='cos')
        sin_buf = s.allocate(D * 2 + 16, name='sin')
        s.upload(qw_buf, q_weight.astype('<u2').tobytes(), offset=8)
        s.upload(kw_buf, k_weight.astype('<u2').tobytes(), offset=8)

        att = compile_kernel('gemv_attention', GV.build_attention, GV.ATTENTION_SIGNATURE, eps=a.eps)
        pack = compile_kernel('gemv_attention_pack', GV.build_attention_pack, GV.PACK_SIGNATURE)
        if a.keep:
            Path(a.keep).write_text(att.asm['asm'])
        att_mod, pack_mod = s.load(att.path), s.load(pack.path)
        s.upload(rt, GV.runtime_block(rt.addr + rt_off), offset=rt_off)
        s.upload(pk, bytes(KV * plan.key_bytes), offset=pk_off)
        s.upload(pv, bytes(KV * plan.value_bytes), offset=pv_off)
        s.upload(maps, plan.maps(pk.addr + pk_off, pv.addr + pv_off))
        s.upload(k_cache, keys.astype('<u2').tobytes())
        s.upload(v_cache, values.astype('<u2').tobytes())
        s.upload(length, struct.pack('<q', a.length))

        ev = s.submit(pack_mod, dict(keys=k_cache, values=v_cache, maps=maps, length=length), grid=(a.programs, 1, 1))
        s.wait(ev)
        pack_cycles, pack_state = ev.device_cycles, str(ev.state)

        def packed_now():
            got_k = bytes(s.download(pk, KV * plan.key_bytes + 64))[pk_off:][:KV * plan.key_bytes]
            got_v = bytes(s.download(pv, KV * plan.value_bytes + 64))[pv_off:][:KV * plan.value_bytes]
            return got_k, got_v

        def packed_want(rows):
            """The packed caches with the first `rows` positions of each head and zeros after them."""
            want_k, want_v = b'', b''
            for g in range(KV):
                kg, vg = keys[g].copy(), values[g].copy()
                kg[rows:], vg[rows:] = 0, 0
                want_k += GV.pack_keys(kg.reshape(-1).tolist(), plan)
                want_v += GV.pack_values(vg.reshape(-1).tolist(), plan)
            return want_k, want_v

        got_k, got_v = packed_now()
        want_k, want_v = packed_want(max(a.length, 1))                    # row 0 is copied even at length 0
        pack_equal = got_k == want_k and got_v == want_v

        for step in range(a.steps):
            pos = a.length + step
            scale = to_bf16(rng.uniform(0.3, 3.0, size=(H + KV, 1)).astype(np.float32))
            q_raw = to_bf16(from_bf16(normal(H, D)) * from_bf16(scale[:H]))
            k_raw = to_bf16(from_bf16(normal(KV, D)) * from_bf16(scale[H:]))
            v_new = normal(KV, D)
            # rotary tables of the position, as the model computes them: D / 2 angles, repeated
            angles = pos * (10000.0 ** (-np.arange(D // 2) / (D // 2)))
            cos = to_bf16(np.concatenate([np.cos(angles), np.cos(angles)]).astype(np.float32))
            sin = to_bf16(np.concatenate([np.sin(angles), np.sin(angles)]).astype(np.float32))
            s.upload(q_buf, q_raw.astype('<u2').tobytes(), offset=q_off)
            s.upload(k_buf, k_raw.astype('<u2').tobytes(), offset=8)
            s.upload(v_buf, v_new.astype('<u2').tobytes(), offset=8)
            s.upload(cos_buf, cos.astype('<u2').tobytes(), offset=8)
            s.upload(sin_buf, sin.astype('<u2').tobytes(), offset=8)
            s.upload(out, struct.pack('<H', 0x7FC0) * (H * D + 16))
            s.upload(length, struct.pack('<q', pos))
            ev = s.submit(att_mod, dict(q=(q_buf, q_off), k=(k_buf, 8), v=(v_buf, 8), out=out, keys=k_cache,
                                        values=v_cache, maps=maps, length=length, rt=(rt, rt_off),
                                        qw=(qw_buf, 8), kw=(kw_buf, 8), cos=(cos_buf, 8), sin=(sin_buf, 8)),
                          grid=(a.programs, 1, 1))
            s.wait(ev)
            raw = bytes(s.download(out, (H * D + 16) * 2))
            got = np.frombuffer(raw[:H * D * 2], dtype=np.uint16).reshape(H, D)
            sentinel = bool((np.frombuffer(raw[H * D * 2:], dtype=np.uint16) == 0x7FC0).all())
            rows_k = np.frombuffer(bytes(s.download(k_cache, KV * T * D * 2)), dtype=np.uint16).reshape(KV, T, D)
            rows_v = np.frombuffer(bytes(s.download(v_cache, KV * T * D * 2)), dtype=np.uint16).reshape(KV, T, D)
            block = bytes(s.download(rt, GV.RT_BYTES + 64))[rt_off:]
            # the normalised, rotated key and queries as the device computed them, against binary64
            k_new = rows_k[:, pos].copy()
            q = np.zeros((H, D), dtype=np.uint16)
            for program, mine in enumerate(program_groups(KV, a.programs)):
                staged = np.frombuffer(block[GV.RT_STAGE + program * GV.STAGE_BYTES:][:H * D * 2], dtype=np.uint16)
                for g in mine:
                    q[g * per:(g + 1) * per] = staged.reshape(H, D)[g * per:(g + 1) * per]
            norm_steps = max(int(np.abs(ordered(k_new) - ordered(norm_rotate(k_raw, k_weight, cos, sin, a.eps))).max()),
                             int(np.abs(ordered(q) - ordered(norm_rotate(q_raw, q_weight, cos, sin, a.eps))).max()))
            norm_differ = int((k_new != norm_rotate(k_raw, k_weight, cos, sin, a.eps)).sum()
                              + (q != norm_rotate(q_raw, q_weight, cos, sin, a.eps)).sum())
            keys[:, pos], values[:, pos] = k_new, v_new
            got_k, got_v = packed_now()
            want_k, want_v = packed_want(pos + 1)

            # the same arithmetic in binary64
            kf, vf, qf = from_bf16(keys).astype(np.float64), from_bf16(values).astype(np.float64), \
                from_bf16(q).astype(np.float64)
            rel, worst = [], 0
            for h in range(H):
                g = h // per
                scores = (kf[g, :pos + 1] @ qf[h]) * (D ** -0.5)
                e = np.exp(scores - scores.max())
                p = from_bf16(to_bf16((e / e.sum()).astype(np.float32))).astype(np.float64)
                want = p @ vf[g, :pos + 1]
                have = from_bf16(got[h]).astype(np.float64)
                rel.append(float(np.linalg.norm(have - want) / max(np.linalg.norm(want), 1e-30)))
                worst = max(worst, int(np.abs(got[h].astype(np.int64) - to_bf16(want.astype(np.float32)).astype(np.int64)).max()))
            # the last head of each program, exactly, from the probabilities it left in its staging area
            exact = []
            for program, mine in enumerate(program_groups(KV, a.programs)):
                h = mine[-1] * per + per - 1
                g = h // per
                stage = block[GV.RT_STAGE + program * GV.STAGE_BYTES:]
                # the kernel reads (and writes) the probabilities only of the sweep bodies up to the token
                covered = min(plan.value_bodies, pos // (32 * plan.value_body) + 1) * plan.value_body * 32
                p_codes = np.frombuffer(stage[plan.stage_p:][:T * 2], dtype=np.uint16).copy()
                p_codes[covered:] = 0
                transposed = np.zeros((256, T), dtype=np.uint16)
                packed_rows = values[g].copy()
                packed_rows[pos + 1:] = np.frombuffer(got_v, dtype=np.uint8).view(np.uint16).reshape(
                    KV, 16, T // 2, 2, 16)[g].transpose(1, 2, 0, 3).reshape(T, 256)[pos + 1:, :D]
                transposed[:D] = packed_rows.T
                ref = to_bf16(G.reference_exact('bf16', p_codes, transposed[:D].reshape(-1), D, T).view(np.float32))
                p_sum = float(from_bf16(p_codes).astype(np.float64).sum())
                exact.append(dict(head=h, equal=bool((ref == got[h]).all()), mismatches=int((ref != got[h]).sum()),
                                  probability_sum=round(p_sum, 6),
                                  positions_read=covered, masked_zero=bool((p_codes[pos + 1:] == 0).all())))
            steps.append(dict(position=pos, state=str(ev.state), device_cycles=ev.device_cycles,
                              norm_bf16_steps_max=norm_steps, norm_elements_differ=norm_differ,
                              norm_elements=(H + KV) * D,
                              rel_l2_max=max(rel), bf16_steps_max=worst, sentinel_intact=sentinel,
                              row_in_model_caches=bool((rows_k[:, :pos + 1] == keys[:, :pos + 1]).all()
                                                       and (rows_v[:, :pos + 1] == values[:, :pos + 1]).all()),
                              later_rows_untouched=bool((rows_k[:, pos + 1:] == keys[:, pos + 1:]).all()
                                                        and (rows_v[:, pos + 1:] == values[:, pos + 1:]).all()),
                              packed_keys_equal=got_k == want_k, packed_values_equal=got_v == want_v, exact=exact))

    good = pack_equal and pack_state.endswith('SUCCEEDED') and all(
        row['state'].endswith('SUCCEEDED') and row['rel_l2_max'] < 2e-2 and row['sentinel_intact']
        and row['norm_bf16_steps_max'] <= 1
        and row['row_in_model_caches'] and row['later_rows_untouched'] and row['packed_keys_equal']
        and row['packed_values_equal'] and all(e['equal'] and e['masked_zero'] for e in row['exact'])
        for row in steps)
    record = dict(schema='tnca-gemv-attention-bench/1',
                  evidence='model-prediction' if a.tlm_config else 'rtl-simulation', board=False, backend=backend,
                  profile=a.profile, heads=H, kv_heads=KV, head_dim=D, bucket=T, length=a.length, programs=a.programs,
                  machine_words=dict(attention=len(att.asm['hex'].splitlines()), pack=len(pack.asm['hex'].splitlines())),
                  pack=dict(state=pack_state, device_cycles=pack_cycles, equal=pack_equal), steps=steps,
                  passed=bool(good), wall_seconds=round(time.time() - started, 1))
    print(json.dumps(record))
    if a.out:
        with a.out.open('a') as fh:
            fh.write(json.dumps(record) + '\n')
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main())
