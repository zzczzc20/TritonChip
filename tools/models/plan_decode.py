#!/usr/bin/env python3
"""Decode steps of the whole model from a launch plan: what a token costs outside the kernels.

    plan_decode.py --model vl --prompt "..." --new-tokens 16 [--warm 2] [--compare] [--out DIR]
                   [--bucket 0] [--prefill-chunk 16] [--tnca-tree TREE]

The prompt is prefilled and `--warm` decode steps run the ordinary way (the compiled graph, one launch at a
time). The next step runs under graph capture, a device-side feedback launch is appended (the chosen token
becomes the next input, is recorded, and the position advances), and the remaining steps are passes of that
launch plan in one task: no Python and no host transfer between launches or between tokens. The tokens are read
back afterwards.

`--compare` then resets the cache and generates the same number of tokens the ordinary way; the two token
lists must be equal. Reports wall and device time per step for both paths.

A measurement tool: it does not apply the chat's status rules and leaves the session at the end of the plan.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', choices=('vl', 'q35'), required=True)
    ap.add_argument('--prompt', default='What is the capital of France? Answer with one word.')
    ap.add_argument('--new-tokens', type=int, default=16)
    ap.add_argument('--warm', type=int, default=2, help='ordinary decode steps before the captured one')
    ap.add_argument('--bucket', type=int, default=0)
    ap.add_argument('--prefill-chunk', type=int, default=16)
    ap.add_argument('--layers', type=int)
    ap.add_argument('--compare', action='store_true')
    ap.add_argument('--tnca-tree')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    if a.new_tokens < a.warm + 3:
        raise SystemExit('--new-tokens must leave at least one planned step after the warm and captured ones')

    import chat as C
    chat_args = ['--model', a.model, '--prompt', a.prompt, '--new-tokens', str(a.new_tokens), '--bucket',
                 str(a.bucket), '--prefill-chunk', str(a.prefill_chunk)]
    if a.layers:
        chat_args += ['--layers', str(a.layers)]
    if a.tnca_tree:
        chat_args += ['--tnca-tree', a.tnca_tree]
    args = C.parser().parse_args(chat_args)
    app = C.ChatApplication(args)
    import torch
    from tnca import hostpath
    from tnca.plan import Plan, decode_feedback
    from tnca.torch_device import MEMORY
    from tnca.torch_device.graph import Graph, graph
    from tnca.torch_device.queue import submit_queued
    from tnca.triton_backend import driver

    inputs, _text = C.make_inputs(app.spec, app.processor, [C.user_message(a.prompt)])
    if args.bucket == 0:
        need = int(inputs['input_ids'].shape[-1]) + args.new_tokens
        args.bucket = next((size for size in C.BUCKET_LADDER if size >= need), need)
    session = app.device_session()
    per_image, _calls = session.vision_features(inputs)
    dev = session.dev
    clock = float(os.environ.get('TNCA_CLOCK_HZ', '100e6'))

    def prefill():
        with torch.no_grad():
            logits = session.prefill_prompt(inputs, per_image)[0]
            return session.greedy(logits.reshape(-1))

    def ordinary_step(token):
        """One decode step and its selection, the ordinary way; (next token, wall seconds, launch summary)."""
        MEMORY.synchronize()
        started = time.perf_counter()
        with driver.launch_summary() as summary, torch.no_grad():
            logits = session.step_device(token)
            chosen = session.greedy(logits.reshape(-1))
            MEMORY.synchronize()
        return chosen, time.perf_counter() - started, summary.finish()

    report = dict(schema='tnca-plan-decode/1', model=a.model, prompt=a.prompt, new_tokens=a.new_tokens,
                  bucket=args.bucket, prefill_chunk=a.prefill_chunk, layers=a.layers, env={
                      k: os.environ.get(k) for k in ('TNCA_BACKEND', 'TNCA_PROFILE', 'TNCA_SESSION_PROFILE',
                                                     'TNCA_GEMV', 'TNCA_HOST_PATH', 'TNCA_NATIVE_IO')})
    started = time.perf_counter()
    token = prefill()
    MEMORY.synchronize()
    report['prefill_seconds'] = round(time.perf_counter() - started, 3)
    device_tokens, ordinary_rows = [token], []
    for _ in range(a.warm):
        token, seconds, summary = ordinary_step(token)
        device_tokens.append(token)
        ordinary_rows.append(dict(wall=round(seconds, 4), device=round((summary['device_cycles'] or 0) / clock, 4),
                                  launches=summary['launches']))

    # the captured step: fixed buffers for the token, the position and the record of chosen tokens
    planned = a.new_tokens - a.warm - 2
    token_buffer = torch.empty((1, 1), dtype=torch.long, device=dev)
    token_buffer.copy_(token)
    position_host = session.last_position + 1
    position_buffer = position_host.clone().to(dev)
    history = torch.zeros(planned + 8, dtype=torch.long).to(dev)
    count = torch.zeros(1, dtype=torch.long).to(dev)
    captured = Graph()
    with torch.no_grad(), graph(captured):
        logits = session.step_device(token_buffer, position_buffer, position_host)
        candidate = session.greedy(logits.reshape(-1))
    device_tokens.append(candidate.clone())
    feedback = decode_feedback(token_buffer, candidate, position_buffer, history, count)
    hardware = MEMORY.session()
    plan = Plan.from_graph(captured, extra=[feedback], name=f'decode-{a.model}')
    report['plan'] = plan.describe()
    # the same step with every kernel where the session has it: what the plan's own code layout saves
    other = Plan.from_graph(captured, extra=[feedback], name=f'decode-{a.model}-session-layout', code_layout='session')
    report['plan_session_layout'] = {k: v for k, v in other.describe().items() if k.startswith('code_')}
    other.close()
    # close the captured step itself, then the planned ones
    first = submit_queued(hardware, *feedback)
    hardware.wait(first)
    before = hostpath.snapshot() if hasattr(hostpath, 'snapshot') else None
    started = time.perf_counter()
    event = hardware.run_plan(plan, planned)
    hardware.wait(event)
    wall = time.perf_counter() - started
    if not event.ok:
        raise SystemExit(f'the plan failed: {event.error}')
    passes = planned
    per_pass = len(event.plan_results) // passes
    by_kernel, code_seconds, block_entries = {}, 0.0, 0
    for (kind, name), result in zip(event.plan_entries * passes, event.plan_results):
        if kind == 'code':
            code_seconds += result['seconds']
            continue
        row = by_kernel.setdefault(name, dict(launches=0, device_cycles=0, seconds=0.0))
        row['launches'] += 1
        row['device_cycles'] += result['cycles']
        row['seconds'] += result['seconds']
    device = event.device_cycles / clock
    report['plan_run'] = dict(passes=passes, entries_per_pass=per_pass, wall_seconds=round(wall, 4),
                              wall_per_step=round(wall / passes, 4), device_per_step=round(device / passes, 4),
                              outside_per_step=round((wall - device) / passes, 4),
                              entry_seconds_per_step=round(sum(r['seconds'] for r in event.plan_results) / passes, 4),
                              code_seconds_per_step=round(code_seconds / passes, 4),
                              by_kernel={name: dict(launches=row['launches'] // passes,
                                                    device_cycles=row['device_cycles'] // passes,
                                                    seconds=round(row['seconds'] / passes, 5))
                                         for name, row in sorted(by_kernel.items(),
                                                                 key=lambda item: -item[1]['device_cycles'])})
    report['ordinary_steps'] = ordinary_rows
    recorded = int(count.cpu().item())
    tokens = [int(t.cpu().item()) for t in device_tokens] + history.cpu()[1:recorded].tolist()
    # history[0] is the captured step's own choice, already in device_tokens
    report['tokens'] = tokens
    report['text'] = app.processor.tokenizer.decode(tokens) if hasattr(app.processor, 'tokenizer') else None
    plan.close()
    if a.compare:
        session.reset()
        session.cached, session._cache_tokens, session.last_position = [], 0, None
        token = prefill()
        reference = [token]
        rows = []
        for _ in range(len(tokens) - 1):
            token, seconds, summary = ordinary_step(token)
            reference.append(token)
            rows.append(dict(wall=round(seconds, 4), device=round((summary['device_cycles'] or 0) / clock, 4),
                             launches=summary['launches']))
        reference = [int(t.cpu().item()) for t in reference]
        report['reference_tokens'] = reference
        report['tokens_equal'] = reference == tokens
        steady = rows[2:] or rows
        report['ordinary_steady'] = dict(wall_per_step=round(sum(r['wall'] for r in steady) / len(steady), 4),
                                         device_per_step=round(sum(r['device'] for r in steady) / len(steady), 4),
                                         launches=steady[-1]['launches'])
    print(json.dumps({k: v for k, v in report.items() if k != 'plan_run'}))
    print(json.dumps(report['plan_run']))
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / 'plan_decode.json').write_text(json.dumps(report, indent=1) + '\n')
    return 0 if report.get('tokens_equal', True) else 1


if __name__ == '__main__':
    sys.exit(main())
