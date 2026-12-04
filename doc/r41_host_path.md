# R41 whole-model chat: time outside the kernels

Scope: the host side of `tools/models/chat.py` on the U280 (`fpga-u280-multicore`), that is, everything a
prompt costs that is not a kernel running on the device: launch round trips, code-store uploads, argument
staging, graph compilation, and device work the chat driver asks for and then discards. The compiler, the ISA and
the RTL are not changed; every kernel, its arguments and its device cycles are what they were.

Every number below is labelled **board** (U280, image `d6bd7770`, base `b476f3fb` + the files of this change,
100 MHz, 2026-11-24 unless a date is given), **model** (a register model of `tnca_multicore_mmio.v` on the host)
or **analytic**. Raw runs: `~/r41-pilot/hostopt/runs/` on the card host.

## Where the time went (board, original host path)

One steady decode step of Qwen3-VL-2B-FP8, 564 launches, measured with the timers of `tnca/hostpath.py`:

| Part | Seconds | Per launch |
|---|---:|---:|
| Device (sum of launch cycles) | 18.36 | |
| Completion noticed late (2 ms sleep between looks) | 0.90 | 1.6 ms |
| Idle check after each launch (opcode 4 request) | 0.73 | 1.3 ms |
| Argument block: ownership handoff, DMA, acknowledgement request | 0.54 | 0.95 ms |
| Worker bookkeeping, lock waits, code uploads | 0.50 | |
| **Step** | **21.03** | |

The device runs one launch at a time and only inside a launch request, so the queue worker's timeline partitions
the wall time of a step; that is what the `worker.*` timers record. Two findings were not visible from totals:

- **The asynchronous queue was not asynchronous.** `Session.submit` asks the device's grid capability on every
  launch. The answer is cached, but the query took the transport lock, which a launch holds for as long as the
  kernel runs. The submitting thread therefore admitted one launch per completed launch, and held the session
  lock while it waited.
- **A register access costs 1.2 us; from Python it cost about 5 us, and a code word 27 us.** The interpreter, and
  the interpreter lock handed back and forth between the worker and the submitting thread, cost more than the bus.

## What changed

| Change | Where | Switch |
|---|---|---|
| Completion polling: back-to-back looks for 300 us, then sleeps doubling to 100 us, one 32-bit read per look | `backends/u50.py` `_await` | `TNCA_HOST_PATH=legacy`, `TNCA_POLL_SPIN_US`, `TNCA_POLL_MAX_US` |
| Idle check by reading the busy register (the negation of the admission condition opcode 4 proved) | `backends/multicore_mmio.py` `quiesce` | `TNCA_HOST_PATH=legacy` |
| No acknowledgement request after a DMA-only upload (on this binding opcode 1 is a range check, made on the host instead) | `backends/multicore_mmio.py` `upload` | `TNCA_HOST_PATH=legacy` |
| One request = one foreign call: descriptor, doorbell, wait, response, fault flags, launch timestamps | `backends/fastio.c`, `u50.py` `request` | `TNCA_NATIVE_IO=0` |
| Code-store words in runs, each word still acknowledged before the next | `fastio.c` `tnca_window_write` | `TNCA_NATIVE_IO=0` |
| A striped argument block's DMA ranges in one foreign call | `fastio.c` `tnca_bo_write` | `TNCA_NATIVE_IO=0` |
| Cached device capabilities read without the transport lock | `transport.py` `cached_query` | `TNCA_HOST_PATH=legacy` |
| Interpreter switch interval 50 us while a board session is open | `u50.py` `start` | `TNCA_GIL_SWITCH_US=0` |
| Parsed artifacts kept across code reloads; code words read through a typed view | `runtime.py`, `u50.py` | |
| Lookahead code-store policy applied to prompt chunks as well as decode steps | `tools/models/chat.py` | `TNCA_PREFILL_CODE_TRACE=0` |
| Prompt chunks that are not the last skip the vocabulary projection | `qwen_fp8_lib.py` `PrefillBodyStage` | `TNCA_PREFILL_BODY=0` |
| Fixed string-hash seed, so the persistent FX graph cache hits in a new process | `tools/models/hash_seed.py` | `TNCA_PIN_HASH_SEED=0` |
| Device EOS guard and early stop enabled automatically on the harness board profile too | `chat.py` `EOS_MEASURED_PROFILES` | `TNCA_DEVICE_EOS_GUARD=0` |
| `--bucket 0`: the smallest of 64, 128, 256, ... that holds the first prompt and its new tokens | `chat.py` | |

`TNCA_HOST_PATH=legacy` restores every wait and round trip of the original path, in the same tree, for an A/B.
The native path is optional: with no C compiler on the host the same sequences run from Python.

The register model test (`python/tnca/test_fastio_cpu.py`) runs the same operations through the original path,
the Python fast path and the native path and requires the same device state and replies; per launch the model
counts 112 bus accesses on the original path and 74 on the fast paths (model).

## Results (board)

All rows are board measurements at full depth; "before" is the original host path. Device time is the sum of
launch cycles at 100 MHz; "outside" is wall time minus device time.

### Decode step (steady state)

| | Wall | Device | Outside | Share outside |
|---|---:|---:|---:|---:|
| Qwen3-VL, before (same tree, `TNCA_HOST_PATH=legacy`) | 21.03 s | 18.36 s | 2.68 s | 12.7 % |
| Qwen3-VL, fast path | 19.42 s | 18.41 s | 1.01 s | 5.2 % |
| Qwen3-VL, fast path, `--bucket 64` | 12.81 s | 11.78 s | 1.03 s | 8.0 % |
| Qwen3.5, before (2026-11-06, same image and base) | 29.37 s | 25.44 s | 3.93 s | 13.4 % |
| Qwen3.5, fast path | 26.87 s | 25.44 s | 1.43 s | 5.3 % |

The bucket row is device time, not host time, and it is the largest single effect on Qwen3-VL: the attention
kernels work over the whole static bucket (28.3 M cycles per layer at 256 against a 21-token context), so a
bucket chosen by the prompt removes 36 % of the step. Qwen3.5 spends about 3 % of a step there.

### Warm prefill (the fact prompt repeated in the same session, chunk 8)

The 2026-11-06 Qwen3.5 warm repeat itself took 620.4 s, but 301.6 s of that was one recompilation (its
state-carrying cache layers exist only after the first use); the scripted turn that repeats the prompt a third
time is the comparable row.

| | Tokens | Wall | Device | Outside | Code written |
|---|---:|---:|---:|---:|---:|
| Qwen3-VL, before (2026-11-06) | 20 | 106.0 s | 56.8 s | 49.3 s | 13.6 MB |
| Qwen3-VL, now | 20 | 61.3 s | 52.5 s | 8.8 s | 7.4 MB |
| Qwen3-VL, now, `--bucket 64` | 20 | 52.8 s | 43.9 s | 8.9 s | 7.1 MB |
| Qwen3.5, before (2026-11-06, scripted turn 1) | 24 | 316.5 s | 196.8 s | 119.7 s | 32.7 MB |
| Qwen3.5, now (without the head-less chunk stage) | 24 | 234.3 s | 197.1 s | 37.2 s | 32.7 MB |

Device time falls on Qwen3-VL because the two chunks that are not the last no longer run the vocabulary
projection (2 x 216 M cycles). Code written falls because the lookahead policy now sees prompt chunks; on
Qwen3.5 it does not, because that model's prefill alternates two 88 KB FP8 kernel variants that cannot both be
resident in the 128 KiB code store.

At reduced depth (4 layers, 20 tokens, repeat prompt) the steps separate cleanly: 21.66 s before, 17.17 s with
the fast path, 15.85 s with the lookahead policy on chunks, 10.84 s with head-less chunks; with chunk 16 instead
of 8 the prompt takes two passes instead of three (10.89 s before head-less chunks existed).

### A whole prompt

The registered quality stage (`chat_quality.py`, spec `quality-author-20261101`, fact prompt, warm repeat,
three scripted turns, chunk 8, bucket 256), run with the same command on the same image on 2026-11-06 from the
unchanged tree and on 2026-11-24 from this one. The earlier run used fresh compile caches and had the EOS guard
pinned off; the later one used a persistent cache already holding the model's graphs and the defaults of this
tree. Both passed, with the same answers, bitwise-equal warm-repeat logits and all scripted checks.

| Qwen3-VL-2B-FP8 | 2026-11-06 | 2026-11-24 |
|---|---:|---:|
| Cold process, prompt to answer ("Paris") | 854.7 s | 237.1 s |
| of which Dynamo compilation (FX cache hits) | 433.8 s (0 of 4) | 116.0 s (4 of 4) |
| decode steps executed for the two returned tokens | 11 | 1 |
| Same prompt again, warm | 336.6 s | 81.8 s |
| of which prefill / decode | 106.0 / 230.2 s | 62.2 / 19.6 s |
| Scripted turn 2 ("Rome", 35 tokens) | 426.6 s | 209.8 s |
| Scripted turn 3 (12 tokens returned) | 426.4 s | 388.6 s |
| Returned non-special tokens per second, warm | 0.00297 | 0.01222 |

| Qwen3.5-4B-FP8 | 2026-11-06 | 2026-11-24 |
|---|---:|---:|
| Cold process, prompt to answer ("Paris") | 1678.1 s | 1091.2 s |
| of which Dynamo compilation (FX cache hits) | 845.6 s (0 of 4) | 627.0 s (3 of 5; the head-less chunk graph was new) |
| decode steps executed for the four returned tokens | 11 | 3 |
| Same prompt again, warm repeat (includes one recompilation in both runs) | 944.6 s | 558.8 s |
| Same prompt a third time (scripted turn 1) | 639.8 s | 309.2 s |
| of which prefill / decode | 316.5 / 323.3 s | 227.8 / 81.4 s |
| Scripted turn 2 ("Rome", 39 tokens) | 1124.7 s | 754.9 s |
| Scripted turn 3 (10 tokens returned) | 537.0 s | 450.1 s |
| Whole stage | about 4930 s | 3177 s |

The Qwen3.5 cold figure above still compiled one graph for the first time. A second new process on the same
cache (`chat.py`, same prompt, 12 tokens requested) hit 5 of 5 graphs, spent 271.3 s in Dynamo and answered in
731.5 s after three decode steps.

Scripted turns 2 and 3 each compile a prefill graph for a chunk length the cache had not seen (3 tokens), which
is most of their prefill time in both runs.

With `--bucket 0 --prefill-chunk 16` (the fact prompt, then again in the same session; not the registered
stage, whose spec fixes the bucket):

| Qwen3-VL-2B-FP8, warm | 2026-11-06 (bucket 256, chunk 8) | 2026-11-24 (bucket 64 chosen, chunk 16) |
|---|---:|---:|
| Prefill, 20 tokens | 106.0 s | 37.4 s (device 31.2 s) |
| Decode step | 20.9 s | 12.83 s (device 11.79 s) |
| Decode tokens per second | 0.0478 | 0.0779 |

The session check passed with bitwise-equal logits. A larger chunk means more distinct last-chunk lengths, and
each is a static graph compiled once per cache.

### Checks

- The session check (another prompt, then the first prompt again with its tokens forced) passed with bitwise
  equal logits in every fast-path run: Qwen3-VL at buckets 256 and 64, Qwen3.5, and the reduced-depth runs
  with each option. Its comparison is now over the rows the first run kept; it raised on any prompt that ended at
  EOS before `--new-tokens`.
- Original path, Python fast path and native path return the same tokens at reduced depth, and the same device
  cycles to within run-to-run variation (4.474 / 4.475 / 4.474 s per step).
- On CPU, a prompt prefilled with head-less non-final chunks leaves the same cache contents and the same final
  logits, bit for bit, for both models (reduced depth).

## Not done, and why

- **Reusing an argument block or its scratch between launches.** It would remove the handoff and the DMA
  (about 1 ms per FP8 launch: the block is three cores x 24 KB of zero scratch, seven 4 KiB stripes). The compiler's
  contract is that scratch arrives zero-filled (`tnca_cc/frontend.py`: sparse TensorMaps store only their non-zero
  words), so reuse would be correct only for kernels that never depend on it; that is a restriction on the
  compiler, and the compiler is not this change's to restrict.
- **Skipping the cache ownership handoff, or writing the next argument block while a launch runs.** Safe on
  today's cache, which fetches a line only when a kernel touches it; not safe on a cache with any speculative
  fetch, which is a hardware choice left open.
- **One submission per decode step.** The register file admits one request at a time and the code RAM is written
  one word per bus round trip; a device-side command list or a bulk code port is an image change.

## What remains outside the kernels

Per decode step on the fast path (Qwen3-VL, 564 launches, 1.01 s outside the device):

| Part | Seconds | What would remove it |
|---|---:|---|
| Argument block DMA (26 KB average, seven 4 KiB stripes) | 0.34 | scratch zeroed on the device, or an unstriped argument region |
| Ownership handoff request before each DMA (14 us on the device, the rest host) | 0.15 | a block the cache is known not to hold |
| Launch request beyond device time | 0.17 | a device-side command list |
| Worker bookkeeping between foreign calls, interpreter lock | 0.27 | the per-launch sequence as one foreign call |
| Code uploads (12 modules, 68 KB) | 0.08 | a working set that fits the code store |

In prefill the remainder is code upload: 4.9 us per word is five bus accesses, the floor of a window that takes
one acknowledged word per round trip, and Qwen3.5 writes 4.1 M words per 24-token prompt.

Compilation is outside this table. With the hash seed fixed, a new process reuses every whole-model graph and
still spends about 2 minutes in Dynamo for Qwen3-VL; each new prompt-chunk length is a new static graph (579 s
for one Qwen3.5 remainder shape, once per cache).
