# AC922: the light-admission gate was dead because it charged the asked reply

Companion to the AC922 tree's `docs/ac922-admission-pool-eval.md` section 9. This file records the
root cause and the measurement protocol in one place, because the local mirror of this repository
is at an older engine bump and cannot carry the code change itself.

## Symptom

A 15 h production boot (6 cards, `--prefill-slots 2 --prefill-light 4096 --default-max-tokens 32768`,
1863 completed requests) served short follow-up requests behind deep cold prefills at worst-case
latency, while the requests themselves were almost free to compute:

| measurement | value |
| --- | --- |
| requests with `queue_ms > 120 s` | 147 (queue p50 219.0 s, max 865.3 s) |
| their own wall clock once admitted | p50 79.3 s |
| their cold prompt tokens (`prompt - cached`) | p50 374, max 4034 |
| `admission ledger` buckets over the boot | only `block_light` nonzero (781 rows); `block_budget`, `block_park`, `block_hydrate`, `stop_prefill_slots` all 0 |
| `light row admitted` log lines over the boot | **0** |

The worst single row: `prompt_tokens=220811 cached_tokens=220484` - 327 tokens of real prefill work -
queued 865.3 s and then completed in 29.2 s.

## Root cause

`Worker::probe_light` returned the tokens a queued job would cold-compute **plus the requested
completion length**:

```rust
Some(prompt.len() - resumable + job.max_tokens as usize)
```

The gate compares that against `--prefill-light`, i.e. it admits an overflow row only when
`cold + max_tokens <= prefill_light`. With `--default-max-tokens 32768` the left side is at least
32769 for every possible request, so for `--prefill-light 4096` the predicate is false for all
inputs: the overflow slot was never granted once since the flag was promoted on 2026-12-12. A
request with 327 cold tokens and a long asked reply - exactly the agent follow-up shape the flag
exists for - is classified as heavy.

Note that `stop_prefill_slots=0` in the ledger does *not* contradict this: when every candidate
returns `Fit::Blocked`, `pop_fit` yields no row, the pass is classified `short`, and the named-slot
bucket is not sampled. It is an artifact of the accounting, not evidence that the slots were idle.

## Fix

Split the two costs, which answer different questions:

* the **gate** is cold prefill work only - `prompt - resumable` (`light_cold_cost`);
* the **budget charge** stays the window the row will hold once it decodes -
  `min(prompt + max_tokens, max_ctx)`, so a light row does not enter on an underpaid estimate.

`src/engine/lm.rs` (free function `light_cold_cost`, used by `probe_light`; the budget branch keeps
the full window), `src/engine/lm/tests.rs`
(`a_light_row_is_gated_on_cold_prompt_tokens_only`), `src/cli/serve.rs` (help text).

## Pre-flight check on the same boot (before running anything)

Replaying the fix against the recorded rows:

| check | result |
| --- | --- |
| rows with `queue > 120 s` that the fixed gate admits | 127 / 147 = **86.4 %** |
| those rows' window charge `min(prompt + 32768, 262144)` | p50 216586, max 254907 |
| fraction of the budget they need (`--resident-window-budget 1581056`) | all 127 are under 25 %, none exceeds the budget |
| light-eligible rows overall | 1742 / 1863 = 93.5 % (1615 of them reached a named slot without waiting) |

So charging the full window does not move the rejection from `block_light` to `block_budget`, and
the fix only bites when every named slot is busy, which is the storm condition. The remaining 20
starved rows are genuinely heavy (cold > 4096) and are the rotation-window ticket's subject, not this one's.

## Acceptance (paired, one idle window)

`eval/lightstorm.py` warms a 24 K shared prefix, fires two 120 K cold rows to fill both named
prefill slots, then fires 8 follow-ups concurrently (prefix plus a short tail, `max_tokens 8192`,
stream, abort at the first token) and reports TTFT. `eval/light-ab.sh` boots both arms from the live
production argv with every flag preserved, loopback only, a fresh conv-tier per arm, and restores
the lane afterwards.

| arm | binary | expected |
| --- | --- | --- |
| A | `bin-lightadmit` | follow-ups wait for a named slot: TTFT p50 in the deep-prefill range or timeouts |
| B | `bin-lightfix.new` | `light row admitted > 0`, follow-up TTFT p50 < 10 s, no timeout |
| both | - | the two deep rows' `prefill_seconds` within 3 % (cold prefill must not regress) |

Admission order changed, so batch shapes change: greedy text is not bitwise stable against the old
binary, and the change goes through the standing three gates (determinism x3, quality/divergence,
deep-window retrieval anchor) before rollout.

## Reproduce the ledger

`eval/qledger.py` (banded request ledger) and `eval/gatecalc.py` (the replay table above) run over a
production log with no GPU access. Engine log timestamps are UTC; local time is CST(+8).
