# Admit-side cold-storm shaping (design, 2026-12-27)

Layer-2 closed with the verdict that the only remaining wall-time handle for cold
storms is at the **admission gate**, not the step budget (W2 round-robin was a
no-op: the small window never entered `prefilling`, docs/ac922-layer2-rotation-window-design.md §九).

## The mechanism, in code

`src/engine/lm.rs` admission wave (~10860):

- each pass pops a candidate, calls `admit -> place`;
- `place()` refuses with `Placement::Wait` when the prompt's blocks (fresh +
  `kv_keep` + hydrate `ext`) exceed `pool.free - reserved`, even after evicting
  the radix cache and warm sequences (two sites, ~11494/~11520; a third at
  ~11619 is the post-upload refill);
- the caller treats **every** capacity Wait as "nothing fits":
  `waiting.put_back(other, ticket); short = true; break;` —
  the comment justifies it as "nothing else fits either", which is only true if
  the queue were ordered by block need. It is arrival/priority ordered.
- hydration Waits (`job.hydrate.is_some()`) are already exempt: they are
  `carried` and the pass continues (#1451 lineage).

Deterministic consequence, measured on the GPU3/4 lane (ra-fair2, 96K + 16K
cold, slots=2): the 96K window fails `place()` at the pass head, the pass
breaks, and the 16K window is never tried this pass. It waits the full
big-prefill checkpoint release, 293,275 ms across three arms, bit-reproducible.

Upstream `slo.rs` (`--itl-target`/`--ttft-target`) shapes step budgets, not
admission order, and refuses `--pipeline-groups > 1` because a group's step time
no longer measures one stream's ITL — our PP6 form is exactly excluded. The
admission gate, by contrast, needs no step-time model: block arithmetic suffices.

## Design: best-fit skip (`--admit-skip N`, default 0 = today)

In the admission wave, when a capacity Wait comes back for a candidate:

1. move it to a `skipped` list instead of `waiting.put_back + break`, and
   continue popping;
2. a later candidate that fits is admitted normally — small windows enter
   alongside a big one that cannot be admitted, so their wall time is their own
   prefill (~90 s at lane rate), not the big window's checkpoint horizon;
3. when the pass exhausts candidates with zero admissions, put every skipped
   item back in queue order and break (the pool genuinely holds nothing, same
   end state as today);
4. starvation bound: a skipped candidate that has been passed `N` times is
   restored to its queue position and forces the old break — with a large
   default (e.g. 16) this only fires against a permanent small-window flood.

Scope notes:

- Only `Waiting::New` capacity Waits skip; `Waiting::Preempted` (resume) keeps
  today's break (they own their blocks' shape, and preempt is on-demand mode).
- Hydration Waits keep the `carried` path unchanged; a capacity Wait *after*
  `hydrate_abort` is a genuine fit problem and joins `skipped`.
- The eviction side effects of a refused `place()` (radix evict of `short`
  blocks before the second refusal site) run per skipped attempt; the flood is
  bounded by candidates per pass (≤ max_seqs+slots) and evicting cache is what
  the current break-time candidate already does once.

## Why this is the right layer

- Wall-time optimality: admitting the 16K costs nothing the 96K is not already
  paying — both wait for pool blocks; admitting the small one first shortens
  two completions and delays none (its blocks return before the big one's
  checkpoints would have been released anyway).
- TTFT/deadline shaping without a step-time model: skip decisions use only
  `pool.free_blocks`, `kv_keep`, and the candidate's block need — all exact
  integers at this point in the code, immune to the PP-groups objection that
  kills `slo.rs` for us.
- Bit-neutrality is **not** claimed: admission order changes which prompts
  share steps, so speculative-verify chunking changes and greedy text can
  diverge at near-ties (same class as W1's sub-micro verdict). The gate is
  behavioral: three-gate NIAH divergence rate + a greedy drift count on the
  battery corpus, plus the wall-time metrics below.

## Acceptance

- Lane (GPU3/4, `ra-w2arm2.sh` protocol): hetero 96K+16K, slots=2 —
  small_queue p100 293 s → ≤ big-window first-checkpoint (~15 s); big window's
  own span within noise (±5%).
- Equal-window fairness (4×32K): fairness ratio stays ≤1.05, no starvation
  (skip counter never at cap in the log line).
- Prod-shaped storm (night window, one-shot authorization): queue p90 under
  cold storms < 10 s, zero timeouts attributable to admit waits, decode tg of
  co-resident streams unchanged.
- Metrics today that see this: none at admission granularity — add a
  `tracing::debug!` line (`skipped` count + block need at the skip point) and a
  dashboard counter for capacity-Wait skips.
