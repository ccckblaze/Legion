Draft issue for eelgaev/Legion (post only after user sign-off).

Title: conv tier: a revive whose tail blocks are still in the writer queue silently places a cut chain and re-prefills the gap

Observed on AC922 (POWER9, 4x/2x V100, UD Q4_K_XL, NVMe conv tier). Reproducible protocol,
dev lane, two same-shape boots differing only by a gate patch:

1. Boot with `--conv-disk ... --kv-host-tokens 786432`.
2. Cold-prefill 2x196K rows (max_tokens=1), then two more pairs (cumulative cold ~1.5x the
   host tier; writer backlog a few GiB at ~71 MiB/s).
3. 40-60 s after each pair, send a follow-up ("Alpha." + 256 tok) on the just-finished rows.

Result (stock engine): one follow-up hydrates a **cut chain**:
`conv tier: hydrated blocks=2944 tokens=188416` for a 195782-token prompt. The 7366-token gap
is re-prefilled (prefill_seconds 27.7 vs 0.6 for the sibling row), request wall 41.4 s vs
13.5 s, apparent tg 6.2 vs 19. The row placed **without any log line saying the chain was
cut**. 11 min later the same prompt rehydrates fully (`blocks=3060 tokens=195840`), proving
the tail was in flight, not absent. Under heavier backlog (a 4-card storm) we measured a far
deeper cut (cached=49152 of 261947) whose 212K re-prefill starved every other row in the
window (step_ms 6.0 s for ~4 min, aggregate tg -89%): the same mechanism, worse exposure.

Mechanism: blocks reach the writer queue at prompt completion or eviction; `pending_gib`
(default 64) is a ceiling, not our trigger. `HydrateTask::plan()` walks
`chain_run(prompt, block, |c| tier.block(c).is_some())` and stops at the first unlinked blob
even when `tier.have(c)` is true (queued, on its way to disk). `take()` then delivers
`done=true` on a short chain, and `place()` extends the table to the cut and recomputes the
rest. The engine thread never blocks (by design) - but nothing distinguishes "absent" from
"in flight", and the placement is silent.

Our fix (working here, happy to shape a PR if it fits the mainline): mark the plan gated when
the walk cut before `cap` and the first missing chain satisfies `have(c) && !block(c)`; in
`place()`, hold the row out of the window for at most `--conv-disk-hydrate-gate-ms` (default
5000, 0 = today's behaviour) - gate waits count as hydration waits so the admit pass keeps
fitting other rows (#459.13 discipline); past the deadline, place the cut chain exactly as
today and WARN with the gap size. `Seq.hydrate_gate` carries the deadline across re-places.
dev before/after on identical shapes: 188416 -> 195968 (full) for the cut row, wall -67%,
zero gate expiries in the storm, det3 byte-identical to anchors (the gate never touches
normal requests).

Related context: the AC922 decode-window anatomy sections 56/57 carry the protocol, the
`hydrated blocks=2944` event and the per-wave numbers; the 1.01 s revive tax (445.6) measured
32 ms after F1+F3 on the same boot, so the backlog explanation stands independently of the
hash path.
