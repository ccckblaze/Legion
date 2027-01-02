# Partial-lend for decode interleaving during long-prompt steps (design draft, AC922 6-GPU PP)

Status: draft for upstream discussion (no issue/PR filed; owner must approve before posting).
Evidence base: docs/ac922-tg-step-rate.md §13.20 addenda ⑦⑧⑨, §13.21.

## Problem

On the AC922 6-GPU pipeline (3+3 two-island, V100), the long-prompt lend already keeps a
quota of the hottest expert-cache VRAM per device (auto-keep: `lend_keep.is_empty() &&
!lend_need.is_empty()` -> spread mode, src/residency/experts.rs:2252; production load log
shows kept_mib 4.8-8.1 GiB per GPU). The gap is not VRAM accounting but **scheduler
permission**: `lend` documents "no step may run while it lends" (experts.rs:4945), so while
the lend window runs, decoding sequences can only ride the prompt's big steps — measured
0.83 tokens per big step per stream (controlled 2-stream + 160K-prompt experiment;
natural-traffic replication 0.071 decode steps/s in pre=1 windows vs 39.45/s pure-decode,
addendum 12). ~1 ride per 11.9 s big step at `--max-batch-tokens 4096`.

Pure-decode batches by contrast step at 36.5-38 steps/s flat from nd=1 to nd=2 (phase-paired
probe), and aggregate token throughput multiplies (22.5/47.5/70.8 tok/s at nd=1/2/3). The
aggregate gap lives entirely inside prefill-coexist windows.

## Proposal

Let the scheduler interleave decode-only steps inside a lend window built on the existing
auto-keep quota (no new VRAM-floor flag is needed — `lend_keep`/`lend_need`/`lend_spread`
already provide it):

1. during a spread (kept-slot) lend, admit decode-only steps between prompt cells (the
   engine already builds decode and prompt groups in one step, src/engine/lm.rs:15065-15083,
   and `micro_chunks` splits within a step, src/model/core/exec.rs:5336; what is missing is a
   step boundary that drops the prompt groups);
2. the decode graphs and expert tables must stay valid against the kept slots through the
   lend (today's contract rebuilds them; per docs "graphs built before it must be rebuilt");
3. (corrected by addendum 14) production is fully NVFP4-scaled: scaled layers cannot lend
   tails at all (experts.rs:5072-5085: `pack` clears ids, `staged_over_hole` unmaps the whole
   slot part, kept rows would fault), so every routed layer falls back to a whole lend and no
   expert stays resident during the window. The prerequisite is therefore a staged-view
   variant that keeps mapped heads (hole-tolerant mirror indexing), not a scheduler flag;
4. `fit_big_step` / `conv_tier::lent_cap` / `stage_min` account for the interleaved steps.

## Expected effect and bounds

- decode rides go from 1/11.9 s to the decode-only step rate (~20-38/s) for the fraction of
  wall time spent in decode-only steps; a k/(k+1) cell:decode ratio yields
  agg ≈ k/(k+1)·0.084 + 1/(k+1)·36.5 tok/s·nd — even 1:8 recovers ~4 tok/s/stream
  (from 0.08), 1:2 recovers ~12.
- costs: TTFT of the prompt + one decode-step per inserted gap; kept VRAM shrinks the cell
  (bigger cells stay 11.9 s link-bound only while link-limited; floor sizing must keep
  `cell_tokens × bytes_per_token` within link time).
- Placement-only for outputs (same experts resident per sequence), like other residency knobs.

## What we measured vs need

- measured: coexist 511 s → +79 gen, 43 big steps, link 10.6 GB/s avg (un-saturated), so the
  11.9 s cell has non-link components (waiting/plan) — intra-step overlap headroom separate.
- needed (per addendum 15's pricing): a CUDA-layout prototype first — a hole-tolerant staged
  view for scaled layers (`Layer::pack`/`staged_over_hole` variant keeping mapped heads, table
  mirror skipping holed rows), since a scheduler-flag-only interleave caps at ~5 tok/s/stream
  (full cold staging per step) and is rejected as a standalone lever; the step-boundary
  insertion on `lent && !decoding.is_empty()` is the skeleton that rides on top of it.
  Price wall-time optimum vs timeout budget per §13 SLO framing once the layout gate passes.
