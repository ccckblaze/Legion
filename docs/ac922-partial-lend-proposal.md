# Partial-lend for decode interleaving during long-prompt steps (design draft, AC922 6-GPU PP)

Status: draft for upstream discussion (no issue/PR filed; owner must approve before posting).
Evidence base: docs/ac922-tg-step-rate.md §13.20 addenda ⑦⑧⑨, §13.21.

## Problem

On the AC922 6-GPU pipeline (3+3 two-island, V100), a long prompt's lend gives the expert
residency's whole VRAM to the prompt (`ExpertResidency::lend() = lend_for(usize::MAX,
usize::MAX)`, src/residency/experts.rs:4952; `whole_lend` raises `stage_min` to i64::MAX,
experts.rs:4880). While the lend window runs, decoding sequences ride the prompt's big steps:
measured 0.83 tokens per big step per stream (gen diffs, controlled 2-stream + 160K-prompt
experiment), i.e. ~1 ride per 11.9 s big step at `--max-batch-tokens 4096`.

Pure-decode batches by contrast step at 36.5-38 steps/s flat from nd=1 to nd=2 (phase-paired
probe), and aggregate token throughput multiplies (22.5/47.5/70.8 tok/s at nd=1/2/3). The
aggregate gap lives entirely inside prefill-coexist windows.

## Proposal

Make the long-prompt lend quotable: keep a configurable floor of expert-cache VRAM
(e.g. `--long-lend-keep-mib N`, default 0 = today's whole lend) so that during a lend window:

1. the resident experts of currently-decoding sequences are not taken back;
2. the scheduler may insert decode-only steps between prompt cells (the engine already
   builds decode and prompt groups in one step, src/engine/lm.rs:15065-15083, and
   `micro_chunks` splits within a step, src/model/core/exec.rs:5336; what is missing is a
   step boundary that drops the prompt groups);
3. `fit_big_step` / `conv_tier::lent_cap` / `stage_min` account for the kept floor.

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
- needed: a dev-lane prototype (floor flag + step-boundary insertion on `lent && !decoding.is_empty()`
  in the scheduler) to price wall-time optimum vs timeout budget per §13 SLO framing.
