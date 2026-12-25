# C1 · piece shadow (tiered prefill piece copy on a side lane) - lane gate (2026-12-25 night)

Change = f6896709 (`--paged-piece-shadow`, default off). Built bin-shadow-1226
(tgt-shadow-1226, rc=0, 8m27s), lane GPU3/4 PP2 (port 8147, script
`/data/work/legion/sh1226-arm.sh off|on`, same binary, only the flag differs).

## Gate results

- **Bit gate (serial branch, pass)**: same payload (SALPHA salt + 6144-token
  repeated body + question tail), greedy, seed=20261226, gen=64 - the OFF arm
  and ON arm outputs are byte-identical (sha256
  `02773fcc46bce02e6631e15f57138c514a24fa836a62809bd2eef89573d5a780`).
  Correction after re-reading the launch code: at cap=256 blocks x 64 tokens =
  16384 tokens per piece, this 6113-token prompt is a *single* piece and takes
  the serial branch (`pieces == 1`), so this pass proves the doubled staging
  allocation + new FFI leave the serial order byte-exact, NOT the shadow branch.
  The multi-piece (shadow) bit gate moved to the production arm below.
- **Flag actually in effect (pass)**: ON arm memory plan `kv_vram_tokens`
  124928 -> 118848 (CUDA0/CUDA1 both) while OFF arm matches the old binary's
  ledger digit-for-digit (124928, expert_cache_mib 2550 identical) - the doubled
  staging deduction only fires under the flag, so the ON boot runs the new code
  (host-tier rows unchanged; the host_available delta was the prod boot's own).
- **Regression sentinel**: short-payload wall OFF 123.08 s / ON 123.10 s
  (0.02%, within noise); the 60K mixed-cache arm (cached=6080, not fully cold)
  ON wall=954 s, prefill roofline 0.93%, same order as the OFF period - the lane
  has no nvfp4-cache so prefill was never copy-bound, flat wall time is expected
  (the 1225f 832.3 s/74786 fully-cold sentinel is not directly comparable to a
  mixed-cache arm).

## Production validation (needs a one-time grant)

On the 6-GPU QFN prod (bin-bump-1225d, PP with nvfp4-cache in place):

1. Deep cold-prefill wall: paired `--paged-piece-shadow` on/off (>=3 same-boot,
   median), criterion = long-prompt prefill_seconds drops (copy hides under the
   previous piece's compute window).
2. Staging cost: prod `--kv-stage-tokens` default 16384 (cap=256 blocks), shadow
   adds ~168 MiB-class per GPU (q8_0 double half-ring); confirm the VRAM ledger
   does not lose concurrency slots.
3. Bit-identity gate: rerun the short-payload greedy compare on the prod argv
   shape (same lane protocol).

## Known nits (non-blocking)

- `common.cuh:98` comment fixed to the new FFI name `legion_paged_attn_pieces` (`
  6c1-piece-shadow-note`); the shipped prod binary predates the comment-only fix, no rebuild needed.
- A pure-cold 60K lane arm was not run (needs a conv-tier clear per boot; high
  time cost, left for a paired production window).

## Multi-piece cold bit gate (33K, lane GPU3/4, 2026-12-25 late)

Same-binary arms 8147 (off) / 8148 (on), payload SALPHA + 32969-token body +
tail (3 pieces at cap 16384 - exercises the shadow branch), greedy, gen=128.

- OFF: wall 1700.7 s, finish=stop, completion 82, output sha256
  `54419e6e0868ad9e27f26122bc33acdf8207a067ce54b6326638fa578f6c4fce`
- ON: wall 1705.5 s, finish=stop, completion 82, output sha256 **identical**
  (full 402-char text byte-equal, not just a prefix).
- Same-boot rerun on the OFF arm 40 min later hit warm prefix cache
  (cached=32960) and diverged as expected - warm-vs-cold decode context
  differs, so it is not a self-consistency counterexample; the cold-vs-cold
  arm pair above is the gate and it passes.

Wall delta 0.28% on the lane (no nvfp4-cache there, copy was never the
prefill constraint) - the gain hypothesis stays with the production
paired window.

## Production switch (authorized 2026-12-25 night, window until 09:00)

Binary `bin-shadowprod/legion` (sha256 f32b80a0... = prod commit 4bb622e8 +
cherry-pick f6896709, `shadow-prod` a3b892b3). Script
`/data/work/legion/prod-switch-shadow.sh`: waits for a quiet window (0 POSTs
5 min + waiting=0, twice), swaps bin, appends `--paged-piece-shadow`, keeps
argv/env, new log. Rollback = rerun `prod-switch-1225d.sh`-style swap back to
`bin-bump-1225d/legion` with identical argv (flag off is code-equivalent).

## Prod ON-arm paired cold samples (boot 20261226-000223, shadowprod a3b892b3)

60K fresh-salt single-stream cold probes (all cached=0, max_tokens=64, queue<=32 ms):

| salt | wall s | prefill s | prefill tok/s |
| ---- | ------ | --------- | ------------- |
| (SALPHA run1) | 46.0 | 44.16 | 1414 |
| (SALPHA run2) | 45.7 | 43.90 | 1423 |
| SCHARLIE (contended) | 88.2 | 86.3 | 724 |

Note: the 1225f OFF sentinel 832.3 s / 74786 tok = 89.8 tok/s was a *full-window*
(262K-class) cold probe, not the 60K shape - not directly comparable. The OFF
arm is being collected by `ab-watch.sh` (idles in, swaps to bin-bump-1225d
without the flag, runs two same-shape fresh-salt probes SIERRA/TANGO, swaps
back to ON), log `/data/work/legion/abwatch.log`.

## Final adjudication (2026-12-26): log-based OFF pairing, flag stays ON

`ab-watch.sh` was abandoned and killed (pgrep clean): production is
continuously in use, so its "6 idle samples then swap" trigger would never
fire, and a stale daemon holding a swap action against live traffic is itself
a hazard. The OFF arm was reconstructed from historical logs instead
(`/tmp/cb6.py`, `cb7.py` on the host): all `request done` rows with
40K < prompt_tokens <= 115K, cached < 10 %, grouped per boot, split by
whether the prefill interval overlaps another cold request.

| boot | bin | C1 | solo cold samples | median tok/s | max |
| ---- | --- | -- | ----------------- | ------------ | --- |
| 20261222-161132 ... 20261224-125243 (5 boots) | pre-1225d upstream | off | 65 (111-118K) | 485-608 | 729 |
| 20261225-090105 | 1225d (main) | off | 27 (73-114K) | 729 | 930 |
| 20261226-000223 | shadowprod a3b892b3 | **on** | 62K x2, 102K x1 | 1415 / 1423 / 1008 | 1423 |

Reading: the OFF distribution never exceeds ~930 tok/s solo at any size;
the ON arm puts 62K at ~1.42 K tok/s and 102K at ~1.01 K tok/s, i.e. the
same-size 73-101 K band moved from ~729-930 to ~1008-1423 (+24 % to +55 %).
The one degraded ON sample (62 K, 83.1 s, 752 tok/s) is the fourth probe run
inside the contended window - the same shape as the ON 88.2 s contention
sample above, not a shadow-path regression. Zero panics in the ON boot log
(`panic` / `CUDA error` / `out of memory` count = 0).

Confounds stated plainly: (a) the ON/OFF comparison crosses boots, so the
1225d-090105 -> shadowprod bin/argv delta is not strictly zero outside the
flag (flag-off is code-equivalent by construction, and argv diff showed no
other cold-path switches); (b) copy pressure scales with KV footprint per
token, so part of the 62 K vs 112 K gap is size-regime, not C1 - the
same-boot 102 K @ 1008 sample sitting above the entire OFF same-boot 100 K
distribution (604-852) is the size-controlled piece of the evidence.

**Decision: `--paged-piece-shadow` stays ON in production.** Bit gate passed
(402-char full-text sha256 identical across arms on lane), no wall or tg
regression signal in 16 h of traffic, cold prefill strictly better than the
OFF envelope. Rollback path unchanged (swap back to `bin-bump-1225d/legion`,
identical argv minus the flag).

Follow-up (small, separate ticket): the flag is now a production dependency;
propose folding the shadow lane into the default tiered-prefill path upstream
(or at minimum keeping it in our rebase series) so a future bump cannot
silently drop it.
