# AC922 cold tier L1: session KV + state on NVMe (oMLX semantics, Legion shape)

Motivation (measured 2026-11-25, 4-card S7, mb8192): a cold 4x123K prefill storm costs
**317.5 s**; the same sessions resumed from RAM cost **16.9 s**. Every restart or
eviction pays the full prefill again. A disk tier turns the worst case into a read:
at the AC922's measured 2.2 GB/s write / 2.4 GB/s O_DIRECT read, one 123K session is
~2.3 GiB of q8 KV (19,200 B/token) plus a few hundred MiB of recurrent state, i.e.
**single-digit seconds**.

## What already exists (the whole reason L1 is a pure addition)

- `src/kv/radix.rs` — `RadixCache`: nodes are `(parent, tokens, blocks)`;
  `insert(pool, tokens, blocks)` links ready-made block ids; `evict*` drops edges.
- `src/engine/saved_states.rs` — `SavedStates`: recurrent state per prefix boundary
  (`--prefix-cache-interval 8192` in production), host-backed already
  (`saved_states_host`, `exec.saved_states_to_host`).
- `src/engine/lm/host_tier.rs` — pinned host tier, block bytes read by the GPU in place
  over NVLink2; a hydrated edge written into host-tier blocks is warm, no promotion step.

## Design (aligned to oMLX main @ 6ff0b269, 2026-11-25 pull)

Keying is **content-addressed per KV block** (oMLX `PagedSSDBlockMetadata` shape), not
per session: blob key = `sha256(block bytes)`, and the header metadata carries the
compatibility signature (model digest, dims, quant, cache class, format version) —
a block whose signature mismatches never matches, and identical blocks shared by
several sessions are stored once (cross-session dedup is free at this granularity).

Four write disciplines oMLX learned the hard way (their fixes: #5543, #5544, #5497,
#5255) go into the spec up front:
1. superseded async writes must never replace a newer file (write to `pending/`, then
   link-or-refuse if the final path exists; a content-hash key is write-once);
2. an inline write-through that lands makes the entry clean (no double queue);
3. the size cap is **global across models** (`--conv-disk-gib` bounds the whole dir,
   LRU trim over blocks, `touch()` O(1) via an intrusive list, not per-model ledgers);
4. restart scan must re-register existing blobs and keep chains reachable in the hot
   index, or a long shared prefix half-restores and the cold storm returns.

Recurrent state is NOT sliceable, so it follows oMLX's `GDNCheckpointIndex` shape: a
sidecar keyed by (chain hash, token position) written at every
`--prefix-cache-interval` boundary; a restore needs the state blob for the deepest
chain boundary the block set can satisfy, else the restore stops earlier.

## Design (original sketch, superseded by the above where they differ)

Restore = allocate pool blocks, write the file bytes into them, `RadixCache::insert`,
`SavedStates::store` for the boundary state. From there the normal warm path runs.

Dump = on shutdown and on radix/save eviction that would free a block, copy the block
bytes into a pending buffer and flush in the background; bytes are immutable q8 blocks,
so content addressing is exact: blob key = `sha256(edge tokens || edge bytes)`.

Files under `--conv-disk-dir`:

- `index.json` — atomic-rewritten on changes: per session, model digest + dims +
  format/quant version, then the edge list (raw token ids, blob keys, state key).
  Key hygiene (oMLX discipline): a mismatched digest/dims/format never matches.
- `blobs/<sha256>.bin` — one edge: `block_bytes * n_blocks` of KV, verbatim.
- `states/<sha256>.bin` — the recurrent state after the edge, verbatim.
- `pending/` — write buffers; a flusher thread drains it (never on a request path).

Eviction: LRU over entries by `last_used`, `--conv-disk-ttl-min` (0: keep), and a cap
`--conv-disk-gib` enforced before writes; the index alone is negligible.

## Flags (serve)

- `--conv-disk <dir>` (off unless set), `--conv-disk-gib <n>` (default 100),
  `--conv-disk-ttl-min <n>` (default 0), `--conv-disk-restore` (on: hydrate at load;
  off: index only, dump-only mode for bisection).
  `--conv-disk-verify-threads <n>` (default 8): workers that read and sha256-verify blobs
  during hydrate; 1 reproduces the serial wall of the first production measurement.

## Verification gates

1. `revive-det`: same prompt -> 60K+ session -> stop -> start -> follow-up; the
   restored `prompt_eval` must show `cached_tokens >= 95%` of the prefix and the answer
   sha must equal the RAM-warm sha (bytes are verbatim, so this is a bitwise expectation).
2. det six-sha vs production baseline on the boot with the flag on (must be equal).
3. Steady state unchanged: throne 8K C4 and 123K C4 anchors within noise (writes are
   shutdown/eviction-time, decode windows untouched).
4. Space gate: refuse writes past the cap; report bytes/parked-session at /health stats.

Gate 1 note from implementation: `usage.cached_tokens` does not report hydrated or
even RAM-radix hits on this engine when the harness was written (observed 0 on every
repeat). It does report them now: a 261,917-token repeat after a restart logged
`cached_tokens=261888`. Keep all three signals anyway - the `conv tier: hydrated
blocks=N tokens=M` INFO line, the wall, and the sha equality; N and M must both be > 0
and the answer sha must equal the cold-computed sha.

## Cut plan

- C1 (this commit): flags + config + module + boot scan + health line. No-op otherwise.
- C2: dump at shutdown (radix walk + saved_states), index write, `pending/` flusher.
- C3: hydrate at load before the first prompt (pool alloc + insert + store), guarded by
  `--conv-disk-restore`; revive-det harness (`eval/revive.py`).
- C4: eviction-time spill (mid-run churn, not just restarts) + TTL/LRU trim.

## Landed status (2026-11-25)

- **C1/C2/C3 are implemented and verified; the cut differs from the sketch above where
  they diverge**: the dump is not shutdown-only. Every completed block and every saved
  state is queued behind the step (`ack`-gated, deduped, writer thread, O_DIRECT), so
  crashes and evictions lose at most the in-flight tail. Hydrate runs in `place()`:
  past what memory resumes, walk the on-disk chain run, cut back to the furthest
  boundary with a byte-length-matched saved state, verify every blob's sha256 at read
  (a mismatch or a trim race aborts the extension and falls back to plain memory
  resume; nothing is poisoned). FORMAT is now 3 (the state region carries the slot's
  token history window; FORMAT-2 fixtures are foreign and ignored by scan).
- **2-card dev verification (port 8097, Q4_K_XL + MTP, q8 KV)**: 48K-char probe ->
  A(12,844 tok)+B(13,477 tok) cold 17.6/18.2 s; dir holds 430 blocks @1,228,800 B +
  9 states (~113 MiB each), 430/430 sha_verified; stop -> start (memory empty) ->
  repeat A: `conv tier: hydrated blocks=200 tokens=12800` (full prefix, the tail 44
  tokens recomputed), wall 6.5 s (-63% vs cold), answer sha identical to warm
  (9081a2af...). A's sha also reproduced bit-identically across two independent boots
  before the restart, which is the det gate for the dump path itself.
- **Production (4 cards, port 8090, 2026-11-25 14:51 CST)**: the CT binary plus
  `--mmproj /data/work/vision-test/mmproj-BF16.gguf --conv-disk
  /data/cache/conv-tier-prod --conv-disk-gib 200` are live via lane.env
  (`LEGION_BIN`, `LEGION_EXTRA`; env backed up before the change). Boot scan
  `0 blocks 0 states ... restore on` (fresh dir; per-geometry digests keep 2-card
  fixtures out), vision tower on the first model GPU, text smoke OK, image probe
  `1,005.50` twice with identical sha, second pass `cached=384`.
- **Vision adoption evidence**: the GPU tower (sm_70 path) and the CPU oracle tower
  (`LEGION_DEBUG_VISION_CPU=1`) return the same invoice amount with 13-char content;
  greedy reasoning text drifts between arms as ggml's "close, not bitwise" contract
  predicts, while GPU-arm repeats are bit-identical (3x dev, 2x prod) and image
  encode is ~2.7 s vs ~32 s on CPU. Per-image cost is a one-time prefill, and the
  image prefix itself is radix-cached (`cached_tokens` on the repeat).
- **4-card revive verification (2026-11-25 18:20-19:05, `eval/ct-revive.py`, four
  distinct 261,917-token sessions, q8 KV, `--conv-disk-gib 200`)**:
  - cold compute, sequential: 133.2-231.1 s per session (pp 1,179-2,073 tok/s), answers
    and spans recorded as the reference.
  - restart (RAM empty), then the same four sessions one at a time: 4/4 answer sha equal
    to the cold reference - revive-det passes on the production geometry. Engine-side
    `prefill_seconds` 0.3-0.5 s and 5.4-6.2 s of decode at 35.6-40.4 tok/s, but 51-53 s
    of end-to-end span, because each request waits ~46 s in `queue_ms`.
  - that ~46 s is the per-blob sha256 verification of the chain, not the read: about
    4.1 GiB hydrated per session (3,254 blocks of 1,228,800 B plus one 112.6 MiB state)
    in ~46 s, i.e. ~90 MB/s single-threaded. Dropping the page cache beforehand changed
    nothing measurable (54.6 s vs 52.7 s, `prefill_seconds` 0.361 both times), so the NVMe
    is not the wall. Parallel or cheaper verification is the next cut and would take a
    full-window revive from ~46 s to single-digit seconds.
  - measured footprint per parked full-window session: 13,014 new block files over four
    sessions (3,254 each, 3.72 GiB) plus 128 state files (32 each at
    `--prefix-cache-interval 8192`, 3.53 GiB) = ~7.2 GiB, so the 200 GiB cap holds roughly
    27 full-window sessions. Two notes: the boot INFO line's GiB figure counts blocks only,
    and 3,254 is fewer than the naive 261,917/64 = 4,092 - unexplained, worth a look
    because it could be dedupe across head-salted chains or an unfilled tail.
  - C=4 revival burst: 267.6 s wall, 3.3 tok/s aggregate, per stream 1.8-40.5 tok/s.
    Repeating that burst with everything already RAM-resident reproduced it (264.5 s,
    3.3 tok/s, same collapse), and only one of four streams kept single-stream speed -
    the tier is not the cause, this is the decode-window composition issue tracked in
    [ac922-perf-seconddev.md](ac922-perf-seconddev.md). Greedy answers are not repeatable
    between two identical C=4 bursts (3 of 4 shas moved), while every C=1 answer was
    bit-identical to its cold reference: cite the C=1 numbers as the correctness gate.
  - **C5 (same evening, `8a32935`, the cut the paragraph above asked for)**: hydrate now
    verifies in windows of at most 512 blobs with `--conv-disk-verify-threads` (default 8)
    workers - the reads and the hashing move off the engine thread, uploads stay strictly
    in order, and the verdict of any blob is unchanged (a `None` still aborts the extension
    at the same place). Measured on the production shape, restart between rounds, same four
    sessions C=1: spans 51.2-53.2 s became 14.9-16.9 s (round wall 209.6 s -> 64.9/65.2 s),
    engine `queue_ms` ~46 s -> 9.1-10.4 s, `vs.cold` bit-identical [true x 4] in both rounds,
    one of them with the page cache dropped first. The state sidecar read stays single-thread
    (~110 MB, ~1 s, not the wall). Full-window revive is in single-digit-to-low-teens seconds.
  - C=4 burst on cold RAM after C5: wall 267.6 s -> 120.1 s, because the four hydrations,
    still serialized on the engine thread, each cost ~10 s instead of ~46 s. Aggregate stayed
    window-composition-bound (7.3 tok/s; one stream at 40.6 tg, the rest starved) and C=4
    shas stayed unreproducible between rounds - unchanged findings, now with the tier wait
    taken out of them. Cross-conversation hydrate overlap would be the next cut, not C5's.
  - this burst's per-session hydrated runs came out at the full 4,092 blocks (261,888
    tokens), not the 3,254 the C=1 rounds showed earlier - the open question flips shape:
    identical fixtures, different run lengths, so the short run was likely a walk stopping
    early (a state-boundary or trim-race condition), not missing blobs. Worth chasing
    against the saved boot logs before quoting revive spans as the tier's floor.
  - largely resolved the same evening: the C=1 rounds' own `prefill_seconds` 0.33-0.52 s
    already prove they served the full prefix from the tier (a walk stopping at 3,254 would
    have prefilled the 53K-token gap cold), so 3,254 was a file-count taken mid async-dump,
    never a walk stop. The true parked cost is 4,092 blocks (5.03 GiB) + 32 states
    (3.53 GiB) = ~8.6 GiB per full-window session, ~23 of them inside the 200 GiB cap;
    the earlier 3.72 GiB / 27-session numbers in this doc's footprint notes are superseded.
  - **the delta-encoding study (offline, `/tmp/delta_probe.py`, 231 consecutive-boundary
    pairs from the live tier): storage-only state deltas are DEAD on this model.** Adjacent
    boundary states share 11.4% of bytes (the GDN cumulative state updates densely every
    window), zeroing the equal bytes and lzma-ing the rest saves 1.6% - and full-file lzma
    on these blobs saves only ~6%, so the 3.53 GiB state column is incompressible, not
    unencoded. oMLX's `deepseek_v41_delta` wins where that state is sparse-delta-friendly;
    here it does not apply. The surviving capacity lever is POLICY, not format: hydrate only
    ever needs the deepest boundary at or below the walk end, so dump-time downsampling of
    older state snapshots (keep the last few, thin the ancient ones) cuts the parked cost
    toward the ~5.5 GiB the blocks alone cost, with zero numeric risk (a missing state
    already falls back to a shallower boundary) and no format change. Tracked as C6.
- **Open**: C4 eviction-time spill beyond the behind-the-step queue (TTL/LRU trim is
  implemented; the churn-vs-cap behaviour under production mix is not yet measured);
  batched reader I/O, now with a price
  tag (verification is the ~112 MB/s floor above, reads are not); the ~45 s wait a
  full-window session pays before its first window even when nothing is being hydrated.
  Post-C5 re-arms this last one: a RAM-resident full-window follow-up should be timed again
  - if its first-window wait is still ~45 s with no hydration involved, it is a separate
  scheduler issue and the C5 thread count is not its lever.

## Stats and C6 (2026-11-25 late)

- **Hydrate accounting is live** (`6e6f9f1`, fixed by `6b794ae`): `/health` carries a
  `conv_tier` object (walks, chains_present, blobs_ok/mismatch, states_ok/bad, alloc/upload
  fails, revive_aborts, tokens/bytes hydrated), the oMLX `cache/stats.py` counterpart. The
  first deploy kept saying null because every route reaches the engine through
  `MeteredEngine`, which swallowed the new trait method with its default - the wrapper now
  forwards it. Verified live: a three-revive sequence moved walks 3->7, tokens_hydrated
  +769,792 (3 x 261,888 minus tails), blobs_ok +12,028 (3 x 4,009), no failures.
- **The state column is incompressible, proven** (231 adjacent boundary-state pairs:
  11.4% equal bytes, diff-zeroing + lzma saves 1.6%, whole-file lzma ~6%). GDN recurrent
  state is dense-updated; storage-level deltas and generic compression are both dead. The
  surviving lever was always policy.
- **C6 landed** (`9db3a2d`): spaced checkpoints are thinned on the way to the disk
  (`--conv-disk-state-stride`, default 8) - every anchor, the last four spaced points of a
  prompt, one per stride older. The revive walk already cut back to the deepest boundary
  holding a state, so thinning costs at most one stride of re-prefill and never a miss;
  no format change. 2-card dev: a 131K session parked 6 states instead of 16 (depths
  65536/98304/106496/114688/122880/130944) and 2,065 blocks unchanged; after a restart the
  same request revived in 9.1 s (cold 135.5), hydrated exactly the deepest kept boundary
  (+130,944 tokens, +2,046 blobs), answer sha bit-identical, zero mismatches. Parked cost
  per full-window conversation: 8.6 GiB -> ~6.5 GiB (~30 sessions inside the 200 GiB cap).
  Production boot 22:5x CST carries it; gates (det x3, image, undeclared) all pass.

## D1: hydrate off the engine thread (2026-11-25 late night)

- The C6 numbers above are one conversation at a time. A C=4 burst paid an engine-thread
  wall instead: pre-D1, `place()` read and sha-verified the disk run inside the step, so
  four parked full-window resumes serialized ~10 s of disk+hashing each, head-blocking
  every other stream's decode (§366: the burst's 4x10 s stall, agg ~4 while one stream ran).
- D1 (`3f0999b`): a revival job gets a `HydrateTask` - a producer thread walks the chain
  run (the same `plan()` the inline path used), reads and verifies blobs in bounded windows
  (cap 2 windows ~ 1.2 GiB RAM per task), and holds the result. Each `place()` attempt
  uploads what is ready, up to `--conv-disk-hydrate-budget` blocks (default 256 ~ 0.3 GiB
  of engine-thread memcpy per window), parks the pool refs it took, and returns Wait; the
  rest arrives across following windows. Disk and hashing therefore overlap decode instead
  of stopping it, and different conversations' hydrations overlap each other. `0` = whole
  plan in one attempt (the pre-D1 one-shot shape); `--conv-disk-hydrate-tasks` (default 4)
  caps concurrent tasks - over-cap jobs place on memory alone, as before.
- Dead jobs (client gone, plan aborted mid-drain) are swept at the step head: their parked
  blocks are decref'd, their producers aborted. Bitwise: the bytes and their sha checks are
  unchanged from C6, only the thread doing them moved - verified against the same tier
  with the cold-baseline sha comparison in `eval/ct-revive.py` (bit-identical, see below).

### D1 verification (2026-11-26): the idle-sleep bug, then the A/B

- Boot hang (budget=0 twice, default once): D1 made `place()` park a job that advances at
  the step head, but the `decoding/prefilling both empty` branch of the worker loop still
  assumed the only cause was KV shortage - "which an idle engine never is" - and blocked
  the worker in `rx.recv()`. The boot warmup's first revive has no next request to wake
  it; the producer delivers its windows and exits, and nobody takes them. Signature: the
  log's last line is `conv tier: live`, 182 threads all futex, no producer. `tasks=0`
  booted because no task is ever born, which pinned the regression to the D1 path.
- Fix (`25a8678`): `Waiting::awaits_hydrate` + a read-only `WaitQueue::any`; the idle
  branch sleeps 5 ms on a hydrate in flight instead of sleeping on the channel.
- A/B (dev 2-card :8092, the 4×131K seeded tier, par burst after each reboot):
  pre-D1 C6 `wall 102.6 s` (spans 102.6/93.7/82.9/82.9) → D1 default (budget 256,
  tasks 4) `wall 66.0 s` (−35.7%, spans 54.3/59.9/66.0/47.2) → D1 budget=0 (one-shot
  upload) `wall 79.0 s` (−23%). The one-shot gain is the producers running ahead across
  jobs; the per-step budget adds ~16% more of streaming uploads on top.
- The burst's outputs are not bit-identical between the arms, nor between two par rounds
  on the same binary (`exact:false` throughout): the revive-vs-cold drift predates D1
  (§369's cold/cache asymmetry) and is not D1's doing; the adoption gate is the 4-card
  production `gate.sh` (det×3, IMG, undecl) instead, run on the same tier.
- Adopted: `lane.env LEGION_BIN=/data/work/legion/bin-D1fix`, prod boot 01:44
  (`legion-4-20261126-014405.log`), tier lines and warmup hydrations normal.

## L2: the oMLX convergence pass (2026-11-26, `aa1b25d`)

The audit against oMLX main (`12a577be`) found the cold tier already carries most of the
mechanisms: chain-keyed block identity, boot scan revival, the global capped LRU (#5497),
link-or-refuse staging (#5543), the signature gate, TTL, state sidecars (C6 stride),
write-through at prompt completion, and the stats surface. Four real gaps remained, all
closed in L2. None of them touches the numerics: key hygiene, write-side flow control,
crash consistency, and one hash-library bug.

### Mechanism matrix (oMLX → Legion)

| oMLX mechanism                    | pre-L2 Legion                                  | post-L2                                   |
| --------------------------------- | ---------------------------------------------- | ----------------------------------------- |
| chain-hash block keys             | had it                                         | unchanged                                 |
| boot scan revive                  | had it                                         | + `N v3 migrated` in the live line        |
| global cap LRU eviction           | had it                                         | unchanged                                 |
| bounded pending writer (#5543)    | unbounded queue                                | `--conv-disk-pending-gib` (default 64)    |
| signature gate                    | model/digest/quant/dims only                   | + pack content fingerprint (FORMAT=4)     |
| key hygiene on pack swap          | stale tier trusted                             | v3 re-signed once, v4 foreign on mismatch |
| fsync on publish                  | rename without sync                            | `sync_file` before, `sync_dir` after      |
| interrupted-write residue         | `pending/` orphans left forever                | boot clears them, logged                  |
| pooling-delta dumps               | considered, rejected (shape mismatch)          | unchanged                                 |

### Pack fingerprint (FORMAT 3 → 4)

`Signature.pack` is `pack_fingerprint(model_path)`: over the GGUF and its `-NNNNN-of-NNNNN`
shard siblings, per file name+size+mtime+first 64 KiB+last 64 KiB, sha256-aggregated. The
gate it closes: previously a re-quantized or re-exported pack at the same path kept serving
old blobs whose KV bytes no longer match the new weights - silently wrong continuations.
Migration is read-side: a v3 manifest's `pack`-less entries that otherwise agree with the
live signature enter the index re-signed (durable at the next shard flush), so the 45.7 GiB
production tier survives the upgrade at zero recompute. The legacy trust is scoped to the
v3 *format*: a v4 entry with an empty pack is corruption or a downgrade attempt, counted
foreign. A v4 scan against the same model but different pack bytes is foreign too - the
fingerprint test pins head/tail sensitivity.

### Write-side backpressure

`Inner.pending` counts staged dump bytes; over `pending_gib` a revive order steps aside
(ids acked, chain not occupied, `dumps_backpressured++` in `/health`) rather than piling
an unbounded writer queue during a big eviction storm. `0` restores the unbounded shape.

### The Sha256 tail bug (found here, largest quality win of the pass)

`Sha256::update` reset `buf_len` to the remainder instead of adding to it, so a stream
ending with a partly-filled block after a prior non-empty buffer dropped the tail bytes -
`sha256(b"abc")` was wrong. It is unreachable for the product paths: chain hashes run on
256-byte token blocks and blob keys on block-sized byte counts (1,228,800 B - a multiple
of 64), so those digests are identical before/after the fix and the 39,940 block keys stay
valid. The state sidecars are NOT: their lengths carry tails (e.g. 118,038,536 % 64 = 8),
so every pre-fix state key in a manifest is the buggy digest of its bytes, and the fixed
engine fails verification - which surfaces not as corruption but as `states_bad` and
`revive_aborts` with zero hydration (`bf930f3` added the warn line naming it). Repair:
`eval/ct-rekey-states.py <tier-dir>` recomputes state keys from the file bytes and
rewrites the shards atomically; run it with the lane stopped, once per tier
(dev2: 61/61, prod: 368/368 re-keyed, blocks untouched - the script counts tail-sized
block entries and only re-hashes those with `--deep`). Both lanes revived green after it.
The added `sha256_vectors` test (FIPS vectors incl. the "abc" and multi-block cases)
guards the fixed path.

### L2 verification sequence (server)

1. `cargo test --release --features cuda --lib conv_tier` - all green (6 tests incl. the
   two new: `sha256_vectors`, `pack_fingerprint_tracks_content`; `scan_migrates_v3_and_gates_by_pack`
   pins the re-sign + v4-foreign semantics).
2. dev :8092: stop, `ct-rekey-states.py` (61/61), boot the L2 binary - `conv tier: live
   18493 blocks 61 states 21.2 GiB (0 missing, 0 foreign, 18554 v3 migrated)`, par revive
   round `wall 74.7 s` (D1 band, prod traffic shares the box), `hydrated` x7, errs 0.
   First dev boots had FAILED with `revive_aborts` = every walk (the state-key story
   above) - the par wall looked "slow", it was actually zero hydration + cold re-prefill.
3. prod 4-card: stop, rekey (368/368), boot `bin-L2` (`bf930f3`), live line green;
   `gate.sh 4 L2rekey` (det×3, acc, IMG, undecl) before handback.

Note on the lane script: `legion-lane.sh 2` reads `lane.env` unless
`LEGION_LANE_ENV=/data/work/legion/lane-dev.env` is prefixed - without it a "dev" boot
carries the prod port and tier and dies on the bind (`Address already in use` on :8090,
logged before "listening"). Always prefix dev lane actions.

## E1: the cap measures the directory (2026-11-28, the orphan leak)

Found while checking capacity, not speed: `/data` at 99% (75 GiB free) with
`conv-tier-prod` holding **264.6 GiB of blobs against a `--conv-disk-gib 128` cap**, and the
boot line insisting `conv tier: live 24590 blocks 54 states 34.1 GiB (0 missing, 0 foreign)`.
Both numbers were true: the line describes what the index attests, the directory holds a lot
more. Forensics (`eval/ct-sweep.py`):

| tier | attested | on disk | stranded | stranded files older than the boot |
|---|---|---|---|---|
| `conv-tier-prod` | 24,691 / 35.1 G | 264.6 G | 158,688 / 229.5 G | all of them |
| `conv-tier-dev` | 22,654 / 33.9 G | 80.9 G | 26,333 / 47.1 G | all of them |
| `conv-tier-fresh` | 16,435 / 22.8 G | 22.8 G | 0 | - |

Zero stranded files were created by the running boot, so this is not an active leak: it is what
a KV geometry change leaves behind. The chain id is a hash over token blocks, so changing
`block_bytes` (the same lane's history: `block of 1359872 bytes, pool wants 1228800`) renames
every chain at once - the old set becomes foreign in its entirety.

Mechanism, two halves that only bite together:

1. `scan()` keeps a foreign entry out of the map, by design: "left on the disk for the model
   that owns it". Hydrate therefore never serves another model's bytes. Good.
2. `flush()` rewrites a **whole shard** from what this boot indexes. So the first dump that
   dirties that shard drops the neighbour's rows from the manifest - and `trim()` can only
   unlink what the index names. The blobs stay, uncounted by `bytes`, unreachable, forever.

`bytes` never exceeded the cap (35 GiB < 128), so the wall never fired and the directory grew
past it by 7x. The cap's own comment says it should be the opposite: "global across models,
oMLX #5497: one number bounds the whole directory".

The fix (this commit, our module - upstream has no `conv_tier.rs`):

- `scan()` returns the foreign entries alongside the live map (`Foreign`), and `Scanned.bytes`
  is the directory: ours + theirs, with `foreign_bytes` broken out for the log line.
- `ConvTier::start` keeps them in two side maps, disjoint from ours by construction, and seeds
  `bytes` with both - so `trim` measures the wall the documented way.
- `flush()` re-emits a shard's foreign rows after ours; a chain this boot now owns is dropped
  from the foreign maps as it is indexed (`forget_foreign`), so no chain is ever attested twice.
- `trim()` picks victims from ours **and** theirs on one LRU clock, blocks then states, and
  unlinks a foreign blob together with its row. A geometry change is now reclaimed by the TTL
  (`--conv-disk-ttl-min`) or by the cap, whichever comes first, instead of leaking.

Operationally, `eval/ct-sweep.py <tier-dir>` reports stranded blobs and reclaims them with
`--apply`, age-guarded (`--min-age-min`, default 30) so a dump between the blob and its shard
flush is never mistaken for litter. `gate.sh` now prints a `DISK` line (free space + the
sweep's verdict) with the boot gate, because the failure order is cruel: /data full makes
`fs::write` of a manifest fail, which strands exactly the blobs that would free space.

Cleanup ran live on the production lane at 13:40 CST (158,688 + 26,333 unlinked, /data 75 GiB
free to 351 GiB, health 200 and the boot's own index untouched - the writer thread never
referenced those rows). The engine fix lands with the next lane restart: it changes cache
policy only, no byte on the serving path, so it needs the standard `gate.sh` pass rather than
a quality run.

## E2: an attested blob the pool cannot place must shorten the walk, not abort the revive (2026-12-01, production)

E1 made the directory measurable. The production lane then still showed three identical
`conv tier: hydrate block: block of 1228800 bytes, pool wants 1359872` warnings, and the reason
is a fourth hole E1's signature test cannot see:

- `adopt_block` indexes a blob this boot did not write by reading it, and signed the entry with
  the **live** geometry while taking `bytes` from the **file**. A truncated write therefore
  matches `sig_matches` (its signature is genuinely the live one), passes `read_verified` (the key
  hashes its own bytes), and only fails at `conv_hydrate_block`, which asks for
  `sig.block_bytes`.
- That failure is fatal by construction: `lm.rs` drops the parked entry, aborts the task, and
  increments `revive_aborts`. One short blob therefore discards an entire hydration and the
  conversation re-prefills from token zero. 1,359,872 − 1,228,800 = 131,072 = exactly one added
  KV component, so every blob written before the bump is unplaceable forever.

The fix is to refuse at the moment of signing, where a miss is just a shorter chain:

- `adopt_block` returns `None` when `raw.len() != sig.block_bytes`, counting
  `ConvStats::blobs_stranded` (surfaced through `ConvStats`, so `/health` sees it).
- `scan` drops a manifest entry whose `bytes` differ from the live `block_bytes` and reports it as
  `stranded` on the boot line - after the signature test, since a foreign-length row is already
  foreign and must stay named (E1) rather than become litter.
- `lm.rs` reports `stranded` only where a pool signature exists to judge against. At `boot()` the
  geometry is not yet known, so a number there would always read 0 and teach the wrong lesson.

Unlike E1 this is **not** cache policy alone: which blocks hydrate is willing to accept changed,
so revive outcomes change (fewer aborts, longer chains). It takes the full gate, and the gate is
now scripted - `eval/ct-integrity.sh <bin> [cards]` boots a lane on a scratch tier, parks a real
conversation, manufactures both shapes offline (`eval/ct_tamper.py <dir> stranded|orphan`), and
requires: the boot line reports `1 stranded`, zero hydrate refusals in the log, a byte-identical
revive, and `revive_aborts == 0`. The litter half is reclaimed by E1's `ct-sweep.py`, deliberately
offline and age-guarded: exactly one mechanism deletes files, and it is not the one that runs
while a model is loading.

Measured on the live production tier (read-only, `gate` not yet applied): manifest attests
402,714 blocks / 510.0 GiB and 1,718 states / 188.9 GiB = 698.9 GiB, which is what the boot line
claims; `du` says 745 GiB; `ct-sweep.py` finds 32,982 blobs no shard names (≈46 GiB) and the
manifest itself carries the 13 poison rows. Disk read bandwidth was ruled out as the cause of
slow revives with `eval/ctread.c`: 2.26 GB/s single-threaded buffered, 5.08 at four, 5.70/5.88 at
eight, direct I/O 5.36/5.85, node0 and node8 indistinguishable - and the default
`--conv-disk-verify-threads 8` already sits on that knee.
