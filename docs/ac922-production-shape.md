# AC922 Production Shape

The exact thing running in production on the AC922, how it is launched and built, and what is
checked on every boot. This is an operations record. The flag-by-flag measurement papers stay
where they are: the author's shapes in [`run/ac922/`](run/ac922/), our campaign numbers in
[ac922-perf-seconddev.md](ac922-perf-seconddev.md) and
[ac922-cold-tier-l1.md](ac922-cold-tier-l1.md), the window anatomy in
[ac922-decode-window-anatomy.md](ac922-decode-window-anatomy.md).

## Machine and contract

| | |
|---|---|
| Box | IBM AC922, POWER9 ppc64le, **597.2 GiB host RAM** (DIMMs filled 2026-11-27; this paper's pre-11-27 numbers were taken on 256 GiB), RHEL 8 |
| GPUs | 4x Tesla V100-SXM2-16GB, physical cards `0,1,3,4` = two NVLink pairs, one pair per NUMA socket |
| Kernel | 4.18 plus the [power9-nvidia-nvlink2](https://github.com/eelgaev/power9-nvidia-nvlink2) patches, driver 550.54.15 |
| Model | Qwen3.8-Flash-Next UD-Q4_K_XL, 4-shard GGUF, BF16 checkpoint converted on load |
| Contract | 262144-token window, 4 concurrent sessions at that window, images accepted on the same endpoint. Four rows hold the edge together (`prompt+gen=262144`, edge-exact, 4/4) **and now share one decode window**: since the 11-30 shape (`--pipeline-min-group 1` + `--resident-window-budget 1310720`) all four land inside the same window at TTFT 8.8-25.0 s, where the earlier shape never put them there. Aggregate at the window, one fixture, two thermal states: **97.8 tok/s all-warm** (calib4 A1) against **81.7 cold-storm** (r6) - that gap is the fixture's warm state, not an engine regression, which is why r7 re-anchors both numbers under the controlled harness. 2 sessions remains the per-stream sweet spot (27.46/27.42 balanced). The mechanism behind the residual cold-storm collapse (deep rows degraded to riders: ~30 tok/s on one stream, 0.6-2 on the rest) is settled in [ac922-decode-window-anatomy.md](ac922-decode-window-anatomy.md) §62-§64. |
| Endpoint | `0.0.0.0:8090`, `LEGION_API_KEY` in the environment; served id `qwen3.8-flash-next-test` |
| Lane | `scripts/legion-lane.sh 4 {start,stop,restart,status}` - 4-card production, and `2` for the development lane. `status` carries the card guard (`guard=alive`), conv-tier counters and `mism=` |

## The command

```sh
CUDA_VISIBLE_DEVICES=0,1,3,4 legion serve \
  --model /data/models/LLM/legion-models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --model-name qwen3.8-flash-next --served-model-name qwen3.8-flash-next-test --port 8090 \
  --device cuda --gpus 4 --experts cache --max-seqs 16 \
  --ctx-size 262144 --cache-type-k q8_0 --cache-type-v q8_0 \
  --kv-cache-tokens 262144 --kv-host-tokens 1179648 \
  --qsa-attn-chain --qsa-scores-tc --ple-ops --hc-fuse \
  --weights-fp16 load --weights-fp16-gates \
  --long-dataflow --long-dataflow-peer --expert-heat-pass-cap 1 \
  --max-batch-tokens 8192 \
  --pipeline-groups 4 --pipeline-min-group 1 \
  --resident-window-budget 1310720 \
  --prefix-cache-states 24 --prefix-cache-interval 8192 \
  --long-batch-tokens 16384 --long-pipeline-micro 1024 --long-micro-per-stage 0 \
  --prefill-slots 2 \
  --spec mtp --spec-draft /data/models/LLM/legion-models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --spec-depth-stop 65536 \
  --expert-profile /data/work/expert-profile-legion.bin \
  --expert-peer-fetch \
  --mmproj /data/models/LLM/vision-test/mmproj-BF16.gguf \
  --conv-disk /data/cache/conv-tier-prod --conv-disk-gib 512 --conv-disk-ttl-min 0 \
  --conv-state-cache-mib 2048 --conv-disk-hydrate-gate-ms 5000 \
  --admit-prefix-wait-ms 60000 \
  --undeclared-tool-calls call --default-max-tokens 32768
```

The block above is the live argv of the 2026-12-05 01:01 boot (`bin-hgate`), read back from
`/proc/<pid>/cmdline` rather than from a template, minus one duplicated `--served-model-name` that
the lane's append style still emits. Card order comes from `scripts/legion-lane.sh:76`
(`CUDA_VISIBLE_DEVICES=0,1,3,4` - two same-node NVLink pairs, one per socket) and the launch is
`setsid nohup` at `:296`, never an interactive shell: a dropped session used to orphan the engine
onto its cards, which is how the 2-card lane leaked GPUs on 2026-11-30.

Five flags that landed after this paper was first written are load-bearing and easy to lose on a
rebuild: `--conv-state-cache-mib 2048` (the revive state cache,
[ac922-revive-state-cache.md](ac922-revive-state-cache.md)), `--admit-prefix-wait-ms 60000`,
`--long-micro-per-stage 0` (without it `MIN_MICRO = 2048` clamps the micro back up, and the lane's
1024 is not what runs - see [ac922-decode-window-anatomy.md](ac922-decode-window-anatomy.md) §64),
`--prefill-slots 2` (storm shaping, anatomy §47) and `--conv-disk-hydrate-gate-ms 5000`
(anatomy §57). `--prefix-cache-states` runs at **24**, not the 4 of the first draft; the conv-tier
quota is **512 GiB with TTL off**, where this draft recorded 746 GiB / 1440 min while the eviction
accounting was still open.

## What the non-obvious flags are doing

| Flag | Why it is here |
|---|---|
| `--experts cache` | The routed experts do not fit 16 GB of VRAM per card, so they live in pinned host memory on the GPU's own NUMA node and the hottest ones are cached in VRAM (35.4 GiB of cache over the four cards, 12157 slots, 48 layers). |
| `--weights-fp16 load` + `-gates` | The V100 has no BF16 tensor cores; convert on load and multiply on the FP16 ones. Opt-in because outputs shift slightly, so it is inside the boot gate below. |
| `--qsa-attn-chain`, `--qsa-scores-tc`, `--ple-ops`, `--hc-fuse` | The four Volta prompt-step kernels: chained `m8n8k4` accumulation in the sparse-attention kernel, indexer pool scores split into FP16 high/low and run on the tensor cores, the n-gram embedding as two ops instead of a thirty-node graph, and the gated shared expert folded into the fused MoE sum. The first two change sums' rounding, so they are gated, not free. |
| `--long-dataflow` + `--long-dataflow-peer` | While a long prompt borrows the cache, each stage starts its next micro-chunk when its own inputs are ready instead of waiting for the slowest stage, and the residual goes straight into the next GPU's mailbox over NVLink instead of through host memory. Same bytes, same outputs. |
| `--max-batch-tokens 8192` | The big prefill step. Prompts longer than a step run in other step sizes when the budget changes, so greedy output can move: this is a gated value, and 4096 is the launcher default. |
| `--kv-cache-tokens 262144` + `--kv-host-tokens 1179648` | The window: 258368 tokens of q8 KV stay resident per card, and the host tier holds 1179648 tokens (23.9 GiB) rather than the 786432 first shipped. The larger tier is what turned four simultaneous windows from two waves into one, and it is cheap - the box has 597 GiB. |
| `--pipeline-groups 4 --pipeline-min-group 1` | Decode runs as four groups whose steps are in flight at once, so one GPU computes a group's step while the next GPU computes another's. The minimum of **1** (not 2, the earlier shape) is what paid for 123K C4 96.7 -> 102.17 and for the window arms landing in the same window. |
| `--resident-window-budget 1310720` | Rows past this queued-window budget wait instead of entering, so a cold storm cannot take the decode window apart. 1310720 = five windows' worth of tokens: the number that let four 262144 sessions hold the edge at once. Past it the engine says so at boot (`resident window budget on`). |
| `--spec mtp` + `--spec-depth-stop 65536` | MTP drafting from the shared head, switched off past 64K of window depth. Short windows run 72-81 tok/s on it; deep streams never draft, which is why the panel reports acceptance over a 60 s window and says `no drafts` rather than showing a boot-cumulative gauge. |
| `--expert-profile /data/work/expert-profile-legion.bin` | The cache's first contents and per-layer sizes come from a learned routing profile (Strata's `profile.bin` v1 format; the file predates the port, and Legion merges its own learned ranking back into it at every clean exit - the file grew 48 layers -> 49 the first time the MTP layer drafted). Same-day paired boots (2026-12-01): 123K C4 36.7/39.0 against the control's 37.4/38.1 and the same full-window arms - **neutral on the 4-card shape**, where decode swaps already climb to the hot set; on the 2-card lane the seeded fill doubles the VRAM hit rate (0.25 -> 0.59 over matched windows). Kept because the cold-boot regime is where the lane starts after every upgrade, and because it makes the learned ranking an auditable artifact. Gates green with it on (det x3 identical, IMG = anchor sha, acc 6/6, needle ok); it is NOT bitwise - one free-text fixture rephrased (see `eval/boost-profile.py` for the ranking's effect on the per-layer split). |
| `--expert-peer-fetch` | The AC922 has two host links per NVLink pair and the automatic choice uses one: `peer::auto()` (model/core/expert_mv/peer.rs) requires `nodes.len()==2`, so a four-stage split is refused outright, and `auto_paired()` - which takes "any split whose GPUs all pair up (an AC922's 2 or 4)" - is gated on `Arch::peer_decode_pairs()`, which GLM overrides and Qwen does not. Forced on: the idle peer of each pair copies half of every MoE layer's missed experts over its own link, so the running GPU's link carries half the bytes. Paired same-order 4-card boots, unseen corpora, empty tier per arm: cold storm C4 729.7 -> 481.9 s (-34%), single cold 158K 107.7 -> 93.1 s, reburst C4 aggregate 4.8 -> 5.7, and the starved streams' own spans fall 582 -> 371 s, which is what the wall is made of - the storm was decode-fairness-bound, not prefill-bound. **Bitwise**: four boots, three shapes, identical det shas over three runs each. |
| `--prefix-cache-states 4 --prefix-cache-interval 8192` | Recurrent-state checkpoints every 8192 prompt tokens, four of them, so the second request over a shared system prefix does not replay it. |
| ~~`--prefill-peer-stage`~~ | Tested and dropped: with it on top of `--expert-peer-fetch` it reproduced nothing the fetch had not already given (storm 482.9 vs 481.9 s) and was slightly worse on a single cold prompt (95.2 vs 93.1 s). Its own doc asks for a stage running a prompt *alone* with its pair idle, which four concurrent 158K streams on a four-stage pipeline never is. Revisit only against a two-GPU-on-one-node, single-prompt shape. |
| ~~`--prefill-keep-cache N`~~ | Not a knob with headroom: the default is measured per GPU at load ("every layer keeps as much of its cache as a long prompt's steps leave"), and pushing past it breaks the boot - 7168 fails the staging allocation (`could not lend the expert cache; long prompts run without staging`, because the `--prefill-ring` floor of 2 wants ~3.8 GiB/card), 5120 takes the step's compute buffer (`out of VRAM for a step's compute buffer ... spills into host memory`, every request erroring). Keeping more experts through a prompt needs a different VRAM budget, not this number. |
| ~~`--pipeline-groups 2 --pipeline-min-group 2`~~ | Tested and dropped (boot 060103, paired against the 4/1 shape of record): the storm wall is a tie (484.2 vs 481.9 s) and the starved streams' tg comes out **byte-identical** (0.69/1.01/2.02 vs 0.69/1.02/2.06), so two groups of two never put two rows in one window; the fast lane just lost 25.6 -> 20.25 tok/s and `cold_roofline_med` halved (47.7 -> 22.9%). `--pipeline-groups` says how many groups are in flight, not how many rows a window holds - that is the `lend` path (see [decode-window anatomy](ac922-decode-window-anatomy.md) §2, §10). Consolidating windows is a code change, not a flag. |
| ~~`--expert-peer-ctas`~~ | Not worth tuning: 48 against the default is a tie on everything stable (storm 482.3 vs 481.9 s, single cold 93.1 vs 93.1 s). The warm arms move (ratio 2.18 vs 3.26) but warm concurrency is bimodal on this box, so it decides nothing. |
| ~~`--kv-cache-tokens` as a decode lever~~ | Rejected by measurement, so it does not get reopened: the engine's own `/metrics` kind counters (`eval/mread.py`) show a deep concurrent window reading **0.4% of its bytes from the KV host tier** and 3.6% from host experts, at 23 of 274 GB/s of link. Moving VRAM from the expert cache to device KV therefore cannot buy more than ~0.4% of window time while it costs the 20% served from VRAM. QSA is why: a window gathers only its selected blocks, so KV residency barely changes the bytes per window. Runbook §437. |
| `--conv-disk ... --conv-disk-gib 746 --conv-disk-ttl-min 1440` | The cold tier: content-addressed KV blocks and state checkpoints on NVMe, so a restart or an eviction resumes from a disk read instead of a prefill storm. TTL a day; the development lane keeps 128 GiB. The wall is 746 because **the cap now counts states as well as blocks** - the pre-`bin-ctfix` arithmetic measured only blocks, so a tier that "fit" in 512 GiB was really 682 GiB, and the first flush after such a boot LRU'd the oldest chains, which are the deepest and the most worth keeping. Against a 6.4T disk this is not generosity, it is the honest number for the data that exists. Both 4- and 6-card lanes point at the same directory: `kv_block_bytes` follows the stage count, so a card-shape switch makes every row of the other shape foreign. Pre-`557d14b` that silently un-indexed them and left the blobs as litter; now they stay named, stay counted, and age out. Do not run the two shapes concurrently on one tier directory. |
| `--mmproj ...` | Image input on the same endpoint. GPU tower on sm_70; the reference-image probe below is what makes this acceptable rather than assumed. |
| `--undeclared-tool-calls call` | A well-formed call that names a tool the request did not declare goes to the client on the tool channel instead of staying in the reply text. See [serving.md](serving.md#constrained-output-json-and-strict-tool-calls). |
| `--default-max-tokens 32768` | The model's longest output, applied to requests that set no `max_tokens`. The engine default is 4096, and the lane's first archived weeks show exactly that ceiling biting: of 9,462 logged requests, nine finished at exactly 4096 (0.095%). The flag does not clamp explicit values (`convert.rs` passes them through), so it only lifts the silent ceiling. Admission cost is `(prompt + max_tokens).min(ctx_size)`, so a full-window request reserves exactly what it did before; mid-window rows reserve up to 28,672 tokens more, which the pool absorbs (4 x 262144 = 1,048,576 inside the 1,310,720 resident budget, 1,431,040 pool). Post-fix proof: a request with no `max_tokens` ran to 32,768 with `finish=length`. |

## Binary of record (2026-12-02 08:58 CST, batched cold-tier hydrate)

`/data/work/legion/bin-hol`, sha256 `30ff1e749830`, built 2026-12-02 08:06 from `locked-4c` at
`cd0227e`. Adopted into `lane.env` (`LEGION_BIN`, `LEGION_LONG_MICRO=1024`) with the previous file
backed up beside it as `lane.env.bak-adopt-<ts>`. The proof of what runs is still `/proc/<pid>/exe`,
and the gate prints both digests on every boot.

Three commits of engine code sit between this and the previous record (`bin-c1`, head `63103a9`);
the rest of that range is evaluation tooling. Each was measured on its own, in a paired boot:

| change | how it was proven | what it buys |
|---|---|---|
| `e045105` - a row hydrating from the cold tier no longer ends the admission pass | warm 261K x4, paired boots: slowest/fastest stream ratio **2.06-2.15 -> 1.00-1.27**, sum of per-stream rates 66 -> 92 tok/s | head-of-line blocking is gone. It did **not** move the aggregate (29.2 -> 30.4), because the wall still carried the revive barrier - a fairness fix, not a speed fix |
| `cd0227e` - a revival's blocks go up as contiguous runs through one `PinnedIo`, one synchronize per batch, instead of one synchronize per block | paired boots on the `6972b90` timing instrumentation, same boot shape / tier / seed corpus: 275 attempts, 69,451 blocks, `sum(upload_ms)` **56.8 -> 17.0 s**, **0.82 -> 0.25 ms/block** (1.27 -> 4.15 GB/s) | warm 261K **x4 aggregate 29.75 -> 39.1 tok/s (+31%)**, storm wall **34.1 -> 26.3 s (-23%)**, admission `queue_ms` median **13.6 -> 6.2 s**. Single stream unchanged (35.6 -> 35.4 tg): the patch moves revival bytes, it does not enter the decode window |
| `6972b90` - the two halves of an upload are logged apart (`take_ms` = waiting on the producer, `upload_ms` = the engine-thread copy) | `eval/hydratelog.py`; on the timed boot `take_ms` was **zero for all 275 attempts**, so the barrier was 100% copy and 0% producer | the ledger that made the row above findable. Cost: one line per attempt, no measurable effect on the wall |

![Legion 4-GPU cold-tier revival path, 2026-12-02](ac922-legion-holr-2026-12-02.png)

Read those three rows as a causal chain, not a leaderboard. `e045105` fixed *who* shares a window and
bought fairness without speed, because the wall still carried ~12 s of revival copying; `cd0227e`
removed that copy and the aggregate followed the wall. The decode window itself never moved: single
stream is flat across all four boots (35.2-36.0 tg at 261K x1), and the delivered byte rate went
594 -> 616 GB/s against a 712-736 GB/s short-window ceiling, so **16% of the link is still unused at
the full window** (it was 25% at 594). The byte-rate ceiling, not the revival path, is the next target.

Quality gate on the adopted boot, three rounds in clean windows (`bash eval/gate.sh 4 hol-adopt`,
`GATE-EXIT=0`): `warn_err=0`; conv tier `live 153,659 blocks / 1,298 states / 337.3 GiB`, **0 missing,
0 foreign, 0 stranded**; `ct-sweep` attested 154,957 / stranded **0**; 4.1 T free on the tier disk;
three `det_same: true` rounds at `acc 6/6` with 18/18 requests in a window carrying no other traffic;
image probe unchanged (`sha 31e1f69e3abd32a4`); undeclared-call probe `NODRIFT`; boot archived.

The six fixture digests are **identical** on `bin-c1`, on `bin-hol@6972b90` and on `bin-hol@cd0227e`
(two of those boots used different learned expert profiles), so the copy path is numerically neutral.
Two fixtures differ from the 2026-12-01 anchor file, but they had already moved on `bin-c1` itself -
a lineage difference, not attributable to this adoption, so the anchor file needs re-anchoring rather
than a revert.

**Full-window survivability, re-certified on this binary**: `262144 x 4`, edge-exact (261,893 prompt
tokens, `finish=length`), revived from the disk tier with `sha_all_match: true` on all four rows and
`errs=0`; per-stream tg **30.0-31.0** with the tier warm, 1.19 s of compute, 261,888/261,893 cached.

Three values are pinned by measurement rather than habit, and all are cheap to lose on a rebuild:

- **`--long-pipeline-micro 1024` is the certified full-window value.** At `4096` a *single* deep stream
  pushes its compute buffer into the unified-memory copy path and dies on
  `cudaMemcpy: invalid argument` (two boots in November, reproduced on this binary on 2026-12-02).
  `--no-expert-cache-fill-prompt-room` moves the budget exactly where you would want
  (CUDA0 `compute_mib 772 -> 1239`, `free_mib 2012 -> 2477`) and **still** faults: it delays the
  collision, it does not remove it.
- **`--kv-host-tokens 1179648` is a floor, not a knob.** Four concurrent full windows need
  4 x 262,144 tokens of host tier. At `393216` (1.5 windows) the rows evict each other and a revival
  becomes **slower than a cold re-prefill**: median span 317 s against 158 s cold, three of four
  streams at 0.18-0.70 tok/s, output still bit-correct (`sha_all_match: true`) - textbook thrash.
  Over-provisioning to `2097152` (8 windows) buys nothing: aggregate back to 26-29, ratio back to ~2.1.
- **`--prefix-cache-interval 8192` is the certified value.** r10 measured `32768` on the full
  production shape: lone cold prefill recovered only ~a third of the states tax (1784/1920 ->
  2130/2232 against the 2687/3056 states-free reference), the warm band, the 123K aggregate and
  the full-window verdict were unchanged, and the snapshot lattice widens the re-prefill tail of
  a follow-up from <=8192 to <=32768 tokens on real sessions. **Not adopted**; the states tax is
  an engine-side item (move snapshot registration off the prefill critical path), see
  [ac922-decode-window-anatomy.md](ac922-decode-window-anatomy.md) section 69-70.

## Previous record: bin-ctfix (2026-12-01 10:36 CST, cold-tier accounting)

`/data/work/legion/bin-ctfix`, sha256 `c79aac96c426`, built from `locked-4c` at `65ca08a` plus
`55cb4e4`, adopted into `lane.env` with a timestamped backup beside it. The evidence that this is the
running code is the digest of `/proc/<pid>/exe` for the process serving `:8090`, not the version
banner, and `gate.sh` now prints both on every boot for exactly that reason.

![Legion 4-GPU cold-tier accounting swap, 2026-12-01](ac922-legion-ctfix-2026-12-01.png)

Four things changed, each proven separately rather than assumed:
Four things changed, each proven separately rather than assumed:

| change | how it was proven | what it buys |
|---|---|---|
| The conv-tier cap counts state checkpoints, not only KV blocks | the boot self-report: `conv tier: live 393953 blocks 1669 states 682.4 GiB (0 missing, 0 foreign entries 0.0 GiB held to the cap, 13 stranded, 0 v3 migrated), restore on` | a wall that measures the data that exists. At the old `512` the arithmetic said the tier fit while it held 682 GiB, so the first flush after boot LRU'd ~176 GiB - and the oldest chains are the deepest ones, the only ones a revive needs |
| A poisoned index entry is accounted, not fatal | `eval/ct-verify-boot.sh 4` PASS: `refusals this boot: 0`, `revive_aborts: 0`, `blobs_mismatch: 0`, and the 13 stranded entries are named instead of killing their chains | before the swap one bad entry turned a revive into a full re-prefill, and it happened 8 times in four hours. Cost of a single one, measured: a 185,536-token request answered `cached_tokens=0` in **101.75 s**, where the same chain revived in 0.5-0.9 s |
| `55cb4e4` refuses a step whose whole compute buffer would land in host memory, naming the card | this boot: `warn_err=0`, no refusal line, `mism=0` over the gate | the 2026-11-30 21:44 `cudaMemcpy: invalid argument` / signal 11 death cannot come back as a silent spill |
| 32,982 unowned blobs reclaimed | `ct-upgrade.sh --apply LEGION_CAP=746`: dry-run `attested=399528 -> 688.1 GiB, stranded=32982 ~= 46.1 GiB`; after the boot, `ct-sweep` reports attested 653.6 GiB / stranded **13** | 45.1 GiB of disk the index could not see, returned; and the residual 13 are now counted instead of invisible |

Measured on this boot, every cell with its own quiet-window count (the gate's `logrequests=n/m` line -
`det_same` on a lane carrying other traffic measures the traffic, not the build, and this boot proved
that the hard way):

| cell | value | n | how |
|---|---|---|---|
| 8K single stream | decode **70.5 / 73.5 / 77.9** tok/s (median 73.5), acceptance 0.675-0.716, prefill 24.8k-29.6k tok/s | 3 | `smoke8k.sh`, window carried 3 requests |
| 123K, 1 session | **36.47 / 36.97** tok/s | 2 | `eval/aggarm.py <label> 123000 256`, two independent content salts, same boot |
| 123K, 2 concurrent | **66.89 / 64.96** | 2 | same |
| 123K, 4 concurrent | **111.41 / 102.24**, per-stream 20.9-37.8, 6.26 GB/token with dense at 74% | 2 | same |
| 262144 window, 2 sessions | **PASS 2/2** edge-exact: span 17.87 s, **wall 28.7 tok/s**, co-decoded overlap **6.3 s**, per-stream 25.8 / 18.3, TTFT 7.9 / 0.2 | 1 | `eval/fullwindow.py run --n 2 --gen 256 --total 262144 --warm 1`, read with `eval/fwanalyze.py` |
| 262144 window, 4 sessions | **PASS 4/4** edge-exact: span 38.62 s, **wall 26.5 tok/s**, overlap **-3.6 s - the four never decode at the same time**, TTFT 7.6-30.2. `sum_tg = 80.0` is a fake aggregate and is labelled as one | 1 | same, `--n 4` |
| quality | det x3 in three clean windows: same six shas as the pre-swap boot, `acc 6/6` each round; image probe unchanged (`sha 31e1f69e3abd32a4`, nums `1,005.50`); undeclared-call probe green | 3 | `bash eval/gate.sh 4 ctfix-boot` |
| real user traffic on the lane | 190K-205K prompts, single stream, decode **29.6-36.8** tok/s at 98.5-99.7% cached, revive prefill **3.3-11.4 s**; the whole lane's `warn/err=0`, `refused=0`, revive 202 | 14 | `eval/logband.py` + `eval/deepprobe.py` on the boot log - the ladder by streams-in-window is 0:29.6-36.8, 1:28.3-37.6, 2:18.2-37.7, 3:13.4-27.6, 4:14.7-20.0 |

Two measurement notes, because both cost time to find:

- **`aggarm.py` cells only compare at the same decode length.** An arm run at `DTOK 400` on this boot
  returned C4 68.7 with 8.59 GB/token and dense at 68%; the standing protocol is `DTOK 256` (6.26
  GB/token, dense 74%), and the two shapes are different cells, not a regression. Read the pair of
  columns, never one of them.
- **`det_same: false` is not a verdict without the window count.** The first gate on this boot showed
  it on round 2; three clean rounds (18 requests each, zero foreign, zero deep) came back identical to
  the old binary's six shas. The two requests that moved it were 54-token probes from an unrelated
  question - they joined the decode steps and changed the sums.

## Previous record: bin-bump280m (2026-11-30, superseded 2026-12-01 by `bin-ctfix`)

`/data/work/legion/bin-bump280m`, `legion --version` stamps `6eaf0d6` - our 88-commit line merged onto
upstream `7e63d6f` (#280, the NVFP4 matvec ring fence and the W4A4 combine grid bound). Adopted into
`lane.env` the same way as before: dated `# ADOPTED` header, timestamped backup beside it.

The source line is **`locked-4c`**, which is what this page is now written against. It matters: the
binary came from one branch (`panel-push`: the bump plus the monitoring panel and the ruler tools) while
the tag for the locked shape pointed at another (`measure-shape-capacity`: the card guard, the refused
step, the full-window fixture). Neither alone reproduces the lane - the tag's tree cannot build the
serving binary or `/monitoring`, and the binary's tree has no guard and a fixture that cannot calibrate.
`locked-4c` is the merge of the two. The tag stays where it is until a binary is built from `locked-4c`
and passes the gate below, so that "the locked version builds from this repository" is literally true.

One known gap in the running binary: `55cb4e4` refuses a step whose whole compute buffer would land in
host memory, naming the card instead of taking `cudaMemcpy: invalid argument` and a signal 11. That is
the 2026-11-30 21:44 death, and the fix is committed but not yet in a shipped binary.

What this shape was measured to do, on the boot recorded in the archive as
`20261130T161825-4c-legionboot20261130T233854` (`warn_err=0`, `mism=0` over 16 revives):

| cell | value | how |
|---|---|---|
| 8K single stream | decode **72.5 / 76.1 / 81.0** tok/s, acceptance 0.657-0.700, `mean_k` 2.0 | `smoke8k.sh`, three runs, warm prefix |
| 123K, 4 concurrent | **102.17** tok/s aggregate | `eval/aggarm.py`; reproduced twice (101.22 on the independent boot), boot-to-boot noise is +/-13% |
| 262144 window, 2 sessions | **PASS 2/2** edge-exact: `prompt+gen = 262144` both, span **18.26 s**, wall **28.15 tok/s**, per-stream **27.58 / 27.54**, TTFT 8.78 / 8.80 | `eval/fullwindow.py run --n 2 --gen 256 --total 262144 --warm 1` |
| 262144 window, 4 sessions | **PASS 4/4** edge-exact: `prompt+gen = 262144` all four, span 40.11 s, wall 25.63 tok/s, per-stream 12.26-29.91 (**2.44x** spread), TTFT spread 23.3 s | same, `--n 4` |
| quality gate | det x3 same six shas, image probe, undeclared-call probe, needle all green | the one-command gate |

The 4-session spread is not new and is not a scheduling accident: a cold prompt lends the expert cache
for 77-213 s (`lend`), and while it is lent the rotation predicate is false, so the other rows ride as
riders sampled once per step. Two sessions stay balanced; four do not. The fix candidates are in
[ac922-rider-lane-plan.md](ac922-rider-lane-plan.md).

Rejections on this shape, recorded so nobody pays for them twice: `--pipeline-mtp-split` (upstream #765,
+6-10% on short prompts at C>=4) costs **-3.4 / -5.9 / -8.6%** at 123K C1/C2/C4 here and 12-15% on cold
prefill, and it changes the image probe's output while leaving all six text shas identical - so a
text-only determinism gate would have waved it through. Both are why the image probe is part of the gate.

## Binary of record (2026-11-27 10:45 CST)

`/data/work/legion/bin-ctlock`, sha256 `24f72fdccb49`, adopted into `lane.env` with a dated
`# ADOPTED` header and a timestamped backup beside it. `legion --version` stamps it `b4a26a4`, one
commit behind its source, for the reason described under Building: `build.rs` reads HEAD when the
build starts, and this build started before the commit that made it. The stamp is not the evidence
that the code is in the binary - the runtime is: the boot created `/data/cache/conv-tier-prod/writer.lock`,
which only the single-writer code path can create, and the tier's own counters plus `devq3`/`devq4`/
`devq6` in [ac922-revive-decode-fix.md](ac922-revive-decode-fix.md) reproduce all three fixes.

What it buys, each verified separately rather than assumed:

| fix | how it was proven | effect measured |
|---|---|---|
| S395 shutdown race | `bin-revive` vs `bin-ctlock` on the same shutdown shape | old: 1 SIGSEGV, backlog landed +2 of ~18; new: 0 SIGSEGV, +302 |
| S396 two writers | unit test 7/7, plus a real `kill -9` mid-load | after the kill: 7/7 states and 221/221 blocks match their index; next boot agrees |
| S394 revive decode | `armud UD2` vs `UD1`, production shape, same night | neutral: 8k -0.1%, 122880x4 0.0%, 262144x4 wall -1.1% / tg +0.7%, det same |

The NV-scale lane keeps `bin-nvscale` on purpose: it is the reproducibility baseline for the
NV-scale arms, and its own tier scanned clean (205/205).

## Launching

Everything is assembled by `/data/work/legion/legion-lane.sh`, which reads
`/data/work/legion/lane.env` for the overrides above. Every tunable is an env var, so an arm can
boot without editing the file; the launcher also refuses to start when any target card already
holds more than 1 GiB.

```sh
bash /data/work/legion/legion-lane.sh 4 status      # health + per-card memory
bash /data/work/legion/legion-lane.sh 4 restart     # stop, boot, wait for /health
bash /data/work/legion/legion-lane.sh 2 start       # dev lane, cards 2 and 5
```

`CARDS` selects the GPU set (`2` -> `2,5`, `4` -> `0,1,3,4`, `6` -> all), the host tier
(`786432` below 6 cards, `1310720` at 6) and the group count. Logs land in
`/data/work/legion/logs/legion-<cards>-<stamp>.log`, the pidfile in `/tmp/legion-lane-<cards>.pid`.

## Building

`/data/work/legion/eval/ct-build.sh`, which is [building.md](building.md#ibm-ac922-power9-ppc64le-v100)
with the machine's paths:

```sh
source /opt/rh/gcc-toolset-12/enable                 # the system gcc is too old
export PATH=/opt/rust/bin:$PATH                      # rustc 1.99.1; RHEL's module cargo is not
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc         #   rustup-driven and ignores the pin
export CMAKE_CUDA_ARCHITECTURES=70
CARGO_TARGET_DIR=/data/work/legion-ct-target cargo build --release --features cuda
```

`legion --version` prints the commit (`legion 0.1.0 (be91f3b, ggml unknown, cuda on)`), taken from
git metadata by `build.rs` at the start of the build. A docs-only commit changes nothing `build.rs`
declares as an input, so `cargo build` finishes in under a second and the binary keeps the previous
stamp: `touch build.rs` before building when the stamp has to prove the source, and note that this
makes the whole ggml/CUDA side rebuild too (about 9 minutes here). A stamp one docs commit behind
its source is not a functional gap, so no restart is spent on the stamp alone.

## Every boot, before traffic

One command, now that it is in the repository:

```sh
bash /data/work/legion/eval/ct-verify-boot.sh 4   # did the cold-tier fix actually boot (refusals must be 0)
bash /data/work/legion/eval/gate.sh 4 <note>      # binary digest, tier wall, det x3 with window counts, image,
                                                  # undeclared-call probe, and the boot archive
```

`gate.sh` prints `BIN pid=... running=<sha>` against the `LEGION_BIN` in `lane.env` and says
`BIN-MISMATCH` when the swap has not been restarted into, and it prints
`DETn-window-clean requests=18/18` or `DETn-CONTENDED` beside every `det_same`. Both exist because
both were missed: a lane was signed off on a banner two commits behind its own code, and a healthy
binary was nearly reverted over a `det_same: false` caused by two foreign requests in the window.

What it runs, if you want to run it by hand:

```sh
. /data/work/legion/lane.env       # LB_API_KEY and PROBE_KEY both derive from LEGION_API_KEY
export LB_URL=http://127.0.0.1:8090
export PROBE_BASE=$LB_URL          # its own statement: bash expands `export A=x B=$A`
                                   # before A takes effect, so chaining them leaves PROBE_BASE empty
L=$(ls -t /data/work/legion/logs/legion-4-*.log | head -1)
grep -acE 'WARN|ERROR' "$L"                                    # expect 0
grep -aE 'conv tier: live|memory plan part="host"|listening' "$L"
python3 /data/work/legion/eval/qualLegion.py det       # three runs, six per-prompt shas, identical
python3 /data/work/vl-probe.py img                   # same amount, same answer sha
python3 /data/work/legion/eval/undecl_probe.py call  # drifted names leave on the tool channel
bash /data/work/legion/eval/plogarch.sh 4            # archive this boot, then hand back traffic
```

Every round is archived, not just read: `plogarch.sh` writes
`logs/archive/<boot-ts>-c<cards>.tar.gz` holding the raw engine log, both lane envs, the binary path
and sha, the argv flags, `nvidia-smi`, `meminfo`, and a derived summary (geometry, conv-tier scan and
live counts, NUMA failure lines, panic count, revive aborts, requests done, mean and slow-row decode
rate, tier footprint, and the index-vs-blob gap). Keys are redacted on the way in and the archive is
checked for leftovers, because a `lane.env` copy would otherwise put `LEGION_API_KEY` into every
archive. The last field is the one that has been wrong silently: on the adopted boot it printed
`indexed_blocks=4388 blobs_on_disk=111605 orphan_blobs=107217 orphan_pct=96.1` next to
`decode_rows=27 decode_mean=46.62 decode_slow_lt5=0` - a healthy decoder on a starved cold tier.

The probes read `PROBE_BASE`/`LB_URL` plus their own key variable, so a gate against a port other
than the default 8097 needs both lines above. Compare one prompt's sha across the three runs *and*
across boots: a boot that moves a sha is a numeric change, not a restart.

A healthy boot says, in this order: `model loaded ... stages=[0..12, 12..24, 24..36, 36..48]
experts=Cache ... kv_bytes_per_token=19200`, `conv tier: live N blocks M states ... restore on`
followed by `hydrated`, `warmup shapes done ... seconds=7`, `listening on http://0.0.0.0:8090`,
and serving 33 seconds after the log's first line (45 s from the launcher's stop to health). The
host line of the memory plan is the one to
read after any change to the cache flags: on this shape it reports `kv_host_tier_mib=14400
saved_states_mib=453 expert_host_mib=73450 ngram_table_mib=27465 host_available_mib=150295`, and
`VRAM after load` leaves 1.3-2.0 GiB free per card, so nothing else may be added to a card.

## Rollback

One variable at a time, in `lane.env`, then `restart`. `--max-batch-tokens`, the four Volta kernel
flags and both weights flags are the gated ones: revert the flag, re-run the det probe, and compare
the content sha with the anchor recorded above rather than eyeballing the answer. Cold-tier and
vision flags revert to their off defaults. `lane.env` keeps a timestamped backup beside it.

## Known anchors

Recorded per binary, because a number with no boot attached is not an anchor.

| binary | 123K C4 aggregate | 262K x4 | source |
|---|---|---|---|
| `bin-ctfix` (2026-12-01) | **111.41 / 102.24** (n=2, same boot, two content salts) | wall **26.5 tok/s**, overlap -3.6 s | the table above |
| `bin-bump280m` (2026-11-30) | 102.17, reproduced 101.22 on an independent boot | wall 25.63, spread 2.44x | the section above |
| earlier managed boots | 129.4 (15.8/stream), reproduced 113.1 | 86.2 **of the fake kind** | perf doc |

The last row's 262K figure is a sum of per-stream rates measured on sessions that admission had
serialised; `eval/fwanalyze.py` exists because of it and now labels such a sum `SUM_TG IS FAKE`.
Quote 262K x4 as a wall number.

A cold 4x123K prefill storm costs 317.5 s, the same sessions resumed from RAM 16.9 s, and the cold
tier turns the eviction case into the read path. Every cell carries the boot-to-boot caveat written
up in the perf doc (here +/-13%, and the two salts above differ by 8.2% inside a single boot); read
the deltas, not the last digit.
**The same cell has two honest values, 35x apart, and the difference is page cache.** `262144 x 4`
measured 18.9 s wall / 87.0 agg when it ran 90 s after another boot had already touched those
chains, and 645-652 s / 2.5 agg when it did not, with `tg_med` staying ~22-26 throughout. With
597 GiB of RAM and a 212 GiB tier sitting inside a 301 GiB page cache, a "revive" is usually a RAM
read, not an NVMe read. Quote the warmth next to the number or the number means nothing.

**Why a chain goes missing:** `tools/convtier_gc.py` (dry-run) reports, on the live tier, 4,388
indexed keys against 111,605 block files - **107,932 unreachable blobs, 201.3 GiB** - because the
pre-S396 binaries let a second writer rename a manifest shard holding its own smaller index over
the first writer's blobs. TTL is ruled out: 111,471 of those blobs were written in the last 24 h.
The token list lives only in the manifest entry, so an orphaned blob cannot be reused, only deleted;
nothing has been deleted, since 516 G is free and the set is the physical evidence.
