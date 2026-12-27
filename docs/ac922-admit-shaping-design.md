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

## 实测判定（12-27，bin-1227d 臂1-3）

**--admit-skip：机制判负，不合入生产。** 三臂（skip=16，异构 96K+16K 冷窗，
slots=2，GPU3/4 外置板）中 skip 臂 debug 触发 0 次。根因不在 admit 波：
big prompt 的 71050-token prefill 在**单次 `step()` 阻塞调用内跑完**
（`exec_us=291.6s` 实测钉死），外层波循环 292 s 不转一圈，small 从未被
pop——"容量 Wait 饿死小窗"的波内假设不成立，阻塞层在 lent-step 的
chunk 粒度，不在 admission gate。补丁保留在分支（默认 0=逐位等价），
生产不上。

**真正把手 = `--long-alone-tokens`（已有 CLI 旗标，零代码改动）：**
一个 prompt alone 时 lent step 的 token 预算（`LongPrompts::alone_tokens`，
默认 262144=整个 prompt 一步读完）。small 窗口的排队时间 ≈ 一个 lent
step 的时长。车道实测（同机同盘，ra-fair2 异构臂）：

| 臂 | alone_tokens | small_queue | big_span | 判读 |
|----|----|----|----|----|
| 基线×4 | 16384(车道)/262144 | ~293 s | ~414 s | 饿死 |
| L1 | 16384 | 79.2 s | 448.8 s | 8 步/窗 |
| L3 | 8192 | 78.5 s | 447.7 s | ≈L1，非单调→每步 lend/restore 固定成本(~0.7s×2)吃掉步频收益 |
| L2 | 4096 | 27.3 s | 578.0 s | big +40%，过切 |

**建议**：生产加 `--long-alone-tokens 16384`（车道 big 窗 71K 从
queue-blocking 292→79 s，big span 448 vs 414 仅 +8%）。更细切在
lend/restore 成本上非线性，暂不取。上生产前需过位门（该旗标改变 chunk
边界 ⇒ 输出 sha 会变，属预期行为变更而非回归；需记录新基线）。

## 追加判定（17:30）： 干净三臂（bin-1227e w2 车道，conv 全新/冷 boot，temp=0 固定随机语料）

| 臂 | lone步块径 | fresh32k | fresh80k | warm q_ms |
|---|---|---|---|---|
| boot A (alone=262144) | 262144 | span 1013 s / pp 37 | span 282 s / pp 286 | 25 |
| boot C (alone=16384=batch) | 16384 | 188 s / 183 | 253 s / 335 | 4 |
| boot E (alone=32768=生产batch) | 32768 | **173 s / 200** | **243 s / 349** | 4 |

- 机制：lm.rs:13721  → 生产 argv 未设 alone ⇒ lone 冷窗整窗一步（实测生产 boot 内 p=105116/cached=0 的请求 seconds=273，与 262144 独占步一致）。这就是冷风暴期 queue 爆增（历史 max 90.7 s）的直接机制。
- 正确生产值 = **32768**（=现 --long-batch-tokens）。设更小值不改变 lone 步（被 .max 吞），只会误伤非 lone 混步——不可取。
- bit 口径：lone 冷长窗输出 sha 随块边界改变（贪心近邻 token 翻位），非质量回归：上游 stages==1 形态本就 alone==batch（lm.rs:8339），32K 分块是上游既有执行形态；且分块方案自洽（E/D 在 80K 案逐位一致，尾部对齐 16962 同边界）。**上生产需记录新输出基线。**
- boot A 的 warm q=21 s / short 步 65-79 s 为冷 boot 首步量测串在 admit（line 8355 measure 65536）——另立 revive/boot 税票，与本票正交。

## Alone 三臂补充（debug 车道 boot F，conv 复用态）
- boot C def / D 16384 / E 32768 / F def-dbg：同盐输入四跑出现三种 sha（c5de4e23/2d743757/a5473c97/a54547d3），
  证明**跨 boot 位差主因是并发批组成（decode 行共享 batch）与复活边界，非 alone 分块本身**。
  单变量 bit 门需在静车道跑（同 ra-1227c-bit 纪律）；本次车道 warm 请求被 boot refit 拖 175 s（q=108.5s 复现）。
- boot F fresh32k pp_s=122765 = 纯 conv 复活（boot E 写过同盐态）；fresh80k span 2.99 s 同。

## 生产机理量化（ctx=262144 ⇒ cap=131072）
- prod 现状：lone 步块径 = min(alone=262144, ctx/2=131072) → 196K 冷窗 = 131072+65077 两步，
  首步按 ~200-275 pp_s ≈ **8-11 分钟独占**——冷风暴串行化的机制根因。
- 候选 --long-alone-tokens 32768：块径 ≤32768 → 每步独占 ≈ 2-3 分钟，slot=2 交错下冷窗公平性显著改善；
  lane 证据（boot C vs D）fresh80k span 395→252 s（含批组成噪声，方向一致）。
- 风险：>32K lone 窗的分块边界改变 → 续写位差（与 boot 间噪声同量级）；需用户确认接受"冷长窗输出基线位移"。

## 生产验证（boot 182303-alone32k，bin-1227e + --long-alone-tokens 32768）
- 切换 18:23 CST，health 75 s；0 ERROR。argv 记录：同 1227e 全参数 + alone=32768（= long-batch-tokens）。
- 首小时 60 请求：queue p50/p90/max = 9/2312/4221 ms（max 属 boot 暖机段）。
- 靶场景实测：102425-token 全冷窗（cached 0%%）seconds=404，期间一条 215101-token 暖请求
  queue=25 ms、23 s 完成；stats 并发形态 pre=1 dec=1 —— lone 步不再独占引擎，
  旧机制同窗为单步 ~420 s 全停（dev 242 tok/s 口径 + 163735 boot 对照组）。
- 结论：alone=32768 达成冷错峰目标；保留生产。回滚 = `switch-prod-bin.sh` +
  `/tmp/argv-prod.nul`（已核实存在；三件 argv 于 19:06 镜像持久化到
  `/data/work/legion/argv-prod*.nul`，防 /tmp 清空）。

### 运维收口（19:05 CST tally，boot 运行 42 分钟）
- reqs=87 / 0 ERROR；cold 4 条：102K/154K/106K/35K，pp=743-878 tok/s，queue 6.5-1511 ms。
- warm(cached>=95%,pt>=50K) 46 条：queue p50/p90 = 16/49 ms，sec p50/p90 = 21.5/71 s。
- tg p10/p50/p90/max = 5.6/25.0/40.3/46.3（对比切前 12-18 档，alone 分块释放了步间交错收益）。
- conv-tier：revive_aborts=0，blobs_mismatch=0，hydrate upload 256MB/91-97 ms(≈2.7 GB/s) 且 take_ms=0。
- 判定：alone=32768 无回归，正式保留生产。本票结案。

## 暖队列尾归因（alone32k boot，11:00Z 复核）

- 17 条 warm queue>400 ms 中 12 条落在 boot 后 2 分钟暖机段
  （10:23:34-10:24:01，queue 934-3100 ms，unc<=73 token），与冷窗/hydrate 无关；
  暖机后 queue p50=15 ms。
- 与 hydrate 事件（35 次）10 s 窗口重叠：0 条。与冷长窗 in-flight span 重叠：1/17。
- 结论：alone=32768 后**冷窗不再是暖队列尾的根因**；冷风暴串行化已解。
  剩余尾 = boot 暖机税（已另立 revive/boot 税票）+ 零星 revive（10:58 q=4336 /
  11:00 q=4296，unc~1K，属单点复活，非机制性）。
- 生产判定：alone32k 保留；F1/F3 复活税修复对 queue p90 的预期收益
  集中在 boot 暖机段之外，需 F2 拍板后再评估是否值得二次切换。

## Byte-inflation interim read (alone32k boot, 1.5h sample)
- decode GB/token p10/p50/p90 = 6.84/13.63/35.99; GB/s p50 = 387; roof p50 = 43%.
- vs morning B boot 22.40 GB/token @ ~210 GB/s (49-min sample): median bytes down 39%,
  throughput up 1.8x with same config family — consistent with warmup/profile transient
  rather than a #592 draft-width regression. Conclusive call requires the 4h+ sample.
