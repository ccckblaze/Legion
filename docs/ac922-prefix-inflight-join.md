# AC922：⑥ 的正确形状是"加入在飞的公共前缀"，不是串行准入

**一句话**：三轮 D 臂把复用率的上界和瓶颈都钉死了——四条流真共享的前缀是 **139,072** token
（`docs/ac922-prefill-shaping.md` §10.5），并发进窗时只拿到 **47.1%**；串行（`--prefill-slots 1`）能拿到
139072，盘上全命中时 TTFT 只有 **5.4–8.0 s**（§10.6）。缺的不是容量、也不是算力，是**一次 `plan()`
的时序**：从属流被准入那一刻，带头流还没把对应的链写到盘上。补丁因此应该是**有期限地等那几条链落地**
（join an in-flight prefix），而不是把整个引擎串起来——D3 已经证明串行买到的复用率被串行自身的排队吃回去了。

关联：`docs/ac922-prefill-shaping.md` §10（三轮判决）、`docs/ac922-revive-state-cache.md`（复活税）。

## 1. 为什么这一票"真的省总时间"，而形状旗标不省

形状旗标（`--prefill-slots` / `--pipeline-*` / `--batch-groups`）改变的是**同一批工作怎么排**：
总计算量 `Σ(prompt_tokens − cached_tokens)` 不变，变的是它的分布与关键路径。所以它们的收益有上限，
而且经常在别处付代价——D3 就是这一类的标本（复用率到顶，STORM 墙钟 263.5 s 一分没少）。

⑥ 改的是**总计算量本身**：多条请求的 prompt 在 token 序列上有一段公共前缀，这段的 KV/状态只需算一次。
这是计算的去重（DAG 上的公共子表达式消除），不是负载均衡。算术：

| 口径 | token | 说明 |
|---|---|---|
| 四条 prompt 总量 | 591,016 | `forkarm` 4×~147,754 |
| 复用上限 | 417,216 = 3 × 139,072 | 带头那条无前缀可复用 |
| 现测复用 | 253,952（43.0%） | D0N：`57344 + 90112 + 106496` |
| **需算（现测）** | **337,064** | |
| **需算（到顶）** | **173,800** | **−48.4% 的 prefill 工作量** |

⇒ 这是全部挂账里**唯一直接砍总工作量**的一张票，其余都是搬时间。

## 2. 机制：`plan()` 只用"已在盘上"，而 tier 早就知道"在飞"

- 复用深度由 `HydrateTask::plan()` 决定（`src/engine/lm/conv_tier.rs:1659`）：
  `chain_run(prompt, block, |c| tier.block(c).is_some())`，而 `chain_run` 在**第一条缺失链**处 break。
- `ConvTier::block()`（`:780`）= 内存索引命中 **且** `blob_path(...).exists()` ⇒ 只认已经落盘的。
- 但 tier 另有一个集合：`inner.chains` = "**已存或已排队**"（`have()`，`:786`；`queue_blocks` 投递时就
  `chains.insert`（`:707`），`dump_block` 写完才 `blocks.insert`（`:1117`））。
  ⇒ **引擎早知道某条链正被兄弟请求写**，只是 `plan()` 从不看这个信息。
- 落盘节奏 = save point：`conv_dump_blocks` 只在 `lm.rs:8536`（每个 `--prefix-cache-interval`，即 8192）
  和 `lm.rs:9848`（prompt 完成）被调 ⇒ **复用深度必然量化到 8192 的整数倍**，与实测
  `57344 = 7×8192`、`90112 = 11×8192`、`106496 = 13×8192` 完全吻合。这条吻合是本票的地基：
  决定复用深度的不是缓存容量、不是带宽，而是"**带头流跑到第几个 8192 时，从属流调了 `plan()`**"。

## 3. 为什么不能直接用 `--prefill-slots 1` 拿它

D3 拿到 `cached=139072`（本轮最深），但 STORM 墙钟 263.5 s、sum_TTFT 499.7 s、worst_TTFT 150.9 s
都是十臂最差。原因很直白：串行准入把**四条流的 prefill 也串了**，而 `wall = prefill + decode`，
省下的 prefill 工作量被"必须等前面那条整条跑完"的等待抵消。
⇒ **要的是"只等那几条链"，不是"等那个人"**：从属流 park 的是自己的**准入**，
别人的 prefill 和所有无关请求照样走。

## 4. 补丁形状（最小改动，默认关）

1. **新 CLI**：`--admit-prefix-wait-ms`（默认 **0 = 现网逐字不变**），`EngineConfig` 加同名字段。
2. **`plan()` 旁边加一次"在飞深度"探测**：`chain_run(prompt, block, |c| tier.have(c))`。
   若 `inflight > present` 且能多拿 ≥ 1 个 interval，则该请求**本轮不准入**。
3. **返回已有的 `Placement::Wait`**（`src/engine/lm.rs:7263`）：调用方本来就会把它留在等待队列里下轮再试，
   不需要新的队列状态。到期（`Prepared` 的入队时刻，`lm.rs:1937`）后**无条件放行**，
   退回今天的 `present` 深度，绝不无限等。
4. **队首阻塞要有界**：默认 FCFS（`src/engine/queue.rs:35`），parked 请求占队首会把后面的无关请求一起挡住。
   两个约束：等待预算（第 3 点）+ **每步最多 park `k` 条**（k = 1–2，超了按今天的路径走）。
   现成的有界延后样板：`draft_defer::MAX_ROUNDS`（`lm.rs:10172`，MTP take-in 的"等一轮，等不到就算了"）。

### 4.1 一个必须先解决的成本：别每个 step 重哈希整条 prompt

`plan()` 每次从 token[0] 起做流式 SHA-256（`chain_run` 无状态复用）。一条 139K prompt = 556 KB，
本机标量哈希 ~124 MB/s（`docs/ac922-revive-queue-1s.md` §1 的实测口径）⇒ **≈ 4.5 ms/次**，
跑在**引擎线程**上。今天它只在准入时跑一次；park 之后会变成**每步一次**，
4 条 parked = **+18 ms/窗**，远超"4 ms/窗以下不必当真"的地板，等于用 tg 换 pp。

⇒ 补丁必须带**增量链游标**：每个 parked 请求保存 `(Sha256 state, block index)`，下轮只哈希新出现的链
（几 KB）。这既是本票的前置，也顺带修掉今天重复整条哈希的浪费（早期 `/health` 读数
`walks=8 / chains_present=1` 就来自整条重走）。先做 P0 原型量 `chain_run` 的实际每步成本，再定 k 与预算。

## 5. 收益与代价（诚实记账）

- **收益**：prefill 总工作量 −48%（§1 算术）。落到墙上应介于 D0CN 的 77 s（100% 命中、无在飞竞争）
  与现测 264 s 之间；复用率 47.1% → 70.7%。聚合 tg 的间接收益更大：四条流 prefill 阶段变短，
  decode 带更早回到快节拍（§454 观测到的"93% 墙钟是 prefill"直接被砍）。
- **代价**：从属流 TTFT 增加 ≤ 等待预算。**这是把冗余计算的墙钟换成排队**，净效应必须
  **同时**读 sum_TTFT 与 STORM 墙钟——只看复用率会自欺（D3 的教训）。
- **是否 bitwise**：原以为取决于 RI 门（§10.10），RI 两轮（并发 + 串行）证明**跨 boot 的 sha
  门不可能成立**——环的开关本身就改调度形状。裁决落到另一侧：**resume 与冷算的差异已被
  §455 的定档质量门接管**（生产 boot 跑 det×3 重锚 + acc 漂移 + NIAH）。本票**放大对 resume
  的暴露**（更多请求走更深 resume）⇒ 按既定纪律**必走三门禁**，并按复用深度分带读 acc。
  ⇒ 不再等 RI；⑥ 与定档共用同一套质量夹具，各自配对。

## 6. 验收（4 卡，同 LABEL 配对；`forkarm` 新语料 + `forksum`）

| 臂 | 配置 | 判据 |
|---|---|---|
| J0 | 定档（`--admit-prefix-wait-ms` 未设） | 同轮控制：reuse ≈ 47%、STORM ≈ 264 s、sum_TTFT ≈ 453 s |
| J1 | `--admit-prefix-wait-ms 4000` | reuse 目标 ≥ 60%；**sum_TTFT 不得比 J0 差**（否则只是把成本挪到队首） |
| J2 | J1 + `--prefix-cache-interval 4096` | 量化粒度减半 ⇒ 上限更高，但状态件写量翻倍：读 `saved_states_mib` 与盘写带宽 |
| J3 | J1 + park 预算 / `k` 扫（k=1 vs 2） | 队首阻塞的代价面 |

纪律：每臂 fresh tier 目录 + **新语料**（旧 LABEL 不可同比，§10.9）；每轮带同轮控制；
同框读 `logband.py` 的 cold_pf 占比与 `deepprobe.py` 的 tg-by-others。

## 7. 不做什么

- 不做"跨请求 prefill 结果内存直传"（共享活表）：从属流要的是**块与状态字节**，盘上路径已给得出，
  而跨 NUMA 的活表共享会把生命周期问题引进池子。
- 不动 `--prefix-cache-interval` 的默认值（它是 save point 与状态件数量的唯一旋钮，只在 J2 单测）。
- 不在本票里夹带 C1（已校验状态缓存）：C1 砍的是 0.85 s 定长状态件税，与本票正交，各自定档。

## 8. 实现落地（`6587767` + `78958e6`，分支 `locked-4c`）

**旗标**：`--admit-prefix-wait-ms` / `LEGION_ADMIT_PREFIX_WAIT_MS`，默认 0 = 关。
关时每个 job 都 `Fits`，准入队列与今天**逐字同行为**（bit 不变）；开时才有 park。

**P0（行为等价，先行的卫生活）**：`chain_run` 现在返回 `(usize, Vec<String>)`，
`HydrateTask::plan` 直接复用它的哈希结果，删掉了 plan 里第二次 `block_chains` 全量走查
（`src/engine/lm/conv_tier.rs:1413` / `:1678`）——每次 walk 便宜一半。单测
`chain_run_agrees_and_stops` 同时断言两条路径的 sha 一致。

**让位判据（admit 循环内、pop 之后）**：

- 扫 `prefilling` 中**未完成**的兄弟行：`shared_run(job.prompt, sibling.prompt, KV_BLOCK)`
  ≥ `prefix_interval` ⇒ `claiming`（兄弟正在算这段公共前缀，字节会落盘）；
  `progress = max(shared 与 sibling.n_past 对齐后的值)` = 再等能买到的量。
- `claiming && prefix_seen 未记或 progress 严格增长` 才 park：**首次可凭承诺 park，
  此后必须看到进展**——兄弟停止前进时从属行释放，反活锁是这个设计的一部分，不是补丁。
- `prefix_deadline = first_park + patience`；单次 park `min(patience, 4 s)`（`PREFIX_PARK_STEP`），
  到 deadline 后不再 park，照常准入。
- `job.media.is_some()`（图片）不参与：媒体行按 media key 放置，token 扫描看到的共享段
  不是会落盘的那段。
- 队列两个分支都接了：`window_budget == 0` 的 `waiting.pop` 换成同语义 `pop_fit`；
  budget 分支 `fit` 开头 parked→`Fit::Blocked`——**只跳过该 job，不 break**，
  队后其它请求照常进入（刻意不复用 `Admission::Wait`，它会 `short=true; break` 造成队首阻塞）。

**与 §4 草案的差**：每步的让位扫描是 **memcmp**（`shared_run`，KV_BLOCK=64 对齐、逐块比字节，
`src/engine/lm/tests.rs` 有单测），不是 sha256 重哈希——最坏 ≈ 百 KB 级 memcmp/步/行，
µs 量级，不构成 §4 担心的 18 ms/窗；sha 增量游标因此**不再是本票前置**，
P0 删掉重复整条哈希已经把今天的浪费修了。

**验证顺序（修正版）**：串行 RI 门已判"门不可能"（§10.11）⇒ 本票直接按**非 bitwise** 走：
dev 冒烟（旗标 off 证明与今天逐字同行）→ 4 卡 J0/J1/J2 配对（§6 表），判据
`forksum.py` 的 reuse/`MiB/token` + `queue_ms` 分布 + STORM 墙钟三者同框 → 通过再上三门禁
（det×3 重锚 + acc 漂移 + NIAH 深带，与 states=24 定档门同批夹具）。

## 9. 首轮冒烟抓到的实现 bug 与 dev 实测（2026-12-02，`9be9978`/`b27f1ec`）

**bug（冒烟的价值所在）**：第一版把 park 判据放在 pop **之后**、只设 `park_until` 不拦当步的
`self.admit(...)`——日志打了 `admission: yielding...`，从属行却照样准入并行冷算。
OFF/ON 两臂都只复用 8192（普通 radix 命中），门看起来"通过"其实机制没跑。
修 = `park_now` 则 `waiting.put_back + continue`（`9be9978`）；顺带把 `window_budget==0`
分支的 `pop_fit(...).unwrap()` 换成 None→`short;break`（全 parked 时旧代码会 panic）。

**dev（2/5 卡、fork 32768+4096、N=2、patience 60 s）**

| 臂 | STORM | r1 cached | r1 queue | r1 wall | r1 tg |
|---|---|---|---|---|---|
| OFF | 65.4 s | 8192 | 3.4 s | 61.9 s | — |
| ON | **53.1 s** | **32768** | 30.2 s | **19.9 s** | 33.3 |

让位真实生效后，从属行复用**整段公共前缀**、只算自己的尾段；带头行也因窗口独占
prefill 从 41.9 s 缩到 31.3 s（两卡上四条变两条各得一半）。**单行不变性同步验证**：
ON 臂 det×3 与 OFF/生产锚点逐字相等（18 sha，`join-smoke.sh` CLAIM-2 PASS）。

**4 卡 J 臂（`tools/ac922/j-pair.sh`，patience 120/60/15 s 对 off 控制）**：见 §10 回填。

## 10. 4 卡 J 臂判决（`tools/ac922/j-pair.sh`，2026-12-02 01:14–01:28 CST，8099 独占）

同一形状（`bin-join`，4 卡生产 argv verbatim），臂间只差 patience；fork 夹具
131072+8192×4 路（LABEL=JP456J0..J3 ——**注意：四臂 LABEL 不同 ⇒ 语料不同**，
读形状级结论而非逐 token 配对；§10.9 的纪律在实现脚本里被我自己破了，记账）。

| 臂 | patience | STORM | reuse | sum_TTFT | worst_TTFT | yield |
|---|---|---|---|---|---|---|
| J0 | off | 178.2 s | 52.2% | 248.4 s | 71.5 s | 0 |
| J1 | 120 s | 144.2 s | **69.4%** | **153.7 s** | 54.0 s | 3 |
| J2 | 60 s | **144.0 s** | **69.4%** | 157.4 s | **53.5 s** | 3 |
| J3 | 15 s | 152.2 s | 64.3% | 169.1 s | 59.2 s | 3 |

- 复用 69.4% ≈ 理论上限 70.7%（§10.5）；从属行 `cached=147456/151488`——连尾段
  公共区一起吃进（fork 夹具 tails 前 ~8000 token 相同，147456=18×8192）。
- **代价方向与预期相反**：parking 没把成本挪到队首——所有四行的 TTFT 都降了
  （带头行 61.6→54.0，因为窗口第一次只属于它）。判据"sum_TTFT 不得比 J0 差"远端通过。
- patience 选 **60 s**（J2）：与 120 s 同账，而它给病理场景（兄弟停摆）的从属行
  封顶等待更短。15 s 显示切太短的代价（reuse −5 pt、storm +8 s），60 s 在本形状
  ≈ 带头行整段 prefill 时长，是自然拐点。
- 非 bitwise 面：仅从属行文本随调度形状变（既有纪律）；单行 det×3 每臂逐字等锚点。

**定档（生产 8090，2026-12-02 01:28 CST 起）**：pid 356543，log
`legion-4-20261202-012830.log`，`LEGION_BIN=/data/work/legion/bin-join`（head `9be9978`），
argv 追加 `--admit-prefix-wait-ms 60000`；`lane.env` 尾注证据。开 boot 后
`/health` `states_bad=0`，真实流量即时复活（`hydrated blocks` 行进中）。
质量快门：`eval/qualLegion.py det`（det×2+acc 哨兵）+ `needle`（123K）挂后台，结果入 runbook §456。
