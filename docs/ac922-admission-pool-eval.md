# AC922 · 深窗请求池（budget 准入）评估 — 2026-11-28

配套前篇 `ac922-decode-window-anatomy.md`。数据：runbook §414/§417/§418（同文/异源/满窗三把尺，
`reburst_steady.py` / `reburst_div.py`，全部 strict-fairness 带内）。

## 一、为什么需要它（三条实测事实）

1. **深窗聚合有悬崖**：4×V100 UD 道，满窗 262144 异源并发
   （每路 tg）：C1 28.7 → C2×2 行 15.8-17.6（agg **31.5**，峰值）→ 第 3 行进入即 **1.5**
   （agg 4.45，−91%@每路）。悬崖位于常驻 (524288, 786432] token 区间；`expert cache lent
   device=*` 与塌缩同步，host-tier 预算恰 3×262144 被穿是首要嫌疑。
2. **现状准入是"赛跑后拒单"**：`lm.rs` 的 decode-state 装配按**瞬时空闲 VRAM** 判定
   （"the decode state does not fit"→ HTTP 400），与 lend 时序竞争——同形态负载 C2 拒 1 行、
   C3 反而跑 2 行，结果不可复现。400 是纯损失：既不排队也不腾挪。
3. **异源多智能体是常态负载**：同文（前缀共享）尺只是上限口径；异源 C4@123K 聚合只有 12.4
   （每路 3.2），且与 KV 深度强相关——调度层必须在"进多少行"这一维度上加闸。

## 二、设计（三要件，全部在引擎外圈+队列层）

- **预算准入** `--resident-window-budget <tokens>`（建议默认 **2×满窗**，本机 524288）：
  新请求进窗前校验 `Σ(运行中行当前窗口) + 新请求全长 ≤ budget`；超预算**排队等待**而非 400。
  400 仅保留 prompt>ctx-size 的真超限。预算即"真实 VRAM 上限"的调度学代理：
  本机 2×满窗 = 每 GPU 常驻 ~261K 的池恰好被 2 行瓜分，3 行起必穿。
- **合并调度（小请求填缝）**：`queue.rs` pick 时按剩余预算 bin-pack：小窗口请求优先塞进
  大请求之间的空隙，正对"总窗口不变、多跑短任务"的诉求；与既有 fair-share（key 维度）
  正交可叠加。
- **防饿死（保护机制）**：等待超 T（建议 90 s 或 N 轮 pick）的请求升级为独占候选：
  暂停接纳新行，让它在当前行排空后整窗进窗。引擎 #1159 的 lend 语义（running 优先、
  idle-warm 让位 host tier）已提供腾挪原语，不需要新 eviction。

**质量中性论证**：只改"何时进窗"，不改任何行的数值路径（同窗内容、同 step 数学）；
验收 det 快扫即可，无需 quant_quality/divprobe。

## 三、收益与代价

- 深饱和满窗档（C4 需求）：现状 agg 4.45 + 1×400 → 预算准入后理论 ~31.5 + 排队行随后
  消化（**≈7×**，取 §418 C3 实跑 2 行值为证）。
- 混合负载（1 满窗 + N 小窗）：小窗不再被大窗 lend 风暴波及——这是多智能体日常形态。
- 代价：深窗请求 P99 延迟上升（排队可见化）；budget 配错（>2×满窗）会退化成现状。
  需要 `lane.sh status` 增加 budget/排队长度自述行。

## 四、实施顺序

1. P0（零码）：生产 `--kv-host-tokens` 从 786432 提到 ≥4×满窗（若 RAM 允许），观察 C3/C4
   悬崖是否右移——钉死"host-tier 被穿"假设。
2. P1：queue.rs 预算准入 + 排队（不动数值路径）；防饿死先用固定 T。
3. P2：bin-pack 填缝 + 悬崖二分（524288+64K/+128K）定最终默认 budget。
4. P3：与 conv-tier 记账/驱逐（128 GiB 帽）联动，复活链走同一预算口径。

## 五、开放问题

- 悬崖机制未钉死（host-tier 穿线 vs 每步全行专家重流 vs lend 抖动），P0 实验即裁决。
- 123K 档预算等价点未测（4×140K=560K 已在塌缩前夜）。
- `--scheduling-policy priority` 与本预算准入的组合语义需先读 `queue.rs` 合并规则
  （classes_of_two_queues_merge_by_priority 已给出先例）。

## 六、落地状态（2026-11-28，4×V100 卡 0/1/3/4）

- **P1 已上线并实测**（`1631acf` + `b2e7d8e`）：`queue.rs` 的 `Fit{Fits,Blocked,Starved}` 与
  `pop_fit()` 只过滤候选、不改 policy 排序；准入环按 `Seq::window` 求和加新请求
  `min(prompt+max_tokens, ctx)` 计窗，超预算排队重试，`--resident-window-starve`（默认 **600 s**：
  90 s 的兜底在 456 s 的 fill 波内必被穿光，budget 形同虚设）强制进窗保活性，被抢占行永不
  `Blocked`。默认 `budget=0` = 与旧版逐字节一致。
- **收益（wb4-c4，`reburst_div 262144 4`）**：聚合 **4.45 → 27.28 rows/s（6.1×）**，每路
  `tg_med` **1.5 → 15.0**（min 9.1 / max 16.9），逼近 §418 的甜点 31.5。排队可见：
  `queue_ms` 最长 186 s，无塌缩。
- **一次碰撞的账**：该轮 `fill_errs=1 / dec_errs=1`。其一在 boot 期（budget 生效前，无责）；
  其二是 B 段后 `copy_states` 被并发抢占瞬时挤压，走向 `Placement::Failed` → 客户端 400。
  **`a8009bf`** 把它改成 `Placement::Retry`：放置已完整回滚（表释放、ring/slot 归还、预约退回），
  作业重新入队、下一步再放置一次；`Job::place_retry` / `Seq::place_retry` 限定只重试一次，
  确定性失败照样报错。`resume()`（抢占复活）同一形状，瞬时碰撞不再打断在跑的对话。
- **P2 的填缝需求（尚未定标）**：dev 道（2 卡，budget 131072/196608）里同尺寸深行只有 2 行进窗，
  其余排队至 **488 s** 才靠 starve 兜底进窗——机制正确，但"小请求能否绕过大请求填空缝"在混排负载
  下从未实测。`pop_fit` 已具备 `Fits` 跳过能力（跳过 `Blocked` 候选继续扫），外层 while 的 slot
  条件是唯一的门，所以 bin-pack 填缝是纯调度层改动，验收场景 = 1 条满窗 + N 条小窗。
- **裁决口径**：收益只在 4 卡以上可测（2 卡 64K 每行本就超供给带宽 §416，且排队行的前缀被洗掉后
  B 轮重算 pp 81-170 s），dev 道只验机制不死。

## 七、本轮净窗给这张票定的价（2026-12-03，anatomy §50）

`fullc4` 臂是同一个 boot、同一个形状、只改"四条流是否已经暖过"的两遍：

| | 聚合 tok/s | 每流 p50 | wall |
|---|---|---|---|
| k1（3/4 冷入，1.02M token 的 prefill/hydrate） | **39.0** | 6.3 | 867.7 s |
| k2（4/4 全暖，`cached≈prompt`） | **90.7** | 23.5 | 96.6 s |

⇒ 这张票买的是 **39 → 91** 这一段（2.3×），来源不是稳态 tg，而是**冷入风暴期间 decode 捡窗缝**。
与 §49.9 的现网账对得上：真实 boot 里 93% 墙钟在 prefill、`<32K` 带 89 条请求 **solo n=0**。

两条落地口径据此收紧：

1. **验收判据换掉末位聚合**：用"冷风暴内已暖流 tg 的谷值"和"第 4 条开解码的 wall"两数，
   配对夹具的稳态聚合（90.7 那档）只能证明没倒退，不能证明买到了红利。
2. **成本函数要按期望而非最坏**：`min(prompt+max_tokens, ctx)` 在 `--default-max-tokens 32768` 下
   把一次 2K 的短追问也记成 34K 窗，正是"短轮次永远和深流抢同一个闸"（§49.8 的 8-32K tg 17.8）
   的机制侧。刀口 = 给短行一个 `expected = prompt + min(max_tokens, 实测输出分位)` 的计价档，
   与 P2 的 bin-pack 填缝同批做（`pop_fit` 已能跳过 `Blocked` 候选，纯调度层）。

## 八、尺寸感知池的裁决（2026-12-10，`tools/ac922/sizebill.py` + `tools/ac922/budgetreplay.py` 读现网日志，零卡）

夹具：四份真实 agent 流量 boot（`111609`/`140430`/`161544`/`162733`），预算闸同为
`budget=1310720 starve_s=600`。分带读 `request done` 与 `admission waited` 两类行。

**等待落在哪一层**

- 52 条 `queue_ms≥1 s` 的 `admission waited` 里 50 条 `last_wait="pop"`、2 条 `kv-blocks`，`place_med` 全 0。
  代码口径（`lm.rs:8435`）：`pop` = 从未走到放置。它是个残差桶，装两类东西：
  队首筛除的三个 `Fit::Blocked` 分支（预算 / park / hydrate_pass），**以及 `while` 头条件
  （`prefilling.len()<prefill_slots`、运行数 `<max_seqs`，`lm.rs:7968-7970`）根本没开始 pop 的情况**；
  `place_why` 只在 `Blocks`/`HydrateGate` 时赋值。**所以现网等待是准入判定问题，不是 KV 块短缺。**
- 预算支路经 `budgetreplay.py` 复放裁决：把每条 `request done` 行还原成占窗区间
  （起点 = done −(seconds − queue_ms)），在每个 pop 等待的进场时刻重算两种计价。
  两份 boot 合计 **61 条 pop 等待，0 条落在预算上**：`111609` 最深 4 次 100 s+ 等待时
  名义驻留和 ≤501K、`161544` 全部等待时 ≤263K，而预算 1310720。sizebill 早先按
  "pop − yield − hydrate" 残差记下的"161544 预算 100%"是桶归因错误，作废。
- 深带自身才是受害者：`111609` 的 `>=160K` 带 queue_sum **836.7 s**（p90 21.3 / max 111.7），
  `64-160K` 370.7 s；同期 `<16K` 带总等待 **1.3 s**。`140430` 同形状（深带 20.4/77.2 s，短带 1.3 s）。
  ⇒ 本节票面写的"大请求一直调度不到"方向反了：现网是**大请求互相排队**，小请求没被挤。
- 唯一的反例 `161544`（短带 p90 47.2 / max 70.9 s）不是预算造成的：该带 19 条请求
  生成均值 1701、p90=max=4000（打满 max_tokens），计价 4108 token **与实际足迹一致**；
  13 条 55K 行的冷 prefill（median 33.9 s）串行 + 批槽占用才是来源。
  节拍证据：6 条 prompt≈108 的等待按 done 行反推**同刻到达（08:21:49，一次 agent 并发批）**，
  之后每 ~11.6 s 放行一条、与 `decode window formation` 行同拍，期间 `veto_prefilling=1` 持续——
  即槽×步周期耦合的"每步一放"：一条在飞的 53K 冷行占 1 槽，剩余 1 槽每引擎步消化一条队列行。
  ⇒ 这是**批槽/串行化**问题，换计价函数不改它。

**超额计价到底有多大（§七 提案 2 的账）**

| 带 | prompt 中位 | 生成中位 | 生成/窗口 |
|---|---|---|---|
| `16-64K` | 59240 | — | growth **1.5%** |
| `64-160K` | 148471 | 533 | growth **0.5%** |
| `>=160K` | 199979 | 533 | growth **0.6%** |

- 深行没有超额空间：`cost=(prompt+max_tokens).min(max_ctx)`，而 `max_ctx=262144` 把 260K 的行
  钳成整窗；预算 `1310720 = 5×262144`，即便把 `max_tokens` 项归零，`1310720/261000 = 5.02`
  **仍进不了第 6 条满窗行**。买不到行，就不是红利。
- 短行有超额（2K prompt + 32768 默认 = 记 34768 vs 实占 ~2.5K，≈14×），**但它是暂态**：
  `resident` 累加用 `Seq::window()=n_past.max(prompt)`（`lm.rs:7707`），行进窗后按真实足迹重算，
  预留自动收缩。超额只在准入那一刻影响排序，不长期占用额度。
- 实测需求侧证据也不支持：短带总等待 1.3 s（两份深流量 boot 一致），14× 的理论超额
  在现网混合比下**没转化为可观测的排队**。

**裁决：本票降级，不落地；§七 提案 2（expected-cost 计价档）同判。**
三条前置假设里只有"等待发生在准入侧"成立，而票面收益来源
（"按真实 VRAM 限制 → 小请求多调度、大请求少驱逐"）在数据上两头落空——深行的额度是
`max_ctx` 钳的、动不了；短行的额度是暂态的，且复放显示现网流量形态下（深并发峰值 ≤2 行）
预算闸 0/61 从未绑定，计价改动连"消除观测到的排队"这个最低要求都不满足。
预算闸真正会咬人的形状是 ≥6 条满窗并发（6×243K > 1310720，第 6 条要等满
`--resident-window-starve` 600 s 才硬进），而 S78 已证满窗 C4 是物理上限，该形状不存在。

**替代（都比二开便宜，且直接打在实测病灶上）**

1. `--default-max-tokens` 从 32768 收到观测 p90（2048）：把短行准入瞬间的 14× 虚占压成 1×，
   零代码；代价是省略 `max_tokens` 的客户端被截长输出——**需业务确认后再动**，不擅自改。
2. `--max-seqs` 定标：`161544` 的短行长生成把 16 个批槽占满，是短带唯一实测到的饿死源。
   但它同时决定 decode 窗形状（层 2 的 rows/窗），必须配对 A/B，不能当纯容量旋钮。
3. 观测件优先于机制件：面板补 nominal vs resident 两条曲线（在队请求的逐条等待时长已由
   `/v1/stats` + 面板 in-flight 行覆盖；`/health` 仍只报数量）。下次再讨论这张票时用曲线而不是抽样。
4. **短行槽豁免**（新捞出的二开候选，直接打在唯一实测饿死源上）：`prompt ≤ prefill-chunk`
   的行一步即可做完前缀，不该与 53K 冷行争专用 `--prefill-slots`；放行条件可改为
   "占当步 batch-token 余量即可"。`161544` 的 6×71 s 短行等待全部由此消除。
   注意它改准入序 ⇒ 可能改批形状，走三门禁，排在面板计数器落地之后。

**方法论记录**：`last_wait` 三值中 `pop` 是混合桶（预算/park/hydrate/头条件未启 pop 全落这里）。
分桶计数器已实现（`cb0dec6`，件 `bin-admitledger`）：三个 `Fit::Blocked` 分支各记一个，
另加头条件两桶（`stop_prefill_slots` / `stop_max_seqs`），与 `FORMATION` 同款 1 s 粒度
flush，日志行 `admission ledger`（字段 `block_budget / block_park / block_hydrate /
stop_prefill_slots / stop_max_seqs`）。纯记录、不动任何判定——boot 无需质量门，冒烟即收。

**dev 实证（12-10 20:2x，2 卡 `2,5`，生产形状原样 + `--prefill-slots 1`）**：同 `161544`
形状的头条件停滞被复现，两侧归因当场对撞——

| 读数 | 值 |
|---|---|
| `admission waited`（B，183 000 tok 冷入） | queue **172.3 s**、`place_ms=0`、`last_wait="pop"` |
| 残差联合（旧 sizebill） | **budget n=1 172.3 s**（误判） |
| 引擎票据 23 行累加 | `budget=0 park=0 hydrate=0` **`stop_prefill_slots=23`** `stop_max_seqs=0` |

即：一条等待 100 % 由"槽满未启 pop"造成，旧口径 100 % 记到预算名下——本票 §八 前文的
复放裁决，从此在 boot 当场可得，不必事后重放。`sizebill.py` 已同时输出两侧（`c6db0f6`），
票据存在时残差联合退为交叉核对。

**上线状态**：`bin-admitledger`（sha `8a4e23cb…`，head `912a96b`）已于 20:3x 顶替
`bin-wallgate` 进生产 lane.env 并重启；回滚 = `LEGION_BIN` 指回 `bin-wallgate` 重启
（`lane.env.bak-admitledger-*`）。boot 落账后，真实风暴的 pop 等待首次具备引擎级归因。
面板尾随该行进"准入归因"块仍挂账（collector 现只吃 `admission waited`）。

## 九、light 门在一个 boot 内零准入：根因是把"请求生成长度"计进了冷计算量（2026-12-17）

**触发**：生产观测到明显饿死（`inflight 6 / waiting 3 / wait_old_ms 328217`，一条 110K 行在
prefill 里待了 1201 s），同时 `win_res 442373 / win_budget 1581056` = 常驻窗只用了 28%。
窗预算和链路带宽都不是约束，于是要么是调度、要么是准入。用 `eval/qledger.py`（本轮新写，
纯 stdlib，读 `request done` 行按 uncached token 分带）把 15 小时 boot 的账拉平：

| 带（uncached = prompt − cached） | n | queue p50 | queue p90 | queue max | TTFT p90 | tg p50 | queue>120 s |
|---|---|---|---|---|---|---|---|
| 1-4K | 1477 | 0.0 | 74.9 | **865.3** | 104.4 | 15.22 | **107（全部落在本带）** |
| 4-16K | 26 | 0.0 | 47.6 | 469.3 | 112.8 | 14.65 | 2 |
| 16-64K | 8 | 68.1 | 124.1 | 294.4 | 235.4 | 14.03 | 2 |
| >64K | 62 | 2.2 | 189.7 | 708.3 | 1069.1 | 15.72 | 11 |

- 全局：n=1573、请求墙钟合计 148913 s、产出 1487904 token；prefill 合计 44811 s（占请求墙钟 30.1%），
  解码流合计 104224 s。冷行（uncached > 16K）只有 70 条，却吃掉 31457 s prefill（均值 119829 token，
  缓存命中 15.0%）；暖行 1503 条平均只冷算 750 token（命中 99.6%）。
- 小时相关：唯一 `queue p50 > 0` 的小时（16:00，103.1 s）正是冷 prefill 最多的小时（5100 s）；
  冷 prefill 只有 284 s 的 04:00 那小时 `queue p90 = 0.0`。**排队尾巴是冷风暴的影子，不是负载量。**
- 最坏样本全是"减去 cache 后就是小请求"：220811 token 提示只冷算 327 token，排队 865.3 s，
  而它自己的墙钟只有 29.2 s（等待是工作的 30 倍）；113556/20 排队 750.2 s；206642/546 排队 703.4 s、墙钟 24.1 s。

**引擎侧归因（无需复放）**：该 boot 的 `admission ledger` 行里 `block_budget=0`、
`stop_prefill_slots=0`、`block_park=0`、`block_hydrate=0`，**唯一非零的桶是 `block_light`（781 行）**；
而 `AC922: light row admitted to the overflow prefill slot` 在整个 boot 里出现 **0 次**。
（注意 §八 的记账口径：所有候选都 `Fit::Blocked` 时 `pop_fit` 返回 None ⇒ `short=true` ⇒
`stalled=false`，所以 `stop_prefill_slots` 在这种形状下必然记 0，不能反推"槽没满"。）

**根因**：`probe_light()` 返回 `prompt − resumable + job.max_tokens`，把"请求要生成多少"也算进了
冷计算量。生产 `--default-max-tokens 32768` > `--prefill-light 4096`，于是判据值恒 ≥ 32768 > 4096，
**门恒假**：上面那条 327-token 冷算的行被算成 33095 token 而被拒。客户端显式给 `max_tokens` 也救不回来
（除非 `uncached + max_tokens ≤ 4096`）。`--prefill-light` 自 12-12 促销进生产以来从未放行过任何一行。

**修复**（`light_cold_cost()`，模块作用域自由函数 + 回归测试）：
- 门的判据只计冷 prefill 量 `prompt − resumable`（生成请求长度不进判据）；
- **窗口预算仍按整窗计费**：走预算分支时 light 行的 cost 仍是 `(prompt + max_tokens).min(max_ctx)`，
  所以放松门不会让 light 行白占它解码后要用到的窗；
- `--prefill-light` 的 help 同步删去"plus the asked reply"。

**判据（上线后）**：`light row admitted` 计数 > 0；1-4K 档 `queue p90` 从 74.9 s 降到 < 10 s；
`queue > 120 s 且 uncached ≤ 4096` 的条数归 0；冷行 prefill 总秒数不退化（±3% 内）。
改准入序 ⇒ 批形状可变，走三门禁，不用旧文本对比。

**诚实记账**：`lane.env` 里 59.24 s93 的促销把"风暴墙钟 −4~6%"记在
`--admit-gather-ms 5 --prefill-light 4096` 组合名下。本轮证据表明 light 那一半从未生效，
该增益应全部归 `--admit-gather-ms 5`。
