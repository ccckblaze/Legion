# AC922 / Legion 行动路径（2026-12-02 侧会话整理，2026-12-03 主线逐票裁决）

这份文档把 2026-12-02 那条侧会话的计划原样归档，并在每条票后面接**实测裁决**与证据位置。
裁决只用三种词：**成立**（有数据支持，可继续投入）、**判负**（有数据反对，勿重开）、
**未决**（夹具或口径不足以判定，需要一次指定测量）。凡"判负"必须写清夹具，因为本项目已有两次
"夹具看不见 ⇒ 误判为机制证伪"的先例（§34 的批4、§40 之前的 GDN 票）。

## 前置约束（每条票都适用，不变）

- 全程中文汇报；绝不输出 token 模板 / 结束标记 / 工具调用明文。
- bench 前先报备。净窗的充要条件是三条，缺一不算纯净：**(1) 停掉生产引擎进程**（`legion-lane.sh 4 stop`），
  断防火墙不算——前门和 `0.0.0.0` 监听都在进程里；**(2) 测试 boot 不用生产端口**；
  **(3) 测试 boot 只绑环回**（`LEGION_HOST_BIND=127.0.0.1`，`scripts/legion-lane.sh` 自 1c562db6 起支持）。
  第三条是 2026-12-03 补的：一个"独占端口"的测量 boot 仍然收到非夹具请求（prompt 13345/53296 打在
  8192/32768 的阶梯上），因为 `serve` 默认 `--host 0.0.0.0`，VPN 与既有转发都能进来看得到这个端口。
- 改 batch 形状 / 非 bitwise 的票一律三门禁（det×3 + acc 漂移 + NIAH/KL）；1K-token 段不得背书。
- 长臂不从交互 ssh 起：`setsid nohup … </dev/null &` + pidfile。
- 质量换速度一票否决。

**新增两条（本轮实测逼出来的，见 anatomy §39.6 / §40.5）**

6. `decode_mem_roofline_pct` 是**串行等效聚合**（分子全 stage 求和、分母第一 stage 屋顶），
   不得当作"某卡 HBM 利用率"。要每卡数字用 `/v1/stats` 的每 stage busy 秒差分（`hwprobe.py` / `dread.py`）。
7. 报聚合必须同时给 **`R`（每组行数）与 `T(R)`** 并声明 `groups`；且**不得用"省字节"论证"省时间"**，
   除非同窗给出 `d` 与忙时achieved。

**再新增三条（§49 逼出来的）**

8. 同窗流数只认 **`seqs`**（组内序列数）；`rows` 是 MTP 验证行数（`rows ≥ seqs`），拿 `rows` 当并发会把
   "批了但批得慢"与"根本没批"混成一谈。留档标准件：`tools/ac922/prodbill.py`。
9. 跨机器借来的百分比（姊妹机 61% 专家乘积等）**不得进入本机结论**；本线的账是
   dense 89.6% / 专家 8.0% / KV 2.3%，且忙时只到 roof 的 20.8%（§49.2）。
10. 生产日志的 `expert cache lent` 有两种：引擎级 `lent to a long prompt`（1 次）与每卡
    `lent device=N`（4 行）。计数只认前者，否则 lend 次数虚高 4×（§49.1）。

## 阶段 0 · 两个分流闸

### 0.1 mem % 分流：31% 是等待还是浪费 — **成立，已判给"等待"，且比预想更极端**

原判断"一个等式定不出三个未知数"是对的，但**不需要 `--hw-counters`**：
`src/server/stats.rs:334-347` 在 `n_stages>1` 时导出真·每 stage 的 `device` 字节与**该 stage 的 busy 秒**
（`memory.legion_bytes` / `memory.legion_seconds`），叠加 `:430-433` 的 NVML `sm_busy_pct`/`mem_busy_pct`，
一次差分就把 `d` 与 `η·ρ` 分开。采样器随负载自起自停。

实测（dev 2 卡、88.8K 暖态 4 行窗、160 个自洽 1 s 样本）：**`d = 0.487`、忙时achieved 102.6 GB/s
（单卡屋顶 894 的 11.5%）、NVML mem 12-13% / sm 50%**，且两套来源互证 ⇒ **ρ ≈ 1（无读放大）**。
证据：anatomy **§40.1**。

⇒ **岔路判给"等待"**：把手在重叠与调度（阶段 2、3.1），**不在字节形态**（阶段 3.3 的冗余、pack 重排族降级）。
且 `round_ms ≈ busy_0 + busy_1`（25.4 vs 24.9 ms）⇒ **2 stage 之间没有重叠**，这是本轮最大的未解释事实。

### 0.2 对平一笔矛盾的账 — **成立，已结案（anatomy §39）**

- 闭合恒等式 `decode_model_gb_s = decode_mem_gb_s + decode_link_gb_s`：191 条请求 **0 违例**，6 位小数全等。
- 代码定义 `src/ggml/model_bytes.rs:162-176`：`device = dense+experts_upper+experts_device+kv`，
  `link = experts_host+kv_host+staged`，`total = device+host`。
- 分母 `src/engine/mod.rs:344-348` 用**第一 stage** 的屋顶（本机实测 894，`src/hw/roofline.rs:27-30`），
  分子是**全 stage 求和** ⇒ "mem 31%" 不含 link，且并发重叠时**低估**每卡占用。
- 分档（191 条）：0-4K roof 31.8% / 4-32K 85.9% / 180K+ 57.5%。**4-32K 那档的 85.9% 不能读成近饱和**，
  它正是多组重叠把求和分子抬上去的假象。
- 结论：**在对平之前禁止写进结论的 69%/61% 类百分比，本轮不需要解禁**——它们本来就不是我们的分子。

## 阶段 1 · 零风险 / 零代码票

| 票 | 裁决 | 依据 |
|---|---|---|
| 热画像上线 | **已结案（票本身过时）** | 生产 argv 实指 `/data/work/expert-profile-legion.bin`（12-03 01:11 产出，sha `8d1b5beb` ≠ `expert-profile-learned.bin` 的 `592b6064`）。"训好了没上线"在 Legion 线已经是"上线了"。 |
| NUMA 落位审计 | **落位正确；失衡存在但不是性能把手（挂运维红线）** | PHB `00000004`→GPU0/1/2→node0，`00000035`→GPU3/4/5→node8；生产 `0,1,3,4` 每岛 2 卡。`numastat -p` 引擎 Private **64,267 / 63,805 MB** 对半。node0 仅剩 3.8 GB 空闲（页缓存 90.8 GB）、node8 剩 76.7 GB；`pgsteal_direct=690,362`。**但** `pgmajfault×64 KiB ≈ 5.8 GB` ⇒ 驱逐重读量级不足以成机制。证据：anatomy §40.4。 |
| huge pages 核查 | **不适用，结案** | `getconf PAGE_SIZE = 65536`：64 KiB 基页，无 4 KiB TLB 问题；该内核无 file-backed THP（`FilePmdMapped` 恒 0 非漏配）。自有 host arena 已 `MADV_HUGEPAGE`（`src/residency/cuda/bench_host.rs:60,100`）。 |
| `--prefix-cache-interval 2048-4096` | **未决（买 PP，不买 tg）** | 生产现 `interval 8192 / states 24`。`states` 是硬上限，调密会让 spaced 点互挤。需在满窗复活档上配对测。 |

## 阶段 2 · bit 中性移植票

### 2.1 GDN decode 16 B state 搬运 — **未决，且"移植"是伪命题**

- **不需要移植**：`LEGION_GDN_DECODE_GPU=1` 已在树里（`src/model/core/gdn.rs:149-176`），
  注释直接点名"price the state moves on Volta"；sm_70 走 register-staged 变体（cp.async 版在 <8.0 编译掉），
  `gdn/tests.rs` 对两条路**逐位对拍** ⇒ 非近似票。
- **历史臂的夹具看不见它**：批4 在 `8×131K 全冷风暴`（`cold_share=1.0`）上测得
  `B4-gdn` 19.6 vs `B4-base` 20.0，四臂全在 ±4% 内；**而 §34 原文自己写了**"冷风暴墙钟 93% 是
  prefill ⇒ 作用在 decode 微步上的把手碰不到主导项，它们若还有肉只可能出现在 decode 主导的量尺上"。
  ⇒ **判负是夹具受限，不是机制证伪**。
- **重开方式（一次 dev boot，bit 中性、免三门禁）**：暖态单流深窗，`LEGION_DEBUG_STEP_TIMING=3` +
  `dread.py`，判据 `round_ms` 下降且 `tg ≥ 基线 +5%`。**注意** 0.1 已把该票的预期下调：
  忙时只到 roof 的 11.5%，state 搬运省的是字节，而字节不是绑定项——**排到重叠类票之后**。

### 2.2 per-slot ready flag — **结案：机制早已在树内且已在最优档，载体旗标在本机几何不可用**

- **载体是死的**：#747 上游载体是 `--glm-prefetch`（`docs/serving.md:385-403`），而
  `docs/ac922-decode-window-anatomy.md:1137`（§26）已裁定 `--glm-*` 全族在本机被拒
  （Q4_K 专家 + host 层 + `--kv-host-tokens>0`）⇒ 本节原先列"第一梯队"是引用了死载体，作废。
- **机制已在**：`Slot::Filling` 态下 `write_table`（`src/residency/policy.rs:277-287`）把该专家映射成
  `n_slots + expert`，即**回落到 host 读、不等拷贝**——这正是 per-slot ready 的语义。
- **现成旋钮**：`LEGION_DEBUG_SWAP_OVERLAP`（`src/residency/host_tier/refill.rs:51`）：
  `0` = after-step 内读并等待；`1` = 后台读、下轮同步拷贝；其它（默认）= `2` 后台读、拷贝自然落地、slot 晚一轮进表。
  压到 `0` 的唯一条件是 `cfg.settles()` = `deterministic && ep_cached && ep.is_some()`
  （`src/residency/mod.rs:501-503`）；生产 argv 无 `--deterministic` ⇒ **生产已在最重叠的 `2` 档**。
- 该族 bit 中性（`src/residency/experts/tests.rs:507 settles_only_deterministic_pair_balance`）⇒ **免三门禁**，
  留作 §49.5 的 P3 配对扫描（0/1/2），预期只在 lend 后的回填爬升期 `1` 档可能赢，稳态 `2` 赢。

### 2.3 明确不开 — **维持**

`--expert-mv-prefetch`（+1.6% plain decode、MTP 下无增益，生产开 `--spec mtp`）；
`--ssd-prefetch` 族（先确认是否真在用 SSD 专家层）。

## 阶段 3 · 结构性

### 3.1 轮转窗（lend / can / micro_for）— **改判：归因需重做，但"重叠缺失"是真的**

- 原文的"`lend` ⇒ `can` 恒假 ⇒ 其余流沦为 rider"**已被 §38 推翻**：全 warm 重跑 2 卡 C1-C4 各流散布 ≤11%，
  **没有快道+rider 形态**；当时的塌陷是 `cached_tokens=0` 的冷行混窗遮蔽。
- 但 §40.1 给了更强的替代事实：**`d ≈ 0.49`、`round = 两级 busy 之和` ⇒ stage 之间零重叠**。
  聚合不乘算的真身在**这里**，不在 rider。
- ⇒ 二开靶子改为"**让 groups 真的填掉 stage 气泡**"。判定性测量正在跑：4 卡满窗 `groups 2 vs 4`
  （`/data/work/p4ladder.sh`，暖态三遍 + 每 stage `d`）。
- **结构性推论（若 P4g2 输给 P4g4）**：4 卡的 `groups` 必须等于深度才能填满流水线，
  而满窗把 `C` 封顶在 5 ⇒ `R = C/G = 1` 是**必然**而非疏忽；要多行共享只剩 **replicas（2×2 卡引擎）**。

### 3.2 跨行合并读 — **机制成立，收益被 0.1 下调**

4 行同窗把每行字节从 5.54 压到 1.89 GB/token（**−66%**，实测在 §40.2）。但机器忙时只到 roof 的 11.5%，
**省字节不折算成墙钟**：`round_ms` 33.9 → 76.4 只换到 4 行。⇒ 这张票的价值在**容量**（RAM/带宽余量、
parking 深度、复活流量），不在 tg。

### 3.3 每 NUMA 冗余热专家 — **维持降级；且 0.1 的"等待"判定对它更不利**

C2C 忙时 link 仅 12-13 GB/s（屋顶 50/卡），冗余买的不是带宽；异源负载下更可能占着 RAM 无人读。

## 阶段 4 · 量尺与挂账（裁决）

| 票 | 裁决 |
|---|---|
| monitoring MTP acceptance 恒 100% | **已修**（面板改读 60 s 窗口值 `acc_win` + `PANEL_ACC_MIN_DRAFTS=20` 门槛，累计值退为副文案；现网实测 `acc_win 0.969 / n=1251 / 累计 0.941 / mean_k 2.0`。`tools/ac922/perf_panel.py:414-440`） |
| 自证窗内分解 | **成立并已部分完成**：`decode step timing`（`src/engine/lm.rs:9540-9586`）已给 per-step 的 `dense/exp_dev/exp_host/staged/kv/kv_host` 与 rows。仍缺**每 stage busy 秒的步内拆分**（`Totals.stages` 有数但只有累计出口）⇒ 二开第一块砖。 |
| 8 路稳态两臂 | **已结案（净窗，anatomy §50）**：C=8 聚合 **180.6 / 213.5**，每流 p50 23.0/26.8 = solo 的 **31-35%**；C=4 是 **187.1/197.7** = **62-66%**。⇒ 8 路不是甜点位，**4 路是**；形状上 C=8 每窗 `piped/2/2`（n≈305，8.8 ms）而 C=4 每窗 `piped/1/2·1/3`。 |
| P1 短窗对平上游 | **成立**：本机 187-198（C=4）/ 181-214（C=8）对上游同机型 **129 / 171**（`docs/serving.md:51`）⇒ **+45~53% / +6~25%**，"引擎档次低"这一条从台账上划掉，现网缺口归因于负载形状 + 冷入风暴。 |
| P5 深窗翻 `--spec-depth-stop` | **不翻（未开 boot，按上游自测定价结案）**：`src/spec/adaptive.rs:43` 的闸门在 96K/260K 档确实把形状压成 `rows=1 verify=false`，但上游同机型量过深窗 MTP = **−2~3%**（`src/cli/serve/adaptive_settings.rs:59-66`），翻闸门最多值 3% 且非 bitwise。**净窗数据与此一致**：深窗每流 22.9-23.5 ≈ 8K 档 C=8 的 23-27，没有"缺草稿"的 3× 塌陷。 |
| P2 `--pipeline-mtp-split` | **挂账不排（本轮不做）**：红利 C=4 129→137 / C=8 171→188 是**在 129/171 的形状上**给的；本机已在 187-214 档，红利不可平移，而代价 **32K prefill −33%**（5239→3509）正打在下面那笔未追平的 PP 账上。 |
| **单流冷 prefill 3-4× 缺口（新案）** | **新案，未排**：本机 1330-1816 tok/s（8K-98K，`prompt/cached==0` 直读）对上游 4×V100 文档的 **5239-5802 tok/s**（`docs/serving.md:51-52`）。前科同族（§50.5）。形状嫌疑：`--max-batch-tokens 8192`/`--long-batch-tokens 16384` 块太小（每步 10240 token 读 406 GB 权重、`link_gb_s≈45` = 74% 来自 host 专家流读）、`--expert-heat-pass-cap 1`。**前置**：每卡只剩 1.3-1.4 GiB 空闲，加大块要先解 compute buffer。**复测臂加一**：`--prompt-step-grid 4096` 保 bit 的大块档（anatomy §51，上游 Spark 自测 prefill +4.7~9% 且 fixed-prompt hash 全匹配 4K 步，本机未证）。 |
| 上游 `836-share-bufs` 分支 | **评估完成，合并无阻塞**（anatomy §51）：三重 gate（`IntegratedGpu`+单 stage+`--deterministic`）对我们是死路径，直接红利吃不到；试合并冲突面 = **代码 1 行**（`lm.rs:5232`，先 `capped_graphs` 后 `charged`）+ 文档 1 行。行动两条：抢占/lend 二开改在含这 7 commits 的树起分支；下次 bump 顺带跟进。（原第三条 conv-tier 记账已结案：`ba740998` 已在树且已在生产件 `06e06f4`，口径与 #836 `kept_bytes` 同族。） |
| 复活 1.01 s 定时器 | **已结案**（F1+F3 在树内并已在生产件里；本 boot 再确认 `revive-queue.py` 税带 **0/5**、hydrate p50 623.9 ms，anatomy §49.7 + `docs/ac922-revive-queue-1s.md` §8）。剩余 ~0.5 s 只有 F2 能压，**待用户拍板**。 |
| 流水线 × 抢占式准入互斥 | **新案，升二开首票候选**（§49.7：`src/engine/lm/preempt.rs:52-76` 在 `--pipeline-groups>1` 时拒绝 `--kv-admission on-demand` 并回落整段预留；现网深会话停放占住 **80.7%** 的 KV 块 ⇒ 冷入 `queue_ms` p50 5.6 s / p90 53.9 s / max 64.7 s。刀口=允许在**组边界**抢占，使 2.2-2.8× 流水线红利与准入公平兼得。） |
| 横切夹具 coldstorm / 配对协议 | **成立**，另加纪律：分组字段必须含 `cached_tokens`（§38）与 `prefilling/decoding`（§39.6） |

## 判负清单（含本轮新增，勿重开）

`--vram-elastic`（分卡拓扑下静默置 false）· QPN2 现 pack 平移（姊妹实测 0 到 −10%）·
`--numa off`（批4 不可分辨）· micro 4096 · `--cpu-expert-share` 族 ·
`keep-cache` 低梯 · `--long-dataflow-async`（判平，逐 bit 中性可留）· `LEGION_CONV_HYDRATE_FAN` ·
route_gate / `GATE_STAGES` / `GATE_SPLIT` 族（§37：省 1.44 TiB 拷贝但墙钟 +5.8%，拷贝从不在关键路径）·
**`--pipeline-groups 1`（§40.2：−31%，4 行同窗把 round 抬到 76.4 ms）**

**改判出列**：`--prefill-slots 2` 曾在名单里（旧尺只看到短突发无差别），§47 在净窗四claim门 +
满窗并发复验后**采纳进生产道**（同刻 4 条 261,639 满窗仍 `sum_tg=62.9`；≤32K 冷入风暴聚合 1,415→3,058）。
本清单以此为准，勿按旧行重开。

## 一句话现状

阶段 0 两闸都判完了：**账是干净的，绑定项是等待**——每卡一半墙钟不在忙、忙时只到屋顶 11.5%、
且 round 恰好等于两级 busy 之和。所以下一枚子弹不是字节、不是卡数、不是并发数，
是**让多组真正叠进同一段时间**；4 卡满窗的 `groups` 阶梯正在测它能不能靠配置买到。

**§49 复核后的重写**：`groups` 阶梯已测完（§42：`G=卡数` 胜 +12.1%，满窗暖态聚合 94.8），
倍率也钉死了（§49.7：整步 27.64 ms vs 流水线 10.02 ms = 2.2-2.8×）。
现在挡在红利前面的是三件具体的事，而不是"账不清"：
① **负载没同窗**（生产 83.7% 的窗口 `seqs=1`，冷入 `queue_ms` p90 53.9 s）；
② **准入与流水线互斥**（§49.7 新案：`preempt.rs:52-76`，抢占只能整段预留 ⇒ 停放会话占 80.7% KV 块）；
③ **`can_pipe()` 的 lend 否决**（§42.7 首票：冷长 prompt 期间整批退回整步）。
字节与带宽不再是矛盾（忙时屋顶 20.8%，dense 89.6%），**别再往"省字节"上投人**。
