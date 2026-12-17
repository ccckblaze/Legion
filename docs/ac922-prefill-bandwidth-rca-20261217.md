# AC922 生产冷 prefill 带宽受限与 decode 窗不成形 — 白盒定位（2026-12-17 boot）

对象：`legion-6-20261217-222126.log`（bump1217b，6 卡生产，bin 1445680）。
窗口 14:22-14:51 UTC（22:22-22:51 CST），34 条完成请求，含真实 agent 流量。

## 1. 账本（rca1217.py 口径，脚本在 /data/work/rca1217.py）

| 项 | 值 | 说明 |
| --- | --- | --- |
| 请求 | 34（暖 28 / 冷 6，暖=cache>90%） | 新 prefill token 415,659；completion 21,756 |
| 排队 | queue_ms p50=7.2s p90=33.3s max=112.6s | admission ledger 反复 `stop_prefill_slots=1` |
| 冷 prefill 有效速率 | ~360-375 tok/s | 1115s prefill 墙钟 ÷ 415K 新 token；独跑单流 1564 tok/s |
| 8192-token prompt 步 | step_ms 10.0-10.7s，model_gb 610-665 GB，link 60-65 GB/s | 每 token 流 ~74-81 MB 权重，roofline 低 → **带宽受限** |
| decode 步 | rows=2（max），step_ms ~161-163ms | `decode wall ledger` grants=1-2 / max_rows=2 / share=90 |
| 窗成形 | `veto_lend=0`（#1369 生效）；主导否决 = `veto_prefilling`，次为 `veto_shape`；`single_seq_steps` 占大头 | 见 §3 |

结论先行：**这一轮生产的主要矛盾不是"prefill 挤占 decode"这一半，而是"prefill 自身撞带宽墙"那一半**——
冷流每步把该层**全部未缓存专家**过 C2C 搬一遍（gate 关死），60+ GB/s 已贴链路顶，
pp 速率与同期 decode 节拍一起被拖住。

## 2. 专家 staging 字节从哪来（源码钉死，含分桶修正）

分桶实测（bucket.py，boot `legion-6-20261217-222126`，n=846 prompt 步）：

（bucket2.py 口径：按 step 内最大 prompt chunk 分档；MB/token = model_gb/该 chunk。
storm 窗单独注记。）

| 档 | n | step_ms p50 | model_gb p50 | link GB/s p50 | MB/token |
| --- | --- | --- | --- | --- | --- |
| chunk>=4096 | 63 | 5887 | 662.9 | 96.1 | ~81 |
| chunk<4096 | 18 | 3194 | 7.7 | 4.8 | 全专家地板价按步摊 |

- 冷风暴时段（14:35-14:50 UTC）的连续 8192-token 步实测 p50 ~10.1 s、model_gb 610-665、
  link 60-65 GB/s——与 boot 全体 p50 5.9 s / 96 GB/s 的差异即风暴期与链路共享的程度。
- prompt 步合计 530 s，其中 chunk>=4096 档占 **88%** 时间、41/42 GB 权重流——带宽票的靶点。

修正与结论：

- **大步（chunk>=4096）= 带宽受限**：每 token 流 ~81 MB 权重（该层全部未缓存专家过 C2C，
  gate 关死），storm 窗 link 60-65 GB/s 已近共享上限。冷 prefill 有效速率 ~360-375 tok/s vs
  独跑单流 1564 的差距，主因是大步把引擎步拖到 5-10 s、且与 decode 争链路。
- **小步（<4096）也有全专家地板价**：gate 关闭时 stage 预算按层的全专家集计，token 越少每
  token 摊得越贵。这正是旧账"chunk 3072→1024 撞每步全专家 stage、62K pp 崩 3.4×"的机制来源
  ——小步不是便宜的步。
- `src/residency/route_gate.rs`（#37 路由门控）：开启时，prompt 步只拷贝**本步 token 实际路由到**
  的未缓存专家；源码自述 Qwen3.8-Flash-Next 上 2K-token 步约 42%、8K-token 步约 29% 的专家
  没有任何 token 经过。门控只改变"拷哪些"，不改变"拷什么" ⇒ **输出不变**（非 greedy 反证）。
- `src/engine/lm.rs:5445` 附近：POWER9 多 stage split 下 `ssd_tier::host_tier_wanted` 恒假
  （要求 x86_64 单卡），`tier_whole`/`host_tier` 两道门都够不着 gate ⇒ **split 的 prompt 步
  默认拷贝每一个未缓存专家，逐字节照旧**。
- 现成的门：`LEGION_DEBUG_GATE_SPLIT=1`（`route_gate.rs:326`）。姊妹 2 卡线实测
  同一 88,805-token 冷 prompt `prefill_model_gb` byte-identical（3621.607065376，
  boot `legion-2-20261203-012504`）。
- 步径上限 `LEGION_DEBUG_ROUTE_GATE`（默认 `GATE_UPTO=8704` token）：chunk=8192 在阈内；
  若 P1 重扫 chunk，档位天然覆盖。
- 前瞻预算 `LEGION_DEBUG_ROUTE_GATE_AHEAD`（默认 96 KiB/token/层，按 RTX 4090 ~26 GB/s 标定）。
  本机大步 link 62 GB/s ≈ 2.4×，**AHEAD 应同比例上调**（候选 192/384）。
- 已知风险（源码原文）："the wait can no longer hide behind one GPU's attention"——门控要等本层
  router 落地才排拷贝，split 流水里这个等待可能吃掉部分收益。**需实机定价**（该开关文档原文
  "AC922 prices that directly"）。

## 3. decode 窗为什么不成形（不是 lend 了）

`src/engine/lm/pipe.rs:263` `step_piped`：

```
let can = prefilling.is_empty() && (!self.lent || allow) && self.exec.can_pipe();
```

- `veto_lend=0`：#1369 lend 修复在生产已生效，借道不再是否决源。
- 主导否决是 **`prefilling.is_empty()`**：只要有任何 prompt 在排队进 engine step，
  pipelined 多行 decode 窗一票否决，退化为 `step()` 整步串行（本 boot `single_seq_steps` 计数佐证）。
- 8192-chunk 的 prompt 步一步 ~10s ⇒ 冷风暴期 decode 每 10s 才捡到一个间隙，
  `decode wall ledger` 里 grants=1 max_rows=2 是常态。**这解释了旧"others≥2 tg≥15"验收判据
  为何在冷带永远不可达——成窗前提被 prefilling 否决挡住，判据需按暖/冷带拆分**。
- 第二否决源 `veto_shape`（45 计数）：`groups_of` 在解码行数 <2 或 min_group 不满足时按源码语义
  属"序列本来就少"的第一种故事（`pipe.rs:149-155` 注释），agent 串行链下属预期，非调度故障。

## 4. 行动项（按序）

1. **P0 GATE_SPLIT A/B（带宽票，主收益候选）**：
   - 夹具：同 boot 配对，冷 C4（`coldstorm.py`）+ 真实暖流旁测；arm0=现网，arm1=`LEGION_DEBUG_GATE_SPLIT=1`。
   - 判据：8192-token 步 `step_ms` 下降（理论 −29% 字节 ⇒ −20~25% 墙钟为过线；−10% 以下为定价失败）；
     `prefill_model_gb` 累计下降；**greedy 三门禁**（虽自述不改数值，仍走全套）；
     queue p50 与风暴内暖行 tg 谷值同框改善。
   - 通过后再扫 `LEGION_DEBUG_ROUTE_GATE_AHEAD=192/384`（带宽标定票，独立配对）。
2. **P1 chunk×gate 重评**：旧账"chunk 3072→1024 撞每步全专家 stage，62K pp 崩 3.4×"是
   **gate 关闭**下的教训。P0 通过后重测 `--prefill-chunk 4096/2048`：更小步 ⇒ `prefilling` 占用窗
   更碎 ⇒ decode 否决间隙更短，同时 gate 保住每步字节账。可能同时买到 pp 带宽红利和 decode 成窗红利。
3. **P2 veto_prefilling 轮转**：若 P0/P1 后冷风暴内 decode 仍饿，把手是 `step_piped` 的
   prefilling 判据（窗间交错：让 pipelined decode 在 prefill 间隙跑半窗）——属二开调度补丁，
   与旧"层 2 轮转窗"合并为一票，预算前提是 P0 把 prompt 步从 10s 压下来。
4. **验收判据修订**：`others≥2 tg≥15` 挂到暖带；冷带判据改为"风暴内暖行 tg 谷值 + 总 wall"。

## 4.5 P0 实测裁决（dev GPU3 单卡，同 boot 配对，2026-12-17 23:21 CST）

夹具：`gate_probe2.py` 两条独立 66.5K-token 冷 prompt（temp=0，chunk=4096，
`--prefill-slots 1`，arm0 无 gate / arm1 `LEGION_DEBUG_GATE_SPLIT=1`，日志
`gate-ab-{off,on}.log`，boot 分别 23:03/23:15 CST）：

| 臂 | P1 墙钟 | P2 墙钟 | P1 prefill_model_gb | P2 |
| --- | --- | --- | --- | --- |
| off | 265.3 s (250.7 tok/s) | 263.9 s (252.1) | 1314.96 | 1275.64 |
| on | 287.4 s (231.4, **-8.3%**) | 291.4 s (228.2, **-9.5%**) | 1242.40 (-5.5%) | 1276.19 (0.0%) |

**判负**。机理修正：源码自述的 42%/29% 跳过率是 RTX 4090 小步场景；本机每步
4096 token × top-k 的选取对全专家集近乎全覆盖（P2 一字节未省），gate 省下的是零头，
付的却是 router readback 的拷贝流空窗（源码原文风险"the wait can no longer hide
behind one GPU's attention"实测 -8~10%）。姊妹 2 卡线"byte-identical"先例与此一致。

**推论（重要）**：冷 prefill 每 token 81 MB 的地板价不是"拷了没路由到的专家"，而是
**每层全专家集根本驻不下、每步都被驱逐重流**——VRAM 专家槽容量 vs 每层专家工作集的
容量病。带宽票因此改道：

- 放弃 GATE_SPLIT 上生产；P1（chunk×gate 重评）连带作废（省字节上限 <6%）。
- 改立 **"每层专家驻留"** 线：对照 sushi `31094bc4c` slab-read 驱逐记账（按 slab 读
  计价 + 近期/长期混合估值，其同构低 VRAM 机实测命中率 96.9%→99.3%）审 Legion
  `expert_cache` 驱逐口径；以及 heat-weighted 驻留（`--expert-profile` 已在位，查其
  是否进了驱逐优先级而非仅初始放置）。
- decode 侧 `veto_prefilling` 轮转（P2 票）不受本裁决影响，仍是在测项。

## 4.6 专家驱逐审计（不占卡，源码+生产日志白盒，2026-12-17 23:50 CST）

对 §4.5 改立的"每层专家驻留"线做判生前死。两条子票：

**(a) heat 记账口径（sushi slab-read 对照）——无罪，结案。**
`--expert-heat-pass-cap 1` 下 prefill 与 decode 已是同币种记账
（`policy.rs:426 add_heat_capped`：每专家每步增益 ≤cap；`experts.rs:3866
record_capped`：decode 每 pick +1）。源码原文自述其目的就是"one expert is worth
one slab read per step it served whichever kind of step it was"——与 sushi
`31094bc4c` slab-read 记账语义等价，sushi 的增量（USAGE_BLEND 近期/长期混合估
值）在本机证据下不是矛盾：风暴期 hit_rate 掉到 0.0 的时段与 lend 窗口完全重合
（下表），不是排序错误而是**排序对象已被整体没收**。

**(b) lend 空窗是主导成本——量化钉死。**
生产 boot `legion-6-20261217-222126.log`（14:21:26Z 起，观测至 15:46:20Z，
wall 5094 s）：

| 项 | 值 |
| --- | --- |
| lend 次数 | 22 |
| lend→restore 合计 | **2156 s = 墙钟 40.1%**（24 lend/23 restore/2 forced，样本 5370 s） |
| 其中 >60 s 的段 | 4 段（608/604/493/308 s），前三段全部撞 `--long-lend-max-s 600` 顶格 |
| 顶格强制回填后 | `LEND_FORCE_COOL=120 s`（`lm.rs:9060-9090`）+ 回填 15-20 s，随后下一批冷 prompt 再 lend——风暴期形成 ~600 s 借出/140 s 归还 的极限环 |
| decode_host_share 时序 | 风暴段中位 0.995-0.998 且 swaps≈0（`experts.rs:3907` 原文："No swaps into lent slots"——空窗期驱逐机制整体停摆，host_share≈1 是没收的结果不是记账的病）；15:10 后回落至 p50 0.05 |

**裁决**：
1. "每层专家容量病"降级——81 MB/token 地板价的构成里，风暴期大头是 **lend
   空窗内的全量 host 流读**（0.998 host_share × 42% 墙钟），不是热专家排序失
   当。驱逐记账票结案，不迁 sushi 机制。
2. 立 **"lend 调度参数+机制"** 线（新 P2 票，配置先行）：
   - 配置臂（免编译，下次静默窗验）：`--long-lend-max-s 600→120~180`，对照
     `LEND_FORCE_COOL` 120 s 的影响——极限环周期从 ~740 s 压到 ~260-320 s，
     归还窗占比从 ~19% 提到 ~45%。判据：同风暴夹具下 decode_host_share>0.5
     的墙钟占比、暖行 tg 谷值、冷行 prefill 完成 wall 三数。
   - 机制臂（二开，小）：`short_lend` 路径已有先例（`experts.rs:1217`——短
     prompt 的 lend 让其在建 ops 时仍按 unlent 步骤跑 staged 副本）。把冷深
     prompt 的"独占全借"改为"部分借出（`lend_spread` 保留带）"或 staged-run
     默认化，使 decode 带在 prefill 期保有热专家下界。改动面集中在
     ` lend/keep/parked`（`experts.rs:112-259`）。
3. `--prefill-slots 2`（生产现值）与 lend 的交互记录在案：收槽并未消除
   host_share≈0.998 段，因为病根是借 cache 给 KV，不是并发 prefill 数。

**边界声明**：本节全部基于只读日志与源码，未起任何新进程；配置臂实验待生产静
默窗申请（既有纪律）。

## 5. 纪律与遗留

- 生产有流量时不得起测；A/B 需 5 分钟静默 + 断进程换端口（既有纪律）。
- node0 DIMM 故障后剩 159GB，expert arena/host 预留的容量计划以 node8 为准。
- DSV4.1 需 391GB host 驻留，GPU3/node8 物理不可行（见 `docs/ac922-gpu3-nvlink-crash.md`），搁置。

## 4.7 专家驱逐审计与 lend 窗口定量（不占卡，源码+生产日志，2026-12-17 23:55 CST）

对象：生产 boot `legion-6-20261217-222126.log`（pid 5812，UTC 14:21:26 起，样本 5370 s）。

### A. heat 记账：三条通道共用同一币种，无需迁移 sushi 记账口径

`--expert-heat-pass-cap 1` 在位，且三条学习通道按同一计价规则写热账：

| 通道 | 函数 | 每步对单个专家的增热 |
| --- | --- | --- |
| 长 prompt（prefill）tally | `learn_tally` → `add_heat_capped`（`experts.rs:3682`） | ≤ `heat_pass_cap` = 1 |
| decode 路由 | `learn` → `record_capped`（`experts.rs:3866`） | 1 |
| host tier RAM 槽 | `host.set_heat`（同层 `slots.heat()` 投影） | 同上 |

源码自述即此意（`experts.rs:3641`）："one expert is worth one slab read per step it served
whichever kind of step it was"。**结论：prefill 不会按 token 数把热账灌爆，驱逐优先级没被
prompt 步污染**。sushi `31094bc4c` 要解决的"按 pick 计 vs 按 slab 读计"偏差，Legion 已由
pass-cap 提前抹平，该迁移票按**不需要**结案。

一处真差异，但非矛盾：`--expert-profile` 只在装载期播种（`experts.rs:2381-2385`，注释
"Seed the heat so the profile's residents are not swapped out at once"），**不进驱逐排序**。
`candidates()` 只按实时 heat 排最冷槽。sushi 的 `USAGE_BLEND`（近期读+长期画像混合估值）在此
缺位——影响的是 restore 后的**回填顺序**，不影响 lend 期间的降级，列为次级把手。

### B. 真正的地板价：lend 窗口占墙钟 40.1%

`lend`/`restore` 事件配对（23 对，1 次 lend 至样本末未归还）：

- 事件计数：lend 24 / restore 23 / forced-restore 2。被借出的累计时长 **2156 s / 5370 s = 40.1%**。
  ≥60 s 的长段共 4 段（608/604/493/308 s，合计 2013 s = 全部借出时长的 93%）：其中 **2 段被
  `--long-lend-max-s 600` 顶格强征归还**（`lent_s=604.1/607.7`，14:35:49、14:59:51），
  2 段自然排空（493/308 s）；其余 19 段是 prefill 排空后的正常归还（9-11 s）。
- 强征窗内 `decode_host_share` 0.995-0.998、`swaps`≈0（14:20/14:30/14:50 三个桶同现），
  即**该窗内 decode 读的专家几乎全走 host，且置换停摆**——正是 §4.5 里 host_share 0.998 尖峰的机制，
  不是驱逐记账错，而是 `lend` 语义本身：VRAM 归还前，槽内无 VRAM 可回填（源码：
  "No swaps into lent slots: their VRAM is gone until `restore`"）。
- 稳态（非风暴）`decode_host_share` p50 0.036-0.06、`hit_rate` 0.96-0.98 —— 与风暴窗相差 17-28 倍。

故**冷 prefill 81 MB/token 的地板与聚合塌方同源（40.1% 口径）**：长 prompt 要在 VRAM 物化 KV ⇒ 专家缓存让位 ⇒
同刻所有 decode 流退化为 host 流读。§4.5 的"每层全专家驻不下"读法需修正为**容量冲突**而非容量不足：
每卡 6.8 GiB 专家缓存在正常工况够热集（命中 0.96-0.98），是深窗 prefill 把它整块借走才失效。

### C. 路线收敛（与冷层 KV 分层立项合流）

- 本审计把靶点从"驱逐记账"移到"**让深窗 prefill 的 KV 不必在 VRAM 物化**"，即立项方案的
  路径 B（`lend` 语义消解：分块流式写 host/盘，专家缓存不外借，`can` 在深 prefill 期间保持成立）。
  这把票的收益上界从"+2-8% tg"改写为"40.1% 墙钟的降级窗"，是本机当前**唯一乘算级把手**。
- 次级把手（便宜、可先行、bit 中性）：把 `--expert-profile` 的长期画像接入 `candidates()` 排序，
  作 restore 后的回填优先级（sushi `USAGE_BLEND` 形态，改动面在 `upload_tables`/`refill` 选序，
  不动数值路径）。判据：回填 `hit_rate` 0.611→0.942 的爬升曲线曲下面积缩短。
- 纯配置可立刻试：`--long-lend-max-s 600` → 120/180 s。代价是 `LEND_FORCE_COOL=120 s` 内新长
  prompt 走 unstaged 路径（同权重同输出的另一条路径），需实测净收益；不占卡的静态判断是
  **净收益应为正**——每省 1 s 借出即少 1 s 的全流 host 读。
- decode 侧 `veto_prefilling` 轮转（P2 票）与本票正交，仍是在测项。

### D. tier-TQ 质量门禁的阻塞项（记账）

`bin-tqlt`（12-16，含 `--conv-disk-codec v-tq4`）在位，dev 三判据已全绿（跨翻旗 367+8、
复活 1.155 s、尺寸诚实、整块 −15.4%）。余三门禁（det×3 / NIAH 多深度 / 复活发散 cells）需
独立车道；GPU3 现被 avatar(pid 4931) 与 acemusic(T2A) 占 17.2 GiB，`gate-ab` 配方需 ~22.7 GiB，
物理不可行。**待 GPU3 释放或经同意改用 2 卡 lane**；不用 6 卡生产跑质量门禁，避免污染生产账。
