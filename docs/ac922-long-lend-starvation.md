# AC922 · 长 prompt lend 饿死（restore 只在 prefilling 空时运行）

日期：2026-12-17。状态：**已上线生产**（6 卡 09:51 CST boot，`bin-lendfix` + `--long-lend-max-s 600`，`lane.env` 定档，备份 `lane.env.bak-1217`）。

## 症状

生产 6 卡 boot（2026-12-16 10:49 起）运行 ~15 h 后：

- 冷长窗请求响应极长：TTFT 实测 ~24 min，200K 级冷 prefill 单条 1600–2700 s。
- decode tok/s 0.66–5.8（正常快道 ~30）。
- 每卡 VRAM 闲置 ~6.2 GiB（boot 时 lend 每卡释出 6.3–6.8 GiB，日志行
  `expert cache lent ... free_mib=6725` 一类），且 `hit_rate=0.0`。
- 2 张卡 sm_busy=0%、53–68 W——不是算力问题。

## 根因

`--prefill-staging` 的长 prompt 路径在 prefill 开始时把 expert cache 的 VRAM 借给 KV
（`lend_cache`，`src/engine/lm.rs`），归还发生在主循环的 restore 分支。原逻辑：
restore 只在 `prefilling` 集合为空时执行。

多智能体生产中冷 prefill 流是持续的——`prefilling` 永不空 → restore 永不执行 →
专家缓存永不回填 → 每个 decode 步从 host 流专家（本 boot 实测 `decode_host_share≈0.9998`，
每 ktok ~300+ GB host 读）→ decode 慢 → 请求滞留 → prefill 队列更满 → `prefilling` 更不空。
正反馈死锁。日志钉死：最后一次 lend `2026-12-16T23:20:01Z`，之后 **0 次 restore**，15 h。

**VRAM 闲置是同一根因的另一面**：闲置的正是借出未还的 expert cache 配额。修好 restore 后
refill 自动回收这块 VRAM，不需要额外机制。

排除项（日志证据）：C2C 链路 14–17 GB/s 未满 roof；stage graph 提交正常；非 launch/graph 问题。

## 补丁

旗标 `--long-lend-max-s <S>`（`src/cli/serve.rs`，默认 0 = off = 现行为 bitwise 不变）：

1. `LongPrompts.lend_max: Duration`（默认 ZERO）。Worker 记 `lent_since: Option<Instant>`
   （`lend_cache` 成功置位、`restore_cache` 清除）。
2. 主循环：行处于 lend 且 `lend_max > 0` 且持有时长超上限 → 强制 restore（info 日志
   `forced restore`），即使 `prefilling` 非空。
3. 强制 restore 后置 `lend_cool_until = now + 120 s`（`LEND_FORCE_COOL`）。冷却只约束
   **长 prompt 的 staging lend**；短 prompt 的 staging lend 不受冷却限制。
   无冷却则 refill 完成瞬间被下一个冷长行 re-lend，收益归零。
4. 冷却期内长 prompt 走 unstaged 路径——同权重同输出（沿用 #1369 语义），不改变数值。

改动面：`src/engine/lm.rs`（结构体/常量/主循环/lend 入口/两函数）、`src/cli/serve.rs`
（旗标+接线）、`src/engine/lm/tests.rs`（单测 `a_lend_holds_the_cache_until_the_ceiling`）。

## 验证记录

- 2026-12-17 09:18：`build-lendfix.sh` BUILD-RC=0；FMT diff 数=11=HEAD 基线。
- lib test 编译错误（`Duration::is_positive` 不存在）→ 改 `> Duration::ZERO` →
  `cargo test --lib lend_holds` **1 passed**，TEST-RC=0。
- bin 已固化：`/data/work/legion/bin-lendfix`（09:18 build，`serve --help` 含 `--long-lend-max-s`）。

## 生产上线与验收

上线：`lane.env` 追加 `--long-lend-max-s 600` + `LEGION_BIN=bin-lendfix`（09:51 CST boot）。
（起步值 600；若日志中 `forced restore` 背靠背出现说明在振荡，调大。）

判据：

- lend 事件后 ≤30 min `hit_rate` 回到 ≥0.9（host 流份额塌下去）。
- decode tg p50 ≥ 15（现 0.66–5.8）；queue p50 回落。
- 每卡 ~6 GiB 闲置 VRAM 被 expert cache refill 回收。
- `forced restore` 频率合理（不连续背靠背）。

## 上线后实测（boot 09:51，流量回流 30 min 内）

- lend→restore 循环恢复：02:15:07 lend → 02:15:12 restored（~5 s）；02:19:09→02:19:13；
  02:22:11→02:22:18。修复前同一流量形态下 15 h 零 restore。
- `hit_rate` 0.952–0.958（修复前 0.0）；`decode_host_share` 0.068–0.073（修复前 0.9998）。
- 深窗 decode_tok_s 21–25（160–170K prompt；修复前 0.66–5.8）。暖路 prefill 158–170K tok
  仅需 1–8 s（prefix 命中），queue_ms p50 <40 ms（一个 13.8 s 冷风暴尖峰）。
- `forced restore` 计数 = 0：当前流量让 `prefilling` 能自然排空，安全网未触发——
  这是期望形态；网的存在防的是持续冷流再次把窗焊死。

## 与其他票的关系

- 层 2 轮转窗（`can`/`micro_for`）：本票解除的是"缓存被无限期借走"这一预算前提；轮转窗
  调度修复仍独立挂账。
- 冷风暴整形（`--prefill-slots` 等）：正交，可叠加。
- 本补丁旗标默认 off，生产未上之前现行为不变。

## 再观察：boot 2026-12-18 18:07 CST（bin-looprm-la，`--long-lend-max-s 600`）

极限环换了形态，`lend_max` 顶格不是这形态的旋钮：

- 观察窗 1099 s 内 4 轮 lend，累计 797 s = **72.5%**；hit_rate<0.5 劣化段合计 **683 s**
  （主段 10:19:31→10:30:01 = 630 s，host_share 0.997-1.0，decode_host_mib_per_ktok ~30 万）。
- **forced restore 计数 = 0**。两轮 lend（319 s / 433 s）都是自然归还（`prefilling` 排空），
  在 600 s 顶格之前。
- 病根在归还侧：10:22:44.13 restored → 10:22:44.93 再 lend（**0.79 s**）；10:29:57 restored
  → 10:31:02 再 lend（65 s，refill 未完成）。refill 一次满窗 15-20 s，re-lend 按 #447 语义
  在下一层边界打断它（experts.rs lend_for 头部注释），于是回填永远跑不完，hit_rate 钉 0。
  `LEND_FORCE_COOL` 只在**强制**分支武装（lm.rs 9084），自然分支不冷却 —— 这是不对称的洞。
- 轻载对照：10:35:08 lend 36 s → 10:35:44 restored → 10:41:21 再 lend 仅 9 s → 10:41:30
  restored，期间 hit_rate 秒级回到 0.95、tg 19.5-21.5。**振荡只在冷流不断档时致病**。
- 请求侧影子（同期 request done）：lend 空窗内 decode_tok_s 4.7/9.9、queue_ms 9.3-20.9 s；
  归还后 30 s 内的行 19.5-21.5、queue_ms 10-37 ms。

**结论与改法**：调小 `--long-lend-max-s` 只会用 forced 振荡替代自然振荡，不解决问题。
正确刀口 = 自然归还同样武装冷却：`if self.lent && prefilling.is_empty() { restore_cache(); }`
分支后置 `lend_cool_until`，新增旗标 `--long-lend-cool-s <S>`（默认 0 = off = 现行为不变；
试验值 60-120），冷却形态复用现成的 `cool_long` 门（只约束长 lend，短 prompt lean lend 不受限）。

## dev A/B 实测（2026-12-18 晚，GPU3 :8097，bin=lendcool 46ef8fb+932d008）

夹具 `lendcool_ring.py`：S1=160K 请求（引擎截到 ~130K，冷入），S2=150K 冷请求，在 S1
日志出现 "expert cache restored, refilling" 的瞬间发出。双臂同形状、不同 boot、不同
内容种子（保证都是冷）。温度 0，各 2048 tokens。

| 判据 | 臂 off (cool=0) | 臂 on (cool=120) |
| --- | --- | --- |
| restore → 再 lend | **+3.0 s**（ring 闭环复现） | **+194 s**（150 s 观察窗内 0 次 lend；窗过期后 S2 才取得 lend） |
| S1 wall | 1081.5 s | **734.3 s (-32%)** |
| S1 decode tg | 3.09 | **6.46 (+109%)** |
| S2 wall | 1742.5 s | **1372.3 s (-21%)** |
| S2 decode tg | 8.92 | **11.30 (+27%)** |

冷却窗内 S1 步时均值 131.9 ms/步（≈7.6 tok/s 上界），对照臂同段 264 ms/步；
`a lend waits` 两臂均为 0——短 prompt lean lend 不受 cool 约束，符合设计。
S2 tg 同升说明收益不是零和挪用：ring 打断的是回填本身，冷却让 refill 走完，
两条流都吃到更高的 hit_rate。

判据达成：自然 restore 后 re-lend 间隔 ≥ cool 值；风暴受害者（S1）tg 翻倍。
结论支持把 `--long-lend-cool-s 120` 上生产做 A/B（生产 18:07 boot 正在持续复现
ring：12:13-12:19 五轮 lend 全部 <20 s 归还、forced restore=0，见上节）。

## 12-18 深夜：lend-cool dev 三臂实测 + lc-slru 合并臂验收

夹具 `/data/work/legion/lendcool_ring.py`（GPU3 单车道，:8097）：S1=160K 冷
（引擎截到 ~130.3K，resident/窗口预算 off 以隔离 ring 本身），restore 事件即时打
S2=150K 冷（截到 ~122.1K），观察窗 150 s 计 re-lend/lend-waits。温度 0、2048 输出。

| 臂 | 树/旗标 | restore→再 lend | S1 tg | S2 tg | 备注 |
| --- | --- | --- | --- | --- | --- |
| 臂1 off | lendcool(46ef8fb+932d008)，cool=0 | **3.0 s**（ring 完整复现） | **3.09** | 8.92 | S1 decode 692→488 ms/步，回填被打断 |
| 臂2 on | 同上，cool=120 | **194 s**（冷却窗内 0 次） | **6.46**（+109%） | 11.30（+27%） | 窗内步时 131.9 ms 均值；hit_rate 0.67→0.75 正常爬坡 |
| 臂3 lcs | lc-slru(4f38f06)+cool=120+`--conv-disk-policy slru` | 窗内 0 次，186 s 后放行 | 5.70 | 11.08 | 与臂2同构；prefill 646 s vs 臂2 418 s 系同期生产 6 卡满载共享 host RAM/C2C 的干扰，非 SLRU 路径 |

**判读**：

1. ring 的病根-修复链在 dev 上闭环：`restore_cache` 自然归还后 3 s 即可被下一条冷长
   prompt 整段借走（#447 lend_for 在层边界打断回填），S1 从 ~7 塌到 3.09；冷却窗把
   再借出推迟到回填完成后，受害流 tg 翻倍、加害流不受伤（S2 走 unstaged prefill，
   tg 反而更高——它不再把缓存借走又还回来）。
2. `--long-lend-max-s 600` 的现网无效性再次确认：三臂 restore 全部走自然分支，
   forced=0；冷却只武装自然分支（生产 18:07 boot 的 12 次 lend→restore 平均间隔
   47 s 即此形态）。
3. lc-slru 合并臂行为与单旗标臂一致（冷却语义、SLRU 驱逐路径、revive 冒烟 cached
   32896/32905 全绿）——两票叠加无相互污染，可作为生产候选的完整形态。
4. 冷却到期后（194/186 s ≈ cool 120 s + 尾窗）系统会重新 lend——这是设计语义（窗
   界是节奏，不是禁令），生产定档时按冷流间隔选 60-180 s。

**残留口径**：臂3 的 prefill 干扰使 tg 对照臂不完全同框；生产 A/B 时以同 boot 内
cool 开/关的时段对照为准，不跨 boot 比绝对值。

## Production A/B (2026-12-18 23:13 cutover -> lcslru arm, operator-approved)

Cutover: lane.env LEGION_BIN=/data/work/legion/bin-lcslru + --long-lend-cool-s 120 --conv-disk-policy slru
(clone of the looprm-la argv, conv-tier-s88six, 512 GiB, ttl off). Rollback: lane.env.bak-lcslru-1218.
First switch attempt via switch-lcslru-6.sh died at CUDA init - the script reads /proc/PID/environ
after the old pid is gone, so MAPS/KEY came up empty. lane.env + legion-lane.sh 6 restart is the
correct path; the switch script needs the environ snapshot moved before the kill.

Equal-length first-60-min windows vs the 18:07 boot (UTC):

| metric (>=100K rows)     | old 18:07 boot | lcslru boot |
|--------------------------|----------------|-------------|
| warm (ct>=90%) n         | 89             | 51          |
| warm tg median           | 17.5           | 18.0        |
| warm tg p10              | 9.6            | 9.5         |
| cold (ct<50%) n          | 7              | 4           |
| cold prefill median (s)  | 366            | 299         |
| cold wall median (s)     | 523            | 348         |
| queue>60s rows           | 13             | 14          |

Lend behaviour: 2 lends, both ended by the --long-lend-max-s 600 forced restore
(lent_s 664.7 and 625.8) - a single super-long cold prefill row held the cache past the cap while
prefilling never went empty, which is by design. No natural restore was followed by a re-lend
inside the cool window: the 12-18 ring (restore -> 3 s re-lend) did not reappear under real traffic.
No panics/OOM/CUDA errors; conv_tier health 4/4 blobs ok after restart with slru policy on the
existing fifo-written tier (no format break).

Caveats: night traffic shapes differ between the two windows (fewer warm rows, four ~200K cold
storms concentrated 23:45-00:10 CST); the warm queue median move 38 ms -> 7.7 s is the cold-storm
prefill backlog (veto_prefilling, cold pf ~300 s x 3 rows at prefill-slots 2), not a lend-cool
effect. Cold-side improvement is directionally right but n=4 - do not quote as a settled number.
The window-formation veto_shape=27-30/formed=0 episodes are the layer-2 (rotating-window) ticket,
logged at the same time as the lends.

## 生产 A/B（2026-12-18 23:15 切换，bin-lcslru = lend-cool 120s + conv-tier slru，git 4f38f06）

切换方式：`lane.env` 追加旗标 + `legion-lane.sh 6 restart`（回滚件 `lane.env.bak-lcslru-1218`）。
注：首个直切脚本因 /proc/environ 读取时序缺陷启动失败（CUDA init error），已由 lane 正规路径重建，无遗留影响。

### 观察窗（23:15-00:15，等长对照 = 旧 boot 18:07-19:07）

| 指标 | 旧臂首60min | 新臂首60min | 判读 |
|---|---|---|---|
| warm(ct>=90%) tg 中位 | 17.5 | 18.0 | +3%，同档噪声内 |
| warm tg p10 | 9.6 | 9.5 | 持平 |
| cold(ct<50%) tg 中位 | 13.2 | **17.1** | **+30%**（n=4，方向性） |
| cold wall 中位 | 522.8s | **347.5s** | **-34%**（n=4） |
| queue>60s 行数 | 13 | 14 | 持平（风暴期准入排队不受本臂影响） |
| forced restore | 0 | 2 | **非回归**：旧臂无冷却机制时 ring 每 3-15s 反复 lend（前文 12:13-12:19 五轮实证）；新臂整窗仅 2 次 lend，且都被 600s max-s 兜底，**冷却期内 0 次再借** —— ring 复燃在生产流量下未出现 |
| panic/OOM/CUDA error | - | 0 | 干净 |

### 结论

1. **ring 打断成立**：生产形态下 lend 只在真实需要时发生，restore 后 120s 内无再借（dev ring 判据的现场印证）。2 次 forced 是单条 216K/152K 超长冷行持有 625-665s，属 `--long-lend-max-s` 设计内兜底，非本机制病态。
2. **冷行 tg/wall 方向性改善**（样本小，n=4，不背书）；warm 持平。
3. **未解决**：queue>60s 风暴排队与 veto_shape 轮转窗起不来 = 层 2（轮转窗）账，与本臂正交。
4. 定档建议：继续跑 ≥2 个自然日观察 forced 频率与 conv-tier SLRU 命中率曲线（`/v1/stats` 的 blob/state cache hit 计数），再议是否把 `--long-lend-max-s` 与 cool 值联动（forced 后 60s LEND_FORCE_COOL vs 自然 120s 已有分档）。

### 补充观察（00:15-00:25，机制侧核账）

1. **SLRU trim 形态正常**：boot 内 135 次 trim、125 次仅驱逐 1 条 —— 这是配额顶格（511.9/512 GiB）下的正确行为：新 dump 入 probationary，刚溢出就按 clock 逐出最老的未保护条目，保护段（hits≥2）不动。批量驱逐（12/16/18/23/27/34 条）各 1 次，对应冷风暴后的集中回收。`states_first=false`（state 侧车未过 100% 阈值）。
2. **`dumps_backpressured=0`**（/health 与 conv_tier 计数一致）：刷盘没有因配额产生背压，驱逐效率不构成瓶颈。
3. **`admission hold: the cold tier has not delivered this run` 33 次**：hold 的是 hydrate 交付时序（budget=256/步 vs blocks=1536-1792 的冷行），属 hydrate-budget 档位，不是 SLRU 问题。
4. **排队账本修正**：queue>60s 全部落在冷风暴段（UTC 16:04-16:10），warm q_med=7.7s 亦是 prefill 抢占的影子。formation 账本两 boot 一致：`veto_lend=0, veto_cache=0`，否决构成 = `veto_shape`（single 序列独decode，= 工作负载形状）+ `veto_prefilling`（冷行挤占）。**生产形态下 lend 已不再是轮转窗否决项**（冷却生效的另一印证）；聚合乘算的剩余病根是 prefill 抢占 + 单序列带，即层 2 的 micro_for/错峰部分。

## 阶段 0 测量结案（2026-12-19 00:30-01:00，GPU3 LCS 车道 + 6 卡生产只读）

依据 2026-12-18 执行路径简报的阶段 0 判据，三项测量全部出数，两票按判据处置。

### 0a · 回填曲线构成 → A 票（`--expert-fill-per-step` 转正）判死

ring 夹具（seed 9300）在开 `legion::residency=debug` 的 LCS 车道重放，回填事件形态：

- `expert cache refilled at a step's start layers=49 ms=2151.75` / `ms=2144.01`：restore 后回填是**单发 ~2.15 s 突发**（49 层全量，host→VRAM 有效 ~15 GB/s），不是每步小口搬运。
- 回填后各次 lend 的 `fill_ms≈0.002、unrefilled=0、fill_skipped=0`：**无遗留搬运欠账**。
- `expert cache, last 512 logged steps hit_rate` 序列 0.669→0.663→0.704 之后下跌至 0.452→0.0，下跌段与 S2 冷行进入（`decode_host_share→1.0`，即全量 lend）同步，属**需求集合构成**而非搬运速度。

判定：生产 boot 上观测到的 hit_rate 0.611→0.942 的 15-20 s 爬升 = 单发 refill（2 s 级）+ 滚动 512 步窗口的需求收敛形状。**搬运不受限 → A 票"回填 per-step 预算"没有靶点，降级为纯观测项结案**（`fill_per_step` 保持 debug 门后不转正）。警示先例（盘线 hydrate-budget 256/1024 无差）在 DRAM 线同样成立，且这次是机制侧证据。

### 0b · 深窗 host-wait 成分 → C 票（窗间 KV staging 预取）上限 ~1%，结案不排

6 卡生产 `/v1/stats` decode 段累计（00:24 CST 快照）：

| 项 | 值 |
| --- | --- |
| experts_streamed（专家 host 读） | 37.98 TB |
| kv_host（KV host 流读） | 1.126 TB |
| 占比 | KV ≈ 2.9% |

host-wait 26% 中 KV 流读份额 ≈ 3% × 26% ≈ **1% 量级**；C 票理论上限 +5-10% 的前提（KV 是 host-wait 主体）不成立。**C 票结案不排**。剩余 ~97% host 流量是专家 host 读，属命中率/驻留槽账（NVFP4 字节红利 +13% 槽已收割；再往下是 61% 专家乘积的算力天花板，非搬运票）。

### 0c · hydrate-budget 现值核对

- `conv_disk_hydrate_budget` 默认 **256 块/放置尝试**（D1 流式；`src/cli/serve.rs:1820`），生产 argv 未覆盖（仅设了 `--conv-disk-hydrate-gate-ms`）。
- 生产日志 `admission hold` 33 次 = hydrate 交付时序（budget 256/步 vs 冷行 blocks 1536-1792），既有盘线实测 budget 256/1024 无差（瓶颈=生产者读+校验），**不动**。

### 账本更新

- A 票：结案（0a 判据未满足）。
- C 票：结案（0b 上限 ~1%）。
- 阶段 0 完成；剩余可动项收敛到：**层 0 风暴整形配置票**（`--prefill-slots`/`--deterministic-gather-ms`/`--resident-window-starve` 三情景 dev 验证）与**层 2 的 subgroup 条件**（生产 subgroup=0，micro_for 挂起至多序列带再现）。

## DSV4.1-Flash-1214-NVFP4 适配现状与阻塞（2026-12-19 核对）

### 已就位
- 权重下载完整：`/data/models/LLM/DeepSeek-V4.1-Flash-1214-NVFP4`，48 shard / 429 GB，无 .incomplete。
- 架构注册在 bump-1218 树（`src/hf/mod.rs:155` → `deepseek_v41`）；`deepseek41.rs` 文档态：dense FP8→BF16 精确反量、routed experts NVFP4 原生栈、Engram 走 host 查找表。
- 加载修复 patch 已写好（`dsv41-nvfp4-load.patch` 317 行 + `dsv41-extra.patch` 50 行），对 dsv4n@bb9a903 已冲突（基线更早），需 rebase 后 apply。
- 测试侧：`dsv-test-1217{b,c}.log` 2 passed。

### 冒烟死因（1217c，12-17 22:39）
- `ggml_aligned_malloc: attempted to allocate 391213 MB` → 单一 CPU arena 391 GB。
- 当时生产 lane 常驻 ~261 GB，机器 available 仅 ~179 GB → 分配失败。
- 前缀拆账：routed experts 291.5 GiB（73%）+ **engram 两张 45.8 GiB 表 + scale 各 2.9 GiB（合计 ~97 GiB，24.7%）** + attention 5.2 GiB。391 GB = 全量入 host arena 的形状。

### 解锁路径（二选一，都要整机窗口）
1. **整机冒烟窗口**：停 6 卡生产（需用户协调，RAM 释放后 ~430 GiB 可用），单次 `legion serve` 全量加载 + 短请求冒烟。这是最快的 go/no-go。
2. **engram 分片/惰性化**：两张 engram 表（合计 384M×2 行）改 mmap 惰性页而非 pin arena；改动面在 `model/deepseek41::engram` host 查找表一侧。若 1 通过但常驻超预算再做。

### 判定
非速度票，是**能不能装下**的容量票。DSV4.1 的注意力是 MLA latent 单向量（KV 分片不适用，KVPP 形态）——上线形态与 QFN 完全不同，需要独立的窗口/并发定档。当前优先级：等生产让道窗口做整机冒烟（1）。

## --long-dataflow-async GPU3 单臂 A/B 结案（2026-12-19）

工况免责：上游自述该旗标作用域为 "long prompts over 3-4 GPUs"（serve.rs:1708）。
GPU3 车道为 `--gpus 1` 单卡形态，不在作用域内——本组 A/B 不构成判据，既不判死也不验证。

数据留档（CS_SEED=9401，win=131072，n=4，两臂前均清空 conv-tier-lcs）：
- 臂1 off:   wall=3107.5 s, agg=0.3, tg=[1.37, 1.92, 4.21, 5.19], ratio=3.79
- 臂2 on:    wall=3211.3 s, agg=0.3, tg=[1.25, 1.56, 3.63, 3.91], ratio=3.13

处置：该票移入生产 6 卡授权窗口清单（判据维持 cold storm wall −20~40%、
same bytes same outputs 免三门禁）。dev 侧结案，车道已还原（去除旗标）。

## bump-1218 上游相关性判读（2026-12-19，对生产 bin 4f38f06  ancestry 实测）

前提核实：生产 bin（lcslru 臂 @ 4f38f06）已含 6 条候选中的 5 条；唯一不在位 = 1bc3c3a。

| 提交 | 内容 | 在位 | 判定 |
| --- | --- | --- | --- |
| d5e8486 #1398 | sm_70/75 paged prefill 原地读 q8_0 KV（`--paged-quant-prefill`，opt-in，声明 same bits） | 在位但 **off** | **高相关**：正打深冷 prefill 的 F16 gather 病理（旧路径 gather 缓冲随上下文增长）。GPU3 dev 双臂验证中（位级 out_sha + wall），过门后进生产灰度票 |
| c0b5d06 #1369 | 长 prompt 背靠背时 lend 不再推迟、refill 先跑完；grouped expert op 默认开 | 在位 | 机制与冷风暴"unstaged 步"病理同题，已在生产臂内；观察 forced/lent 频率即可，无需动作 |
| 1bc3c3a #1369 | 单序列 anchor 后步流水化 | 不在位 | **不 bump**：TP 形态显式关闭（我们 tp 分 KV）、场景为 ~360-1.5K 短 prompt，与深窗瓶颈无关 |
| 898f254 #1131 | 溢出 decode 态按环保 VRAM | 在位 | 已随生产 bin，无需动作 |
| a7b6f57 #1183 | Flash-Next NVFP4 docs 命令修复 | 在位 | 离线工具修复，无需动作 |
| abe3f46 #1371 | MTP depth 按用户链自适应 | 在位 | 在位；生产 MTP 分带另票跟踪 |

结论：**bump 本身对生产无增量（除 1bc3c3a，判不需要）**。真正的未收割项是
d5e8486 的旗标——bin 里已有、生产未开。dev 验证臂：off（进行中）→ on（同文本同清盘），
判据 = out_sha 相等（bit 精确）+ 单流 131K wall 收益量级。若 wall 收益 <2%，
按纪律挂账不排；≥5% 则申请生产窗口。

## UD 聚合 80 vs 本期风暴 10-17 的对账（2026-12-19）

数据源：生产 pid 1000138 boot（legion-6-20261218-180735/231342/231540 三份日志，n=1044）。

- tokens_in=182.8M，cached=176.5M（**96.6% 命中**），new_prefill=6.27M，tokens_out=931K。
- 逐小时聚合 decode：15:00 n=37 tg=19.2（新pf 732K）；16:00 n=118 tg=10.9（新pf 473K）；
  17:00 n=79 tg=10.9（新pf 528K）；18:00 n=212 tg=16.7（新pf 373K）；19:00 n=24 tg=13.2。
- 结论：**80 属暖路稳态口径**（缓存命中主导、prefill 近零、轮转窗成立）；
  冷风暴段（小时新 prefill >40 万 token）聚合塌到 10-17，两者非同一工况，不构成矛盾。
- 归因链：NVFP4 深窗 prefill 每 token 流 144.6 MB 权重（UD ~24-30 MB）⇒ 风暴窗时长 ~7× ⇒
  lend/rider 病根被拉长暴露成主症状。UD 时代同样流量下风暴短到几乎无感。
- 把手优先级因此不变：冷 PP 抬升（--paged-quant-prefill 在 GPU3 双臂验证中，off 臂
  131K 冷跑 wall=436.6s / prefill 421.7s / 单卡 309 tok/s）+ 层 2 轮转窗修复。

## --paged-quant-prefill (d5e8486) GPU3 单流裁决（2026-12-19）

工况：QFN-NVFP4，131072 窗冷跑单流，贪心，同 prompt（sha 42e588de20b5513d），两臂均清空 conv-tier 后首跑。

| 臂 | wall | prefill 速率 | 输出 |
| --- | --- | --- | --- |
| off (gather 旧路) | 436.6 s (pf 421.7 s) | ~310 tok/s | out_sha e3b0…（首轮 content 空，reasoning 非空，客户端解析口径问题，见下） |
| on (--paged-quant-prefill) | 435.9 s | ~310 tok/s | 0abeef132a36063d |

- **速度判定：无增益**（−0.2%，噪声内）。归因：NVFP4 深窗 prefill 每 token 流 ~9.1 MB/token 权重侧字节
  （本请求 prefill_model_gb=1187 GB），KV 的 F16 gather 段（~0.16 GB）在其下不可见。
  d5e8486 打的是"KV gather 缓冲随上下文增长"的容量/速度病理（小卡长 ctx 的 KV 侧），
  我们的冷 PP 瓶颈在专家权重流——两回事。
- 附带确认：生产冷 PP ~310 tok/s（单卡）与 UD 生产 C2 单流 2528 tok/s（6 卡 tp 分摊）不同拓扑，不可直比；
  NVFP4 的 1187 GB 权重流水 / 421 s = 2.82 GB/s 单卡读，远低于 C2C roof——**冷 PP 慢是延迟/串行受限而非带宽受限**，
  与 §此前"host-wait 是串行等待非带宽耗尽"的结论同构，进一步支持层 2（轮转/流水）而非字节压缩类票。
- 质量注记：help 自述该旗标非 bitwise（summation order），两臂 out_sha 不同与该声明一致；因速度判死不进入质量门。
- 首轮 off 的 content 空问题：模型把答案放进 reasoning_content（chat 桥的字段），
  probe 已改为同时记 ctok/finish；不影响 wall/prefill_seconds 判据（引擎侧一致）。

处置：该票对 QFN-NVFP4 路径判不排；车道已还原（去旗标）。
