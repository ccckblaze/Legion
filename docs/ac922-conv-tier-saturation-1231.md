# conv-tier 预算饱和 → 冷 prefill 风暴 → decode 步率冻结（2026-12-31 生产实测）

**口径**：生产 pid 2261620（bin-1231 + `--long-lent-step-cap 16384` 回归修复后首夜），
boot 起点 2026-12-31T15:45Z。日志 `legion-6-20261231-234507-cap16384-r2.log`（UTC 时间戳）。
采样器 `/tmp/starve-sampler.py` → `logs/starve-1231b.jsonl`（20 s 粒度，字段 t/steps/gen/dec/pf/agg/ds/dg/freeze）。

## 现象：两段步率冻结窗

- **风暴1 16:24:37Z–16:31:17Z（~6.7 min）**：链式 agent 会话逐轮增长
  id=134→136→137→138，prompt 22975→57777→97617→151259，每轮尾部 35–54 K token 冷 prefill
  36.9/60.7/62.9/83.7 s。期间暖请求 id=135（215761 tok，cached 99.9 %）被饿：
  queue_ms=14177、decode_tok_s=0.304、wall=230.7 s。采样 ds≈1/20 s。
- **风暴2 16:37:10Z–16:46:09Z（~9 min）**：id=162（45924 tok，**cached=0**）prefill 70.5 s；
  id=164（235771 tok，**cached=0**）prefill **320.5 s**；暖流 id=161（161896 tok，cached 99.9 %）
  wall=552.5 s、decode 0.64 tok/s、queue 17.6 ms→完成时排队总账 14.7 s。
  采样 16:38–16:46 ds=1–3/20 s 连续冻结，16:47 恢复 250–675 步/20 s（~31 步/s）。

## 根因链（因果闭合）

1. **conv-tier 磁盘预算饱和**：`--conv-disk-gib 512`，本 boot 13 次
   `trim evicted 1666–3284 entries held_gib=510.2–511.8 free_mib=219–1869`（15:46 起每 3–8 min 一次）。
   物理盘 `/data` 5.7 T 用了 3.3 T、**余 2.5 T**——饱和是配置上限，不是硬件容量。
2. **trim 淘汰打断前缀链**：16:37:10 `reuses nothing prompt_tokens=45924`、16:37:31
   `111733 …its start is cached, but no recurrent state is saved there`——链式会话上一轮的
   saved state 被 trim 掉，新轮 cached=0，整段 45 K/235 K 重做冷 prefill。
3. **冷 prefill 独占引擎**：本 boot 冷 prefill>60 s 共 9 次合计 956 s、30–60 s 3 次 105 s——
   boot 前 63 min 内约 **17.6 % 墙钟**在做 >30 s 冷 prefill。prefill 期
   `prefill_mem_roofline_pct≈2.6–3.0 %`、link 21–25 GB/s——远未到带宽墙，是串行大块占步；
   期间 decode 步率 ds≈1/20 s，暖流 tok_s 塌到 0.05–0.6。
4. **与 cap16384 无因果**：两段风暴均为 prefill 主导（pf>0），lent 帽只作用于 decode 大步；
   风暴间隙暖态形态良好（纯 decode 聚合 35–74.5 tok/s，ds 240–617/20 s，freeze=0，
   hit_rate p50≈0.998，capture refused=0）。

## 冷 prefill 有效速率标定

| prompt | cached | prefill_seconds | 有效 tok/s |
| --- | --- | --- | --- |
| 22975 | 0 | 36.9 | 623 |
| 45924 | 0 | 70.5 | 651 |
| 235771 | 0 | 320.5 | 736 |
| 尾块 35–84 K | 部分 | 60.7–83.7 | 583–1000 |

即 PP 冷路径 ~620–740 tok/s，与用户观察"PP 才 1k 左右"一致；roofline <3 % 说明约束在
调度/串行而非算力带宽，属已知层 2（rider/轮转窗）问题的 prefill 侧表现。

## 可动把手（均需单独授权，勿未经流量窗实施）

1. **`--conv-disk-gib` 512→1024–2048**：盘余 2.5 T 充足；直接消除 trim→链断裂→全量重灌风暴。
   预期消灭本 boot 型 >200 s 冷窗（2/9 次即 629 s 占比最大的两条）。
2. **冷 prefill 分片让路**：风暴期 ds≈1/20 s 说明 prefill 大块间 decode 让渡粒度太粗；
   与 `--long-lent-step-cap` 正交，属 prefill-ring/rider 通道（lm.rs:14833 ring-gate）适配票。
3. **`states_first=true`（trim 先弃 state 保 KV）**：现值 false；若上游支持，可让
   链断裂退化为"KV 命中、state 重算"而非整段 cached=0。
4. 观察项：风暴后恢复段聚合 35–74.5，说明 cap16384 下暖态量子正常，无需回退。

## 回退判据复核

- 暖税改善：风暴间隙暖流 decode 20–35 tok/s（修复前深窗单流 9.4–17.2），成立。
- capture refused=0，成立。→ **不回退**，继续观察至授权窗尾。

## 恢复窗与风暴3（16:47–17:20Z）

- **恢复窗 16:47–17:09Z（~22 min）**：纯暖 decode 聚合 39–74.5 tok/s、ds 166–739/20 s
  （步率峰值 ~35/s）、freeze=0、hit_rate p50 0.998——cap16384 下暖态量子稳定成立。
- **风暴3 17:10–17:19Z（~9 min，同型第 3 次）**：17:09:58Z `reuses nothing
  prompt_tokens=114129 …no recurrent state is saved there` → ds 塌至 1–5/20 s；
  17:09:07Z trim 745 条、17:18:36Z trim 5231 条（held 511.3→506.1 GiB，free_mib 恢复 6000）；
  17:17Z 起恢复步率 19–37/s、暖流 21–34 tok/s。
- **累计（boot 15:45–17:20Z，95 min）**：trim 19 次（每 3–9 min 一次）、reuse-miss 6 次、
  步冻结 3 段（6.7/9/9 min，合计 ~25 min ≈ 21–27 % 墙钟）、wall>120 s 请求 29 条。
- **暖态注意项**：风暴尾后首两条请求 wall 61.5/73.9 s 而 prefill 仅 7/10 s——长 decode 段
  仍与风暴尾补灌/轮转分享步率，属层 2 已知形态，非新回归。
- **结论**：三段风暴同因同型——512 GiB conv-tier 预算对当前深窗 agent 流量
  （chains_present≈284 K）确定不够；健康 trim 与病态连续 trim 交替说明稳态就在预算边缘。
  把手 1（扩 `--conv-disk-gib`）为唯一能消灭根因的配置项，待流量窗授权；
  把手 2（prefill 分片让路）为引擎侧立项票。`states_first`/`protect_over` 无保护
  最新链 state 的现成旋钮（conv_tier.rs:1865，仅 state 字节占比 ≥75 % cap 触发），排除为快捷解。

## 长恢复窗（17:20–17:51Z，41 min 连续样本）

- **零新增 freeze**（累计仍 3 段，均在风暴1-3 内）；17:40:32Z trim 2631 条后未再触发
  reuse-miss（累计仍 6 次）——证明 trim 本身不必然断链，风暴需"trim × 恰有链主回填"叠加。
- 稳态形态：ds 250–739/20 s（步率 12.5–37/s 波动，pf=1 样本步率减半属 ring 让路正常形态）；
  聚合 12–68.2 tok/s，dec 并发 1–3，暖流单流 21–35.3 tok/s；hit_rate 回稳 0.998。
- **本夜判定**：cap16384 修复达成两项目的——①暖态量子稳定（风暴间隙无饿死）；
  ②风暴后自愈（三段均在 ≤9 min 内恢复且无残留）。不回退。
- **遗留**：风暴根因未除（把手 1 待授权）；授权窗至 09:00 CST，采样器 03:12 CST 自停，
  届时若仍需观察再续期。

## 后半夜续观察（17:51–18:22Z）

- 新增两段轻度风暴：17:53:31Z reuse-miss（prompt=115865，`no recurrent state`）；
  18:15:08Z trim free_mib=93（预算贴零）。freeze 采样计数 3→5。
- **关键差异**：新风暴段 ds=122–409/20 s，**不再完全冻结**（此前 ds=1）；聚合维持
  9–60.8，dec 并发不断流。chains_present 439049（较晚 284 K 再涨）下系统仍自愈。
- 采样器已续期（pid 2323399，18:22Z 起重计 3 h 窗）。

## 18:21–18:53Z 窗（含采样器失写插曲）

- 18:27:38Z 第 6 次 reuse-miss（prompt=111200，cached_kv=37824，同型 `no recurrent
  state`）——**未再产生 freeze 采样**（累计仍 5），trim 32 次。风暴继续向"轻度让路"退化。
- 插曲：18:22Z 首个续期采样器进程实际未存活（jsonl 停在 18:21:54）；18:53Z 起重起
  （pid 2334138 单实例确认）。空窗 31 min 内引擎健康由 steps 反推：
  170130→213081 = **~23 步/s 持续**，无长冻结。

## 18:53–19:23Z 窗 + 慢墙钟裁决

- 稳态尾段样本：ds 312–581/20 s、agg 16–50、dec 并发 1–2——无完全冻结复发。
- 累计（boot 15:45–19:23Z，3.6 h）：freeze 6、trim 34、reuse-miss 9、wall>120 s 66 条。
- **wall>120 s 全量裁决（脚本按 `deco − ct/tg > 20 s` 判 decode 饿死）**：
  **SLOW-DECODE=0 / 长生成正常=54（另 12 条风暴期冷 prefill 主导）**——
  慢墙钟全部由 ①冷 prefill 风暴段 或 ②长输出请求（completion 1400–9206 tok）解释，
  **不存在独立的 decode 段饿死回归**。cap16384 + 温和风暴形态下 decode 侧健康。
- 本夜总结论：修复成立不回退；剩余墙钟损耗集中在 conv-tier 预算风暴（把手 1），
  待授权流量窗执行 `--conv-disk-gib` 扩容 A/B。



## 19:23–19:53Z 窗（常态波动）

- ds 195–768/20 s（步率 10–38/s），agg 1.7–65；freeze 新增 1（累计 6），trim 41 次、
  miss 10 次——miss 增速 > freeze 增速，说明断链多数被 cached_kv 部分兜住（轻度风暴化）。
- 形态与本夜终章一致：无新增回归，等待把手 1 授权。

## 19:28–19:58Z 窗口（cap16384 r2 boot，观察第7段）

- 暖态稳定：采样器步率 ~38–41 steps/20s，聚合 tg 35.4–69.9，dec 1–2 流；无全冻结（ds≈1 型风暴未再现）。
- 根因仍在活跃：held_gib 顶格 512.0，30 min 内 trim 7 次，其中 3 次批量淘汰（19:34 evicted 1171、19:42 evicted 1203、19:48 evicted 3436，均 states_first=false）；19:29 一次 `reuses nothing`（111349 tok 冷 prefill）。
- 与 boot 早期对比：淘汰规模从 745–5231 收敛到 1171–3436，说明负载画像趋稳后预算边缘压力减小，但顶格饱和未除，把手1（512→1536 GiB）仍是唯一根因项。
- 采样器 2334138 存活（18:53Z 起，脚本内置 ~21:53Z 自停，届时需续跑）。

## 2026-12-31 20:09Z 窗口（19:59–20:09Z）

- trim=6 / freeze=1：预算贴顶（held_gib≈512）的轻度风暴持续，淘汰量级 1–1203 条/次混合。
- 采样器 alive（mtime 04:09:41 CST=19:59Z+ 新鲜）；末两段 agg 0.8→17.8 tok/s，ds=2→188，风暴间隙步率恢复中（306k steps 累计）。
- 裁决不变：根因是 conv-disk 512 GiB 预算饱和；把手1（扩 1536）见 docs/ac922-conv-disk-cap-plan.md（67ea3229），待授权切换。

## 2026-12-31 20:21Z 窗口（20:09–20:21Z）

- trim=10/10min（频次较上窗 6 次略升），freeze=1，自 20:00Z 起已淘汰 4248 条——预算贴顶风暴持续，无恶化拐点。
- 风暴间隙健康：末两段 agg 36.9/36.0 tok/s、ds≈620-650、steps 324k 累计、采样器 alive（mtime 04:21:01 CST）。
- 裁决维持：cap16384 修复不回退；根因 512 GiB 预算饱和未除，唯一止血=把手1（扩 1536），待授权。

## 2026-12-31 20:33Z 窗口（20:21–20:33Z）— 首个完全静默窗

- trim=0 / freeze=0 / evicted=0：预算压力自解（held_gib 回落至阈值下，无需淘汰），boot 内首次 12 分钟零风暴。
- 稳态质量高：agg 57.9/58.8 tok/s、ds≈690、steps 340k、采样器 alive（mtime 04:33:22 CST）。
- 含义：风暴与请求混合相关（新长会话批量入场时逼近预算→批量淘汰），非持续性劣化；cap16384 下系统可在预算边缘振荡自愈。把手1（1536）价值=消除振荡期而非改变稳态上限。

## 2026-12-31 20:45Z 窗口（20:33–20:45Z）

- trim=9 / freeze=0：风暴与请求突发相关（ quiet 窗后突发恢复 trim），未再现链断裂。
- 暖态稳：agg 33.2–46.2 tok/s、ds≈600、steps 357k；采样器 alive（mtime 04:45:03 CST），上限 540 轮≈21:53Z 自停，届时重启。
- 裁决维持：把手1（512→1536 GiB）待授权；/data 余 2496G 空间充裕。

## 2026-12-31 20:56Z 窗口（20:45–20:56Z）

- trim=3 / freeze=1：突发退潮，trim 频次回落；freeze 为单次深链 miss，未升级风暴。
- 暖态良：agg 37.4–61.3 tok/s、ds≈630-715、steps 373k；采样器 alive。
- 采样器将于 ~21:53Z 到达 540 轮上限自停，计划重启续采至观察窗尾（01:00Z）。

### 20:40Z freeze 明细（链断裂样本，根因佐证）

- id=793: prompt=113559 / cached=0 / prefill 154.6s / wall 308.3s——状态缺失后全量冷 prefill，roofline<3% 属串行占步。
- 同窗暖请求正常（id=787 cached 99.6% / id=794 99.97%），饿死仅限风暴段。
- 采样器自 18:18Z 起（etime 1:40），540 轮 ≈21:18Z 自停，届时重启续采。

## 2026-12-31 21:06Z 全天分型统计（采样器 16:30Z 起 707 ticks）

- **frozen 分型**：128 个冻结 tick（18.2%）中 126 个发生在 prefill 风暴期间（frozen_storm），纯 idle 冻结仅 2 个——idle 死区基本消失，cap16384 有效。
- degraded=182（25.7%）、healthy=528（74.7%）。
- **把手1预期收益量化**：风暴 tick≈92/707（13%）直接归零；126 个 storm-frozen 大概率解除；degraded 段部分改善。
- 分钟形态：风暴呈约 30–40 min 周期突发（16:4/17:1/17:5/18:1/19:0/19:3/20:0/20:4 各 ~10 冻结 tick），与 agent 批量轮次到达相关。
