# QFN NVFP4 深窗路线校对（支线评估 vs light-admit 谱系定案，2026-12-18）

对象：支线会话《执行路径建议：QFN NVFP4 深窗性能》（2026-12-18）。
对照系：生产实际运行的 light-admit 谱系（tip ab7bd8a + loop-removal-la），
其权威白盒账本 = docs/ac922-prefill-bandwidth-rca-20261217.md §4.5/§4.6。

## 1. 支线三个"代码层修正"的核对结果

1. **QFN 无 KV 复制** — 成立，与谱系一致。`tp_net/shard/qwen4.rs` 按 kv heads
   切分缓存（GQA 几何可分 head）；KV 层分片形态仅 DSV4.1（MLA）需要。
   该票从 QFN 路径移除，无异议。
2. **复活 1.01 s 税** — 支线信息过期。票已结案而非"修复待上产"：
   `0cf6a8f`(#60.12) F1（rolling 16-word SHA 表，conv_tier.rs:2416/2675）
   + F3（sidecar 与块窗口重叠）+ RAM sidecar 缓存全部已在谱系内落地，
   活 boot 尺 p50 1013 → 37.3 ms，0.9-1.1 s 税带 0/62。
   looprm-la 新 boot（18:07）hydrate 组 queue p50=638 ms 属窗口准入排队
   （resident-window admission），非复活税；66.16.2 已注明"residual hydrate
   queue is window admission, not the timer"。**B 票无事可做，结案确认。**
3. **回填预算"缺的只是转正"** — 前提不成立。`fill_per_step` 默认值不是 0：
   `RAM_FILL_LAYERS = 8`（experts.rs:6398，#37 round 27 已转正），注释自述
   设计即"~8 层/步 ≈ 55 ms 而非 48 层一次性 ~335 ms 停顿"；
   `LEGION_DEBUG_RAM_FILL_LAYERS` 只是覆盖入口。**A 票（转正）作废；
   若阶段 0 判定需要调常数，那是"预算定标"而非"接线"，且需与 §2 的
   lend 没收账分开。**

## 2. 阶段 0 两项判据 — 谱系已给出答案

- **回填曲线构成**：RCA §4.6(b) 已钉死——风暴期 hit_rate→0 的时段与 lend
  空窗完全重合（decode_host_share 中位 0.995-0.998 且 swaps≈0，
  "No swaps into lent slots"）。不是搬运受限，也不是热度排序病
  （§4.6(a)：pass-cap=1 下 prefill/decode 同币种记账，与 sushi 31094bc4c
  语义等价，驱逐记账票结案）。"0.611→0.942 爬 15-20 s"发生在 lend 归还 +
  LEND_FORCE_COOL(120 s) 之后，是回填窗本身，其上限由 lend 空窗占比决定。
- **host-wait 26% 构成**：风暴期大头 = lend 空窗内的全量专家 host 流读
  （墙钟占比 40.1%），不是 KV staging。C 票（窗间 KV staging 预取）的
  收益上限 = 非 lend 期的 KV 流读份额，须待 lend 线落定后另行拆账，
  不可与专家流读混记。

## 3. 层 2 / 验收判据状态

- 支线引用的 others>=2 tg>=15 冷带判据已修订：RCA §3 证明成窗被
  `veto_prefilling` 否决（`prefilling.is_empty()` 主导，veto_lend=0 即
  #1369 lend 修复已生效），冷风暴带该判据结构性不可达；66.16.2 layer-2
  closes，66.16.3 re-anchored to admission serialization。
- 现行判据（RCA §4 第 4 项）：暖带挂 others>=2 tg>=15；冷带读
  "风暴内暖行 tg 谷值 + 总 wall"。

## 4. 修订后的排序（取代支线阶段 1-3 顺序）

1. **lend 极限环（P2 新票，配置先行）**：`--long-lend-max-s 600→120~180`
   A/B，免编译，待生产静默窗（5 分钟无请求 + 断原端口换端口，既有纪律）。
   判据三数：decode_host_share>0.5 墙钟占比、暖行 tg 谷值、冷行 prefill
   完成 wall。
2. **lend 机制臂（二开小刀）**：冷深 prompt 由"独占全借"改"部分借出
   （保留带）"或 staged-run 默认化（short_lend 先例 experts.rs:1217）；
   改动面 lend/keep/parked（experts.rs:112-259）。dev GPU3 可先行原型。
3. **veto_prefilling 轮转**：与 2 合并验收（prompt 步被 2 压短后，成窗
   间隙自然变多；若仍饿再做窗间交错）。
4. **C 票（窗间 KV staging 预取）**：保留，降级到 1-3 落定后按非 lend 期
   KV 份额重新定价。
5. A 票作废、B 票结案确认（见 §1）。

## 5. 附带记录

- `--conv-disk-hydrate-budget` 默认 256 blocks/步（serve.rs:1798），
  盘线预算不绑定先例（256/1024 实测无差）继续适用为 A 票作废的旁证。
- node0 DIMM 故障后剩 ~159 GB，容量计划以 node8 为准（RCA §5）。

## 阶段 0 判据结案（2026-12-21，生产 boot legion-6-20261221-203313 只读日志）

**测量 1 · 回填曲线构成**：984 条 hit_rate 行（~1s 粒度）显示：
- 稳态 hit_rate=0.988-0.993，decode_host_share=0.008-0.014（host 字节仅占 0.8-1.4%）。
- 全部 31 次 <0.5 的下探都发生在**冷 prefill 或 revive-hydrate 期间**（hit_rate=0.0 段与
  admission-hold/prefill 行时间对齐），decode 起步后 1-2 个采样行内回到 0.98。
- 未发现旧叙事"复活后沿 0.611→0.942 爬 15-20 s"的渐进形态——6 卡 + lendfix +
  `--expert-peer-fetch` 形态下回填呈阶跃式，非带宽爬坡。
⇒ **A 票（fill_per_step 转正）在本配置判"无收益面"，降级为观察项结案**。
若未来出现"hit_rate 从低值以每采样行 <30% 斜率缓爬"的形状再重启（该斜率=搬运受限的直接证据）。
（`expert cache refilled` 行需 LEGION_DEBUG_RAM_FILL_* 旗标，本 boot 未开，0 条；结案依据用
hit_rate/host_share 的 1s 序列完成，等价口径。）

**测量 2 · 深窗 host-wait 构成（字节口径）**：boot 全量 piped-round 行求和：
- 总 host 读 kv_host=45.6 GB / exp_host=243.7 GB；**decode 部分** kv_host=45.6 / exp_host=92.8
  ⇒ decode host 字节 KV:EXP = **33%:67%**。
- 同期 decode_link_gb_s=1.3-1.4（C2C 可用带宽的 ~5%），decode 行 tg=24-25 tok/s 满速带。
⇒ **C 票（窗间 KV staging 预取）的遮蔽对象（decode 期 KV host 读）在当前暖流量形态下
只占 host 字节的 1/3、且链路利用率 <5%——不存在 26% 量级的 host-wait 时间份额**。
26% 是 1M 档深窗 host 流读的历史读数（§SS 档），在 262K/暖流量生产不再现。
⇒ C 票改挂条件：**仅当 1M 窗（q4a3b）或冷风暴形态上线时重启**；现网 bin-1221d 不排编码。

**测量 3 · boot argv 复核**：tp=6 内岛、`--prefill-slots 2`、`--conv-disk-hydrate-gate-ms 5000`、
`--long-micro-per-stage 0`（=micro 走 micro_for）、`--conv-disk-policy slru`、
`--resident-window-starve 300`、ws90 经 lane.env 末行确认落位（进程 environ LEGION_DECODE_WALL_SHARE=90）。
ws90 现网行为：decode wall ledger grants 极少且 max_rows=1（暖流量下单行 rider 场景本就稀少），
rounds/grant 100-900，机制在位、无异常记账。

**净结果**：层 2 与阶段 0 关联的四票（ALLOW_LEND A/B、A 票、C 票、rider-lane 编码）全部以
现网账本结案或改挂条件；剩余生产相关票 = S4（micro 2048/4096，官方 3072 对照）一票，等让道窗。
