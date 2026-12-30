# R1-a 原型规格：dataflow 步内 decode 让位（2026-12-31）

状态：设计定稿待实施（等 dev 卡道）。依据：记录 25（co-run 冻结实测）、26（三点审计）、27（exec 层交叉审计，双仓 `docs/dash-1227-sync-note.md`）。

## 问题

`--long-dataflow` + lend 专家缓存的生产形态下，lent 长 prompt 步不可中断：
- `takes_prompt_cuts()`（exec.rs:4072）在 `dataflow && experts.is_lent()` 时恒 False；
- rounds 路径的 `prompt_stop`（exec.rs:4427）又要求 `captures.is_empty() && cut_copies.is_empty()`，
  生产 `--prefix-cache-states 16` 使两者恒非空。

结果：每 lent 步（cap 8192 ⇒ ~7-14 s）内 decode 零产出；自然负载实测 pf-active 时
decode 步冻结 92.2%（回滚基线 boot 复核，记录 25 同口径 84%）。

## 已存在的件（审计结论）

1. **riders**：`micro_chunks()`（exec.rs:5073）把 lent 步拆成 `[riders微块, lead微块×N]`，
   decode 只骑步首一次；且 `let [g]/let [seq]` 约束使 riders 在**多 prompt 共跑时不触发**
   （exec.rs:4686 `matches!(groups, [g] …)` 同形）。
2. **cut_copy**：exec/capture.rs:182 明确支持 "in rounds **or in a dataflow step**" 的微块
   边界状态拷贝，bit 背书："every graph is the one the separate steps ran"。
3. **flow_loop 状态机**：dataflow.rs:359，(stage, micro) 对齐由 `Progress` 的
   launched/finished/taken/queued/mailbox 五个游标 + `f.shapes[m]` 索引驱动；
   `stopped()` 闭包只在 rounds 侧存在。

## 原型改动（最小版：单 lead 步内每微块边界插 decode）

### 改动面

- `micro_chunks()`：riders 拆段从 `[riders, lead…]` 扩为
  `[riders, lead₁, riders₂, lead₂, …]`（riders 微块 = 现 decode 组，≤ micro 预算）。
  riders₂+ 仅当 `pipeline_riders && 有decode行 && 非verify尾` 时插入。
- `flow_loop` 的 `Progress`：**不重编号**。riders 微块在 `f.micros` 中占真实槽位，
  shapes/mailbox 随之对齐——即"插组"发生在 lm 层组序，exec 层只见更长的 micros 序列。
  mailbox 深度 MAILBOX=2 按形状字节预留（`mailboxes()` 用 shapes[0] 每 token 单价 ×
  max_tokens），riders 微块 token 少，不撑爆预留，但需复核 `res.nbytes().div_ceil(tokens(0))`
  的每 token 单价在 riders 形状下的外推是否成立（riders 无 prompt 的 MTP 行）。
- `stopped()` 等价物：host 主循环在 `next_work` 判定前检查 `prompt_stop`（dataflow 分支
  传入），命中则把 `n_micro` 收缩到当前 lead 序号——`take_prompt_ran` 已有回传通道。
- `dataflow_for`/`takes_prompt_cuts` 的 `is_lent()` 禁令**保留**：微块边界让位不需要
  prompt_cuts（那是"引擎连步折叠"的机制），只需要步内早退；两者不同源。

### 不动的部分

- lend/restore 记账（步级，不受微块内插组影响）。
- `cut_copies` 对齐：capture.rs:196 的 `let [g]/let [seq]` continue 已把 riders 微块排除在
  状态拷贝之外（"Decoding sequences and other prompts riding ahead save nothing here"）——
  中间插入的 riders 微块同样被排除，无需改动。
- MTP verify：第一版 riders 只插纯 decode 行，verify 行维持步首（避免 draft 陈旧度问题）。

### 风险清单（三门禁前必须核）

1. `GroupShape`/graph cache 键是否含 batch 组成哈希——交替形状会让 capture 表翻倍
   （~3 GB/8K prompt 注记 lm.rs:14765；riders 图的 capture 成本另计）。
2. `stage_ahead` 预取（dataflow.rs flow_launch 尾部）：`f.shapes.get(m+1)` 若是 riders
   微块，预取的专家集 = decode 路由——会挤掉 lead 下一块的 staging。需让 lead 序号的
   stage_ahead 看**下一个 lead** 而非相邻形状。
3. `hidden_read`/`sinks.join(parity)`：parity=(m+s)%2 的 bounce 交替假设每微块都有
   hidden 行；riders 微块的 captured rows 走同一通道，需核 bounce 预算
   （3072-token 级 rows 与 24-token 级 rows 交替，取大者预留即可）。
4. bit 口径：lead 每微块的图不变（形状、输入、序全同）；decode 行的图也不变
   （独立组）；**唯一语义差** = decode 行的 KV/状态推进点从步末移到微块边界——
   对模型输出是纯调度位移（同 token 序），但 `--deterministic` 位图需重跑确认。

### 收益判据（dev A/B）

- 主判据：pfd 口径 starve/act% 92→≤30；warm-tail（cached≥95% 请求）prefill 段 p50 从
  3.5-4.2 s → 微块时长级（~2-3 s/cap8192 步内多次喘息）。
- 护栏：cold4 风暴墙钟 ≤ 基线 +5%（每微块 +1 次 decode 批 ~15 ms × 2-3 微块 = 步 +3-5%）。
- 聚合：dec≥3 档乘算恢复（记录 25 已证 dec=2 乘算成立，3+ 是轮转窗层 2 的域）。

## 实施顺序

1. dev 卡道归还 → 在 legion-wt-bump1232 @32faa77f 上开 R1-a 分支（先原型 = 改动面第 1、4 条）。
2. 单元测试：exec/capture/tests.rs 已有 `set_pipeline_riders(true/false)` 臂
   （tp_node/tests/two_pairs.rs 同）——加 dataflow+riders 交替的形状断言。
3. 三门禁 → deepprobe 冷风暴夹具（abcap3 脚本族）→ 生产授权窗 A/B。
