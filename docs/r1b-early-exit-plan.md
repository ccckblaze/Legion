# R1-b：dataflow 步早退（暖路 decode 让位）实施预案

状态：**设计封版，代码票等 micro-A/B 数据**（记录 30/32 结论：drain ≈ n_stages ×
micro_time ≈ 1.5-2 s，micro=2048×4）。本文所有坐标 @ legion-wt-bump1232（32faa77f）。

## 1. 因果链（为什么早退在 token 语义上安全）

- `step_dataflow` 出口后**必然回到 rounds 出口共享段**：`hidden.truncate(run)` /
  `deferred.cut(run, …)` / `prompt_ran = Σ shapes[..run]`（exec.rs:4986-4990）——
  dataflow 臂只是把 `run` 置为 n_micro 并令 `n_rounds = 0`（exec.rs:4508-4527）。
- `prompt_ran` 的消费链现成：lm.rs `take_prompt_ran` → `plan.chunks[0].len = ran`
  → 步末正常采样 → 下一 lent 步从 ran 续 prefill。
- captures 每步重问自愈（记录 31），续步 plan 天然重算，无需补发。

## 2. 三闸门改动清单（~40-60 行，另加 engine 谓词 ~15 行）

**G1｜stop 注入到 dataflow 臂**（exec.rs step() 顶部 filter，:4427）
- 现状：`stop.take().filter(单组单序列 && captures.is_empty() && cut_copies.is_empty() && remote none)`。
- 改动：允许 dataflow 路径携带 stop，条件收紧为
  `captures.is_empty() && cut_copies.is_empty()`（生产 prefix-cache-states=16 时
  between-capture 非空 → 不启用；这正是要守的状态拷贝一致性）。
  `prompt_steps_stop()`（exec.rs:4034 = `takes_prompt_cuts()`）dataflow+lent 恒 False——
  **只影响 engine 的 auto_stops 谓词（#1467），与 R1-b 通道无关，不动**（记录 28 结论）。
- G1a｜单组条件放宽：riders 步是 [lead+decoding+riders] 多组——早退只砍 lead 的微块尾，
  riders 在步首微块 m=0 已完成，truncate 从 run 起砍的是纯 lead 行；需验证
  `shapes[..run]` 的 lead.tokens() 求和与 riders 无关（shapes 是 lead 的 micros 切分）。
  **原型第一验证点**（单测夹具：riders + 早退 → answers 位一致）。

**G2｜flow_loop 边界谓词**（dataflow.rs:443-447 ahead 判定处）
- 追加：`&& !(s == 0 && m >= stop_run(&stop, p.finished[0]))`——stage0 的下一个微块 m
  一旦 ≥ 停点即不再 fill/handoff/launch（`next_work` 天然按 n_micro 停发的同型条件）。
- 停点 = 最后已 done 微块 + 1：`run_dyn = p.finished[0].max(1)`，谓词命中后固定；
  其余 stage 靠数据依赖自然收敛（mailbox 深度 2 保证 ≤4 个在飞微块排空）。
- 排空循环退出条件改 `p.finished.iter().all(|&n| n == run_dyn 后的各 stage 目标)`：
  即每 stage 的 n_micro 视图收缩为 run_dyn + s（对角线补全）。**原型第二验证点**：
  CPU 夹具（pipeline_groups 形制）断言早退步输出 = 截断后 rounds 步输出。

**G3｜记账回填**（exec.rs dataflow 臂尾，step_dataflow 返回后）
- `run = 返回的实际微块数`（flow_loop 通过 &mut 传出），复用 :4986 现有记账：
  `prompt_ran / hidden.truncate / deferred.cut` ——只需把 `n_rounds = 0` 分支的
  跳过逻辑改为 `if run < n_micro` 也走 truncate 段。

**G4｜engine 谓词（lm.rs 步组装，big 分支 :14892-14905）**
- 触发：`self.lent && decoding 非空 && decode 已等待 ≥ deadline`（新，非请求到达）。
  deadline 起步 = 1 个 itl 目标 × 系数（`--r1b-deadline-ms`，默认 0=关闭，bit-safe）。
- 通道：复用 `set_prompt_stop(Arc<AtomicU64>, seen)` 形制；engine 侧维护
  "decode 饥饿计数"原子（每完成一次 decode 采样 +1），谓词 = 计数在步开始快照后未增。
- 门：仅 `dataflow && stop-eligible(G1 条件)` 时注入；不满足 = 现状（整步跑完）。

## 3. 验证阶梯

1. CPU 单测（dev 可跑）：夹具早退位一致 ×{captures 空/非空, riders, taper, mailbox depth 2}。
2. `--long-dataflow` dev 单卡道（2 stage 模拟）：storm 夹具 cold4 + 暖流 tg 曲线。
3. 生产 A/B（授权窗）：cur1231 vs cur1231+r1b；判据 starve/pf_active 57.6%→≤25%、
   cold4 ≤282s×1.15、after-restore 窗 ≥40 tok/s 不回退、错误全零。

## 4. 风险与回退

- drain 期间 stage 仍占 VRAM（lent 的步缓冲驻留）——G2 停发即释放 fill pinned，
  实测 VRAM 曲线确认。
- 与 `--long-dataflow-async`（queued/early 谓词）交互：原型先 dataflow 同步臂，
  async 臂第二阶段再开。
- 回退 = argv 不设 deadline（默认关闭）；bin 内 `prompt_stop` 注入点唯一。

## 5. 经济性预估（记录 32/34 数据）

每解冻 5 s 级 decode 流付 1.5-2 s drain；本 boot starve 672 s / pf_active 1166 s。
若 R1-b 把 starve 57.6%→25%，全窗 tg_agg 26.95 → ~33（+23%），暖流 p50 40.3 向
2 流 73.2 的乘算行为靠拢——这是聚合乘算之外的第二条把手。
