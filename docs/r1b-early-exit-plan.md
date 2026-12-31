# R1-b：dataflow 步早退（暖路 decode 让位）实施预案

**修订记录（2026-12-31）**：设计稿 G1-G4 收敛为 v0.3 原型——常量时间门 `--flow-stop-ms`，
不再走 engine 饥饿谓词（G4 暂缓）。本文 §0/§2 已按实现更新，§1 因果链与 §4 经济性不变。

状态：**v0.3 原型已在工作树**（legion-wt-bump1232 @ r1b-draft，基于 32faa77f；
commits 46e8f458 → 3c7fd6b8 机制+测试）。`--flow-stop-ms 0`（默认）= 关闭 = bit 中性。

## 0. v0.3 实现语义（以代码为准）

- 参数链：`--flow-stop-ms`（serve.rs）→ `LmConfig.flow_stop_ms`（lm.rs）→
  `exec.set_flow_stop_ms()`（lm.rs set_dataflow 区）→ `Flow.stop_ms`（dataflow.rs）。
- 准入（exec.rs step() `flow_lead` gate，~:4535）：`flow_stop_ms>0` 且 riders 步
  （`pipeline_riders`）且 `captures.is_empty() && cut_copies.is_empty() && remote.is_none()`
  且 groups 恰为 [riders…, lead]、riders 全 decode 行、lead 单序列非 verify 无 media、
  `taper::splits(lead.logits)` 且 `flow_ends_early(lead)`。命中则 lead 微块的
  `GroupShape.flow_lead=true`（core.rs 新字段）。
- 切点（dataflow.rs flow_loop，~:466）：`k = max(p.launched)`（已排队图不可撤回，
  切点取最远已发微块之后）；`k>1 && k<n_run && shapes[k-1] 含 lead 组 &&
  ms_since(t0) >= stop_ms` → `n_run=k; defcut=k`。每步只切一次。
- Epilogue（dataflow.rs ~:598）：`prompt_ran = Σ shapes[..k] 中 flow_lead 组 tokens`
  （纯 lead 进度，riders 不计）；`sinks.1[k..]` 各 clear；`sinks.0.cut(k, sinks.1)`；
  debug 日志 "a dataflow step ended early for a waiting decode sequence"。
- 与 rounds 臂共享出口记账（`prompt_ran / hidden.truncate / deferred.cut`，
  exec.rs:4986-5010 原路径），engine 侧 `take_prompt_ran` → 续 prefill 链不变（§1）。

## 1. 因果链（为什么早退在 token 语义上安全）

- `step_dataflow` 出口后**必然回到 rounds 出口共享段**：`hidden.truncate(run)` /
  `deferred.cut(run, …)` / `prompt_ran = Σ shapes[..run]`（exec.rs:4986-4990）。
- `prompt_ran` 的消费链现成：lm.rs `take_prompt_ran` → `plan.chunks[0].len = ran`
  → 步末正常采样 → 下一 lent 步从 ran 续 prefill。
- captures 每步重问自愈（记录 31），续步 plan 天然重算，无需补发。
- riders 微块恒为 m=0（micro_chunks 先 riders 后 lead parts，exec.rs:5113+），
  切点 k>1 保证其行不被砍；lead 行 last_only 在末 part（taper::micro_logits），
  切掉的尾 part 无采样行。

## 2. 验证阶梯

1. CPU 单测（capture::tests）：`a_dataflow_step_cut_mid_chunk_continues_bit_identical`
   ——riders+lead（micro=16，PROMPT=320，2/3 stage 两种 cuts）：stop=1ms 断言
   切臂 rows = 全程步 rows 去掉最后（lead 末行落在续步）、续步 rows = 全程末行、
   两 seq 槽 state_digests 与全程一致；stop=0 断言无切。**已过**（r1b-ut2 8/8）。
   全库回归 **3969/0/352 绿**（r1b-full.log，rc=0，07:52 CST）。
   定向集成 `residency.rs` 1/1、`pipeline_groups.rs` 10/10 绿（r1b-int.log，rc=0，
   08:03 CST）；two_pairs 系 lib 内 tp_pair 单测，已随全量覆盖。
   **备用二进制**：`/data/work/legion/bin-1232b-r1b/legion`（md5
   `08cc56982ee22e1fc82d943d1e63f4c3`，树 @4f70e919）。CLI 冒烟过（09:07 CST）：
   `--flow-stop-ms` help 正常、非数字被 clap 拒、合法值启动至模型加载。注：版本横幅
   显示 `80c64e16`——build.rs git 戳未随 HEAD 刷新（共享 target + rerun-if 不含 .git
   的存量 quirk），代码内容以树哈希为准。
2. `--long-dataflow` dev 卡道：storm 夹具 cold4 + 暖流 tg 曲线（待 GPU 窗口）。
3. 生产 A/B（授权窗）：cur vs cur+flow-stop；判据（记录 34 全窗口径，
   `snap1231c.py` 定义 starve = pf_active 且 dec==0）：starve_pct 66.2%→≤30%、
   tg_agg 17.5→≥25、cold4 ≤282s×1.15、after-restore 窗 ≥40 tok/s 不回退、错误全零。

## 3. 风险与回退

- drain：切点取 `max(p.launched)` 后，在飞图自然跑完——不撤回已发工作，无一致性窗口。
- `--long-dataflow-async` 交互：queued/early 谓词下 `p.launched` 语义仍为已发图数，
  原型先同步臂，async 臂另票。
- 回退 = 不设 `--flow-stop-ms`（默认 0）；bin 内注入点唯一。
- 常量时间门是保守近似：真实目标（G4）是 decode 饥饿谓词驱动，留待 engine 票。

## 4. 经济性预估（记录 32/34 数据）

每解冻 5 s 级 decode 流付 drain（已排队图的尾）；本 boot starve 672 s / pf_active
1166 s。若 R1-b 把 starve 57.6%→25%，全窗 tg_agg 26.95 → ~33（+23%），暖流 p50
40.3 向 2 流 73.2 的乘算行为靠拢——这是聚合乘算之外的第二条把手。
