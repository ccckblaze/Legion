# AC922 · form A（回填窗允许成窗）配对实验设计（2026-12-19）

状态：**未测量**。本文档只定形状与判据，数字一律待 dev 配对出账后回填。

## 背景（一手证据锚点）

- 挂钩现成：`LEGION_PIPE_ALLOW_LEND`（`src/engine/lm.rs:13490`）+ 逐步热读
  `pipe_allow_lend_live()`（:13502，配 `LEGION_PIPE_ALLOW_LEND_FILE` 供同 boot 双臂翻转）；
  executor 侧 `set_pipe_allow_lend`（`src/engine/lm/pipe.rs:262` →
  `src/model/core/exec.rs:1030`）。#60.24 form A 立案时判"非 bitwise（行按组推进而非整批）"。
- §69.25（12-19 生产 6 卡 boot，只读）：暖稳态 `veto_lend=0`、formed 48.4 %、round 中位 21.9 ms。
  lend 对**轮转窗否决**在生产暖态不是主因；它的实测代价在 `restore_cache` 后的回填窗
  （hit_rate 0.611→0.942 爬 15-20 s，rider 高发期——行仍 lent/回填中，窗不形）。
- `--long-lend-max-s 600` + 120 s 冷却已上线生产（docs/ac922-long-lend-starvation.md）。

## 假设（待裁决）

在深窗冷入→复活→回填这条路径上，回填窗内放开 lend 否决让轮转窗成窗，
能把回填期的聚合 decode 抬起来；代价是回填期步墙钟拉长、后续 prefill 排队时间增加。

## 实验形状（dev GPU3 单车道，两 boot 各自开关，另加同 boot 文件翻转臂）

- 臂 A：`LEGION_PIPE_ALLOW_LEND=0`（现行为）；臂 B：`=1`。
- 夹具：`eval/ct-revive-dev.py` 同款——冷 4×262K 入、重启、4 并发复活；
  复活窗后 60 s 为回填窗，正好落在 hit_rate 爬升段。
- 读数（全部来自本 boot 日志，不做跨 boot 混读）：
  1. `decode window formation`：回填窗内 formed 比例、veto_lend 计数（臂 B 预期 veto_lend 不再否决）。
  2. 回填期聚合 tg：revive 阶段每流 `ctok/span` 与四条之和（配对判据主数）。
  3. 冷 prefill 侧回冲：本 boot 后续冷入的 `queue_ms` p90 与 `span`（负外部性）。
  4. 质量：非 bitwise 声明生效——det×3 两臂各自闭合即可，不要求跨臂同 sha（推进形状不同）。
- 判据（预登记）：
  - **过**：臂 B 回填窗聚合 tg ≥ 臂 A ×1.3，且冷入 queue p90 ≤ 臂 A ×1.2。
  - **不过即结案**：聚合 <×1.15 或 queue >×1.5；把 §60.24 form A 标"实测判负"。
- 预算：两 boot + 夹具 ≈ 3-4 h（GPU3 在 tqpair 之后）。不与 tier-TQ 配对混跑同一 tier 目录。

## 关联

- 与层 2 主线（轮转窗乘算）同题；§69.25 已把预算从"lend 否决"改记"行数不足 + 回填窗"。
- 若过门，再谈进生产 lane.env（默认 off，flag 上线灰度）；不过门则维持 #60.24 现状仅存档。
