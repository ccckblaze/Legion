# 1226b2 生产切换收尾（2026-12-27 01:40 CST）

## 1. CUDA 901 图谱捕获拒绝 — 结案：一次性、已自愈、非回归源

- 计数：`CUDA status 901` 全 boot 仅 1 次（17:15:12Z），伴随 `paged_attn
  CUDA launch failed (2)`（cudaErrorMemoryAllocation）2 次（17:15:12 /
  17:15:45）。此后 30+ 分钟零复发。
- 触发窗：d2w n=8 曲线（8×8K 流）与 reviveprobe 负载叠加、max-seqs 高位的
  捕获瞬间分配失败 → stream capture invalidated（901）。#1401 兜底按设计
  生效：该 step shape 转入无重放串行发射，每 256 次启动重试实例化
  （graph_oom.rs RETRY_EVERY=256），日志无 "step without its CUDA graph
  failed"，服务无损。
- 归因裁定：n=2 复测（低峰、无 901 窗口）= 60.01/61.14，与 901 前的
  d2w-b2.log 61.17-62.33 一致 → **901 不解释 n=2 读数**。

## 2. d2w 暖窗曲线归因 — "n=2 72" 对照作废

- 交接口径的 fill1226-mb2 对照（n=2 72 / n=4 82 / n=8 110）原始日志
  （legion-6-20261226-222459-fillmb2.log）为 0 行空文件，读数无存档可考，
  **对照无效**。
- 1226b2 现值（同一 boot、两轮独立复测）：n=2 **61-62** / n=4 85-89 /
  n=6 101-102 / n=8 123-131。单流 61.6-63.4，128tok 窗。
- 斜率 n2→n8 = 62→127（2.05×），与层 2 结论一致：并发乘算仍受每行串行
  pipeline 遍历延迟地板约束，非带宽。

## 3. #1479 生产生效 — 确认生效，0 日志行为开关门控

- `draft depth:` 行由 `stats::logging()`（`--stage-graph-stats`）门控，
  生产 argv 无该旗标 → 0 行是预期，不代表未生效。
- 探测逻辑（计时无草稿轮、停稿、复探）无条件运行（f39ebf22，仅日志门控）。
- `/v1/stats` 实证：spec = {drafted 389, accepted 333, 接受率 85.6%,
  by_position [[212,193],[160,128]]}，定价窗口在暖流量中正常出稿。

## 4. 生产健康快照（01:40 CST）

- reviveprobe: turn1 12.2s（33.6K 冷入）/ turn2 wall 0.8s（复活税修复在位）。
- expert cache hit_rate 0.9997+，swaps 669-671/512步，conv-tier hydrate 正常。
- 6 卡占用 14.0-14.8 GiB/16 GiB（岛内），GPU3/4 外置 0 MiB（正确未入生产）。
