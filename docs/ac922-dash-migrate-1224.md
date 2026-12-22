# dash-migrate-1224：legion-gh 面板线迁移（2026-12-22）

## 内容

以 srv-1222 基座（c73e970f）cherry-pick upstream `dash-panel` 分支全部 11 个面板提交
（6a374bb4 → 7a8689d5），加 3 个本地修复，共 14 提交，分支 `dash-migrate-1224`。

面板提交：冷层 TUI/网页卡与盘命名、GPU NUMA 节点、每卡内存带宽表、全卡展示与整齐布局、
Legion 自有字节分解、带宽/链路折线、VRAM 五段条（weights/KV/states/experts/compute）、
完成请求二级页与抽屉、wall 分段标签。

本地修复（迁移冲突与上游自身问题）：
- `7d7569a5` stats.rs：GPU 分区选择后 `gpus` 需 `mut` 供 rank merge；`host_gpus` 去 `mut`。
- `eaea76b3` tui.rs：`VramParts.experts` 直接取 `expert_slot_bytes`（该字段是各层槽数×槽字节
  的累计总字节，见 `report/tests.rs:34` 断言）；上游原式再乘 `expert_slots`，双重相乘溢出
  （实测 85.5 TB vs 真实 15.7 GiB）。
- `e6c95b31` metrics.rs：`MeteredEngine` 补转发 `conv_disk_desc`，否则 `/` 面板盘名恒 null
  （`conv_stats` 有转发而此字段漏了）。

冲突解决要点：
- `conv_tier.rs`：保留 srv 的 `blob_cache_bytes` 行，并入上游 held/cap/disk 字段。
- `lm.rs` boot 行：丢弃 4f985c78 的重复整块，把 `disk_desc` 手工并入 srv 版（保留 stale-shards 字段）。
- `StatsSnapshot` 更名 `ConvTierSnap` 全量跟进（0 残留）。
- srv 自有字段（waiting_oldest_ms / expert_dec_* / wall_grants）未回退；node --test 60 全绿。

## 构建与冒烟（GPU3，e6c95b31）

二进制 `/data/work/legion/bin-1224d`，sha256 `b1bff87042ffea9b1a1cad33a5650b934b61fb9942c2f80ba5f7758f4852acd0`。

nemo MXFP4 单卡（:8141，带 `--conv-disk`）验收全过：
- `/v1/stats`：`engine.conv_tier` 带 held/cap/disk_read/disk_write；`gpus[].numa_node`（GPU3=8）；
  `header.conv_disk_desc` = "nvme0n1 Dell Express Flash PM1725b 6.4TB AIC ssd"。
- `vram_parts.experts` = 18.95 GiB，与 boot 日志 15.75 GiB + staging 量级一致（修复前 85.5 TB）。
- `/` webui 新面板 JS（dashboard.js 含 vram_parts/conv_tier/numa_node）；`/monitoring/` 代理正常。
- det3r 三轮对拍 DETERMINISM-PASS（6 prompt 全同哈希）。

## 上生产

未上。需按纪律：确认生产 5 分钟无流量 → 断旧进程 → 新端口验证或经批准原位替换。
两笔生产注意：① `eaea76b3`/`e6c95b31` 修的是面板显示口径，不改数值路径；② 生产 argv 有
`--conv-disk`，`conv_disk_desc` 修复上产后冷层卡才显示盘名。
