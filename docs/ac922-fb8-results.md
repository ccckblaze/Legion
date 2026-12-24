# fb8 电池结果：--prefix-cache-states 16 完全消解冷却-复活崩塌（2026-12-24）

## 设计

同 fb6/fb7 协议与 bin（c97f3f6e），单臂 p16（--prefix-cache-states 16，其余同 base）。
对照=fb7 base7（崩塌 wall 跨 boot 复现方差 <1.2%，直接引用不重跑）。
依据：fill 4 链 + 波 8 行 = 12 个独立对话竞争 8+2=10 个驻留槽，r1 后槽位挤出，
r2/r3 走全量 revive；p16=18 槽 ≥ 需求。

## 数据（wave8 r1→cool300s→r2→cool→r3）

| 配置 | R1 | R2 | R3 |
|------|----|----|----|
| base（states 8, fb6+fb7 共 4 次复现） | 8.8-8.9s / agg 85-87 | 117.2-118.5s / agg 6.5-6.6 | 116.3-117.7s / agg 6.5-6.6 |
| **p16（states 16）** | 9.0 / 85.4 | **8.6 / 89.2** | **8.3 / 92.3** |

- r2/r3 全 8 行 cached 保持 7168（base 崩至 5120）；wall ×13.7、聚合 ×14 恢复。
- **崩塌根因结案**：驻留态槽位容量不足导致的驱逐-复活循环。不是哈希税（fb7 scc 判负）、
  不是批形（fb6 l32 判负）、不是 SLO 旗标（与 pipeline-groups≥2 互斥）。

## 无损与成本

- 旗标只改驻留槽数，不改数值路径：p16 的 fill md5 与 base/scc 同 salt 全同
  （088cf29801/32e1fb7172/7768e24dfb/95c14e389c）。**PASS**。
- 成本：states 默认驻 pinned host RAM（非 VRAM），~55 MiB/槽/GPU；
  18 槽 ×2 GPU ≈ 2.0 GiB host RAM，车道/生产余量充足。

## 生产含义（6 卡形态，待授权变更后验证）

- 生产现值 `--prefix-cache-states 8`、`--max-seqs 16`：最坏 16 活跃链 + fill 系竞争 10 槽，
  槽压力比车道更重。本 boot（legion-6-20261224-125243）深窗 1720 请求中
  cached≥90% 1674、全冷/部分命中 46 条，**冷面 wall p50=447 s、max=738 s**——
  与车道崩塌同构，正是超时风险来源。
- 建议：`--prefix-cache-states 16`（=max-seqs，槽=18）。纯旗标改动、bit 中性、
  重启一次生效；变更后复测冷面 wall 与夜间低峰后首批请求时长。
- 若槽仍不足（>16 并发深窗链），方向是同比例抬 states；`--prefix-states-vram` 不适用
  （VRAM 已满，host 驻留正是本设计的选择）。
