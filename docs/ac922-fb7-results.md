# fb7 电池结果：--conv-state-cache-mib 判负——崩塌主体不是 sidecar 哈希税（2026-12-24）

## 设计

与 fb6 同协议、同 bin（bin-bump-1225b / c97f3f6e）、同车道（外置板 GPU3,4，--gpus 2）：
boot→500s warmup→fill 26246×4→wave8 r1→cool 300s→r2→cool→r3。
臂：base7（对照）/ scc（--conv-state-cache-mib 2048，把已验证 state sidecar 留在 RAM）。

## 数据

| 臂 | R1 wall/agg | R2 wall/agg | R3 wall/agg |
|----|----|----|----|
| base7 | 8.9/86.2 | 117.2/6.6 | 117.3/6.5 |
| scc   | 9.2/83.1 | 116.1/6.6 | 115.9/6.6 |

- base7 与 fb6 base 完全同构（8.8→118.5→117.7 vs 8.9→117.2→117.3）：崩塌是**跨 boot 稳态**，
  复现率 6/6 波。
- 每行 cached 在 r2/r3 一致从 7168 退到 5120 为主（两臂相同）——驻留态过期形态固定。

## 裁决

1. **scc 判负**：2 GiB state cache 只买到 ~1 s（116.1 vs 117.2）。含义：**F1+F3 修复
   （滚动表哈希 + scope 重叠，已确认在 c97f3f6e 主线内，`ba71a76c` 起）+ sidecar RAM 缓存
   三者叠加后，revive 的哈希/盘读段已不在关键路径上**——117 s 崩塌的主体是
   **驻留态过期后的重 prefill + 护航串行**，不是复活税。
2. 由此修正 fb6 的把手排序：revive 税票（B）对该画像**收益封顶 ~1 s/波**；
   生产收益要另找——暖路 3.5-4.2 s/轮的税里 hydrate 段占比小，大头在别处（回填/重验证）。
3. 崩塌构成（fb6 阶梯证据 + 本轮 cached 形态）：8 行波每行需从 5120 点重走 ~2.1K token
   prefill 并逐行串行护航（16→98 s 递增）。`--prefix-cache-states 8` 恰等于波宽 8，
   fill 4 链+波 8 链=12 链竞争 8+2 槽，r1 后槽位已被挤出，r2/r3 全走冷路。

## fb8 候选（下一步）

- **p16：`--prefix-cache-states 16`**（+2 尾窗槽=18 ≥ 12 链）。若驻留态不再被挤出，
  r2/r3 应回到 r1 形态（~9 s）。成本：16×55 MiB×2 GPU ≈ 1.7 GiB pinned host RAM（默认
  存 host，非 VRAM）。旗标现成、bit 中性（不改数值路径，只改驻留容量）。
- 若 p16 有效，生产建议同步评估 states 容量与典型并发波宽的关系，这是纯配置票。
